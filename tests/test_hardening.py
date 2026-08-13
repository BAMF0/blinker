"""Tests for production hardening: HTTP retries, fetch failure semantics,
deterministic Qdrant point ids, and LLM cost gating in the actions pipeline."""
from __future__ import annotations

from datetime import datetime, timezone

import httpx
import pytest
import respx
from sqlmodel import Session, SQLModel, create_engine

from blinker.sources.github import GitHubSource


@pytest.fixture(autouse=True)
def _no_retry_wait(monkeypatch):
    """Zero out tenacity backoff so retry tests stay fast."""
    monkeypatch.setattr("blinker.utils.http._WAIT_SCALE", 0.0)


def _issue_json(number: int, updated_at: str, state: str = "open") -> dict:
    return {
        "number": number,
        "title": f"Issue {number}",
        "body": f"Body {number}",
        "state": state,
        "html_url": f"https://github.com/owner/repo/issues/{number}",
        "created_at": "2024-01-01T00:00:00Z",
        "updated_at": updated_at,
        "labels": [],
    }


_REPO_URL = "https://api.github.com/repos/owner/repo"


def _repo_ok():
    return respx.get(_REPO_URL).mock(return_value=httpx.Response(200, json={"id": 1}))


# ---- GitHub retries + failure semantics ---------------------------------------


@respx.mock
def test_github_retries_429_then_succeeds() -> None:
    _repo_ok()
    route = respx.get(f"{_REPO_URL}/issues").mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "0"}),
            httpx.Response(200, json=[_issue_json(1, "2024-06-01T00:00:00Z")]),
        ]
    )
    source = GitHubSource(token="token")
    bugs = list(source.fetch(upstream_repo="owner/repo"))
    assert len(bugs) == 1
    assert route.call_count == 2


@respx.mock
def test_github_page_failure_fails_fetch() -> None:
    """A page that keeps failing must fail the whole fetch (no silent holes:
    the run is marked failed and the incremental cursor is not advanced)."""
    _repo_ok()
    base = f"{_REPO_URL}/issues"
    respx.get(base, params={"page": 1}).mock(
        return_value=httpx.Response(
            200,
            json=[_issue_json(1, "2024-06-03T00:00:00Z")],
            headers={"Link": f'<{base}?page=2>; rel="next", <{base}?page=2>; rel="last"'},
        )
    )
    respx.get(base, params={"page": 2}).mock(
        return_value=httpx.Response(500, json={"message": "boom"})
    )

    source = GitHubSource(token="token", fetch_workers=1)
    with pytest.raises(RuntimeError, match="pages \\[2\\] failed"):
        list(source.fetch(upstream_repo="owner/repo"))


@respx.mock
def test_github_400_does_not_retry() -> None:
    _repo_ok()
    route = respx.get(f"{_REPO_URL}/issues").mock(
        return_value=httpx.Response(400, json={"message": "bad request"})
    )
    source = GitHubSource(token="token")
    with pytest.raises(httpx.HTTPStatusError):
        list(source.fetch(upstream_repo="owner/repo"))
    assert route.call_count == 1  # permanent error: no wasted retries


# ---- OpenRouter embedder retries ----------------------------------------------


@respx.mock
def test_openrouter_embedder_retries_429() -> None:
    from blinker.embed.openrouter import OpenRouterEmbedder

    route = respx.post("https://openrouter.ai/api/v1/embeddings").mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "0"}),
            httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2, 0.3]}]}),
        ]
    )
    emb = OpenRouterEmbedder(api_key="k", model="m")
    vectors = emb.embed_texts(["hello"])
    assert vectors == [[0.1, 0.2, 0.3]]
    assert route.call_count == 2
    assert emb.dim == 3


@respx.mock
def test_openrouter_embedder_400_fails_fast() -> None:
    from blinker.embed.openrouter import OpenRouterEmbedder

    route = respx.post("https://openrouter.ai/api/v1/embeddings").mock(
        return_value=httpx.Response(400, json={"error": "bad model"})
    )
    emb = OpenRouterEmbedder(api_key="k", model="m")
    with pytest.raises(httpx.HTTPStatusError):
        emb.embed_texts(["hello"])
    assert route.call_count == 1


# ---- Deterministic Qdrant point ids --------------------------------------------


def test_point_id_for_bug_is_deterministic() -> None:
    from blinker.embed.qdrant_client import point_id_for_bug

    a = point_id_for_bug(42)
    b = point_id_for_bug(42)
    c = point_id_for_bug(43)
    assert a == b
    assert a != c
    # Must be a valid UUID string for Qdrant.
    import uuid

    uuid.UUID(a)


# ---- Actions pipeline: hash gate skips LLM refinement --------------------------


@pytest.fixture(name="session")
def session_fixture():
    engine = create_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)
    with Session(engine) as s:
        yield s


def _seed_cluster(session) -> None:
    from blinker.models.bug import Bug, BugSource, BugStatus
    from blinker.models.cluster import Cluster, ClusterMembership

    bug1 = Bug(source=BugSource.LAUNCHPAD, source_id="100", package="foo",
               title="Crash on startup", body="segfault", status=BugStatus.OPEN,
               severity="High", updated_at=datetime.now(timezone.utc))
    bug2 = Bug(source=BugSource.LAUNCHPAD, source_id="101", package="foo",
               title="Crash too", body="segfault", status=BugStatus.OPEN,
               severity="High", updated_at=datetime.now(timezone.utc))
    session.add_all([bug1, bug2])
    session.flush()
    cluster = Cluster(package="foo", canonical_bug_id=bug1.id, member_count=2, rank_score=80.0)
    session.add(cluster)
    session.flush()
    bug1.cluster_id = cluster.id
    bug2.cluster_id = cluster.id
    session.add(ClusterMembership(cluster_id=cluster.id, bug_id=bug1.id, confidence=0.9))
    session.add(ClusterMembership(cluster_id=cluster.id, bug_id=bug2.id, confidence=0.9))
    session.commit()


def _patch_pipeline_env(session, monkeypatch):
    from blinker.actions import pipeline as pipe_mod

    class _Ctx:
        def __enter__(self):
            return session

        def __exit__(self, *a):
            return None

    monkeypatch.setattr(pipe_mod, "session_scope", lambda: _Ctx())

    import blinker.ui as ui_mod

    def _noop_progress(*args, **kwargs):
        class _Fake:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return None

            def add_task(self, *a, **kw):
                return 0

            def update(self, *a, **kw):
                pass

        return _Fake()

    monkeypatch.setattr(ui_mod, "make_progress", _noop_progress)


def test_actions_second_run_skips_llm(session, monkeypatch) -> None:
    """Unchanged clusters must not spend LLM calls on re-runs (daemon cost)."""
    from blinker.actions.agent import _rule_fallback
    from blinker.actions.pipeline import generate_actions
    from blinker.config import Settings

    _seed_cluster(session)
    _patch_pipeline_env(session, monkeypatch)

    refine_calls: list[int] = []

    def fake_refine(agent, cv, candidates):
        refine_calls.append(cv.cluster_id)
        return _rule_fallback(cv, candidates)

    monkeypatch.setattr("blinker.actions.pipeline.build_agent", lambda settings: object())
    monkeypatch.setattr("blinker.actions.pipeline.refine_actions", fake_refine)

    settings = Settings(sqlite_path=":memory:", openrouter_api_key="test")  # type: ignore[call-arg]

    first = generate_actions(settings, package="foo", dry_run=False)
    assert first.generated > 0
    calls_after_first = len(refine_calls)
    assert calls_after_first > 0

    second = generate_actions(settings, package="foo", dry_run=False)
    assert len(refine_calls) == calls_after_first  # no new LLM calls
    assert second.generated == 0
    assert second.reused > 0


def test_actions_force_reruns_llm(session, monkeypatch) -> None:
    from blinker.actions.agent import _rule_fallback
    from blinker.actions.pipeline import generate_actions
    from blinker.config import Settings

    _seed_cluster(session)
    _patch_pipeline_env(session, monkeypatch)

    refine_calls: list[int] = []

    def fake_refine(agent, cv, candidates):
        refine_calls.append(cv.cluster_id)
        return _rule_fallback(cv, candidates)

    monkeypatch.setattr("blinker.actions.pipeline.build_agent", lambda settings: object())
    monkeypatch.setattr("blinker.actions.pipeline.refine_actions", fake_refine)

    settings = Settings(sqlite_path=":memory:", openrouter_api_key="test")  # type: ignore[call-arg]

    generate_actions(settings, package="foo", dry_run=False)
    n = len(refine_calls)
    generate_actions(settings, package="foo", dry_run=False, force=True)
    assert len(refine_calls) > n

"""Tests for daemon-facing API behavior: triggers, locks, schedule, status, SSE."""
from __future__ import annotations

import os
import tempfile
import warnings

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, SQLModel, select

_TEST_DB_DIR = tempfile.mkdtemp(prefix="blinker-apidaemon-test-")
os.environ.setdefault("SQLITE_PATH", os.path.join(_TEST_DB_DIR, "test.db"))

from blinker.api.main import app  # noqa: E402
from blinker.db import _engine, init_db  # noqa: E402
from blinker.models.pipeline_run import PipelineRun  # noqa: E402
from blinker.models.run_lock import acquire_lock  # noqa: E402
from blinker.models.tracked_package import TrackedPackage  # noqa: E402


def _reset_db() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=Warning)
        SQLModel.metadata.drop_all(_engine)
    init_db()


@pytest.fixture(name="client")
def client_fixture():
    _reset_db()
    with TestClient(app) as client:
        yield client


def _wait_for_run(client: TestClient, run_id: int, timeout: float = 5.0) -> None:
    """Block until the registry's future for run_id completes."""
    from blinker.api.runs import get_registry

    state = get_registry().get(run_id)
    if state and state.future is not None:
        state.future.result(timeout=timeout)


# ---- add package (form post, like the real HTMX-less form) -------------------


def test_add_package_registers_and_fetches(client: TestClient, monkeypatch) -> None:
    fetched: list[str] = []

    def fake_fetch(source, package, upstream_repo=None, trigger="cli", run_id=None, **kw):
        fetched.append(source.source.value)
        from blinker.runs import complete_run

        complete_run(run_id, "completed", counters={"bugs_fetched": 1})
        return {"bugs_fetched": 1}

    monkeypatch.setattr("blinker.cli._fetch_source", fake_fetch)

    resp = client.post(
        "/packages/add",
        data={"package_name": "newpkg", "upstream_repo": "o/r", "limit": "25"},
        follow_redirects=False,
    )
    assert resp.status_code == 303

    with Session(_engine) as session:
        tracked = session.exec(
            select(TrackedPackage).where(TrackedPackage.name == "newpkg")
        ).first()
        assert tracked is not None
        assert tracked.upstream_repo == "o/r"
        assert tracked.enabled is True

        runs = list(session.exec(select(PipelineRun).where(PipelineRun.package == "newpkg")))
        # launchpad + github → one run row per source
        assert {r.source for r in runs} == {"launchpad", "github"}
        assert all(r.trigger == "web" for r in runs)

    _wait_for_run(client, runs[0].id if runs else 0)
    assert "launchpad" in fetched


def test_add_package_rejects_bad_name(client: TestClient) -> None:
    resp = client.post(
        "/packages/add",
        data={"package_name": "BAD NAME!!", "limit": "10"},
        follow_redirects=False,
    )
    assert resp.status_code == 400


def test_add_package_rejects_bad_repo(client: TestClient) -> None:
    resp = client.post(
        "/packages/add",
        data={"package_name": "okpkg", "upstream_repo": "not-a-repo", "limit": "10"},
        follow_redirects=False,
    )
    assert resp.status_code == 400


# ---- triggers: locks + PipelineRun records ------------------------------------


def test_embed_trigger_creates_pipeline_run(client: TestClient, monkeypatch) -> None:
    monkeypatch.setattr("blinker.cli._embed_bugs", lambda settings, package, *a: 4)
    resp = client.post("/api/packages/foo/embed", json={"batch": 32, "force": False})
    assert resp.status_code == 202
    run_id = resp.json()["run_id"]
    assert run_id != 0  # real run id, not the old shared 0
    assert "blinker:runStarted" in resp.headers.get("HX-Trigger", "")

    _wait_for_run(client, run_id)
    with Session(_engine) as session:
        run = session.get(PipelineRun, run_id)
        assert run.stage == "embed"
        assert run.status == "completed"
        assert run.get_counters()["bugs_embedded"] == 4


def test_trigger_conflict_returns_409(client: TestClient, monkeypatch) -> None:
    with Session(_engine) as session:
        lock = acquire_lock(session, "foo", "embed", owner="test")
        assert lock is not None

    resp = client.post("/api/packages/foo/embed", json={"batch": 32})
    assert resp.status_code == 409
    assert "already active" in resp.json()["detail"]


def test_classify_dry_run_does_not_call_pipeline(client: TestClient, monkeypatch) -> None:
    def _boom(*a, **kw):
        raise AssertionError("dry-run must not invoke the real pipeline")

    monkeypatch.setattr("blinker.classify.pipeline.classify_and_rank", _boom)
    resp = client.post("/api/packages/foo/classify", json={"dry_run": True})
    assert resp.status_code == 200
    assert resp.json()["status"] == "completed"
    assert "clusters" in resp.json()


def test_dedup_trigger_creates_run_with_scope(client: TestClient, monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_scan(*args, **kw):
        # run_id is passed as the final positional arg by the trigger.
        captured["run_id"] = args[-1]
        from blinker.runs import complete_run

        complete_run(args[-1], "completed", counters={"candidates_total": 0})

    monkeypatch.setattr("blinker.cli._run_dedup_scan_only", fake_scan)
    resp = client.post("/api/packages/foo/dedup", json={"stage": "scan", "scope": "all"})
    assert resp.status_code == 202
    run_id = resp.json()["run_id"]
    _wait_for_run(client, run_id)
    with Session(_engine) as session:
        run = session.get(PipelineRun, run_id)
        assert run.stage == "scan"
        assert run.scope == "all"
        assert run.status == "completed"


# ---- schedule endpoints --------------------------------------------------------


def test_schedule_roundtrip(client: TestClient) -> None:
    resp = client.get("/packages/foo/schedule")
    assert resp.status_code == 200
    assert "Schedule" in resp.text

    resp = client.post(
        "/packages/foo/schedule",
        data={
            "enabled": "on",
            "fetch_interval_minutes": "30",
            "scan_interval_minutes": "120",
            "verify_enabled": "on",
            "upstream_repo": "o/r",
        },
    )
    assert resp.status_code == 200

    with Session(_engine) as session:
        tracked = session.exec(
            select(TrackedPackage).where(TrackedPackage.name == "foo")
        ).first()
        assert tracked.enabled is True
        assert tracked.fetch_interval_minutes == 30
        assert tracked.scan_interval_minutes == 120
        assert tracked.verify_enabled is True
        assert tracked.classify_enabled is False  # unchecked checkbox omitted
        assert tracked.upstream_repo == "o/r"


# ---- status / health / active runs --------------------------------------------


def test_status_endpoints(client: TestClient) -> None:
    resp = client.get("/api/status")
    assert resp.status_code == 200
    data = resp.json()
    assert "sqlite_size_mb" in data
    assert "running_runs" in data

    resp = client.get("/status")
    assert resp.status_code == 200
    assert "System Status" in resp.text


def test_health(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_active_runs_badge(client: TestClient) -> None:
    resp = client.get("/api/active-runs/badge")
    assert resp.status_code == 200
    assert resp.text == ""  # idle → no pill

    with Session(_engine) as session:
        session.add(PipelineRun(package="foo", stage="fetch", status="running"))
        session.commit()

    resp = client.get("/api/active-runs/badge")
    assert "1 run active" in resp.text


# ---- SSE stream -----------------------------------------------------------------


def test_sse_stream_terminal_run(client: TestClient) -> None:
    with Session(_engine) as session:
        run = PipelineRun(
            package="foo", stage="embed", status="completed", trigger="web",
        )
        run.set_counters({"bugs_embedded": 12})
        session.add(run)
        session.commit()
        run_id = run.id

    with client.stream("GET", f"/api/packages/foo/runs/{run_id}/stream") as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        body = "".join(resp.iter_text())

    assert "event: progress" in body
    assert "event: complete" in body
    assert "bugs embedded: 12" in body


def test_sse_stream_unknown_run(client: TestClient) -> None:
    with client.stream("GET", "/api/packages/foo/runs/99999/stream") as resp:
        body = "".join(resp.iter_text())
    assert "event: complete" in body
    assert "run not found" in body


# ---- runs pages -----------------------------------------------------------------


def test_index_lists_tracked_package_without_bugs(client: TestClient) -> None:
    """A freshly-added package (0 bugs) must still appear on the index."""
    with Session(_engine) as session:
        session.add(TrackedPackage(name="freshpkg", enabled=True))
        session.commit()

    resp = client.get("/")
    assert resp.status_code == 200
    assert "freshpkg" in resp.text
    assert "never fetched" in resp.text
    assert "scheduled" in resp.text


def test_runs_page_and_detail(client: TestClient) -> None:
    with Session(_engine) as session:
        run = PipelineRun(package="foo", stage="classify", status="completed", trigger="daemon")
        run.set_counters({"categorized": 3, "skipped": 1})
        session.add(run)
        session.commit()
        run_id = run.id

    resp = client.get("/packages/foo/runs")
    assert resp.status_code == 200
    assert "classify" in resp.text
    assert "daemon" in resp.text

    resp = client.get(f"/packages/foo/runs/{run_id}")
    assert resp.status_code == 200
    assert "categorized" in resp.text

    resp = client.get("/api/packages/foo/runs")
    assert resp.status_code == 200
    runs = resp.json()
    assert any(r["id"] == run_id and r["trigger"] == "daemon" for r in runs)

    resp = client.get(f"/api/packages/foo/runs/{run_id}")
    assert resp.status_code == 200
    assert resp.json()["counters"]["categorized"] == 3

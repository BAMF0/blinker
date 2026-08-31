"""Tests for the actions pipeline (orchestration + persistence)."""
from __future__ import annotations

import pytest
from sqlmodel import Session, SQLModel, create_engine, select

from blinker.actions.pipeline import (
    _action_content_hash,
    _bug_to_view,
    _load_cluster_view,
    _mark_stale_actions,
    _upsert_action,
    ActionRunResult,
    generate_actions,
)
from blinker.actions.types import ClusterView
from blinker.config import Settings
from blinker.dedup.clusterer import VerifiedPair, cluster_pairs
from blinker.models.action import ActionPriority, ActionStatus, ActionType, SuggestedAction
from blinker.actions.types import RefinedAction


# ---- fixtures ----------------------------------------------------------------


@pytest.fixture(name="engine")
def engine_fixture():
    engine = create_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)
    yield engine


@pytest.fixture(name="session")
def session_fixture(engine):
    with Session(engine) as s:
        yield s


def _settings() -> Settings:
    return Settings(sqlite_path=":memory:")


# ---- content hash ------------------------------------------------------------


def test_content_hash_changes_with_membership():
    from blinker.actions.types import BugView

    canonical1 = BugView(
        id=1, source="launchpad", source_id="100", source_url=None,
        title="A", body="b", status="open", severity=None, labels=None,
        package="foo", upstream_repo=None, duplicate_of_source_id=None,
        content_hash="h1", updated_at=None,
    )
    canonical2 = BugView(
        id=1, source="launchpad", source_id="100", source_url=None,
        title="A", body="b", status="open", severity=None, labels=None,
        package="foo", upstream_repo=None, duplicate_of_source_id=None,
        content_hash="h2",  # different hash
        updated_at=None,
    )
    cv1 = ClusterView(
        cluster_id=1, package="foo", rank_score=0, category=None,
        subcategory=None, rank_basis=None, canonical_bug_id=1,
        canonical=canonical1, members=[], avg_confidence=0.9,
    )
    cv2 = ClusterView(
        cluster_id=1, package="foo", rank_score=0, category=None,
        subcategory=None, rank_basis=None, canonical_bug_id=1,
        canonical=canonical2, members=[], avg_confidence=0.9,
    )
    h1 = _action_content_hash(cv1, ActionType.MARK_DUPLICATE)
    h2 = _action_content_hash(cv2, ActionType.MARK_DUPLICATE)
    assert h1 != h2


def test_content_hash_same_for_same_content():
    from blinker.actions.types import BugView

    canonical = BugView(
        id=1, source="launchpad", source_id="100", source_url=None,
        title="A", body="b", status="open", severity=None, labels=None,
        package="foo", upstream_repo=None, duplicate_of_source_id=None,
        content_hash="h1", updated_at=None,
    )
    cv = ClusterView(
        cluster_id=1, package="foo", rank_score=0, category=None,
        subcategory=None, rank_basis=None, canonical_bug_id=1,
        canonical=canonical, members=[], avg_confidence=0.9,
    )
    h1 = _action_content_hash(cv, ActionType.MARK_DUPLICATE)
    h2 = _action_content_hash(cv, ActionType.MARK_DUPLICATE)
    assert h1 == h2


# ---- upsert ------------------------------------------------------------------


def test_upsert_creates_new_action(session):
    from blinker.models.bug import Bug, BugSource, BugStatus
    from blinker.models.cluster import Cluster
    from datetime import datetime, timezone

    bug1 = Bug(source=BugSource.LAUNCHPAD, source_id="100", package="foo",
               title="A", body="b", status=BugStatus.OPEN, updated_at=datetime.now(timezone.utc))
    bug2 = Bug(source=BugSource.LAUNCHPAD, source_id="101", package="foo",
               title="B", body="b", status=BugStatus.OPEN, updated_at=datetime.now(timezone.utc))
    session.add_all([bug1, bug2])
    session.flush()
    cluster = Cluster(package="foo", canonical_bug_id=bug1.id, member_count=2)
    session.add(cluster)
    session.flush()
    bug1.cluster_id = cluster.id
    bug2.cluster_id = cluster.id
    session.commit()

    refined = RefinedAction(
        action_type=ActionType.MARK_DUPLICATE,
        cluster_id=cluster.id,
        target_cluster_id=None,
        bug_id=None,
        priority=ActionPriority.HIGH,
        confidence=0.9,
        rationale="test",
        details={"key": "value"},
    )
    status = _upsert_action(session, refined, "foo", "hash123")
    assert status == "new"

    actions = list(session.exec(select(SuggestedAction)))
    assert len(actions) == 1
    assert actions[0].action_type == ActionType.MARK_DUPLICATE
    assert actions[0].priority == ActionPriority.HIGH
    assert actions[0].content_hash == "hash123"


def test_upsert_reuses_unchanged_action(session):
    from blinker.models.bug import Bug, BugSource, BugStatus
    from blinker.models.cluster import Cluster
    from datetime import datetime, timezone

    bug1 = Bug(source=BugSource.LAUNCHPAD, source_id="100", package="foo",
               title="A", body="b", status=BugStatus.OPEN, updated_at=datetime.now(timezone.utc))
    session.add(bug1)
    session.flush()
    cluster = Cluster(package="foo", canonical_bug_id=bug1.id, member_count=1)
    session.add(cluster)
    session.flush()
    session.commit()

    refined = RefinedAction(
        action_type=ActionType.PRIORITIZE,
        cluster_id=cluster.id,
        target_cluster_id=None,
        bug_id=None,
        priority=ActionPriority.MEDIUM,
        confidence=0.7,
        rationale="test",
        details={},
    )
    _upsert_action(session, refined, "foo", "hash123")
    status = _upsert_action(session, refined, "foo", "hash123")
    assert status == "reused"

    actions = list(session.exec(select(SuggestedAction)))
    assert len(actions) == 1


def test_upsert_updates_changed_action(session):
    from blinker.models.bug import Bug, BugSource, BugStatus
    from blinker.models.cluster import Cluster
    from datetime import datetime, timezone

    bug1 = Bug(source=BugSource.LAUNCHPAD, source_id="100", package="foo",
               title="A", body="b", status=BugStatus.OPEN, updated_at=datetime.now(timezone.utc))
    session.add(bug1)
    session.flush()
    cluster = Cluster(package="foo", canonical_bug_id=bug1.id, member_count=1)
    session.add(cluster)
    session.flush()
    session.commit()

    refined = RefinedAction(
        action_type=ActionType.PRIORITIZE,
        cluster_id=cluster.id,
        target_cluster_id=None,
        bug_id=None,
        priority=ActionPriority.MEDIUM,
        confidence=0.7,
        rationale="original",
        details={},
    )
    _upsert_action(session, refined, "foo", "hash123")

    refined_updated = RefinedAction(
        action_type=ActionType.PRIORITIZE,
        cluster_id=cluster.id,
        target_cluster_id=None,
        bug_id=None,
        priority=ActionPriority.HIGH,
        confidence=0.95,
        rationale="updated",
        details={},
    )
    status = _upsert_action(session, refined_updated, "foo", "hash456")
    assert status == "updated"

    actions = list(session.exec(select(SuggestedAction)))
    assert len(actions) == 1
    assert actions[0].rationale == "updated"
    assert actions[0].priority == ActionPriority.HIGH
    assert actions[0].content_hash == "hash456"


def test_upsert_allows_multiple_request_info_per_cluster(session):
    """Two REQUEST_INFO for different bugs in the same cluster must coexist."""
    from blinker.models.bug import Bug, BugSource, BugStatus
    from blinker.models.cluster import Cluster
    from datetime import datetime, timezone

    bug1 = Bug(source=BugSource.LAUNCHPAD, source_id="100", package="foo",
               title="A", body="short", status=BugStatus.OPEN, updated_at=datetime.now(timezone.utc))
    bug2 = Bug(source=BugSource.LAUNCHPAD, source_id="101", package="foo",
               title="B", body="also short", status=BugStatus.OPEN, updated_at=datetime.now(timezone.utc))
    session.add_all([bug1, bug2])
    session.flush()
    cluster = Cluster(package="foo", canonical_bug_id=bug1.id, member_count=2)
    session.add(cluster)
    session.flush()
    bug1.cluster_id = cluster.id
    bug2.cluster_id = cluster.id
    session.commit()

    r1 = RefinedAction(
        action_type=ActionType.REQUEST_INFO,
        cluster_id=cluster.id,
        target_cluster_id=None,
        bug_id=bug1.id,
        priority=ActionPriority.LOW,
        confidence=0.7,
        rationale="needs info A",
        details={"bug": "A"},
    )
    r2 = RefinedAction(
        action_type=ActionType.REQUEST_INFO,
        cluster_id=cluster.id,
        target_cluster_id=None,
        bug_id=bug2.id,
        priority=ActionPriority.LOW,
        confidence=0.6,
        rationale="needs info B",
        details={"bug": "B"},
    )

    s1 = _upsert_action(session, r1, "foo", "h1")
    s2 = _upsert_action(session, r2, "foo", "h2")
    assert s1 == "new"
    assert s2 == "new"

    actions = list(session.exec(select(SuggestedAction).where(
        SuggestedAction.action_type == ActionType.REQUEST_INFO,
    )))
    assert len(actions) == 2
    assert {a.bug_id for a in actions} == {bug1.id, bug2.id}


# ---- mark_stale_actions ------------------------------------------------------


def test_mark_stale_dismisses_outdated_actions(session):
    from blinker.models.bug import Bug, BugSource, BugStatus
    from blinker.models.cluster import Cluster
    from datetime import datetime, timezone

    bug1 = Bug(source=BugSource.LAUNCHPAD, source_id="100", package="foo",
               title="A", body="b", status=BugStatus.OPEN, updated_at=datetime.now(timezone.utc))
    session.add(bug1)
    session.flush()
    cluster = Cluster(package="foo", canonical_bug_id=bug1.id, member_count=1)
    session.add(cluster)
    session.flush()
    session.commit()

    action = SuggestedAction(
        package="foo",
        cluster_id=cluster.id,
        action_type=ActionType.PRIORITIZE,
        priority=ActionPriority.HIGH,
        confidence=0.8,
        rationale="old",
        status=ActionStatus.PENDING,
        content_hash="old_hash",
    )
    session.add(action)
    session.commit()

    # The current hash is different → action should be dismissed.
    current_hashes: dict[tuple[int | None, ActionType], str] = {
        (cluster.id, ActionType.PRIORITIZE): "new_hash",
    }
    count = _mark_stale_actions(session, "foo", current_hashes)
    assert count == 1
    session.commit()

    action = session.get(SuggestedAction, action.id)
    assert action.status == ActionStatus.DISMISSED


def test_mark_stale_keeps_matching_actions(session):
    from blinker.models.bug import Bug, BugSource, BugStatus
    from blinker.models.cluster import Cluster
    from datetime import datetime, timezone

    bug1 = Bug(source=BugSource.LAUNCHPAD, source_id="100", package="foo",
               title="A", body="b", status=BugStatus.OPEN, updated_at=datetime.now(timezone.utc))
    session.add(bug1)
    session.flush()
    cluster = Cluster(package="foo", canonical_bug_id=bug1.id, member_count=1)
    session.add(cluster)
    session.flush()
    session.commit()

    action = SuggestedAction(
        package="foo",
        cluster_id=cluster.id,
        action_type=ActionType.PRIORITIZE,
        priority=ActionPriority.HIGH,
        confidence=0.8,
        rationale="current",
        status=ActionStatus.PENDING,
        content_hash="good_hash",
    )
    session.add(action)
    session.commit()

    current_hashes = {(cluster.id, ActionType.PRIORITIZE): "good_hash"}
    count = _mark_stale_actions(session, "foo", current_hashes)
    assert count == 0


# ---- generate_actions (dry-run) ----------------------------------------------


def test_generate_actions_dry_run_no_llm(session, monkeypatch):
    from blinker.models.bug import Bug, BugSource, BugStatus
    from blinker.models.cluster import Cluster, ClusterMembership
    from datetime import datetime, timezone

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

    # Patch session_scope to use our in-memory session.
    from blinker.actions import pipeline as pipe_mod

    class _Ctx:
        def __init__(self):
            self._count = 0
        def __enter__(self):
            return session
        def __exit__(self, *a):
            return None

    ctx = _Ctx()
    monkeypatch.setattr(pipe_mod, "session_scope", lambda: ctx)

    # Also patch make_progress to avoid Rich progress bars in tests.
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

    settings = _settings()
    result = generate_actions(settings, package="foo", dry_run=True)
    assert result.generated > 0
    assert len(result.candidates) > 0
    types = [c.action_type for c in result.candidates]
    assert ActionType.MARK_DUPLICATE in types
    assert ActionType.PRIORITIZE in types


# ---- generate_actions (Qdrant failure resilience) ----------------------------


def test_generate_actions_survives_qdrant_failure(session, engine, monkeypatch):
    """Qdrant failure in merge detection should not kill rule-based action persistence."""
    from blinker.models.bug import Bug, BugSource, BugStatus
    from blinker.models.cluster import Cluster, ClusterMembership
    from datetime import datetime, timezone
    from contextlib import contextmanager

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

    from blinker.actions import pipeline as pipe_mod

    @contextmanager
    def fake_scope():
        s = Session(engine)
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise
        finally:
            s.close()

    monkeypatch.setattr(pipe_mod, "session_scope", fake_scope)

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

    class FailingQdrantStore:
        def retrieve_vector(self, point_id):
            raise ConnectionError("Connection refused")
        def search_neighbors(self, *args, **kwargs):
            raise ConnectionError("Connection refused")
        def close(self):
            pass

    settings = _settings()
    result = generate_actions(
        settings, package="foo", dry_run=False, qdrant_store=FailingQdrantStore()
    )

    assert result.generated > 0
    assert result.errors == 0

    with Session(engine) as s:
        actions = list(s.exec(select(SuggestedAction)))
        assert len(actions) > 0
        types = {a.action_type for a in actions}
        assert ActionType.MARK_DUPLICATE in types


def test_generate_actions_without_llm_persists_rules(session, engine, monkeypatch):
    """Actions pipeline without an API key should persist rule-based actions via _rule_fallback."""
    from blinker.models.bug import Bug, BugSource, BugStatus
    from blinker.models.cluster import Cluster, ClusterMembership
    from datetime import datetime, timezone
    from contextlib import contextmanager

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

    from blinker.actions import pipeline as pipe_mod

    @contextmanager
    def fake_scope():
        s = Session(engine)
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise
        finally:
            s.close()

    monkeypatch.setattr(pipe_mod, "session_scope", fake_scope)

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

    settings = _settings()
    settings.openrouter_api_key = None
    result = generate_actions(settings, package="foo", dry_run=False)

    assert result.generated > 0

    with Session(engine) as s:
        actions = list(s.exec(select(SuggestedAction)))
        assert len(actions) > 0
        types = {a.action_type for a in actions}
        assert ActionType.MARK_DUPLICATE in types
        for a in actions:
            assert a.confidence == 0.0, (
                f"rule-based confidence should be 0.0, got {a.confidence}"
            )


def test_format_action_context() -> None:
    """format_action_context returns readable strings for each action type."""
    from blinker.actions.types import format_action_context

    assert format_action_context(ActionType.MARK_DUPLICATE, None) == ""
    assert format_action_context(ActionType.MARK_DUPLICATE, {}) == ""
    assert format_action_context(ActionType.MARK_DUPLICATE, {
        "canonical_source_id": "1234",
        "missing_source_ids": ["100", "101", "102"],
        "missing_bug_ids": [1, 2, 3],
    }) == "canonical #1234, 3 missing dup links"
    assert format_action_context(ActionType.MARK_DUPLICATE, {
        "missing_source_ids": ["100"],
    }) == "1 missing dup link"

    assert format_action_context(ActionType.FORWARD_UPSTREAM, {
        "github_issue_source_id": "5678",
        "launchpad_bug_ids": [1, 2],
    }) == "GH #5678, 2 LP bugs"

    assert format_action_context(ActionType.FORWARD_UPSTREAM, {
        "upstream_repo": "owner/repo",
        "launchpad_bug_ids": [1, 2, 3],
    }) == "upstream: owner/repo, 3 LP bugs"

    assert format_action_context(ActionType.CLOSE_STALE, {
        "canonical_source_id": "999",
        "open_member_ids": [5, 6],
    }) == "canonical #999, 2 open members"

    assert format_action_context(ActionType.PRIORITIZE, {
        "rank_score": 85.0,
        "member_count": 4,
        "max_severity": 0.8,
    }) == "rank=85.0, 4 members, max sev=0.8"

    assert format_action_context(ActionType.REQUEST_INFO, {
        "source_id": "5678",
        "body_chars": 57,
    }) == "bug #5678, 57 chars"

    assert format_action_context(ActionType.SPLIT_CLUSTER, {
        "avg_confidence": 0.45,
        "threshold": 0.7,
    }) == "avg confidence=0.45, threshold=0.70"

    assert format_action_context(ActionType.MERGE_CLUSTERS, {
        "cosine_score": 0.92,
        "cluster_a_canonical": "1234",
        "cluster_b_canonical": "5678",
    }) == "cosine=0.920, canonicals #1234↔#5678"

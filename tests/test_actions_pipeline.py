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

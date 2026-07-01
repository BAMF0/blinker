"""Tests for the clusterer: Union-Find over verified pairs → DB persistence."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest
from sqlmodel import Session, SQLModel, create_engine, select

from blinker.dedup.clusterer import VerifiedPair, cluster_pairs
from blinker.models.bug import Bug, BugSource, BugStatus
from blinker.models.cluster import Cluster, ClusterMembership


@pytest.fixture(name="session")
def session_fixture():
    engine = create_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)
    with Session(engine) as s:
        yield s


def _persist(session: Session, bid: int, title: str, updated=None) -> Bug:
    bug = Bug(
        id=bid,
        source=BugSource.LAUNCHPAD,
        source_id=str(bid),
        title=title,
        body="body",
        package="foo",
        status=BugStatus.OPEN,
        updated_at=updated or datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    session.add(bug)
    session.commit()
    session.refresh(bug)
    return bug


def _patch_session_scope(monkeypatch, session):
    from blinker.dedup import clusterer as cl_mod
    class _Ctx:
        def __enter__(self): return session
        def __exit__(self, *a): return None
    monkeypatch.setattr(cl_mod, "session_scope", lambda: _Ctx())


def test_no_pairs_returns_empty(monkeypatch, session):
    _patch_session_scope(monkeypatch, session)
    result = cluster_pairs([])
    assert result.total_clusters == 0
    assert result.bugs_assigned == 0


def test_single_pair_creates_cluster(monkeypatch, session):
    _patch_session_scope(monkeypatch, session)
    _persist(session, 1, "Crash on startup")
    _persist(session, 2, "Segfault on launch")

    pairs = [VerifiedPair(a=1, b=2, confidence=0.9, reason="same crash")]
    result = cluster_pairs(pairs)

    assert result.total_clusters == 1
    assert result.clusters_created == 1
    assert result.bugs_assigned == 2

    clusters = list(session.exec(select(Cluster)))
    assert len(clusters) == 1
    assert clusters[0].member_count == 2

    members = list(session.exec(select(ClusterMembership)))
    assert len(members) == 2
    # Both bugs should have cluster_id set.
    bugs = list(session.exec(select(Bug)))
    assert all(b.cluster_id is not None for b in bugs)


def test_transitive_pairing_merges_into_one_cluster(monkeypatch, session):
    """1~2, 2~3 → all in one cluster of size 3."""
    _patch_session_scope(monkeypatch, session)
    _persist(session, 1, "Bug A")
    _persist(session, 2, "Bug B")
    _persist(session, 3, "Bug C")

    pairs = [
        VerifiedPair(a=1, b=2, confidence=0.9, reason="AB"),
        VerifiedPair(a=2, b=3, confidence=0.85, reason="BC"),
    ]
    result = cluster_pairs(pairs)

    assert result.total_clusters == 1
    assert result.bugs_assigned == 3

    clusters = list(session.exec(select(Cluster)))
    assert len(clusters) == 1
    assert clusters[0].member_count == 3


def test_canonical_bug_is_most_recently_updated(monkeypatch, session):
    _patch_session_scope(monkeypatch, session)
    _persist(session, 1, "Old bug", updated=datetime(2024, 1, 1, tzinfo=timezone.utc))
    _persist(session, 2, "Recent bug", updated=datetime(2024, 6, 1, tzinfo=timezone.utc))

    cluster_pairs([VerifiedPair(a=1, b=2, confidence=0.9, reason="same")])

    cluster = session.exec(select(Cluster)).first()
    assert cluster.canonical_bug_id == 2  # more recently updated


def test_recluster_updates_existing(monkeypatch, session):
    """Re-running with the same pairs should update, not duplicate."""
    _patch_session_scope(monkeypatch, session)
    _persist(session, 1, "Bug A")
    _persist(session, 2, "Bug B")

    pairs = [VerifiedPair(a=1, b=2, confidence=0.9, reason="same")]
    cluster_pairs(pairs)

    # Re-run.
    result = cluster_pairs(pairs)
    assert result.clusters_created == 0
    assert result.clusters_updated == 1
    assert result.total_clusters == 1

    clusters = list(session.exec(select(Cluster)))
    assert len(clusters) == 1


def test_membership_confidence_uses_best(monkeypatch, session):
    _patch_session_scope(monkeypatch, session)
    _persist(session, 1, "Bug A")
    _persist(session, 2, "Bug B")

    pairs = [VerifiedPair(a=1, b=2, confidence=0.95, reason="high conf")]
    cluster_pairs(pairs)

    members = list(session.exec(select(ClusterMembership)))
    for m in members:
        assert m.confidence == 0.95


def test_orphaned_bug_cleared(monkeypatch, session):
    """Bug that was in a cluster but pair is no longer verified → cluster_id cleared."""
    _patch_session_scope(monkeypatch, session)
    _persist(session, 1, "Bug A")
    _persist(session, 2, "Bug B")
    _persist(session, 3, "Bug C")

    # First run: 1~2, 2~3 all clustered.
    cluster_pairs([
        VerifiedPair(a=1, b=2, confidence=0.9, reason="AB"),
        VerifiedPair(a=2, b=3, confidence=0.9, reason="BC"),
    ])
    bugs_after_first = {b.id: b for b in session.exec(select(Bug))}
    assert all(b.cluster_id is not None for b in bugs_after_first.values())

    # Second run: only 1~2. Bug 3 should be orphaned.
    cluster_pairs([VerifiedPair(a=1, b=2, confidence=0.9, reason="AB")])

    bugs_after_second = {b.id: b for b in session.exec(select(Bug))}
    assert bugs_after_second[1].cluster_id is not None
    assert bugs_after_second[2].cluster_id is not None
    assert bugs_after_second[3].cluster_id is None

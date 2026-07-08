"""Tests for the clusterer: Union-Find over verified pairs → DB persistence."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest
from sqlmodel import Session, SQLModel, create_engine, select

from blinker.dedup.clusterer import (
    VerifiedPair,
    cluster_pairs,
    expand_verified_pairs_for_source_clusters,
)
from blinker.models.bug import Bug, BugSource, BugStatus
from blinker.models.cluster import Cluster, ClusterMembership


@pytest.fixture(name="session")
def session_fixture():
    engine = create_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)
    with Session(engine) as s:
        yield s


def _persist(session: Session, bid: int, title: str, updated=None, source=BugSource.LAUNCHPAD) -> Bug:
    bug = Bug(
        id=bid,
        source=source,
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


def test_scoped_recluster_preserves_other_package_clusters(monkeypatch, session):
    """Running cluster_pairs for a disjoint set of bugs must not null
    ``cluster_id`` on bugs in other, still-valid clusters.

    Regression test: the orphan-clearing step previously matched every bug
    not in the current run's ``all_member_ids``, which wiped ``cluster_id``
    for healthy cross-scope clusters and made ``classify`` skip them.
    """
    _patch_session_scope(monkeypatch, session)
    # Package A cluster: bugs 1~2.
    _persist(session, 1, "Pkg A bug 1")
    _persist(session, 2, "Pkg A bug 2")
    cluster_pairs([VerifiedPair(a=1, b=2, confidence=0.9, reason="A")])

    pkg_a_cluster_id = session.exec(select(Cluster)).first().id
    assert pkg_a_cluster_id is not None

    # Disjoint run: package B cluster bugs 3~4.
    _persist(session, 3, "Pkg B bug 3")
    _persist(session, 4, "Pkg B bug 4")
    cluster_pairs([VerifiedPair(a=3, b=4, confidence=0.9, reason="B")])

    # Package A bugs must still be clustered.
    bugs = {b.id: b for b in session.exec(select(Bug))}
    assert bugs[1].cluster_id == pkg_a_cluster_id
    assert bugs[2].cluster_id == pkg_a_cluster_id
    # Package B bugs clustered too.
    assert bugs[3].cluster_id is not None
    assert bugs[4].cluster_id is not None
    assert bugs[3].cluster_id != pkg_a_cluster_id

    # Both clusters survive with their memberships intact.
    clusters = list(session.exec(select(Cluster)))
    assert len(clusters) == 2
    memberships = list(session.exec(select(ClusterMembership)))
    assert len(memberships) == 4


def test_empty_cluster_cascade_deletes_stale_categorization(monkeypatch, session):
    """When a cluster is deleted because it has no memberships left, its
    Categorization audit rows should be deleted too so a recycled cluster
    id does not inherit a stale categorization."""
    _patch_session_scope(monkeypatch, session)
    from blinker.models.categorization import Categorization

    # Bug 2 is more recently updated → canonical of first cluster is bug 2.
    _persist(session, 1, "Bug A", updated=datetime(2024, 1, 1, tzinfo=timezone.utc))
    _persist(session, 2, "Bug B", updated=datetime(2024, 6, 1, tzinfo=timezone.utc))
    _persist(session, 3, "Bug C", updated=datetime(2024, 12, 1, tzinfo=timezone.utc))

    # First run: cluster {1,2}, canonical=2 (most recent).
    cluster_pairs([VerifiedPair(a=1, b=2, confidence=0.9, reason="AB")])
    old_cluster = session.exec(select(Cluster)).first()
    old_cluster_id = old_cluster.id

    # Add a categorization audit row for this cluster.
    session.add(
        Categorization(
            target_type="cluster",
            target_id=old_cluster_id,
            category="Crash / Segfault",
            confidence=0.9,
        )
    )
    session.commit()
    assert session.exec(select(Categorization)).first() is not None

    # Second run: cluster {1,2,3}, canonical=3 (most recent). The old
    # cluster (canonical_bug_id=2) is not found by canonical_bug_id==3,
    # so a new cluster is created. The old cluster's memberships are
    # cleared (bugs 1,2 are in all_member_ids), leaving it empty → deleted.
    cluster_pairs([
        VerifiedPair(a=1, b=2, confidence=0.9, reason="AB"),
        VerifiedPair(a=2, b=3, confidence=0.9, reason="BC"),
    ])

    # The old cluster row is gone.
    old_cluster_after = session.exec(
        select(Cluster).where(Cluster.id == old_cluster_id)
    ).first()
    assert old_cluster_after is None

    # The stale categorization row for the deleted cluster id is gone.
    stale = session.exec(
        select(Categorization).where(Categorization.target_id == old_cluster_id)
    ).first()
    assert stale is None


def test_expansion_pulls_source_specific_cluster_members(monkeypatch, session):
    """A verified pair touching a cluster canonical is expanded to all members."""
    _patch_session_scope(monkeypatch, session)
    _persist(session, 1, "Crash A")
    _persist(session, 2, "Crash B")
    _persist(session, 3, "Same crash github", source=BugSource.GITHUB)

    # Create a source-specific launchpad cluster {1,2}, canonical=2 (latest).
    cluster_pairs([VerifiedPair(a=1, b=2, confidence=0.9, reason="same")])

    # Verified only between the canonical (2) and the github bug.
    verified = [VerifiedPair(a=2, b=3, confidence=0.9, reason="cross")]
    expanded = expand_verified_pairs_for_source_clusters(verified)

    # Expansion should connect both cluster members to github bug 3.
    pairs = {(p.a, p.b) for p in expanded}
    assert (1, 3) in pairs
    assert (2, 3) in pairs

    # Cluster the expanded set and ensure all three bugs are in one cluster.
    result = cluster_pairs(expanded)
    assert result.total_clusters == 1

    members = list(session.exec(select(ClusterMembership)))
    assert len(members) == 3
    assert {m.bug_id for m in members} == {1, 2, 3}

    clusters = list(session.exec(select(Cluster)))
    assert len(clusters) == 1

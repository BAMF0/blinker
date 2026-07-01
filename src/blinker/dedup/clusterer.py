"""Cluster verified duplicate pairs via Union-Find and persist to SQLite.

Pipeline:
  1. Feed each verified pair (``duplicate=True``) into :class:`UnionFind`.
  2. Collect clusters (groups of ≥2 bugs; singletons are ignored).
  3. Pick a canonical bug per cluster (highest activity = most recent update,
     tie-break by lowest source_id for stability).
  4. Upsert :class:`Cluster` rows + :class:`ClusterMembership` edges.
  5. Set ``Bug.cluster_id`` on every member.

Re-runnable: old memberships for bugs no longer in a cluster are cleared.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlmodel import Session, select

from blinker.db import session_scope
from blinker.dedup.union_find import UnionFind
from blinker.models.bug import Bug
from blinker.models.cluster import Cluster, ClusterMembership

log = logging.getLogger(__name__)


@dataclass(slots=True, frozen=True)
class VerifiedPair:
    """Input to the clusterer: a pair confirmed as duplicate by the agent."""

    a: int  # bug_id
    b: int  # bug_id
    confidence: float
    reason: str


@dataclass(slots=True)
class ClusterResult:
    """Summary of a clustering run."""

    clusters_created: int = 0
    clusters_updated: int = 0
    bugs_assigned: int = 0
    total_clusters: int = 0


def _pick_canonical(bugs: list[Bug]) -> Bug:
    """Choose the canonical bug for a cluster.

    Heuristic: most recently updated bug; tie-break by lowest source_id so the
    choice is deterministic across runs.
    """
    return max(
        bugs,
        key=lambda b: (b.updated_at or datetime.min, -int(b.id or 0)),
    )


def _clear_old_membership(session: Session, bug_ids: set[int]) -> None:
    """Remove memberships for bugs that are no longer in any cluster."""
    if not bug_ids:
        return
    old = session.exec(
        select(ClusterMembership).where(
            ClusterMembership.bug_id.in_(bug_ids)  # type: ignore[attr-defined]
        )
    ).all()
    for m in old:
        session.delete(m)


def cluster_pairs(pairs: list[VerifiedPair]) -> ClusterResult:
    """Run Union-Find over verified pairs and persist clusters.

    Idempotent: re-running with the same pairs yields the same cluster
    structure. Bugs that lose their cluster membership (because a pair was
    no longer verified as duplicate) have their ``cluster_id`` cleared.
    """
    result = ClusterResult()

    if not pairs:
        log.info("no verified pairs to cluster")
        return result

    uf = UnionFind()
    pair_meta: dict[tuple[int, int], VerifiedPair] = {}

    for pair in pairs:
        uf.add(pair.a)
        uf.add(pair.b)
        uf.union(pair.a, pair.b)
        key = tuple(sorted((pair.a, pair.b)))
        # Keep the highest-confidence verdict for the edge.
        existing = pair_meta.get(key)
        if existing is None or pair.confidence > existing.confidence:
            pair_meta[key] = pair

    groups = uf.clusters()

    with session_scope() as session:
        all_member_ids = set(uf._parent.keys())  # noqa: SLF001
        _clear_old_membership(session, all_member_ids)

        for root, member_ids in groups.items():
            if len(member_ids) < 2:
                continue

            bugs = list(
                session.exec(select(Bug).where(Bug.id.in_(member_ids)))  # type: ignore[attr-defined]
            )
            if not bugs:
                continue
            canonical = _pick_canonical(bugs)

            # Find or create the cluster keyed by canonical bug.
            existing_cluster = session.exec(
                select(Cluster).where(Cluster.canonical_bug_id == canonical.id)
            ).first()

            if existing_cluster is None:
                cluster = Cluster(
                    package=canonical.package,
                    canonical_bug_id=canonical.id,
                    member_count=len(bugs),
                )
                session.add(cluster)
                session.flush()
                result.clusters_created += 1
            else:
                cluster = existing_cluster
                cluster.package = canonical.package
                cluster.canonical_bug_id = canonical.id
                cluster.member_count = len(bugs)
                cluster.updated_at = datetime.now(timezone.utc)
                session.add(cluster)
                session.flush()
                result.clusters_updated += 1

            # Persist memberships.
            for bug in bugs:
                bug.cluster_id = cluster.id
                session.add(bug)

                # Find the best verdict between this bug and any other member.
                best: VerifiedPair | None = None
                for other in bugs:
                    if other.id == bug.id:
                        continue
                    key = tuple(sorted((bug.id, other.id)))  # type: ignore[arg-type]
                    verdict = pair_meta.get(key)
                    if verdict and (best is None or verdict.confidence > best.confidence):
                        best = verdict

                membership = ClusterMembership(
                    cluster_id=cluster.id,  # type: ignore[arg-type]
                    bug_id=bug.id,  # type: ignore[arg-type]
                    confidence=best.confidence if best else 1.0,
                    reason=best.reason if best else "canonical",
                )
                session.add(membership)
                result.bugs_assigned += 1

            result.total_clusters += 1

        # Clear cluster_id for bugs that are no longer in any cluster.
        orphaned = session.exec(
            select(Bug).where(
                Bug.cluster_id.is_not(None),  # type: ignore[attr-type]
                ~Bug.id.in_(all_member_ids) if all_member_ids else False,  # type: ignore[attr-defined]
            )
        ).all()
        for bug in orphaned:
            bug.cluster_id = None
            session.add(bug)

    log.info(
        "clustering done: %d created, %d updated, %d bugs assigned, %d total clusters",
        result.clusters_created,
        result.clusters_updated,
        result.bugs_assigned,
        result.total_clusters,
    )
    return result

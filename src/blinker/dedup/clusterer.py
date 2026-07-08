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
from blinker.models.categorization import Categorization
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


def _load_source_specific_clusters(
    session: Session,
) -> tuple[dict[int, set[int]], dict[int, int]]:
    """Return (members_by_cluster, canonical_by_cluster) for single-source clusters."""
    rows = list(
        session.exec(
            select(ClusterMembership, Bug).where(ClusterMembership.bug_id == Bug.id)  # type: ignore[arg-type]
        )
    )
    grouped: dict[int, list[Bug]] = {}
    for membership, bug in rows:
        grouped.setdefault(membership.cluster_id, []).append(bug)

    members: dict[int, set[int]] = {}
    canonical: dict[int, int] = {}
    for cluster_id, bugs in grouped.items():
        sources = {b.source.value for b in bugs}
        if len(sources) != 1:
            continue
        members[cluster_id] = {b.id for b in bugs if b.id is not None}  # type: ignore[misc]
        canonical_bug = max(
            bugs,
            key=lambda b: (b.updated_at or datetime.min, b.id or 0),
        )
        canonical[cluster_id] = canonical_bug.id  # type: ignore[assignment]
    return members, canonical


def expand_verified_pairs_for_source_clusters(
    pairs: list[VerifiedPair],
    session: Session | None = None,
) -> list[VerifiedPair]:
    """Expand verified pairs that touch source-specific cluster canonicals.

    When a verified pair connects the canonical bug of a source-specific
    cluster to another bug/cluster, we expand it into pairs that connect every
    member of that source-specific cluster to the other side. This makes the
    resulting cluster contain the full source-specific cluster rather than only
    its representative.
    """
    if not pairs:
        return []
    if session is None:
        with session_scope() as s:
            return expand_verified_pairs_for_source_clusters(pairs, s)

    members, canonical = _load_source_specific_clusters(session)
    if not canonical:
        return pairs

    canonical_to_cluster = {bug_id: cid for cid, bug_id in canonical.items()}

    expanded: list[VerifiedPair] = []
    seen: set[tuple[int, int]] = set()
    for pair in pairs:
        endpoints = (pair.a, pair.b)
        work: list[tuple[int, int]] = [(pair.a, pair.b)]
        for idx, bug_id in enumerate(endpoints):
            cluster_id = canonical_to_cluster.get(bug_id)
            if cluster_id is None:
                continue
            other = endpoints[1 - idx]
            for member_id in members[cluster_id]:
                if member_id != bug_id and member_id != other:
                    work.append((member_id, other))

        for a, b in work:
            key = tuple(sorted((a, b)))
            if key in seen:
                continue
            seen.add(key)
            expanded.append(
                VerifiedPair(
                    a=key[0],
                    b=key[1],
                    confidence=pair.confidence,
                    reason=pair.reason,
                )
            )
    return expanded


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

            # Clear ALL existing memberships for this cluster so stale members
            # (bugs no longer in this cluster after re-clustering, e.g. a
            # pair that was dropped) are removed. ``_clear_old_membership``
            # only covers bugs in the current run's pairs, so without this
            # a bug that left the cluster between runs would keep a stale
            # membership row and never be detected as an orphan.
            stale_memberships = session.exec(
                select(ClusterMembership).where(
                    ClusterMembership.cluster_id == cluster.id  # type: ignore[attr-defined]
                )
            ).all()
            for m in stale_memberships:
                session.delete(m)
            session.flush()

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

        # Clear cluster_id for bugs that are no longer a member of any
        # cluster. A bug is genuinely orphaned only when it has no
        # ClusterMembership row left — ``_clear_old_membership`` already
        # removed stale rows for bugs in this run, so this catches bugs
        # whose membership was removed previously. Scoping by actual
        # membership absence (rather than ``all_member_ids``) keeps
        # cross-scope / cross-package clusters intact when dedup is run
        # with a limited scope.
        orphaned = session.exec(
            select(Bug).where(
                Bug.cluster_id.is_not(None),  # type: ignore[attr-defined]
                ~Bug.id.in_(select(ClusterMembership.bug_id)),  # type: ignore[attr-defined]
            )
        ).all()
        for bug in orphaned:
            bug.cluster_id = None
            session.add(bug)

        # Clean up cluster rows that no longer have any memberships. This can
        # happen when source-specific clusters are merged into a cross-source
        # cluster and their old row is left empty. Also delete their
        # Categorization audit rows so a later cluster reusing this id (SQLite
        # may recycle non-AUTOINCREMENT primary keys) does not inherit a
        # stale categorization.
        for cluster in session.exec(select(Cluster)).all():
            membership_count = len(
                list(
                    session.exec(
                        select(ClusterMembership).where(
                            ClusterMembership.cluster_id == cluster.id  # type: ignore[arg-type]
                        )
                    )
                )
            )
            if membership_count == 0:
                stale_cats = session.exec(
                    select(Categorization).where(
                        Categorization.target_type == "cluster",
                        Categorization.target_id == cluster.id,
                    )
                ).all()
                for cat in stale_cats:
                    session.delete(cat)
                session.delete(cluster)

    log.info(
        "clustering done: %d created, %d updated, %d bugs assigned, %d total clusters",
        result.clusters_created,
        result.clusters_updated,
        result.bugs_assigned,
        result.total_clusters,
    )
    return result

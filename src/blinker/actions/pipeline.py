"""Suggested-actions pipeline: rules → LLM refinement → persistence.

Mirrors the classify pipeline's structure: load cluster IDs in one session,
reload each cluster in a per-cluster session (to avoid DetachedInstanceError),
run rules, refine with the agent, and upsert ``SuggestedAction`` rows with
content-hash invalidation.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field

from sqlmodel import select

from blinker.actions.agent import RefinedAction, _rule_fallback, build_agent, refine_actions
from blinker.actions.rules import detect_merge_clusters, run_per_cluster_rules
from blinker.actions.types import BugView, ClusterView
from blinker.config import Settings
from blinker.db import session_scope
from blinker.models.action import ActionPriority, ActionStatus, ActionType, SuggestedAction
from blinker.models.bug import Bug
from blinker.models.cluster import Cluster, ClusterMembership

log = logging.getLogger(__name__)


@dataclass(slots=True)
class ActionRunResult:
    """Summary of a ``generate_actions`` invocation."""

    generated: int = 0
    reused: int = 0
    superseded: int = 0
    errors: int = 0
    # Refined actions (for dry-run display).
    candidates: list[RefinedAction] = field(default_factory=list)


# ---- Content hash -----------------------------------------------------------


def _action_content_hash(
    cluster: ClusterView, action_type: ActionType, target: str | None = None
) -> str:
    """Compute a fingerprint that changes when cluster membership/content changes."""
    all_bugs = []
    if cluster.canonical:
        all_bugs.append(cluster.canonical)
    all_bugs.extend(cluster.members)
    member_ids = sorted(b.id for b in all_bugs)
    member_hashes = sorted((b.content_hash or "") for b in all_bugs)
    raw = (
        "|".join(map(str, member_ids))
        + ":"
        + "|".join(member_hashes)
        + ":"
        + action_type.value
        + ":"
        + (target or "")
    )
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


# ---- Data loading -----------------------------------------------------------


def _bug_to_view(bug: Bug) -> BugView:
    """Convert a SQLModel Bug to a detached BugView."""
    return BugView(
        id=bug.id,
        source=bug.source.value,
        source_id=bug.source_id,
        source_url=bug.source_url,
        title=bug.title,
        body=bug.body,
        status=bug.status.value,
        severity=bug.severity,
        labels=bug.labels,
        package=bug.package,
        upstream_repo=bug.upstream_repo,
        duplicate_of_source_id=bug.duplicate_of_source_id,
        content_hash=bug.content_hash,
        updated_at=bug.updated_at,
    )


def _load_cluster_view(
    session, cluster_id: int, package: str | None,
    tracked_upstream_repo: str | None = None,
) -> ClusterView | None:
    """Load a cluster and its members as a detached ClusterView."""
    cluster = session.get(Cluster, cluster_id)
    if cluster is None:
        return None

    bugs = list(
        session.exec(select(Bug).where(Bug.cluster_id == cluster_id))  # type: ignore[arg-type]
    )
    if not bugs:
        return None

    canonical_bug = next(
        (b for b in bugs if b.id == cluster.canonical_bug_id),
        bugs[0],
    )
    members = [b for b in bugs if b.id != canonical_bug.id]

    # Load membership confidences for avg_confidence.
    memberships = list(
        session.exec(
            select(ClusterMembership).where(  # type: ignore[arg-type]
                ClusterMembership.cluster_id == cluster_id
            )
        )
    )
    confidences = [m.confidence for m in memberships if m.confidence is not None]
    avg_conf = sum(confidences) / len(confidences) if confidences else 0.0

    return ClusterView(
        cluster_id=cluster_id,
        package=cluster.package or package,
        rank_score=cluster.rank_score or 0.0,
        category=cluster.category,
        subcategory=cluster.subcategory,
        rank_basis=cluster.rank_basis,
        canonical_bug_id=cluster.canonical_bug_id,
        canonical=_bug_to_view(canonical_bug),
        members=[_bug_to_view(m) for m in members],
        avg_confidence=avg_conf,
        tracked_upstream_repo=tracked_upstream_repo,
    )


def _load_cluster_ids(session, package: str | None) -> list[int]:
    stmt = select(Cluster.id)
    if package:
        stmt = stmt.where(Cluster.package == package)
    return [row for row in session.exec(stmt) if row is not None]


def _load_tracked_upstream_repos(
    session, package: str | None
) -> dict[str, str | None]:
    """Return a ``{package_name: upstream_repo}`` map for tracked packages.

    Used so ``detect_forward_upstream`` can fall back to the tracked package's
    configured upstream repo when individual bugs don't carry one.
    """
    from blinker.models.tracked_package import TrackedPackage

    stmt = select(TrackedPackage)
    if package:
        stmt = stmt.where(TrackedPackage.name == package)
    return {
        tp.name: tp.upstream_repo
        for tp in session.exec(stmt)
    }


# ---- Persistence ------------------------------------------------------------


def _upsert_action(
    session,
    refined: RefinedAction,
    package: str,
    content_hash: str,
) -> str:
    """Upsert a SuggestedAction row. Returns "new", "reused", or "updated"."""
    # For bug-scoped actions, uniqueness is (package, bug_id, action_type).
    # For cluster-scoped, uniqueness is (package, cluster_id, action_type).
    if refined.bug_id is not None:
        existing = session.exec(
            select(SuggestedAction).where(
                SuggestedAction.package == package,
                SuggestedAction.bug_id == refined.bug_id,
                SuggestedAction.action_type == refined.action_type,
            )
        ).first()
    else:
        existing = session.exec(
            select(SuggestedAction).where(
                SuggestedAction.package == package,
                SuggestedAction.cluster_id == refined.cluster_id,
                SuggestedAction.action_type == refined.action_type,
            )
        ).first()

    if existing is not None:
        if existing.content_hash == content_hash and existing.status == ActionStatus.PENDING:
            # Unchanged and still pending — skip.
            return "reused"
        # Update the existing row (even if dismissed/applied, to re-surface).
        existing.action_type = refined.action_type
        existing.target_cluster_id = refined.target_cluster_id
        existing.bug_id = refined.bug_id
        existing.priority = refined.priority
        existing.confidence = refined.confidence
        existing.rationale = refined.rationale
        existing.details = json.dumps(refined.details, default=str) if refined.details else None
        existing.content_hash = content_hash
        existing.status = ActionStatus.PENDING
        session.add(existing)
        return "updated"

    action = SuggestedAction(
        package=package,
        cluster_id=refined.cluster_id,
        target_cluster_id=refined.target_cluster_id,
        bug_id=refined.bug_id,
        action_type=refined.action_type,
        priority=refined.priority,
        confidence=refined.confidence,
        rationale=refined.rationale,
        details=json.dumps(refined.details, default=str) if refined.details else None,
        status=ActionStatus.PENDING,
        content_hash=content_hash,
    )
    session.add(action)
    return "new"


def _mark_stale_actions(
    session,
    package: str,
    current_hashes: dict[tuple[int | None, ActionType], str],
) -> int:
    """Dismiss actions whose content_hash no longer matches.

    ``current_hashes`` maps ``(cluster_id, action_type)`` to the fresh hash.
    Actions not in the map (or with a different hash) are marked dismissed.
    Only pending actions are affected.
    """
    rows = list(
        session.exec(
            select(SuggestedAction).where(
                SuggestedAction.package == package,
                SuggestedAction.status == ActionStatus.PENDING,
            )
        )
    )
    count = 0
    for row in rows:
        key = (row.cluster_id, row.action_type)
        expected = current_hashes.get(key)
        if expected is None or row.content_hash != expected:
            row.status = ActionStatus.DISMISSED
            row.rationale = (row.rationale or "") + " [superseded — cluster changed]"
            session.add(row)
            count += 1
    return count


# ---- Main pipeline ----------------------------------------------------------


def generate_actions(
    settings: Settings,
    package: str | None = None,
    *,
    dry_run: bool = False,
    force: bool = False,
    no_llm: bool = False,
    qdrant_store=None,
) -> ActionRunResult:
    """Generate suggested actions for all clusters in a package.

    Args:
        settings: Application settings.
        package: Package to scope to. If None, all packages.
        dry_run: If True, run rules only (no LLM, no persistence).
        force: If True, regenerate all actions ignoring content-hash matches.
        no_llm: If True, skip LLM refinement; persist rule-based actions directly.
        qdrant_store: Optional QdrantStore for cross-cluster merge detection.

    Returns:
        ActionRunResult with counts.
    """
    from blinker.ui import make_progress
    from rich.progress import BarColumn, TaskProgressColumn, TextColumn

    result = ActionRunResult()

    # Phase 0: load cluster IDs + tracked upstream repo map (for the
    # forward_upstream fallback when bugs don't carry their own upstream_repo).
    with session_scope() as session:
        cluster_ids = _load_cluster_ids(session, package)
        tracked_repos = _load_tracked_upstream_repos(session, package)

    if not cluster_ids:
        log.info("no clusters found for package %r", package)
        return result

    # Phase 1: per-cluster rules.
    cluster_views: dict[int, ClusterView] = {}
    all_candidates: list[tuple[ClusterView, list]] = []

    with make_progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TextColumn("({task.completed}/{task.total})"),
        transient=True,
    ) as progress:
        task = progress.add_task("Scanning clusters for actions", total=len(cluster_ids))
        for cluster_id in cluster_ids:
            with session_scope() as session:
                cv = _load_cluster_view(session, cluster_id, package)
            if cv is None:
                result.errors += 1
                progress.update(task, advance=1)
                continue
            # Resolve the tracked package's upstream_repo as a fallback for
            # detect_forward_upstream when bugs don't carry their own.
            cv.tracked_upstream_repo = tracked_repos.get(cv.package)
            cluster_views[cluster_id] = cv
            candidates = run_per_cluster_rules(cv, settings)
            all_candidates.append((cv, candidates))
            progress.update(task, advance=1)

    # Phase 2: cross-cluster merge detection.
    try:
        merge_candidates = _detect_merges(cluster_views, settings, qdrant_store)
    except Exception as exc:
        log.warning(
            "merge detection failed (Qdrant unavailable?): %s — skipping", exc
        )
        merge_candidates = []
    if merge_candidates:
        # Attach merge candidates to a synthetic cluster view for agent input.
        # The agent processes per-cluster, so we attach merge candidates to
        # the first cluster involved. We'll handle them separately in persistence.
        for mc in merge_candidates:
            cv = cluster_views.get(mc.cluster_id)
            if cv:
                found = False
                for i, (cv2, cands) in enumerate(all_candidates):
                    if cv2.cluster_id == cv.cluster_id:
                        cands.append(mc)
                        found = True
                        break
                if not found:
                    all_candidates.append((cv, [mc]))

    # Dry-run: print candidates and return.
    if dry_run:
        for cv, candidates in all_candidates:
            for c in candidates:
                refined = RefinedAction(
                    action_type=c.action_type,
                    cluster_id=c.cluster_id,
                    target_cluster_id=c.target_cluster_id,
                    bug_id=c.bug_id,
                    priority=c.rule_priority,
                    confidence=0.0,
                    rationale=c.rule_reason,
                    details=c.details,
                )
                result.candidates.append(refined)
                result.generated += 1
        return result

    # Phase 3: LLM refinement.
    agent = None
    if not no_llm and settings.openrouter_api_key:
        try:
            agent = build_agent(settings)
        except Exception as exc:
            log.warning("could not build actions agent: %s — using rule fallback", exc)

    current_hashes: dict[tuple[int | None, ActionType], str] = {}

    with make_progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TextColumn("({task.completed}/{task.total})"),
        transient=True,
    ) as progress:
        task = progress.add_task(
            "Refining actions" if agent else "Persisting actions",
            total=len(all_candidates),
        )
        for cv, candidates in all_candidates:
            if not candidates:
                progress.update(task, advance=1)
                continue

            # Cost gate: compute hashes from rule candidates *before* the LLM
            # call. If every candidate's hash already matches a pending stored
            # action, nothing changed — skip refinement entirely.
            pkg = package or cv.package or ""
            candidate_hashes: dict[ActionType, str] = {}
            for c in candidates:
                candidate_hashes[c.action_type] = _action_content_hash(
                    cv, c.action_type,
                    str(c.target_cluster_id) if c.target_cluster_id else None,
                )
            if agent is not None and not force:
                with session_scope() as session:
                    stored = list(
                        session.exec(
                            select(SuggestedAction).where(
                                SuggestedAction.package == pkg,
                                SuggestedAction.cluster_id == cv.cluster_id,
                                SuggestedAction.status == ActionStatus.PENDING,
                            )
                        )
                    )
                stored_hashes = {a.action_type: a.content_hash for a in stored}
                if stored_hashes and all(
                    stored_hashes.get(t) == h for t, h in candidate_hashes.items()
                ):
                    current_hashes.update(
                        {(cv.cluster_id, t): h for t, h in candidate_hashes.items()}
                    )
                    result.reused += len(candidate_hashes)
                    progress.update(task, advance=1)
                    continue

            if agent is not None:
                try:
                    refined = refine_actions(agent, cv, candidates)
                except Exception as exc:
                    log.warning(
                        "agent refine failed for cluster %d: %s — using fallback",
                        cv.cluster_id, exc,
                    )
                    refined = _rule_fallback(cv, candidates)
            else:
                refined = _rule_fallback(cv, candidates)

            # Phase 4: persist.
            with session_scope() as session:
                for r in refined:
                    ch = _action_content_hash(
                        cv, r.action_type, str(r.target_cluster_id) if r.target_cluster_id else None
                    )
                    current_hashes[(r.cluster_id, r.action_type)] = ch
                    if force:
                        # Force: delete existing and re-insert.
                        _delete_existing(session, pkg, r)
                        action = _create_action(r, pkg, ch)
                        session.add(action)
                        result.generated += 1
                    else:
                        status = _upsert_action(session, r, pkg, ch)
                        if status == "new":
                            result.generated += 1
                        elif status == "reused":
                            result.reused += 1
                        else:
                            result.generated += 1

            progress.update(task, advance=1)

    # Phase 5: mark stale actions.
    if not force and package:
        with session_scope() as session:
            result.superseded = _mark_stale_actions(session, package, current_hashes)

    return result


def _delete_existing(session, package: str, refined: RefinedAction) -> None:
    """Delete existing action rows for a given refined action (force mode)."""
    if refined.bug_id is not None:
        rows = list(
            session.exec(
                select(SuggestedAction).where(
                    SuggestedAction.package == package,
                    SuggestedAction.bug_id == refined.bug_id,
                    SuggestedAction.action_type == refined.action_type,
                )
            )
        )
    else:
        rows = list(
            session.exec(
                select(SuggestedAction).where(
                    SuggestedAction.package == package,
                    SuggestedAction.cluster_id == refined.cluster_id,
                    SuggestedAction.action_type == refined.action_type,
                )
            )
        )
    for row in rows:
        session.delete(row)
    # Flush deletes before the caller re-inserts replacement rows, or the
    # unique constraint can trip on the not-yet-deleted row in the same flush.
    session.flush()


def _create_action(refined: RefinedAction, package: str, content_hash: str) -> SuggestedAction:
    """Create a new SuggestedAction from a RefinedAction."""
    return SuggestedAction(
        package=package,
        cluster_id=refined.cluster_id,
        target_cluster_id=refined.target_cluster_id,
        bug_id=refined.bug_id,
        action_type=refined.action_type,
        priority=refined.priority,
        confidence=refined.confidence,
        rationale=refined.rationale,
        details=json.dumps(refined.details, default=str) if refined.details else None,
        status=ActionStatus.PENDING,
        content_hash=content_hash,
    )


def _detect_merges(
    cluster_views: dict[int, ClusterView],
    settings: Settings,
    qdrant_store,
) -> list:
    """Run cross-cluster merge detection using Qdrant if available."""
    if qdrant_store is None:
        return []

    clusters = list(cluster_views.values())
    if len(clusters) < 2:
        return []

    # For each cluster's canonical, search Qdrant for neighbors in other clusters.
    neighbor_pairs: list[tuple[int, int, float]] = []
    seen: set[tuple[int, int]] = set()

    for cv in clusters:
        if cv.canonical is None:
            continue
        # We need the canonical's embedding_id to retrieve its vector.
        # BugView doesn't carry embedding_id, so we query Qdrant by bug_id payload.
        # Fall back to retrieving by the bug's embedding_id if available.
        from blinker.db import session_scope
        from blinker.models.bug import Bug as BugModel

        with session_scope() as session:
            bug = session.get(BugModel, cv.canonical.id)
            if bug is None or not bug.embedding_id:
                continue
            vec = qdrant_store.retrieve_vector(bug.embedding_id)
            if vec is None:
                continue

        hits = qdrant_store.search_neighbors(
            query_vector=vec,
            query_bug_id=cv.canonical.id,
            top_k=min(10, len(clusters) * 2),
            package=cv.package,
        )
        for hit in hits:
            # Find which cluster the neighbor belongs to.
            neighbor_cluster_id = None
            for other_cv in clusters:
                if other_cv.cluster_id == cv.cluster_id:
                    continue
                if other_cv.canonical and other_cv.canonical.id == hit.neighbor_bug_id:
                    neighbor_cluster_id = other_cv.cluster_id
                    break
                if any(m.id == hit.neighbor_bug_id for m in other_cv.members):
                    neighbor_cluster_id = other_cv.cluster_id
                    break
            if neighbor_cluster_id is None:
                continue
            key = (min(cv.cluster_id, neighbor_cluster_id), max(cv.cluster_id, neighbor_cluster_id))
            if key in seen:
                continue
            seen.add(key)
            neighbor_pairs.append((cv.cluster_id, neighbor_cluster_id, hit.score))

    return detect_merge_clusters(clusters, settings, neighbor_fn=neighbor_pairs)

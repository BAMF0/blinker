"""Deterministic rule detectors for suggested actions.

Each rule function takes a :class:`ClusterView` (plus its members) and returns
zero or more :class:`ActionCandidate` instances. The rules are intentionally
conservative — they surface *candidate* actions, which the LLM agent then
refines and may discard.
"""
from __future__ import annotations

import logging
from collections.abc import Iterable

from blinker.actions.types import ActionCandidate, BugView, ClusterView
from blinker.config import Settings
from blinker.models.action import ActionPriority, ActionType
from blinker.utils.text import strip_apport

log = logging.getLogger(__name__)


def _severity_rank(sev: str | None) -> float:
    """Return a coarse 0..1 severity weight for prioritisation."""
    s = (sev or "").strip().casefold()
    table = {
        "critical": 1.0, "crasher": 1.0,
        "high": 0.8,
        "medium": 0.5,
        "low": 0.3,
        "wishlist": 0.1,
        "unknown": 0.4,
    }
    return table.get(s, 0.4)


# ---- Per-cluster rules ------------------------------------------------------


def detect_mark_duplicate(
    cluster: ClusterView, settings: Settings
) -> ActionCandidate | None:
    """Suggest setting ``duplicate_of`` links on Launchpad.

    Triggered when ≥2 Launchpad bugs are clustered but at least one member
    doesn't have ``duplicate_of_source_id`` pointing to the canonical.
    """
    if cluster.canonical is None:
        return None

    canonical = cluster.canonical
    canonical_sid = canonical.source_id

    lp_members = [
        b
        for b in cluster.members
        if b.source == "launchpad" and b.id != canonical.id
    ]
    if not lp_members:
        return None

    # Canonical itself must be a Launchpad bug for the dup link to make sense.
    if canonical.source != "launchpad":
        return None

    missing = [
        b
        for b in lp_members
        if not b.duplicate_of_source_id
        or b.duplicate_of_source_id != canonical_sid
    ]
    if not missing:
        return None

    return ActionCandidate(
        action_type=ActionType.MARK_DUPLICATE,
        cluster_id=cluster.cluster_id,
        rule_reason=(
            f"{len(missing)} Launchpad member(s) missing duplicate_of link "
            f"to canonical #{canonical_sid}."
        ),
        rule_priority=ActionPriority.HIGH,
        details={
            "canonical_source_id": canonical_sid,
            "missing_bug_ids": [b.id for b in missing],
            "missing_source_ids": [b.source_id for b in missing],
        },
    )


def detect_forward_upstream(
    cluster: ClusterView, settings: Settings
) -> ActionCandidate | None:
    """Suggest forwarding/linking to the upstream GitHub repo.

    Triggered when:
    - A cluster has both Launchpad and GitHub members (cross-source), but
      Launchpad bugs don't reference the GitHub issue, or
    - A Launchpad-only cluster has ``upstream_repo`` set but no GitHub member.
    """
    if cluster.canonical is None:
        return None

    lp_bugs = [b for b in cluster.members + [cluster.canonical] if b.source == "launchpad"]
    gh_bugs = [b for b in cluster.members + [cluster.canonical] if b.source == "github"]

    if not lp_bugs:
        return None

    if gh_bugs:
        # Cross-source cluster: suggest linking LP bugs to the GH issue.
        gh_canonical = next(
            (b for b in gh_bugs if b.id == cluster.canonical_bug_id), gh_bugs[0]
        )
        return ActionCandidate(
            action_type=ActionType.FORWARD_UPSTREAM,
            cluster_id=cluster.cluster_id,
            rule_reason=(
                f"Cross-source cluster: Launchpad bugs match GitHub issue "
                f"#{gh_canonical.source_id}. Suggest linking."
            ),
            rule_priority=ActionPriority.MEDIUM,
            details={
                "github_issue_source_id": gh_canonical.source_id,
                "github_issue_url": gh_canonical.source_url,
                "launchpad_bug_ids": [b.id for b in lp_bugs],
            },
        )

    # LP-only cluster with upstream_repo but no GitHub member.
    upstream = next((b.upstream_repo for b in lp_bugs if b.upstream_repo), None)
    upstream_source = "bug" if upstream else None
    if upstream is None:
        # Fall back to the tracked package's upstream_repo (set from
        # TrackedPackage config by the pipeline) so bugs fetched without -r
        # still get a forward-upstream suggestion when the package is tracked.
        upstream = cluster.tracked_upstream_repo
        upstream_source = "tracked" if upstream else None
    if upstream:
        return ActionCandidate(
            action_type=ActionType.FORWARD_UPSTREAM,
            cluster_id=cluster.cluster_id,
            rule_reason=(
                f"Launchpad-only cluster with upstream_repo '{upstream}' but "
                f"no GitHub issue in cluster. Consider filing upstream."
            ),
            rule_priority=ActionPriority.LOW,
            details={
                "upstream_repo": upstream,
                "upstream_repo_source": upstream_source,
                "launchpad_bug_ids": [b.id for b in lp_bugs],
            },
        )

    return None


def detect_close_stale(
    cluster: ClusterView, settings: Settings
) -> ActionCandidate | None:
    """Suggest closing open duplicates when the canonical is already closed."""
    if cluster.canonical is None:
        return None

    canonical = cluster.canonical
    if canonical.status != "closed":
        return None

    open_members = [b for b in cluster.members if b.status == "open"]
    if not open_members:
        return None

    return ActionCandidate(
        action_type=ActionType.CLOSE_STALE,
        cluster_id=cluster.cluster_id,
        rule_reason=(
            f"Canonical bug is closed but {len(open_members)} member(s) "
            f"are still open. Consider closing them as duplicates."
        ),
        rule_priority=ActionPriority.MEDIUM,
        details={
            "canonical_source_id": canonical.source_id,
            "open_member_ids": [b.id for b in open_members],
        },
    )


def detect_prioritize(
    cluster: ClusterView, settings: Settings
) -> ActionCandidate | None:
    """Suggest prioritising a high-impact, fully-open cluster for triage."""
    if cluster.canonical is None:
        return None

    all_bugs = [cluster.canonical] + cluster.members
    n_total = len(all_bugs)
    n_open = sum(1 for b in all_bugs if b.status == "open")
    open_ratio = n_open / n_total if n_total else 0.0

    max_sev = max((_severity_rank(b.severity) for b in all_bugs), default=0.0)

    if (
        cluster.rank_score >= settings.actions_prioritize_min_rank
        and open_ratio == 1.0
        and max_sev >= 0.8
    ):
        return ActionCandidate(
            action_type=ActionType.PRIORITIZE,
            cluster_id=cluster.cluster_id,
            rule_reason=(
                f"High-impact cluster (rank={cluster.rank_score:.1f}, "
                f"all {n_total} open, severity≥High). Prioritise triage."
            ),
            rule_priority=ActionPriority.HIGH,
            details={
                "rank_score": cluster.rank_score,
                "member_count": n_total,
                "max_severity": max_sev,
            },
        )
    return None


def detect_request_info(
    cluster: ClusterView, settings: Settings
) -> list[ActionCandidate]:
    """Suggest requesting more information for low-information bug reports.

    Returns a list because multiple bugs in a cluster may need follow-up.
    """
    min_chars = settings.actions_info_min_body_chars
    candidates: list[ActionCandidate] = []

    for bug in [cluster.canonical] + cluster.members if cluster.canonical else cluster.members:
        if bug is None or bug.status != "open":
            continue
        cleaned = strip_apport(bug.body).strip()
        if len(cleaned) < min_chars:
            candidates.append(
                ActionCandidate(
                    action_type=ActionType.REQUEST_INFO,
                    cluster_id=cluster.cluster_id,
                    bug_id=bug.id,
                    rule_reason=(
                        f"Bug #{bug.source_id} has only {len(cleaned)} chars "
                        f"of non-apport content. Request repro steps."
                    ),
                    rule_priority=ActionPriority.LOW,
                    details={
                        "body_chars": len(cleaned),
                        "min_required": min_chars,
                        "source_id": bug.source_id,
                    },
                )
            )
    return candidates


def detect_split_cluster(
    cluster: ClusterView, settings: Settings
) -> ActionCandidate | None:
    """Suggest re-auditing a low-confidence cluster that may be a false grouping."""
    if cluster.avg_confidence <= 0.0:
        return None

    if cluster.avg_confidence < settings.actions_split_min_confidence:
        return ActionCandidate(
            action_type=ActionType.SPLIT_CLUSTER,
            cluster_id=cluster.cluster_id,
            rule_reason=(
                f"Average membership confidence {cluster.avg_confidence:.2f} "
                f"is below threshold {settings.actions_split_min_confidence}. "
                f"Cluster may contain false positives."
            ),
            rule_priority=ActionPriority.MEDIUM,
            details={
                "avg_confidence": cluster.avg_confidence,
                "threshold": settings.actions_split_min_confidence,
            },
        )
    return None


_PER_CLUSTER_RULES = [
    detect_mark_duplicate,
    detect_forward_upstream,
    detect_close_stale,
    detect_prioritize,
    detect_split_cluster,
]


def run_per_cluster_rules(
    cluster: ClusterView, settings: Settings
) -> list[ActionCandidate]:
    """Run all per-cluster rules and return non-None candidates."""
    results: list[ActionCandidate] = []
    for rule in _PER_CLUSTER_RULES:
        try:
            candidate = rule(cluster, settings)
            if candidate is not None:
                results.append(candidate)
        except Exception:
            log.exception("rule %s failed on cluster %d", rule.__name__, cluster.cluster_id)
    # request_info returns a list
    try:
        results.extend(detect_request_info(cluster, settings))
    except Exception:
        log.exception("detect_request_info failed on cluster %d", cluster.cluster_id)
    return results


# ---- Cross-cluster rule -----------------------------------------------------


def detect_merge_clusters(
    clusters: list[ClusterView],
    settings: Settings,
    *,
    neighbor_fn: "Iterable[tuple[int, int, float]] | None" = None,
) -> list[ActionCandidate]:
    """Suggest merging two clusters whose canonical bugs are highly similar.

    ``neighbor_fn`` is an optional iterable of ``(cluster_a_id, cluster_b_id,
    cosine_score)`` tuples produced by a Qdrant k-NN search between canonicals.
    If not provided, the rule returns an empty list (the pipeline supplies the
    neighbor pairs from Qdrant).
    """
    if neighbor_fn is None:
        return []

    threshold = settings.actions_merge_cosine_threshold
    cluster_by_id = {c.cluster_id: c for c in clusters}

    seen: set[tuple[int, int]] = set()
    results: list[ActionCandidate] = []
    for a_id, b_id, score in neighbor_fn:
        if score < threshold:
            continue
        key = (min(a_id, b_id), max(a_id, b_id))
        if key in seen:
            continue
        seen.add(key)

        ca = cluster_by_id.get(a_id)
        cb = cluster_by_id.get(b_id)
        if ca is None or cb is None:
            continue

        results.append(
            ActionCandidate(
                action_type=ActionType.MERGE_CLUSTERS,
                cluster_id=a_id,
                target_cluster_id=b_id,
                rule_reason=(
                    f"Canonical bugs of clusters {a_id} and {b_id} have "
                    f"cosine similarity {score:.3f} ≥ {threshold}. "
                    f"Likely the same root cause."
                ),
                rule_priority=ActionPriority.HIGH,
                details={
                    "cosine_score": score,
                    "threshold": threshold,
                    "cluster_a_canonical": ca.canonical_bug_id,
                    "cluster_b_canonical": cb.canonical_bug_id,
                },
            )
        )
    return results

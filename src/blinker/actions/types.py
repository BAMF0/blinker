"""Pydantic/dataclass types for the actions pipeline.

These are detached, serializable views used between the rule detectors,
the LLM agent, and the persistence layer. SQLModel objects are never carried
across session boundaries (per the DetachedInstanceError rule in AGENTS.md).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from blinker.models.action import ActionPriority, ActionType


@dataclass(slots=True)
class BugView:
    """Detached snapshot of a bug for rule evaluation."""

    id: int
    source: str
    source_id: str
    source_url: str | None
    title: str
    body: str | None
    status: str
    severity: str | None
    labels: str | None
    package: str | None
    upstream_repo: str | None
    duplicate_of_source_id: str | None
    content_hash: str | None
    updated_at: object | None


@dataclass(slots=True)
class ClusterView:
    """Detached snapshot of a cluster for rule evaluation."""

    cluster_id: int
    package: str | None
    rank_score: float
    category: str | None
    subcategory: str | None
    rank_basis: str | None
    canonical_bug_id: int | None
    canonical: BugView | None
    members: list[BugView] = field(default_factory=list)
    # Average membership confidence (from ClusterMembership rows).
    avg_confidence: float = 0.0
    # Upstream repo from the tracked package config (TrackedPackage.upstream_repo),
    # used as a fallback when bugs in the cluster don't carry their own upstream_repo.
    tracked_upstream_repo: str | None = None


@dataclass(slots=True)
class ActionCandidate:
    """A candidate action emitted by a rule detector."""

    action_type: ActionType
    cluster_id: int | None = None
    target_cluster_id: int | None = None
    bug_id: int | None = None
    rule_reason: str = ""
    rule_priority: ActionPriority = ActionPriority.MEDIUM
    details: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class RefinedAction:
    """An action after LLM refinement (or rule-only fallback)."""

    action_type: ActionType
    cluster_id: int | None
    target_cluster_id: int | None
    bug_id: int | None
    priority: ActionPriority
    confidence: float
    rationale: str
    details: dict[str, object] = field(default_factory=dict)


def format_action_context(action_type: ActionType, details: dict[str, object] | None) -> str:
    """Format ``details`` into a concise human-readable context string.

    Returns ``""`` when ``details`` is None or missing expected keys, so
    callers (CLI tables, HTML templates) can safely embed the result.
    """
    if not details:
        return ""

    if action_type == ActionType.MARK_DUPLICATE:
        sid = details.get("canonical_source_id")
        missing = details.get("missing_source_ids")
        n = len(missing) if isinstance(missing, list) else 0
        parts = [f"canonical #{sid}"] if sid else []
        if n:
            parts.append(f"{n} missing dup link{'s' if n != 1 else ''}")
        return ", ".join(parts) or ""

    if action_type == ActionType.FORWARD_UPSTREAM:
        gh_id = details.get("github_issue_source_id")
        upstream = details.get("upstream_repo")
        lp_ids = details.get("launchpad_bug_ids")
        n_lp = len(lp_ids) if isinstance(lp_ids, list) else 0
        if gh_id:
            return f"GH #{gh_id}, {n_lp} LP bug{'s' if n_lp != 1 else ''}"
        if upstream:
            return f"upstream: {upstream}, {n_lp} LP bug{'s' if n_lp != 1 else ''}"
        return ""

    if action_type == ActionType.CLOSE_STALE:
        sid = details.get("canonical_source_id")
        open_ids = details.get("open_member_ids")
        n = len(open_ids) if isinstance(open_ids, list) else 0
        parts = [f"canonical #{sid}"] if sid else []
        if n:
            parts.append(f"{n} open member{'s' if n != 1 else ''}")
        return ", ".join(parts) or ""

    if action_type == ActionType.PRIORITIZE:
        rank = details.get("rank_score")
        members = details.get("member_count")
        sev = details.get("max_severity")
        parts: list[str] = []
        if isinstance(rank, (int, float)):
            parts.append(f"rank={rank:.1f}")
        if isinstance(members, int):
            parts.append(f"{members} member{'s' if members != 1 else ''}")
        if isinstance(sev, (int, float)):
            parts.append(f"max sev={sev}")
        return ", ".join(parts) or ""

    if action_type == ActionType.REQUEST_INFO:
        sid = details.get("source_id")
        chars = details.get("body_chars")
        parts: list[str] = []
        if sid is not None:
            parts.append(f"bug #{sid}")
        if isinstance(chars, int):
            parts.append(f"{chars} chars")
        return ", ".join(parts) or ""

    if action_type == ActionType.SPLIT_CLUSTER:
        avg = details.get("avg_confidence")
        threshold = details.get("threshold")
        parts: list[str] = []
        if isinstance(avg, (int, float)):
            parts.append(f"avg confidence={avg:.2f}")
        if isinstance(threshold, (int, float)):
            parts.append(f"threshold={threshold:.2f}")
        return ", ".join(parts) or ""

    if action_type == ActionType.MERGE_CLUSTERS:
        cosine = details.get("cosine_score")
        ca = details.get("cluster_a_canonical")
        cb = details.get("cluster_b_canonical")
        parts: list[str] = []
        if isinstance(cosine, (int, float)):
            parts.append(f"cosine={cosine:.3f}")
        if ca is not None and cb is not None:
            parts.append(f"canonicals #{ca}↔#{cb}")
        return ", ".join(parts) or ""

    return ""

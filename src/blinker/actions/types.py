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

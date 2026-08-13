"""Suggested actions generated from cluster/bug analysis.

Actions are produced by the hybrid rule + LLM pipeline and persisted so users
can triage them (pending / dismissed / applied). Each action has a content
hash that invalidates it when the underlying cluster membership changes.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Optional

from sqlmodel import Field, SQLModel, UniqueConstraint


class ActionType(StrEnum):
    MARK_DUPLICATE = "mark_duplicate"
    FORWARD_UPSTREAM = "forward_upstream"
    CLOSE_STALE = "close_stale"
    PRIORITIZE = "prioritize"
    REQUEST_INFO = "request_info"
    SPLIT_CLUSTER = "split_cluster"
    MERGE_CLUSTERS = "merge_clusters"


class ActionPriority(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class ActionStatus(StrEnum):
    PENDING = "pending"
    DISMISSED = "dismissed"
    APPLIED = "applied"


class SuggestedAction(SQLModel, table=True):
    """A single actionable recommendation for a cluster or bug."""

    __tablename__ = "suggested_actions"
    __table_args__ = (
        # bug_id is part of the identity: bug-scoped actions (REQUEST_INFO)
        # can legitimately appear several times per cluster (one per bug).
        # Note: SQLite treats NULLs as distinct, so the application-level
        # upsert in actions/pipeline.py is the real dedup mechanism for
        # cluster-scoped rows; this constraint is the backstop.
        UniqueConstraint(
            "package",
            "cluster_id",
            "action_type",
            "bug_id",
            name="uq_action_package_cluster_type",
        ),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    package: str = Field(index=True)
    cluster_id: Optional[int] = Field(
        default=None, foreign_key="clusters.id", index=True, nullable=True
    )
    # For MERGE_CLUSTERS: the *other* cluster that should be merged with
    # ``cluster_id``.
    target_cluster_id: Optional[int] = Field(
        default=None, foreign_key="clusters.id", nullable=True
    )
    # For bug-scoped actions (REQUEST_INFO): the specific bug.
    bug_id: Optional[int] = Field(
        default=None, foreign_key="bugs.id", index=True, nullable=True
    )
    action_type: ActionType = Field(index=True)
    priority: ActionPriority = Field(default=ActionPriority.MEDIUM)
    confidence: float = Field(default=0.0)
    rationale: str = ""
    # Structured params as JSON string, e.g. target_bug_id, upstream_url.
    details: str | None = None
    status: ActionStatus = Field(default=ActionStatus.PENDING, index=True)
    # Fingerprint of cluster members + their content hashes + action type;
    # used to detect stale actions when clusters change.
    content_hash: str = Field(default="", index=True)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

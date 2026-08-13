"""Duplicate clusters (Union-Find output)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlmodel import Field, Relationship, SQLModel, UniqueConstraint


class Cluster(SQLModel, table=True):
    __tablename__ = "clusters"

    id: Optional[int] = Field(default=None, primary_key=True)
    package: str | None = Field(default=None, index=True)
    # The bug chosen to represent the cluster (highest activity / lowest source_id).
    canonical_bug_id: Optional[int] = Field(default=None, foreign_key="bugs.id")
    member_count: int = Field(default=0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    # Classification + ranking (populated by classify pipeline).
    category: str | None = None
    subcategory: str | None = None
    rank_score: float = Field(default=0.0, index=True)
    rank_basis: str | None = None  # short rationale text from agent
    # Fingerprint of member ids + content hashes at last classification.
    # classify skips the LLM when this is unchanged (unless --force).
    classification_hash: str | None = None


class ClusterMembership(SQLModel, table=True):
    """Explicit edge from cluster to each member bug.

    The Bug.cluster_id column is the fast lookup; this table is the canonical
    relation so re-clustering can be replayed without losing history.
    """

    __tablename__ = "cluster_memberships"
    __table_args__ = (
        UniqueConstraint("cluster_id", "bug_id", name="uq_membership_cluster_bug"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    cluster_id: int = Field(foreign_key="clusters.id", index=True)
    bug_id: int = Field(foreign_key="bugs.id", index=True)
    joined_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    confidence: float | None = None
    reason: str | None = None

"""Unified Bug record, persisted after normalization from any source."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Optional

from sqlalchemy import UniqueConstraint
from sqlmodel import Field, SQLModel


class BugSource(StrEnum):
    LAUNCHPAD = "launchpad"
    GITHUB = "github"


class BugStatus(StrEnum):
    OPEN = "open"
    CLOSED = "closed"
    UNKNOWN = "unknown"


class Bug(SQLModel, table=True):
    __tablename__ = "bugs"
    __table_args__ = (
        UniqueConstraint("source", "source_id", name="uq_bug_source_id"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    source: BugSource = Field(index=True)
    # Original id at the source, e.g. LP bug #12345 or GitHub issue #42
    source_id: str = Field(index=True)
    source_url: str | None = None

    package: str | None = Field(default=None, index=True)
    upstream_repo: str | None = None

    title: str
    body: str | None = None
    status: BugStatus = BugStatus.UNKNOWN
    severity: str | None = None
    # Tags / labels as a single comma-separated string (kept simple for SQLite).
    labels: str | None = None

    created_at: datetime | None = None
    updated_at: datetime | None = None
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    # Set when the bug is written to Qdrant, so dedup can tell which bugs are new.
    embedded_at: datetime | None = None
    # Content hash of (title + body) so incremental runs can skip re-embedding.
    content_hash: str | None = Field(default=None, index=True)
    # Qdrant point id (uuid). Null until embeddings have been written.
    embedding_id: str | None = None
    # Cluster membership (set by dedup pipeline).
    cluster_id: Optional[int] = Field(default=None, foreign_key="clusters.id", index=True)
    # Launchpad duplicate_of link (source_id of the canonical bug, if this bug
    # is marked as a duplicate on Launchpad). Used as free ground-truth labels
    # for the classifier training.
    duplicate_of_source_id: str | None = Field(default=None, index=True)

    def __hash__(self) -> int:
        return hash(self.id)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Bug):
            return NotImplemented
        return self.id == other.id

    def as_indexable_text(self) -> str:
        """Concatenated text used as the embedding source."""
        parts = [self.title]
        if self.package:
            parts.append(f"[package: {self.package}]")
        if self.body:
            parts.append(self.body)
        return "\n".join(parts)

"""Cached duplicate-verification verdicts for resumable dedup."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlmodel import Field, SQLModel, UniqueConstraint


class PairVerdict(SQLModel, table=True):
    """LLM verdict for a single candidate pair.

    Storing both positive and negative verdicts lets `dedup` resume after an
    interruption and skip re-verifying pairs whose content has not changed.
    """

    __tablename__ = "pair_verdicts"
    __table_args__ = (
        UniqueConstraint("bug_a_id", "bug_b_id", name="uq_pair_verdict"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    bug_a_id: int = Field(index=True)
    bug_b_id: int = Field(index=True)
    # Content hashes at the time of verification; used to invalidate stale verdicts.
    bug_a_hash: str | None = None
    bug_b_hash: str | None = None
    duplicate: bool = Field(default=False)
    confidence: float = Field(default=0.0)
    reason: str | None = None
    verified_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

"""LLM-assigned categorization for a bug or cluster."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlmodel import Field, SQLModel, UniqueConstraint


class Categorization(SQLModel, table=True):
    __tablename__ = "categorizations"
    __table_args__ = (
        UniqueConstraint(
            "target_type", "target_id", "category", name="uq_categorization_target"
        ),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    # "bug" or "cluster"
    target_type: str = Field(index=True)
    target_id: int = Field(index=True)
    category: str = Field(index=True)
    subcategory: str | None = None
    confidence: float = Field(default=0.0)
    rationale: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

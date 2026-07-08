"""Per-package threshold overrides adjusted by adversarial audit."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlmodel import Field, SQLModel


class PackageThresholds(SQLModel, table=True):
    """Per-package threshold overrides + audit metrics.

    Created/updated by ``blinker dedup audit``. When present, these values
    override the global defaults from :class:`Settings` during pre-filtering
    and classifier auto-accept/reject.
    """

    __tablename__ = "package_thresholds"

    id: Optional[int] = Field(default=None, primary_key=True)
    package: str = Field(index=True, unique=True)

    # Classifier thresholds (override global defaults when set)
    accept_threshold: float = Field(default=0.85)
    reject_threshold: float = Field(default=0.15)
    min_tfidf_similarity: float = Field(default=0.25)
    combined_score_floor: float = Field(default=0.20)

    # Audit metrics from last adversarial audit run
    last_audit_at: datetime | None = None
    last_audit_precision: float | None = None
    last_audit_recall: float | None = None
    last_audit_f1: float | None = None
    total_audited: int = Field(default=0)
    false_positives_found: int = Field(default=0)
    false_negatives_found: int = Field(default=0)

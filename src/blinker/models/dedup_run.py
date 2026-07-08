"""Record of each dedup run, for resumability + observability."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlmodel import Field, SQLModel


class DedupRun(SQLModel, table=True):
    """Tracks the state of a `blinker dedup` invocation.

    A row is created at the start of each run. If the run is interrupted after
    some pairs were verified, the row is left with status `interrupted` and the
    cached PairVerdict rows can be reused on the next run.
    """

    __tablename__ = "dedup_runs"

    id: Optional[int] = Field(default=None, primary_key=True)
    package: str | None = Field(default=None, index=True)
    scope: str | None = Field(default=None, index=True)  # all|cross|within
    source: str | None = Field(default=None, index=True)  # launchpad|github
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    finished_at: datetime | None = None
    candidates_total: int = Field(default=0)
    verified_count: int = Field(default=0)
    reused_count: int = Field(default=0)
    status: str = Field(default="running")  # running|completed|interrupted|failed
    error: str | None = None
    # Tracks which stage of the dedup pipeline this run represents.
    stage: str = Field(default="full")  # scan|verify|full|audit

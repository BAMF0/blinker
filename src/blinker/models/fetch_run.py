"""Record of each fetch run, for observability + incremental sync."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlmodel import Field, SQLModel

from blinker.models.bug import BugSource


class FetchRun(SQLModel, table=True):
    __tablename__ = "fetch_runs"

    id: Optional[int] = Field(default=None, primary_key=True)
    source: BugSource = Field(index=True)
    package: str | None = Field(default=None, index=True)
    upstream_repo: str | None = None
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    finished_at: datetime | None = None
    bugs_fetched: int = Field(default=0)
    bugs_created: int = Field(default=0)
    bugs_updated: int = Field(default=0)
    bugs_changed: int = Field(default=0)
    status: str = Field(default="running")  # running|completed|failed
    error: str | None = None

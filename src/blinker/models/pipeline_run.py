"""Unified pipeline run record for every stage (fetch/embed/scan/verify/...).

Supersedes the split FetchRun/DedupRun tables for new writes: one table means
no run-id collisions when streaming progress, one place for heartbeats, and a
single query for the Runs page. Legacy tables remain for read-only history.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Optional

from sqlmodel import Field, SQLModel

# Stages in pipeline order.
STAGES = ("fetch", "embed", "scan", "verify", "classify", "actions", "audit")

# Who started the run.
TRIGGERS = ("cli", "web", "daemon")


class PipelineRun(SQLModel, table=True):
    """One invocation of a pipeline stage for a package."""

    __tablename__ = "pipeline_runs"

    id: Optional[int] = Field(default=None, primary_key=True)
    package: str | None = Field(default=None, index=True)
    stage: str = Field(index=True)  # fetch|embed|scan|verify|classify|actions|audit
    # Only meaningful for stage=fetch (launchpad|github) and dedup scopes.
    source: str | None = Field(default=None, index=True)
    scope: str | None = None  # all|cross|within (dedup stages only)
    # Upstream GitHub repo (owner/name) for fetch runs; used by the
    # incremental cursor to scope per repo.
    upstream_repo: str | None = None
    trigger: str = Field(default="cli", index=True)  # cli|web|daemon

    started_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc), index=True
    )
    finished_at: datetime | None = None
    # Updated periodically while the run is active; the reaper fails runs
    # whose heartbeat goes silent.
    heartbeat_at: datetime | None = Field(default=None, index=True)

    status: str = Field(default="running", index=True)  # running|completed|interrupted|failed
    error: str | None = None

    # Stage-specific counters as a JSON object, e.g.
    # {"bugs_fetched": 10, "bugs_created": 2} or
    # {"candidates_total": 42, "verified_count": 5, "reused_count": 3}.
    counters: str = Field(default="{}")

    def get_counters(self) -> dict[str, int]:
        try:
            data = json.loads(self.counters or "{}")
        except (TypeError, ValueError):
            return {}
        return {str(k): int(v) for k, v in data.items() if isinstance(v, (int, float))}

    def set_counters(self, values: dict[str, int]) -> None:
        merged = self.get_counters()
        merged.update({k: int(v) for k, v in values.items()})
        self.counters = json.dumps(merged, sort_keys=True)

    def touch_heartbeat(self) -> None:
        self.heartbeat_at = datetime.now(timezone.utc)

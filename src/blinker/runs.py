"""Shared pipeline-run bookkeeping: create/complete/heartbeat/reap.

Used by the CLI, the web API background runner, and the daemon so every stage
leaves the same observability trail in ``pipeline_runs``.
"""
from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta, timezone

from sqlmodel import Session, select

from blinker.db import session_scope
from blinker.models.pipeline_run import PipelineRun

log = logging.getLogger(__name__)

#: Runs whose heartbeat is older than this are considered dead by the reaper.
HEARTBEAT_TIMEOUT = timedelta(minutes=10)
#: How often the heartbeat thread writes.
HEARTBEAT_INTERVAL_SECONDS = 15


def create_run(
    package: str | None,
    stage: str,
    *,
    source: str | None = None,
    scope: str | None = None,
    upstream_repo: str | None = None,
    trigger: str = "cli",
    session: Session | None = None,
) -> int:
    """Insert a running PipelineRun and return its id."""
    run = PipelineRun(
        package=package,
        stage=stage,
        source=source,
        scope=scope,
        upstream_repo=upstream_repo,
        trigger=trigger,
        status="running",
        heartbeat_at=datetime.now(timezone.utc),
    )
    if session is not None:
        session.add(run)
        session.flush()
        return run.id  # type: ignore[return-value]
    with session_scope() as own:
        own.add(run)
        own.flush()
        return run.id  # type: ignore[return-value]


def complete_run(
    run_id: int | None,
    status: str,
    *,
    error: str | None = None,
    counters: dict[str, int] | None = None,
) -> None:
    """Mark a run finished (completed|interrupted|failed)."""
    if not run_id:
        return
    with session_scope() as session:
        run = session.get(PipelineRun, run_id)
        if run is None:
            return
        run.status = status
        run.finished_at = datetime.now(timezone.utc)
        run.error = error
        if counters:
            run.set_counters(counters)
        session.add(run)


def update_run_counters(run_id: int | None, **counters: int) -> None:
    """Merge counter values into a running run (progress reporting)."""
    if not run_id:
        return
    with session_scope() as session:
        run = session.get(PipelineRun, run_id)
        if run is None:
            return
        run.set_counters(counters)
        run.touch_heartbeat()
        session.add(run)


def touch_run_heartbeat(run_id: int | None) -> None:
    if not run_id:
        return
    with session_scope() as session:
        run = session.get(PipelineRun, run_id)
        if run is None:
            return
        run.touch_heartbeat()
        session.add(run)


def reap_stale_runs(
    heartbeat_timeout: timedelta = HEARTBEAT_TIMEOUT,
) -> int:
    """Fail runs stuck at ``running`` whose heartbeat has gone silent.

    Called at daemon/web startup so crashed processes don't leave phantom
    "running" rows forever. Returns the number of reaped runs.
    """
    cutoff = datetime.now(timezone.utc) - heartbeat_timeout
    reaped = 0
    with session_scope() as session:
        rows = list(
            session.exec(
                select(PipelineRun).where(PipelineRun.status == "running")
            )
        )
        for run in rows:
            last_beat = run.heartbeat_at or run.started_at
            if last_beat.tzinfo is None:
                last_beat = last_beat.replace(tzinfo=timezone.utc)
            if last_beat < cutoff:
                run.status = "failed"
                run.finished_at = datetime.now(timezone.utc)
                run.error = "reaped: heartbeat lost (process died or was killed)"
                session.add(run)
                reaped += 1
    if reaped:
        log.warning("reaped %d stale pipeline run(s)", reaped)
    return reaped


class RunHeartbeat:
    """Context manager / background thread that keeps a run's heartbeat fresh.

    Long stages (fetch, verify) call this so the reaper and the UI can tell a
    legitimately long run from a dead one.
    """

    def __init__(self, run_id: int | None, interval: float = HEARTBEAT_INTERVAL_SECONDS):
        self.run_id = run_id
        self.interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "RunHeartbeat":
        if self.run_id:
            self._thread = threading.Thread(
                target=self._beat, name=f"heartbeat-run-{self.run_id}", daemon=True
            )
            self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def _beat(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                touch_run_heartbeat(self.run_id)
            except Exception:  # noqa: BLE001 — heartbeat must never kill a run
                log.debug("heartbeat update failed for run %s", self.run_id)

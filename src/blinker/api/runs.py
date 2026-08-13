"""Background task runner for pipeline operations triggered from the web UI.

Uses a ThreadPoolExecutor to run synchronous pipeline functions in worker
threads. Progress is tracked via the existing DedupRun/FetchRun DB records;
an SSE endpoint polls these records to stream progress to the browser.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

log = logging.getLogger(__name__)

_executor: ThreadPoolExecutor | None = None
_lock = threading.Lock()


def _get_executor() -> ThreadPoolExecutor:
    global _executor
    with _lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="blinker-web")
    return _executor


def shutdown_executor() -> None:
    """Shut down the thread pool on app shutdown (cancel queued runs)."""
    global _executor
    with _lock:
        if _executor is not None:
            _executor.shutdown(wait=False, cancel_futures=True)
            _executor = None


@dataclass(slots=True)
class RunState:
    """In-memory tracking of a background pipeline run."""

    run_id: int
    run_type: str  # "fetch" | "embed" | "dedup" | "classify" | "actions"
    package: str | None
    future: Future[Any] | None = None
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    error: str | None = None
    # Event queue for SSE (not currently used; progress is polled from DB).
    events: list[dict[str, object]] = field(default_factory=list)


class RunRegistry:
    """Singleton registry of active and recently-completed pipeline runs."""

    def __init__(self) -> None:
        self._runs: dict[int, RunState] = {}
        self._lock = threading.Lock()

    def register(self, run_id: int, run_type: str, package: str | None) -> RunState:
        state = RunState(run_id=run_id, run_type=run_type, package=package)
        with self._lock:
            self._runs[run_id] = state
        return state

    def get(self, run_id: int) -> RunState | None:
        with self._lock:
            return self._runs.get(run_id)

    def list_active(self, package: str | None = None) -> list[RunState]:
        with self._lock:
            return [
                s for s in self._runs.values()
                if s.future is not None and not s.future.done()
                and (package is None or s.package == package)
            ]

    def submit(
        self,
        run_id: int,
        run_type: str,
        package: str | None,
        fn: Any,
        /,
        *args: Any,
        **kwargs: Any,
    ) -> RunState:
        """Submit a function to the thread pool and register its state."""
        state = self.register(run_id, run_type, package)

        def _wrapper() -> Any:
            try:
                result = fn(*args, **kwargs)
                return result
            except Exception as exc:
                state.error = str(exc)
                log.exception("background run %d (%s) failed", run_id, run_type)
                raise
            finally:
                pass

        future = _get_executor().submit(_wrapper)
        state.future = future
        return state

    def cleanup(self, max_age_seconds: int = 3600) -> None:
        """Remove completed runs older than max_age_seconds."""
        now = datetime.now(timezone.utc)
        with self._lock:
            to_remove = [
                rid for rid, state in self._runs.items()
                if state.future is not None
                and state.future.done()
                and (now - state.started_at).total_seconds() > max_age_seconds
            ]
            for rid in to_remove:
                del self._runs[rid]


_registry: RunRegistry | None = None


def get_registry() -> RunRegistry:
    global _registry
    if _registry is None:
        _registry = RunRegistry()
    return _registry

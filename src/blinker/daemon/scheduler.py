"""Daemon scheduler: periodically run the pipeline for tracked packages.

Design notes
------------
- One process, one thread, one tick loop. Stages within a package cycle run
  sequentially; packages are processed one at a time. This keeps SQLite
  contention trivial and failure modes obvious.
- Mutual exclusion with web/CLI runs happens through ``run_locks`` rows
  (unique per (package, stage)), so overlapping processes skip rather than
  corrupt each other's work.
- ``pipeline_runs`` rows provide the history the UI streams and the scheduler
  uses to compute "due" (last success + interval).
- SIGTERM/SIGINT set a stop event; the loop finishes the current stage's
  in-flight batch (the verify loop handles KeyboardInterrupt-style shutdown)
  and exits cleanly.

Stage chain per package per tick:
    fetch (per source, isolated failures) -> embed (only if new bugs)
    scan interval: verify_enabled ? full dedup (scan+verify+cluster) : scan
    then classify_enabled -> classify, actions_enabled -> actions
"""
from __future__ import annotations

import logging
import signal
import threading
from datetime import datetime, timedelta, timezone

from sqlmodel import select

from blinker.config import Settings
from blinker.db import init_db, session_scope
from blinker.models.pipeline_run import PipelineRun
from blinker.models.run_lock import acquire_lock, release_lock
from blinker.models.tracked_package import TrackedPackage
from blinker.runs import RunHeartbeat, reap_stale_runs

log = logging.getLogger(__name__)


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


class DaemonScheduler:
    """Tick-based scheduler over enabled TrackedPackage rows."""

    def __init__(self, settings: Settings, tick_seconds: int | None = None) -> None:
        self.settings = settings
        self.tick_seconds = tick_seconds or settings.daemon_tick_seconds
        self._stop = threading.Event()
        self._owner = f"daemon:{threading.current_thread().name}"

    # ---- lifecycle ----------------------------------------------------------

    def install_signal_handlers(self) -> None:
        """Translate SIGTERM/SIGINT into a stop request (graceful shutdown)."""

        def _handler(signum, _frame) -> None:
            log.info("received signal %s — finishing current work then stopping", signum)
            self._stop.set()

        signal.signal(signal.SIGTERM, _handler)
        signal.signal(signal.SIGINT, _handler)

    def run_forever(self) -> None:
        """Main loop: reap stale runs once, then tick until stopped."""
        self.install_signal_handlers()
        init_db()
        reaped = reap_stale_runs()
        log.info(
            "daemon started (tick=%ds, reaped %d stale runs)",
            self.tick_seconds,
            reaped,
        )
        while not self._stop.is_set():
            try:
                self.run_once()
            except Exception:  # noqa: BLE001 — the loop must never die
                log.exception("scheduler tick failed")
            self._stop.wait(self.tick_seconds)
        log.info("daemon stopped")

    def stop(self) -> None:
        self._stop.set()

    # ---- scheduling ----------------------------------------------------------

    def run_once(self) -> None:
        """One tick: run due stage chains for all enabled packages."""
        with session_scope() as session:
            packages = list(
                session.exec(
                    select(TrackedPackage).where(TrackedPackage.enabled == True)  # noqa: E712
                )
            )
            for p in packages:
                session.refresh(p)
                session.expunge(p)

        if not packages:
            log.debug("no enabled tracked packages")
            return

        now = datetime.now(timezone.utc)
        for pkg in packages:
            if self._stop.is_set():
                break
            try:
                self._run_package_cycle(pkg, now)
            except Exception:  # noqa: BLE001 — isolate package failures
                log.exception("package cycle failed for %r", pkg.name)

    def _last_success(self, package: str, stages: tuple[str, ...]) -> datetime | None:
        """Most recent successful run start across the given stages."""
        with session_scope() as session:
            started_at = session.exec(
                select(PipelineRun.started_at)
                .where(
                    PipelineRun.package == package,
                    PipelineRun.stage.in_(stages),  # type: ignore[attr-defined]
                    PipelineRun.status == "completed",
                )
                .order_by(PipelineRun.started_at.desc())  # type: ignore[attr-defined]
                .limit(1)
            ).first()
        if started_at is None:
            return None
        return _aware(started_at)

    def _due(self, package: str, stages: tuple[str, ...], interval_minutes: int, now: datetime) -> bool:
        last = self._last_success(package, stages)
        if last is None:
            return True
        return now - last >= timedelta(minutes=interval_minutes)

    def _has_unembedded_bugs(self, package: str) -> bool:
        from blinker.models.bug import Bug

        with session_scope() as session:
            row = session.exec(
                select(Bug.id)
                .where(Bug.package == package, Bug.embedding_id.is_(None))  # type: ignore[attr-defined]
                .limit(1)
            ).first()
        return row is not None

    # ---- stage execution -----------------------------------------------------

    def _run_locked(self, package: str, lock_stage: str, fn, *, ttl: timedelta | None = None) -> bool:
        """Run fn under the (package, lock_stage) lock. Returns True if it ran."""
        with session_scope() as session:
            lock = acquire_lock(session, package, lock_stage, owner=self._owner)
            if lock is not None:
                session.expunge(lock)
        if lock is None:
            log.debug("skipping %s for %s: lock held by another process", lock_stage, package)
            return False
        try:
            fn()
            return True
        finally:
            with session_scope() as session:
                release_lock(session, lock)

    def _run_package_cycle(self, pkg: TrackedPackage, now: datetime) -> None:
        from blinker.cli import _fetch_source, _resolve_sources
        from blinker.runs import complete_run, create_run

        # --- fetch + embed chain ---
        if self._due(pkg.name, ("fetch",), pkg.fetch_interval_minutes, now):
            sources = _resolve_sources(pkg.name, pkg.upstream_repo)
            if not sources:
                log.warning("package %r enabled but has no sources configured", pkg.name)
            for source in sources:
                if self._stop.is_set():
                    return

                def _do_fetch(src=source):
                    run_id = create_run(
                        pkg.name, "fetch", source=src.source.value,
                        upstream_repo=pkg.upstream_repo, trigger="daemon",
                    )
                    try:
                        _fetch_source(
                            src,
                            package=pkg.name,
                            upstream_repo=pkg.upstream_repo,
                            trigger="daemon",
                            run_id=run_id,
                        )
                    except Exception:
                        # _fetch_source already marked the run failed; keep the
                        # daemon alive and move to the next source.
                        log.exception(
                            "daemon fetch failed for %s via %s", pkg.name, src.source.value
                        )

                self._run_locked(pkg.name, "fetch", _do_fetch)

            if not self._stop.is_set() and self._has_unembedded_bugs(pkg.name):
                from blinker.cli import _embed_bugs

                def _do_embed():
                    run_id = create_run(pkg.name, "embed", trigger="daemon")
                    with RunHeartbeat(run_id):
                        try:
                            embedded = _embed_bugs(self.settings, pkg.name)
                        except Exception as exc:
                            complete_run(run_id, "failed", error=str(exc))
                            raise
                        complete_run(run_id, "completed", counters={"bugs_embedded": embedded})

                try:
                    self._run_locked(pkg.name, "embed", _do_embed)
                except Exception:
                    log.exception("daemon embed failed for %s", pkg.name)

        # --- dedup chain (scan or full verify, on the scan interval) ---
        if self._stop.is_set():
            return
        if self._due(pkg.name, ("scan", "verify"), pkg.scan_interval_minutes, now):
            try:
                if pkg.verify_enabled:
                    self._daemon_verify(pkg)
                else:
                    self._daemon_scan(pkg)
            except Exception:
                log.exception("daemon dedup failed for %s", pkg.name)

            if pkg.classify_enabled and not self._stop.is_set():
                try:
                    self._daemon_classify(pkg)
                except Exception:
                    log.exception("daemon classify failed for %s", pkg.name)

            if pkg.actions_enabled and not self._stop.is_set():
                try:
                    self._daemon_actions(pkg)
                except Exception:
                    log.exception("daemon actions failed for %s", pkg.name)

    def _daemon_scan(self, pkg: TrackedPackage) -> None:
        from blinker.cli import _run_dedup_scan_only
        from blinker.runs import create_run

        def _do_scan():
            run_id = create_run(pkg.name, "scan", scope="all", trigger="daemon")
            with RunHeartbeat(run_id):
                _run_dedup_scan_only(
                    self.settings, pkg.name, "all", None,
                    None, 0.65, 0.30, 4, False, False, run_id,
                )

        self._run_locked(pkg.name, "dedup", _do_scan)

    def _daemon_verify(self, pkg: TrackedPackage) -> None:
        from blinker.cli import _run_dedup_pipeline
        from blinker.runs import create_run

        if not self.settings.openrouter_api_key:
            log.warning(
                "package %r has verify_enabled but OPENROUTER_API_KEY is not set; skipping",
                pkg.name,
            )
            return

        def _do_verify():
            run_id = create_run(pkg.name, "verify", scope="all", trigger="daemon")
            with RunHeartbeat(run_id):
                _run_dedup_pipeline(
                    self.settings, pkg.name, "all", None, False,
                    None, 0.65, 10, 0.30, False, 2, 4, False, False, run_id,
                )

        self._run_locked(pkg.name, "dedup", _do_verify)

    def _daemon_classify(self, pkg: TrackedPackage) -> None:
        from blinker.classify.pipeline import classify_and_rank
        from blinker.runs import complete_run, create_run

        if not self.settings.openrouter_api_key:
            log.warning(
                "package %r has classify_enabled but OPENROUTER_API_KEY is not set; skipping",
                pkg.name,
            )
            return

        def _do_classify():
            run_id = create_run(pkg.name, "classify", trigger="daemon")
            with RunHeartbeat(run_id):
                try:
                    categorized, skipped = classify_and_rank(self.settings, package=pkg.name)
                except Exception as exc:
                    complete_run(run_id, "failed", error=str(exc))
                    raise
                complete_run(
                    run_id, "completed",
                    counters={"categorized": categorized, "skipped": skipped},
                )

        self._run_locked(pkg.name, "classify", _do_classify)

    def _daemon_actions(self, pkg: TrackedPackage) -> None:
        from blinker.actions.pipeline import generate_actions
        from blinker.runs import complete_run, create_run

        def _do_actions():
            run_id = create_run(pkg.name, "actions", trigger="daemon")
            store = None
            with RunHeartbeat(run_id):
                try:
                    if not self.settings.openrouter_api_key:
                        log.warning(
                            "package %r has actions_enabled but OPENROUTER_API_KEY is not set; skipping",
                            pkg.name,
                        )
                        complete_run(run_id, "completed", counters={"skipped_no_key": 1})
                        return
                    try:
                        from blinker.embed.qdrant_client import QdrantStore

                        store = QdrantStore(
                            url=self.settings.qdrant_url,
                            api_key=self.settings.qdrant_api_key,
                        )
                    except Exception:
                        log.debug("qdrant unavailable for merge detection", exc_info=True)
                    result = generate_actions(
                        self.settings, package=pkg.name, dry_run=False, qdrant_store=store
                    )
                except Exception as exc:
                    complete_run(run_id, "failed", error=str(exc))
                    raise
                finally:
                    if store is not None:
                        store.close()
                complete_run(
                    run_id, "completed",
                    counters={
                        "generated": result.generated,
                        "reused": result.reused,
                        "superseded": result.superseded,
                        "errors": result.errors,
                    },
                )

        self._run_locked(pkg.name, "actions", _do_actions)

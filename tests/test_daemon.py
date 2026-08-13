"""Tests for the daemon scheduler: due logic, locking, stage chaining."""
from __future__ import annotations

import os
import tempfile
import warnings
from datetime import datetime, timedelta, timezone

import pytest
from sqlmodel import Session, SQLModel, create_engine, select

_TEST_DB_DIR = tempfile.mkdtemp(prefix="blinker-daemon-test-")
os.environ.setdefault("SQLITE_PATH", os.path.join(_TEST_DB_DIR, "test.db"))

from blinker.config import Settings  # noqa: E402
from blinker.daemon.scheduler import DaemonScheduler  # noqa: E402
from blinker.db import _engine, init_db  # noqa: E402
from blinker.models.pipeline_run import PipelineRun  # noqa: E402
from blinker.models.run_lock import RunLock, acquire_lock  # noqa: E402
from blinker.models.tracked_package import TrackedPackage  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_db():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=Warning)
        SQLModel.metadata.drop_all(_engine)
    init_db()
    yield


def _settings() -> Settings:
    return Settings(openrouter_api_key=None)  # type: ignore[call-arg]


def _track(name: str = "pkg", **overrides) -> TrackedPackage:
    defaults = {"name": name, "upstream_repo": None, "enabled": True}
    defaults.update(overrides)
    with Session(_engine) as session:
        pkg = TrackedPackage(**defaults)
        session.add(pkg)
        session.commit()
        session.refresh(pkg)
        session.expunge(pkg)
    return pkg


def test_due_logic_no_prior_run() -> None:
    _track()
    sched = DaemonScheduler(_settings())
    now = datetime.now(timezone.utc)
    assert sched._due("pkg", ("fetch",), 60, now) is True


def test_due_logic_recent_success() -> None:
    _track()
    with Session(_engine) as session:
        session.add(PipelineRun(
            package="pkg", stage="fetch", status="completed", trigger="daemon",
            started_at=datetime.now(timezone.utc) - timedelta(minutes=30),
        ))
        session.commit()
    sched = DaemonScheduler(_settings())
    now = datetime.now(timezone.utc)
    assert sched._due("pkg", ("fetch",), 60, now) is False
    assert sched._due("pkg", ("fetch",), 15, now) is True


def test_due_logic_failed_run_does_not_count() -> None:
    _track()
    with Session(_engine) as session:
        session.add(PipelineRun(
            package="pkg", stage="fetch", status="failed", trigger="daemon",
            started_at=datetime.now(timezone.utc) - timedelta(minutes=5),
        ))
        session.commit()
    sched = DaemonScheduler(_settings())
    assert sched._due("pkg", ("fetch",), 60, datetime.now(timezone.utc)) is True


def test_run_once_fetch_and_scan(monkeypatch) -> None:
    """A fresh package is due for everything: fetch per source, then scan."""
    _track()
    calls: list[tuple[str, str]] = []

    class FakeSource:
        def __init__(self, name):
            from blinker.models.bug import BugSource
            self.source = BugSource(name)

    def fake_resolve(package, upstream_repo, fetch_workers=4):
        return [FakeSource("launchpad")]

    def fake_fetch(source, package, upstream_repo=None, trigger="cli", run_id=None, **kw):
        calls.append(("fetch", source.source.value))
        from blinker.runs import complete_run
        complete_run(run_id, "completed", counters={"bugs_fetched": 3})
        return {"bugs_fetched": 3}

    def fake_scan(settings, package, scope, source, top_k, min_score, min_title,
                  qdrant_workers, no_prefilter, no_classifier, run_id):
        calls.append(("scan", package))
        from blinker.runs import complete_run
        complete_run(run_id, "completed", counters={"candidates_total": 0})

    monkeypatch.setattr("blinker.cli._resolve_sources", fake_resolve)
    monkeypatch.setattr("blinker.cli._fetch_source", fake_fetch)
    monkeypatch.setattr("blinker.cli._run_dedup_scan_only", fake_scan)

    sched = DaemonScheduler(_settings())
    sched.run_once()

    assert ("fetch", "launchpad") in calls
    assert ("scan", "pkg") in calls

    with Session(_engine) as session:
        runs = list(session.exec(select(PipelineRun)))
        locks = list(session.exec(select(RunLock)))
    stages = {r.stage for r in runs}
    assert "fetch" in stages and "scan" in stages
    assert all(r.trigger == "daemon" for r in runs)
    assert all(r.status == "completed" for r in runs)
    assert locks == []  # all released


def test_run_once_skips_when_not_due(monkeypatch) -> None:
    _track()
    with Session(_engine) as session:
        session.add(PipelineRun(
            package="pkg", stage="fetch", status="completed", trigger="daemon",
            started_at=datetime.now(timezone.utc),
        ))
        session.add(PipelineRun(
            package="pkg", stage="scan", status="completed", trigger="daemon",
            started_at=datetime.now(timezone.utc),
        ))
        session.commit()

    monkeypatch.setattr(
        "blinker.cli._fetch_source",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not fetch")),
    )
    sched = DaemonScheduler(_settings())
    sched.run_once()  # nothing due → no-op, no exception


def test_run_once_respects_disabled(monkeypatch) -> None:
    _track(enabled=False)
    called = []
    monkeypatch.setattr("blinker.cli._resolve_sources", lambda *a, **kw: called.append(1) or [])
    DaemonScheduler(_settings()).run_once()
    assert called == []


def test_run_once_skips_locked_stage(monkeypatch) -> None:
    """A held (package, fetch) lock makes the daemon skip fetch but still scan."""
    _track()
    with Session(_engine) as session:
        held = acquire_lock(session, "pkg", "fetch", owner="someone-else")
        assert held is not None

    calls = []
    monkeypatch.setattr(
        "blinker.cli._fetch_source",
        lambda *a, **kw: calls.append("fetch"),
    )

    def fake_scan(*a, **kw):
        calls.append("scan")
    monkeypatch.setattr("blinker.cli._run_dedup_scan_only", fake_scan)

    DaemonScheduler(_settings()).run_once()
    assert "fetch" not in calls
    assert "scan" in calls


def test_run_once_verify_enabled_uses_full_pipeline(monkeypatch) -> None:
    _track(verify_enabled=True)
    calls = []

    monkeypatch.setattr("blinker.cli._fetch_source", lambda *a, **kw: {"bugs_fetched": 0})

    def fake_pipeline(settings, package, scope, source, dry_run, top_k, min_score,
                      batch_size, min_title, force, llm_workers, qdrant_workers,
                      no_prefilter, no_classifier, run_id):
        calls.append("verify")
        from blinker.runs import complete_run
        complete_run(run_id, "completed")

    monkeypatch.setattr("blinker.cli._run_dedup_pipeline", fake_pipeline)
    monkeypatch.setattr(
        "blinker.cli._run_dedup_scan_only",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("scan must not run")),
    )

    settings = Settings(openrouter_api_key="test")  # type: ignore[call-arg]
    DaemonScheduler(settings).run_once()
    assert "verify" in calls

    with Session(_engine) as session:
        verify_run = session.exec(
            select(PipelineRun).where(PipelineRun.stage == "verify")
        ).first()
        assert verify_run is not None
        assert verify_run.status == "completed"


def test_run_once_verify_skipped_without_api_key(monkeypatch) -> None:
    """verify_enabled with no OPENROUTER_API_KEY logs + skips (no LLM spend)."""
    _track(verify_enabled=True)
    calls = []
    monkeypatch.setattr("blinker.cli._fetch_source", lambda *a, **kw: {})
    monkeypatch.setattr("blinker.cli._run_dedup_pipeline", lambda *a, **kw: calls.append(1))

    DaemonScheduler(_settings()).run_once()  # no api key
    assert calls == []

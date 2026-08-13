"""Tests for the unified pipeline-run bookkeeping and run locks."""
from __future__ import annotations

import os
import tempfile
import warnings
from datetime import datetime, timedelta, timezone

import pytest
from sqlmodel import Session, SQLModel, create_engine, select

_TEST_DB_DIR = tempfile.mkdtemp(prefix="blinker-runs-test-")
os.environ.setdefault("SQLITE_PATH", os.path.join(_TEST_DB_DIR, "test.db"))

from blinker.db import _engine, init_db  # noqa: E402
from blinker.models.pipeline_run import PipelineRun  # noqa: E402
from blinker.models.run_lock import RunLock, acquire_lock, release_lock  # noqa: E402
from blinker.runs import (  # noqa: E402
    complete_run,
    create_run,
    reap_stale_runs,
    update_run_counters,
)


@pytest.fixture(autouse=True)
def _clean_db():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=Warning)
        SQLModel.metadata.drop_all(_engine)
    init_db()
    yield


def test_create_and_complete_run() -> None:
    run_id = create_run("pkg", "fetch", source="github", trigger="daemon")
    with Session(_engine) as session:
        run = session.get(PipelineRun, run_id)
        assert run is not None
        assert run.status == "running"
        assert run.stage == "fetch"
        assert run.source == "github"
        assert run.trigger == "daemon"
        assert run.heartbeat_at is not None

    complete_run(run_id, "completed", counters={"bugs_fetched": 7, "bugs_created": 2})
    with Session(_engine) as session:
        run = session.get(PipelineRun, run_id)
        assert run.status == "completed"
        assert run.finished_at is not None
        counters = run.get_counters()
        assert counters["bugs_fetched"] == 7
        assert counters["bugs_created"] == 2


def test_update_run_counters_merges() -> None:
    run_id = create_run("pkg", "verify", trigger="web")
    update_run_counters(run_id, candidates_total=10, verified_count=2)
    update_run_counters(run_id, verified_count=5, reused_count=3)
    with Session(_engine) as session:
        counters = session.get(PipelineRun, run_id).get_counters()
    assert counters == {"candidates_total": 10, "verified_count": 5, "reused_count": 3}


def test_complete_run_ignores_none_id() -> None:
    complete_run(None, "failed")  # must not raise
    complete_run(0, "failed")


def test_reap_stale_runs_fails_silent_runs() -> None:
    stale_id = create_run("pkg", "fetch", trigger="daemon")
    fresh_id = create_run("pkg", "embed", trigger="web")
    with Session(_engine) as session:
        stale = session.get(PipelineRun, stale_id)
        stale.heartbeat_at = datetime.now(timezone.utc) - timedelta(hours=1)
        session.add(stale)
        session.commit()

    reaped = reap_stale_runs()
    assert reaped == 1
    with Session(_engine) as session:
        assert session.get(PipelineRun, stale_id).status == "failed"
        assert "reaped" in session.get(PipelineRun, stale_id).error
        assert session.get(PipelineRun, fresh_id).status == "running"


def test_lock_acquire_release() -> None:
    with Session(_engine) as session:
        lock = acquire_lock(session, "pkg", "fetch", owner="test")
        assert lock is not None
        session.expunge(lock)

    # Second acquire while held → None.
    with Session(_engine) as session:
        assert acquire_lock(session, "pkg", "fetch", owner="other") is None

    # Different stage → ok.
    with Session(_engine) as session:
        lock2 = acquire_lock(session, "pkg", "embed", owner="other")
        assert lock2 is not None

    with Session(_engine) as session:
        release_lock(session, lock)
        release_lock(session, lock2)

    with Session(_engine) as session:
        lock3 = acquire_lock(session, "pkg", "fetch", owner="test")
        assert lock3 is not None


def test_lock_stale_reclaim() -> None:
    with Session(_engine) as session:
        lock = acquire_lock(session, "pkg", "fetch", owner="dead-owner")
        # Force expiry into the past.
        lock.expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        session.add(lock)
        session.commit()

    with Session(_engine) as session:
        reclaimed = acquire_lock(session, "pkg", "fetch", owner="new-owner")
        assert reclaimed is not None
        assert reclaimed.owner == "new-owner"

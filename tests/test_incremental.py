"""Tests for incremental sync / re-embed invalidation."""
from __future__ import annotations

from datetime import datetime, timezone

from sqlmodel import Session, SQLModel, create_engine, select

from blinker.models.bug import Bug, BugSource, BugStatus
from blinker.models.fetch_run import FetchRun
from blinker.sources.base import RawBug
from blinker.sources.normalize import upsert_bug


def _raw(**overrides) -> RawBug:
    base = dict(
        source=BugSource.LAUNCHPAD,
        source_id="123",
        source_url="https://launchpad.net/bugs/123",
        package="foo",
        title="Crash on startup",
        body="Steps: ...\nExpected: ...\nActual: segfault",
        status=BugStatus.OPEN,
        severity="High",
        labels=["crash", "regression"],
        created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
        updated_at=datetime(2024, 6, 1, tzinfo=timezone.utc),
    )
    base.update(overrides)
    return RawBug(**base)


def test_embedding_id_cleared_when_content_changes():
    engine = create_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        raw = _raw()
        bug, _, _ = upsert_bug(session, raw)
        # Simulate that the bug has already been embedded.
        bug.embedding_id = "point-uuid"
        session.add(bug)
        session.commit()
        original_hash = bug.content_hash

        # Upsert with a different body.
        upsert_bug(session, _raw(body="NEW body text describing the issue differently"))

        refreshed = session.exec(select(Bug).where(Bug.id == bug.id)).first()
        assert refreshed.embedding_id is None
        assert refreshed.cluster_id is None
        # content_hash is updated.
        assert refreshed.content_hash != original_hash


def test_embedding_id_preserved_when_content_unchanged():
    engine = create_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        raw = _raw()
        bug, _, _ = upsert_bug(session, raw)
        bug.embedding_id = "point-uuid"
        session.add(bug)
        session.commit()

        upsert_bug(session, _raw())

        refreshed = session.exec(select(Bug).where(Bug.id == bug.id)).first()
        assert refreshed.embedding_id == "point-uuid"


def test_fetch_run_tracks_bugs_changed():
    # Simple model field test.
    run = FetchRun(
        source=BugSource.GITHUB,
        package="foo",
        upstream_repo="org/repo",
        bugs_fetched=10,
        bugs_created=2,
        bugs_updated=8,
        bugs_changed=3,
        status="completed",
    )
    assert run.bugs_changed == 3

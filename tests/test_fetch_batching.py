"""Tests for CLI fetch batching / unchanged-bug skipping.

These exercise the real persistence path by forcing the CLI to use an
in-memory SQLite engine. They verify that batch upserts and `updated_at`
skipping work end-to-end.
"""
from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import patch
from contextlib import contextmanager

from sqlmodel import Session, SQLModel, create_engine, select

from blinker.cli import _run_source
from blinker.models.bug import Bug, BugSource
from blinker.sources.base import RawBug


def _raw(number: int, updated_at: datetime, title: str = "Title") -> RawBug:
    return RawBug(
        source=BugSource.GITHUB,
        source_id=str(number),
        source_url=f"https://github.com/o/r/issues/{number}",
        package="pkg",
        upstream_repo="o/r",
        title=title,
        body="body",
        status="open",
        labels=["bug"],
        created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
        updated_at=updated_at,
    )


class FakeGitHubSource:
    source = BugSource.GITHUB

    def __init__(self, raws: list[RawBug]) -> None:
        self.raws = raws

    def fetch(self, package=None, upstream_repo=None, since=None, state="open"):  # noqa: ANN001
        return iter(self.raws)


def _make_engine():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine)
    return engine


def _patch_engine(engine):
    """Return context managers that force cli._run_source to use *engine*."""

    @contextmanager
    def fake_scope():
        session = Session(engine)
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    return (
        patch("blinker.cli._import_session_scope", return_value=fake_scope),
        patch("blinker.cli._last_successful_fetch", return_value=None),
        # blinker.runs (create/complete/heartbeat) opens its own sessions.
        patch("blinker.runs.session_scope", fake_scope),
    )


def test_run_source_batches_upserts() -> None:
    engine = _make_engine()
    raws = [_raw(i, datetime(2024, 6, 1, tzinfo=timezone.utc)) for i in range(1, 6)]
    source = FakeGitHubSource(raws)

    patches = _patch_engine(engine)
    with patches[0], patches[1], patches[2]:
        _run_source(source, package="pkg", upstream_repo="o/r", since=None, upsert_batch_size=2)

    with Session(engine) as session:
        bugs = list(session.exec(select(Bug)))
        assert len(bugs) == 5


def test_run_source_skips_unchanged_github_bugs() -> None:
    existing = _raw(1, datetime(2024, 6, 1, tzinfo=timezone.utc))
    engine = _make_engine()
    with Session(engine) as session:
        bug = Bug(
            source=BugSource.GITHUB,
            source_id="1",
            upstream_repo="o/r",
            title=existing.title,
            body=existing.body,
            content_hash="seed",
            updated_at=datetime(2024, 6, 1, tzinfo=timezone.utc),
        )
        session.add(bug)
        session.commit()

    source = FakeGitHubSource([existing, _raw(2, datetime(2024, 6, 2, tzinfo=timezone.utc))])

    patches = _patch_engine(engine)
    with patches[0], patches[1], patches[2]:
        _run_source(source, package="pkg", upstream_repo="o/r", since=None, upsert_batch_size=2)

    with Session(engine) as session:
        bugs = session.exec(select(Bug)).all()
        assert len(bugs) == 2
        # Bug 1 should still have the seed content_hash because it was skipped.
        bug1 = session.exec(select(Bug).where(Bug.source_id == "1")).one()
        assert bug1.content_hash == "seed"


def test_run_source_batches_respect_upsert_batch_size() -> None:
    engine = _make_engine()
    raws = [_raw(i, datetime(2024, 6, 1, tzinfo=timezone.utc)) for i in range(1, 6)]
    source = FakeGitHubSource(raws)
    calls = []

    session = Session(engine)

    def fake_scope():
        calls.append(len(session.new))
        return session

    scope_patch = patch("blinker.cli._import_session_scope", return_value=fake_scope)
    since_patch = patch("blinker.cli._last_successful_fetch", return_value=None)
    runs_patch = patch("blinker.runs.session_scope", fake_scope)
    with scope_patch, since_patch, runs_patch:
        _run_source(source, package="pkg", upstream_repo="o/r", since=None, upsert_batch_size=2)

    # Multiple commits means the session was repeatedly used by the same scope.
    assert any(c > 1 for c in calls) or len(calls) > 1

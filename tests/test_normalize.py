"""Tests for normalize + upsert path (no network required)."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest
from sqlmodel import Session, SQLModel, create_engine, select

from blinker.models.bug import Bug, BugSource, BugStatus
from blinker.sources.base import RawBug
from blinker.sources.normalize import content_hash, raw_to_bug, upsert_bug


@pytest.fixture(name="session")
def session_fixture() -> Session:
    engine = create_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)
    with Session(engine) as s:
        yield s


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


def test_content_hash_stable():
    h1 = content_hash("Hello", "world")
    h2 = content_hash("Hello", "world")
    assert h1 == h2
    # case-insensitive + whitespace-trimmed
    assert content_hash("  Hello  ", "World") == h1
    assert content_hash("hello", "world") == h1
    # different content → different hash
    assert content_hash("Hello", "mars") != h1


def test_raw_to_bug_maps_fields():
    raw = _raw()
    bug = raw_to_bug(raw)
    assert bug.source == BugSource.LAUNCHPAD
    assert bug.source_id == "123"
    assert bug.title == "Crash on startup"
    assert bug.labels == "crash,regression"
    assert bug.content_hash is not None
    assert bug.id is None  # not persisted


def test_upsert_creates_then_updates(session: Session):
    raw = _raw()
    bug, created, changed = upsert_bug(session, raw)
    assert created and changed
    assert bug.id is not None
    assert bug.content_hash == content_hash(raw.title, raw.body)

    # Same content again → exists, no change
    bug2, created2, changed2 = upsert_bug(session, _raw())
    assert not created2 and not changed2
    assert bug2.id == bug.id
    original_hash = bug2.content_hash

    # Mutate body → should flag changed
    raw_mutated = _raw(body="NEW body text describing the issue differently")
    bug3, created3, changed3 = upsert_bug(session, raw_mutated)
    assert not created3 and changed3
    assert bug3.id == bug.id
    assert bug3.content_hash != original_hash


def test_upsert_distinct_sources(session: Session):
    lp_raw = _raw(source=BugSource.LAUNCHPAD, source_id="1")
    gh_raw = _raw(source=BugSource.GITHUB, source_id="1")
    b1, c1, _ = upsert_bug(session, lp_raw)
    b2, c2, _ = upsert_bug(session, gh_raw)
    assert c1 and c2
    assert b1.id != b2.id
    all_bugs = list(session.exec(select(Bug)))
    assert len(all_bugs) == 2


def test_as_indexable_text_includes_package():
    bug = raw_to_bug(_raw(package="systemd"))
    text = bug.as_indexable_text()
    assert "Crash on startup" in text
    assert "systemd" in text


def test_launchpad_status_mapping():
    from blinker.sources.launchpad import _status_from_lp

    assert _status_from_lp("New") == BugStatus.OPEN
    assert _status_from_lp("Triaged") == BugStatus.OPEN
    assert _status_from_lp("Fix Released") == BugStatus.CLOSED
    assert _status_from_lp("Invalid") == BugStatus.CLOSED
    assert _status_from_lp(None) == BugStatus.UNKNOWN

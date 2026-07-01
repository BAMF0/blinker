"""Tests for dedup verdict caching (PairVerdict helpers)."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest
from sqlmodel import Session, SQLModel, create_engine, select

from blinker.dedup.clusterer import VerifiedPair
from blinker.dedup.pair_verdicts import (
    is_fresh,
    load_verdicts,
    save_verdicts,
    verdict_to_verified_pair,
)
from blinker.dedup.verify_agent import Verdict
from blinker.models.bug import Bug, BugSource, BugStatus
from blinker.models.pair_verdict import PairVerdict


@pytest.fixture(name="session")
def session_fixture() -> Session:
    engine = create_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)
    with Session(engine) as s:
        yield s


def _bug(bid: int, title: str, content_hash: str = "hash") -> Bug:
    return Bug(
        id=bid,
        source=BugSource.LAUNCHPAD,
        source_id=str(bid),
        title=title,
        body="body",
        package="foo",
        status=BugStatus.OPEN,
        content_hash=content_hash,
    )


def test_load_verdicts_returns_cached_rows(session: Session) -> None:
    v1 = PairVerdict(
        bug_a_id=1,
        bug_b_id=2,
        bug_a_hash="a",
        bug_b_hash="b",
        duplicate=True,
        confidence=0.9,
        reason="same",
    )
    v2 = PairVerdict(
        bug_a_id=3,
        bug_b_id=4,
        bug_a_hash="c",
        bug_b_hash="d",
        duplicate=False,
        confidence=0.2,
        reason="different",
    )
    session.add_all([v1, v2])
    session.commit()

    cached = load_verdicts(session, [(1, 2), (2, 1), (3, 4)])
    assert len(cached) == 2
    assert cached[(1, 2)].duplicate is True
    assert cached[(3, 4)].duplicate is False


def test_is_fresh_requires_matching_hashes() -> None:
    bug_a = _bug(1, "A", content_hash="a")
    bug_b = _bug(2, "B", content_hash="b")
    verdict = PairVerdict(bug_a_id=1, bug_b_id=2, bug_a_hash="a", bug_b_hash="b")
    assert is_fresh(verdict, bug_a, bug_b) is True

    verdict.bug_a_hash = "changed"
    assert is_fresh(verdict, bug_a, bug_b) is False


def test_save_verdicts_upserts_rows(session: Session) -> None:
    bug_a = _bug(1, "A", content_hash="a")
    bug_b = _bug(2, "B", content_hash="b")
    bug_by_id = {1: bug_a, 2: bug_b}

    verdict = Verdict(duplicate=True, confidence=0.85, reason="looks similar")
    save_verdicts(session, [(1, 2)], [verdict], bug_by_id)
    session.commit()

    rows = list(session.exec(select(PairVerdict)))
    assert len(rows) == 1
    assert rows[0].bug_a_id == 1
    assert rows[0].bug_b_id == 2
    assert rows[0].duplicate is True

    # Update existing row.
    verdict2 = Verdict(duplicate=False, confidence=0.1, reason="nope")
    save_verdicts(session, [(1, 2)], [verdict2], bug_by_id)
    session.commit()
    rows = list(session.exec(select(PairVerdict)))
    assert len(rows) == 1
    assert rows[0].duplicate is False


def test_verdict_to_verified_pair_returns_none_for_reject() -> None:
    verdict = PairVerdict(
        bug_a_id=1,
        bug_b_id=2,
        duplicate=False,
        confidence=0.1,
        reason="nope",
    )
    assert verdict_to_verified_pair(verdict) is None


def test_verdict_to_verified_pair_returns_pair_for_duplicate() -> None:
    verdict = PairVerdict(
        bug_a_id=1,
        bug_b_id=2,
        duplicate=True,
        confidence=0.85,
        reason="same",
    )
    pair = verdict_to_verified_pair(verdict)
    assert isinstance(pair, VerifiedPair)
    assert pair.a == 1
    assert pair.b == 2
    assert pair.confidence == 0.85

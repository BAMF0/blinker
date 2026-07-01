"""Caching of duplicate-verification verdicts for resumable dedup."""
from __future__ import annotations

import logging
from collections.abc import Iterable
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from sqlalchemy import or_
from sqlmodel import Session, select

from blinker.models.pair_verdict import PairVerdict

if TYPE_CHECKING:
    from blinker.models.bug import Bug

log = logging.getLogger(__name__)


def _ordered_pair(a: int, b: int) -> tuple[int, int]:
    """Return an unordered (low, high) pair key."""
    return (a, b) if a < b else (b, a)


def load_verdicts(
    session: Session,
    pairs: Iterable[tuple[int, int]],
) -> dict[tuple[int, int], PairVerdict]:
    """Load any cached PairVerdict rows for the given candidate pairs."""
    keys = {_ordered_pair(a, b) for a, b in pairs}
    if not keys:
        return {}

    # SQLite has a limit on the number of host parameters per query; 500 is a
    # safe batch size.
    results: dict[tuple[int, int], PairVerdict] = {}
    key_list = list(keys)
    for i in range(0, len(key_list), 500):
        chunk = key_list[i : i + 500]
        conditions = [
            (PairVerdict.bug_a_id == lo) & (PairVerdict.bug_b_id == hi)
            for lo, hi in chunk
        ]
        stmt = select(PairVerdict).where(or_(*conditions))
        for row in session.exec(stmt):
            session.refresh(row)
            session.expunge(row)
            key = _ordered_pair(row.bug_a_id, row.bug_b_id)
            results[key] = row
    return results


def _content_hash(bug: Bug | None) -> str:
    """Return a stable string for the bug's content hash, even if unset."""
    return bug.content_hash or ""


def is_fresh(verdict: PairVerdict | None, bug_a: Bug | None, bug_b: Bug | None) -> bool:
    """Return True if the cached verdict still matches both bugs' content."""
    if verdict is None or bug_a is None or bug_b is None:
        return False
    return (
        verdict.bug_a_hash == _content_hash(bug_a)
        and verdict.bug_b_hash == _content_hash(bug_b)
    )


def save_verdicts(
    session: Session,
    pairs: Iterable[tuple[int, int]],
    verdicts: Iterable["Verdict"],
    bug_by_id: dict[int, Bug],
) -> None:
    """Upsert PairVerdict rows for the given pairs and agent verdicts.

    ``pairs`` and ``verdicts`` must be the same length and in the same order.
    """
    now = datetime.now(timezone.utc)
    for (a, b), verdict in zip(pairs, verdicts, strict=True):
        lo, hi = _ordered_pair(a, b)
        bug_a = bug_by_id.get(lo)
        bug_b = bug_by_id.get(hi)
        existing = session.exec(
            select(PairVerdict).where(
                PairVerdict.bug_a_id == lo,
                PairVerdict.bug_b_id == hi,
            )
        ).first()
        if existing is None:
            existing = PairVerdict(bug_a_id=lo, bug_b_id=hi)
            session.add(existing)
        existing.bug_a_hash = _content_hash(bug_a)
        existing.bug_b_hash = _content_hash(bug_b)
        existing.duplicate = verdict.duplicate
        existing.confidence = verdict.confidence
        existing.reason = verdict.reason
        existing.verified_at = now


def verdict_to_verified_pair(verdict: PairVerdict) -> "VerifiedPair | None":
    """Convert a cached duplicate verdict to a VerifiedPair, or None if rejected."""
    from blinker.dedup.clusterer import VerifiedPair

    if not verdict.duplicate:
        return None
    return VerifiedPair(
        a=verdict.bug_a_id,
        b=verdict.bug_b_id,
        confidence=verdict.confidence,
        reason=verdict.reason or "Cached verdict",
    )

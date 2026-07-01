"""Tests for the classify ranker and categorize agent formatting."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from blinker.classify.categorize_agent import (
    CategoryResult,
    ClusterInput,
    _format_cluster_input,
    cluster_input,
)
from blinker.classify.rank import compute_rank
from blinker.models.bug import Bug, BugSource, BugStatus


def _bug(
    bid: int,
    title: str,
    severity: str | None = None,
    status: BugStatus = BugStatus.OPEN,
    updated_at: datetime | None = None,
    body: str = "body",
    source: BugSource = BugSource.LAUNCHPAD,
) -> Bug:
    return Bug(
        id=bid,
        source=source,
        source_id=str(bid),
        title=title,
        body=body,
        package="foo",
        status=status,
        severity=severity,
        updated_at=updated_at or datetime.now(timezone.utc),
    )


def test_rank_high_severity_cluster_scores_higher():
    canonical_high = _bug(1, "Crash", severity="High")
    members_high = [_bug(2, "Crash too", severity="High")]
    score_high, _ = compute_rank(canonical_high, members_high)

    canonical_low = _bug(1, "Wish", severity="Wishlist")
    members_low = [_bug(2, "Wish too", severity="Wishlist")]
    score_low, _ = compute_rank(canonical_low, members_low)

    assert score_high > score_low


def test_rank_more_members_score_higher_up_to_cap():
    canonical = _bug(1, "Crash", severity="High")
    members2 = [_bug(i, f"dup {i}", severity="High") for i in range(2, 4)]
    members5 = [_bug(i, f"dup {i}", severity="High") for i in range(2, 7)]
    score2, _ = compute_rank(canonical, members2)
    score5, _ = compute_rank(canonical, members5)
    assert score5 > score2


def test_rank_recency_penalizes_stale_bugs():
    now = datetime.now(timezone.utc)
    canonical_recent = _bug(1, "Crash", severity="High", updated_at=now)
    canonical_old = _bug(1, "Crash", severity="High", updated_at=now - timedelta(days=365))
    score_recent, _ = compute_rank(canonical_recent, [])
    score_old, _ = compute_rank(canonical_old, [])
    assert score_recent > score_old


def test_rank_open_ratio_matters():
    canonical_open = _bug(1, "Crash", severity="High", status=BugStatus.OPEN)
    members_open = [_bug(2, "Crash", severity="High", status=BugStatus.OPEN)]
    score_open, _ = compute_rank(canonical_open, members_open)

    canonical_closed = _bug(1, "Crash", severity="High", status=BugStatus.CLOSED)
    members_closed = [_bug(2, "Crash", severity="High", status=BugStatus.CLOSED)]
    score_closed, _ = compute_rank(canonical_closed, members_closed)

    assert score_open > score_closed


def test_rank_basis_contains_components():
    canonical = _bug(1, "Crash", severity="Medium")
    members = [_bug(2, "Crash", severity="Medium", status=BugStatus.OPEN)]
    _, basis = compute_rank(canonical, members)
    assert "severity=" in basis
    assert "members=" in basis
    assert "open=" in basis
    assert "recency=" in basis


def test_cluster_input_excludes_canonical_from_member_titles():
    canonical = _bug(1, "Main title")
    members = [_bug(2, "Dup one"), _bug(3, "Dup two")]
    inp = cluster_input(canonical, members)
    assert inp.canonical_title == "Main title"
    assert "Main title" not in inp.member_titles
    assert "Dup one" in inp.member_titles


def test_format_cluster_input_truncates_long_body():
    canonical = _bug(1, "T", body="x" * 3000)
    text = _format_cluster_input(cluster_input(canonical, []))
    assert "…[truncated]" in text


def test_format_cluster_input_lists_member_titles():
    canonical = _bug(1, "Main")
    members = [_bug(i, f"Dup {i}") for i in range(2, 8)]
    text = _format_cluster_input(cluster_input(canonical, members))
    for i in range(2, 7):
        assert f"Dup {i}" in text
    assert "and 1 more" in text


def test_category_result_validates_confidence():
    with pytest.raises(ValueError):
        CategoryResult(category="Crash", confidence=1.5, rationale="x")
    with pytest.raises(ValueError):
        CategoryResult(category="Crash", confidence=-0.1, rationale="x")

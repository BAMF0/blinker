"""Tests for the actions agent (prompt formatting + fallback)."""
from __future__ import annotations

from blinker.actions.agent import (
    ActionResult,
    RefinedActionItem,
    _format_input,
    _rule_fallback,
)
from blinker.actions.types import ActionCandidate, BugView, ClusterView
from blinker.models.action import ActionPriority, ActionType


def _bug(bid: int, title: str = "Bug", body: str = "body", source: str = "launchpad") -> BugView:
    return BugView(
        id=bid, source=source, source_id=str(bid), source_url=None,
        title=title, body=body, status="open", severity="High",
        labels=None, package="foo", upstream_repo=None,
        duplicate_of_source_id=None, content_hash="h", updated_at=None,
    )


def _cluster(canonical: BugView, members: list[BugView]) -> ClusterView:
    return ClusterView(
        cluster_id=1, package="foo", rank_score=75.0, category="Crash / Segfault",
        subcategory=None, rank_basis="severity=High", canonical_bug_id=canonical.id,
        canonical=canonical, members=members, avg_confidence=0.85,
    )


def test_format_input_includes_cluster_context():
    canonical = _bug(1, "Crash on startup", "segfault details")
    members = [_bug(2, "Crash too")]
    candidates = [
        ActionCandidate(
            action_type=ActionType.MARK_DUPLICATE,
            cluster_id=1,
            rule_reason="2 members missing duplicate_of link",
            rule_priority=ActionPriority.HIGH,
        ),
    ]
    from blinker.actions.agent import _build_input

    inp = _build_input(_cluster(canonical, members), candidates)
    text = _format_input(inp)
    assert "Crash on startup" in text
    assert "segfault details" in text
    assert "mark_duplicate" in text
    assert "high" in text.lower()


def test_format_input_truncates_long_body():
    canonical = _bug(1, "T", body="x" * 3000)
    candidates = [
        ActionCandidate(action_type=ActionType.PRIORITIZE, cluster_id=1),
    ]
    from blinker.actions.agent import _build_input

    text = _format_input(_build_input(_cluster(canonical, []), candidates))
    assert "…[truncated]" in text


def test_format_input_lists_member_summaries():
    canonical = _bug(1, "Main")
    members = [_bug(i, f"Dup {i}") for i in range(2, 12)]
    candidates = [ActionCandidate(action_type=ActionType.MARK_DUPLICATE, cluster_id=1)]
    from blinker.actions.agent import _build_input

    text = _format_input(_build_input(_cluster(canonical, members), candidates))
    for i in range(2, 10):
        assert f"Dup {i}" in text
    assert "more" in text


def test_rule_fallback_preserves_all_candidates():
    canonical = _bug(1, "Main")
    candidates = [
        ActionCandidate(
            action_type=ActionType.MARK_DUPLICATE,
            cluster_id=1,
            rule_reason="missing link",
            rule_priority=ActionPriority.HIGH,
        ),
        ActionCandidate(
            action_type=ActionType.PRIORITIZE,
            cluster_id=1,
            rule_reason="high impact",
            rule_priority=ActionPriority.MEDIUM,
        ),
    ]
    refined = _rule_fallback(_cluster(canonical, []), candidates)
    assert len(refined) == 2
    assert refined[0].action_type == ActionType.MARK_DUPLICATE
    assert refined[0].confidence == 0.0
    assert refined[0].rationale == "missing link"
    assert refined[1].action_type == ActionType.PRIORITIZE


def test_rule_fallback_empty_candidates():
    refined = _rule_fallback(_cluster(_bug(1), []), [])
    assert len(refined) == 0


def test_action_result_validates_confidence():
    with __import__("pytest").raises(ValueError):
        RefinedActionItem(
            action_type=ActionType.PRIORITIZE,
            keep=True,
            confidence=1.5,
            rationale="x",
        )


def test_action_result_accepts_valid_confidence():
    item = RefinedActionItem(
        action_type=ActionType.PRIORITIZE,
        keep=True,
        confidence=0.85,
        rationale="x",
    )
    assert item.confidence == 0.85

"""Tests for the verify agent prompt formatting + snapshot extraction.

The LLM call itself is not tested here (requires network + API key); we test
the pure logic: snapshot construction, prompt formatting, and that the Verdict
model validates correctly.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from blinker.dedup.verify_agent import (
    BatchVerdict,
    BugSnapshot,
    Verdict,
    _build_batch_prompt,
    _build_prompt,
    _format_bug,
    _bug_snapshot,
)
from blinker.models.bug import Bug, BugSource, BugStatus


def _bug(bid: int = 1, title: str = "Crash", body: str = "It crashes.") -> Bug:
    return Bug(
        id=bid,
        source=BugSource.LAUNCHPAD,
        source_id=str(bid),
        title=title,
        body=body,
        package="foo",
        status=BugStatus.OPEN,
        updated_at=datetime(2024, 6, 1, tzinfo=timezone.utc),
    )


def test_bug_snapshot_extracts_fields():
    bug = _bug(1, "Crash", "body text")
    snap = _bug_snapshot(bug)
    assert snap.source == "launchpad"
    assert snap.source_id == "1"
    assert snap.title == "Crash"
    assert snap.body == "body text"
    assert snap.package == "foo"


def test_format_bug_includes_source_and_title():
    snap = BugSnapshot(source="github", source_id="42", title="Segfault", body="steps", package="bar")
    text = _format_bug(snap)
    assert "[github #42]" in text
    assert "(bar)" in text
    assert "Title: Segfault" in text
    assert "steps" in text


def test_format_bug_truncates_long_body():
    snap = BugSnapshot(
        source="launchpad", source_id="1", title="T",
        body="x" * 3000, package=None,
    )
    text = _format_bug(snap)
    assert "…[truncated]" in text
    assert len(text) < 3000


def test_format_bug_handles_missing_body():
    snap = BugSnapshot(source="launchpad", source_id="1", title="T", body=None, package="pkg")
    text = _format_bug(snap)
    assert "(no description)" in text


def test_build_prompt_contains_both_bugs():
    a = BugSnapshot(source="launchpad", source_id="1", title="Crash A", body="body A", package="foo")
    b = BugSnapshot(source="github", source_id="2", title="Crash B", body="body B", package="foo")
    prompt = _build_prompt(a, b)
    assert "Bug A" in prompt
    assert "Bug B" in prompt
    assert "Crash A" in prompt
    assert "Crash B" in prompt


def test_verdict_validates_correctly():
    v = Verdict(duplicate=True, confidence=0.9, reason="same issue")
    assert v.duplicate is True
    assert v.confidence == 0.9


def test_verdict_rejects_confidence_out_of_range():
    with pytest.raises(ValidationError):
        Verdict(duplicate=True, confidence=1.5, reason="x")
    with pytest.raises(ValidationError):
        Verdict(duplicate=False, confidence=-0.1, reason="x")


def test_verdict_rejects_missing_fields():
    with pytest.raises(ValidationError):
        Verdict(duplicate=True)  # type: ignore[call-arg]


def test_build_batch_prompt_contains_all_pairs():
    pairs = [
        (
            BugSnapshot(source="launchpad", source_id="1", title="Crash A", body="body A", package="foo"),
            BugSnapshot(source="github", source_id="2", title="Crash B", body="body B", package="foo"),
        ),
        (
            BugSnapshot(source="launchpad", source_id="3", title="Hang", body="hangs", package="foo"),
            BugSnapshot(source="github", source_id="4", title="Freeze", body="freezes", package="foo"),
        ),
    ]
    prompt = _build_batch_prompt(pairs)
    assert "Pair 1" in prompt
    assert "Pair 2" in prompt
    assert "Crash A" in prompt
    assert "Crash B" in prompt
    assert "Hang" in prompt
    assert "Freeze" in prompt
    assert "verdicts" in prompt


def test_batch_verdict_model():
    bv = BatchVerdict(
        verdicts=[
            Verdict(duplicate=True, confidence=0.9, reason="same"),
            Verdict(duplicate=False, confidence=0.2, reason="different"),
        ]
    )
    assert len(bv.verdicts) == 2
    assert bv.verdicts[0].duplicate is True
    assert bv.verdicts[1].duplicate is False

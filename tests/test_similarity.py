"""Tests for lexical similarity pre-filter."""
from __future__ import annotations

import pytest

from blinker.dedup.similarity import lexical_similarity


def test_identical_titles():
    assert lexical_similarity("Crash on startup", "Crash on startup") == 1.0


def test_unrelated_titles():
    assert lexical_similarity("Support for make install", "Crash on startup") == 0.0


def test_partial_title_overlap():
    # "crash" and "startup" overlap; "launch" does not.
    score = lexical_similarity("Crash on startup", "Crash on launch")
    assert 0.0 < score < 1.0


def test_short_title_uses_body_fallback():
    title_a = "Bug"
    title_b = "Bug"
    body_a = "segfault happens during startup"
    body_b = "startup segfault observed"
    score = lexical_similarity(title_a, title_b, body_a, body_b)
    assert score > 0.0


def test_stopwords_ignored():
    # Only stopwords differ.
    assert lexical_similarity("The crash", "A crash") == 1.0


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("", ""),
        (None, None),
        ("", "Crash"),
    ],
)
def test_empty_titles_zero(a, b):
    assert lexical_similarity(a, b) == 0.0

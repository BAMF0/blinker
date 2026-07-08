"""Cheap lexical similarity for pre-filtering duplicate candidates.

This is intentionally much faster than embeddings/LLMs: it tokenizes titles
(and optionally bodies) and computes Jaccard overlap. Pairs below a threshold
are auto-rejected before any LLM call.
"""
from __future__ import annotations

from blinker.dedup.blocking import _tokenize_with_versions

_MIN_TITLE_TOKENS = 3


def _tokens(text: str | None) -> set[str]:
    """Return normalized content tokens from a string.

    Drops stopwords and one/two-character tokens to keep signal high.
    Version sequences (``18.04``) are kept atomic via the shared tokenizer
    so reports referencing different versions are not scored as near-duplicates.
    """
    if not text:
        return set()
    return set(_tokenize_with_versions(text))


def _jaccard(a: set[str], b: set[str]) -> float:
    """Jaccard similarity of two token sets."""
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def lexical_similarity(
    title_a: str | None,
    title_b: str | None,
    body_a: str | None = None,
    body_b: str | None = None,
) -> float:
    """Return a 0..1 lexical similarity score for two bugs.

    Title overlap is primary. If one or both titles are too short to be
    informative, body overlap is used as a fallback (tie-break).
    """
    title_tokens_a = _tokens(title_a)
    title_tokens_b = _tokens(title_b)
    title_sim = _jaccard(title_tokens_a, title_tokens_b)

    # If both titles are reasonably informative, trust title overlap.
    if (
        len(title_tokens_a) >= _MIN_TITLE_TOKENS
        and len(title_tokens_b) >= _MIN_TITLE_TOKENS
    ):
        return title_sim

    # Otherwise also consider body overlap.
    body_sim = _jaccard(_tokens(body_a), _tokens(body_b))
    return max(title_sim, body_sim)


def normalized_pair_similarity(
    title_a: str | None,
    title_b: str | None,
    body_a: str | None = None,
    body_b: str | None = None,
) -> float:
    """Alias for :func:`lexical_similarity` with a name that reads well in
    candidate-generation code.
    """
    return lexical_similarity(title_a, title_b, body_a, body_b)

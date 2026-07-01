"""Blocking keys: cheap pre-filter to prune candidate pairs.

Two bugs that share a blocking key are guaranteed to be considered as a
candidate pair (in addition to k-NN hits). This catches near-identical
titles that embeddings might score slightly apart, at near-zero cost.

Blocking keys are intentionally coarse and source-agnostic so cross-source
duplicates (Launchpad ↔ GitHub) still collide.
"""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict

from blinker.models.bug import Bug

# Standard English stopwords + generic verbs. Domain words like "crash",
# "bug", "error", "fail" are deliberately KEPT because they carry signal
# for duplicate blocking.
_STOP = frozenset(
    """
    a an the of to in on at by for with from into is are was were be been being
    it this that these those do does did not no cannot can could would should
    will may might must and or but if then else when while
    doesn't does not cannot won't will not
    """.split()
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_TRACES = re.compile(r"(Traceback|File \", line \d+| at 0x[0-9a-fA-F]+)")


def _title_tokens(title: str) -> list[str]:
    return [
        t.casefold()
        for t in _TOKEN_RE.findall(title)
        if t.casefold() not in _STOP and len(t) > 2
    ]


def blocking_keys(bug: Bug) -> list[str]:
    """Return blocking keys for a bug.

    Strategy:
      - ``pkg:<package>:sig:<hash>`` — package + bag-of-tokens signature of the
        title (first 4 tokens, sorted) so rephrasings of the same symptom land
        in the same bucket.
      - ``prefix:<first-token>:<second-token>`` — coarse global bucket useful
        when package is missing (e.g. GitHub issues with no package mapping).
      - ``trace:<has-trace>`` — only useful combined with others; emitted only
        when the body contains a traceback so trace-heavy bugs collide.

    Note: the bare ``pkg:<package>`` key is deliberately NOT emitted because it
    would collide every bug in a package and create far too many low-signal
    cross-source pairs.
    """
    keys: list[str] = []
    pkg = (bug.package or "").casefold().strip()
    toks = _title_tokens(bug.title)

    if pkg and toks:
        sig = ",".join(sorted(toks[:4]))
        keys.append(f"pkg:{pkg}:sig:{_short_hash(sig)}")

    if len(toks) >= 2:
        keys.append(f"prefix:{toks[0]}:{toks[1]}")

    if bug.body and _TRACES.search(bug.body):
        keys.append(f"trace:{pkg or 'nopkg'}")

    return keys


def _short_hash(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:8]


def block_index(bugs: list[Bug]) -> dict[str, list[int]]:
    """Build ``blocking-key -> [bug_id, ...]`` index. O(n * avg_keys)."""
    idx: dict[str, list[int]] = defaultdict(list)
    for b in bugs:
        if b.id is None:
            continue
        for k in blocking_keys(b):
            idx[k].append(b.id)
    return dict(idx)

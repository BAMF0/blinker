"""Candidate pair generation: k-NN (Qdrant) ∪ blocking → deduped pairs.

The output is a set of unordered ``(bug_id_a, bug_id_b)`` pairs that should be
scored by the LLM verify agent. Keeping candidate gen separate from scoring
lets us tune thresholds / batch the LLM calls independently.
"""
from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from sqlmodel import Session, select

from blinker.config import Settings
from blinker.db import session_scope
from blinker.dedup.blocking import block_index, blocking_keys
from blinker.dedup.similarity import lexical_similarity
from blinker.embed.base import Embedder, Vector
from blinker.embed.qdrant_client import QdrantStore
from blinker.models.bug import Bug

log = logging.getLogger(__name__)


@dataclass(slots=True, frozen=True)
class CandidatePair:
    a: int
    b: int
    score: float  # 0..1; cosine similarity if from k-NN, else 0.0 (blocking-only)
    source: str  # "knn" | "blocking"


@dataclass(slots=True, frozen=True)
class BugRef:
    """Detached view of a Bug: only the fields needed for candidate gen."""

    id: int
    embedding_id: str
    source: str
    package: str | None
    title: str
    body: str | None


def _fetch_bug_refs(session: Session, package: str | None) -> list[BugRef]:
    """Load embedded bugs as detached :class:`BugRef` records (no session needed)."""
    stmt = select(Bug).where(Bug.embedding_id.is_not(None))  # type: ignore[arg-type]
    if package:
        stmt = stmt.where(Bug.package == package)
    rows = session.exec(stmt).all()
    return [
        BugRef(
            id=b.id,  # type: ignore[arg-type]
            embedding_id=b.embedding_id,  # type: ignore[arg-type]
            source=b.source.value,
            package=b.package,
            title=b.title,
            body=b.body,
        )
        for b in rows
    ]


def _bug_ref_blocking_keys(ref: BugRef) -> list[str]:
    """Compute blocking keys from a BugRef without needing a full Bug ORM object."""
    # Reconstruct the minimum Bug shape blocking_keys() needs.
    proxy = Bug(
        id=ref.id,
        source="launchpad",  # blocking_keys ignores source
        source_id="",
        title=ref.title,
        body=ref.body,
        package=ref.package,
    )
    return blocking_keys(proxy)


def generate_candidates(
    embedder: Embedder,  # noqa: ARG001 (kept for API symmetry; unused in dry-run)
    store: QdrantStore,
    settings: Settings,
    package: str | None = None,
    top_k: int | None = None,
    knn_min_score: float = 0.55,
    cross_source_only: bool = False,
    min_title_similarity: float = 0.10,
    qdrant_workers: int = 1,
    progress_callback: Callable[[int], None] | None = None,
) -> list[CandidatePair]:
    """Return deduped candidate pairs to be LLM-verified.

    Combines:
      - Qdrant k-NN per bug, filtered to ``knn_min_score`` (cosine)
      - blocking-key collisions

    Pairs are unordered: ``(a, b)`` always has ``a < b`` to dedupe.

    Args:
        cross_source_only: If True, only keep pairs where the two bugs come
            from different sources (e.g. Launchpad ↔ GitHub).
        min_title_similarity: Minimum lexical title/body similarity required
            for blocking-only candidate pairs. Lower-scoring blocking pairs are
            discarded before LLM verification. k-NN pairs keep their cosine
            score and are not filtered by this gate.
        qdrant_workers: Number of threads for concurrent Qdrant retrieve/search
            calls. Safe for local Qdrant; use 1 if you see rate-limit errors.
        progress_callback: Optional callable invoked with the number of bugs
            finished so far during k-NN retrieval.
    """
    k = top_k or settings.dedup_top_k

    with session_scope() as session:
        refs = _fetch_bug_refs(session, package)

    if not refs:
        log.info("no embedded bugs to dedup (package=%s)", package)
        return []

    by_id: dict[int, BugRef] = {r.id: r for r in refs}
    pairs: dict[tuple[int, int], CandidatePair] = {}

    def _add(a: int, b: int, score: float, src: str) -> None:
        lo, hi = (a, b) if a < b else (b, a)
        if lo == hi:
            return
        if cross_source_only:
            ref_a = by_id.get(lo)
            ref_b = by_id.get(hi)
            if ref_a is None or ref_b is None or ref_a.source == ref_b.source:
                return
        key = (lo, hi)
        existing = pairs.get(key)
        if existing is None or score > existing.score:
            pairs[key] = CandidatePair(lo, hi, score, src)

    # --- 1. k-NN via Qdrant (parallel over bugs) ---
    log.info("k-NN candidate gen: %d bugs, top_k=%d, workers=%d", len(refs), k, qdrant_workers)

    def _knn_for_ref(ref: BugRef) -> list[tuple[int, int, float]]:
        with store_lock:
            vec: Vector | None = store.retrieve_vector(ref.embedding_id)
        if vec is None:
            return []
        with store_lock:
            hits = store.search_neighbors(
                query_vector=vec,
                query_bug_id=ref.id,
                top_k=k,
                package=ref.package,
            )
        return [
            (ref.id, h.neighbor_bug_id, h.score)
            for h in hits
            if h.score >= knn_min_score
        ]

    store_lock = threading.Lock()
    if qdrant_workers > 1:
        with ThreadPoolExecutor(max_workers=qdrant_workers) as executor:
            futures = [executor.submit(_knn_for_ref, ref) for ref in refs]
            for i, future in enumerate(futures, start=1):
                for a_id, b_id, score in future.result():
                    _add(a_id, b_id, score, "knn")
                if progress_callback is not None:
                    progress_callback(i)
    else:
        for i, ref in enumerate(refs, start=1):
            for a_id, b_id, score in _knn_for_ref(ref):
                _add(a_id, b_id, score, "knn")
            if progress_callback is not None:
                progress_callback(i)

    # --- 2. Blocking pass: every pair sharing a blocking key ---
    block_map: dict[str, list[int]] = {}
    for ref in refs:
        for bk in _bug_ref_blocking_keys(ref):
            block_map.setdefault(bk, []).append(ref.id)
    for ids in block_map.values():
        if len(ids) < 2:
            continue
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a_id, b_id = ids[i], ids[j]
                ref_a = by_id.get(a_id)
                ref_b = by_id.get(b_id)
                if ref_a is None or ref_b is None:
                    continue
                lex_score = lexical_similarity(
                    ref_a.title,
                    ref_b.title,
                    ref_a.body,
                    ref_b.body,
                )
                if lex_score < min_title_similarity:
                    continue
                _add(a_id, b_id, lex_score, "blocking")

    out = sorted(pairs.values(), key=lambda p: p.score, reverse=True)
    log.info(
        "candidates: %d pairs (knn=%d, blocking=%d)",
        len(out),
        sum(1 for p in out if p.source == "knn"),
        sum(1 for p in out if p.source == "blocking"),
    )
    return out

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
from datetime import datetime

from sqlmodel import Session, select

from blinker.config import Settings
from blinker.db import session_scope
from blinker.dedup.blocking import blocking_keys
from blinker.dedup.similarity import lexical_similarity
from blinker.embed.base import Embedder, Vector
from blinker.embed.qdrant_client import QdrantStore
from blinker.models.bug import Bug, BugSource

log = logging.getLogger(__name__)

# Maximum number of bugs allowed in a single blocking bucket before the bucket
# is skipped entirely. Buckets larger than this are too coarse to produce useful
# signal — the O(n²) pair enumeration would generate mostly low-scoring pairs
# that get pruned by the lexical gate and universal floor anyway, wasting CPU.
MAX_BUCKET_SIZE = 50


@dataclass(slots=True, frozen=True)
class CandidatePair:
    a: int
    b: int
    score: float  # 0..1; cosine similarity for k-NN pairs, lexical Jaccard for blocking-only pairs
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
    updated_at: datetime | None
    cluster_id: int | None


@dataclass(slots=True, frozen=True)
class _SourceSpecificCluster:
    """Internal view of an cluster whose members all share one source."""

    cluster_id: int
    source: str
    member_ids: frozenset[int]
    canonical_id: int


def _fetch_bug_refs(
    session: Session,
    package: str | None,
    scope_source: str | None = None,
) -> list[BugRef]:
    """Load embedded bugs as detached :class:`BugRef` records (no session needed).

    Args:
        package: Optional package filter.
        scope_source: If set, only return bugs from that source. This is only
            used for the `within` scope.
    """
    stmt = select(Bug).where(Bug.embedding_id.is_not(None))  # type: ignore[arg-type]
    if package:
        stmt = stmt.where(Bug.package == package)
    if scope_source:
        stmt = stmt.where(Bug.source == BugSource(scope_source))
    rows = session.exec(stmt).all()
    return [
        BugRef(
            id=b.id,  # type: ignore[arg-type]
            embedding_id=b.embedding_id,  # type: ignore[arg-type]
            source=b.source.value,
            package=b.package,
            title=b.title,
            body=b.body,
            updated_at=b.updated_at,
            cluster_id=b.cluster_id,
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


def _source_specific_clusters(refs: list[BugRef]) -> list[_SourceSpecificCluster]:
    """Return clusters whose members all come from the same source.

    These clusters can be treated as a single representative (their canonical
    bug) when comparing against another source, because the issue members are
    already known to be related.
    """
    by_cluster: dict[int, list[BugRef]] = {}
    for ref in refs:
        if ref.cluster_id is None:
            continue
        by_cluster.setdefault(ref.cluster_id, []).append(ref)

    clusters = []
    for cluster_id, members in by_cluster.items():
        sources = {m.source for m in members}
        if len(sources) != 1:
            continue
        canonical = max(members, key=lambda m: (m.updated_at or datetime.min, m.id))
        clusters.append(
            _SourceSpecificCluster(
                cluster_id=cluster_id,
                source=members[0].source,
                member_ids=frozenset(m.id for m in members),
                canonical_id=canonical.id,
            )
        )
    return clusters


def generate_candidates(
    embedder: Embedder,  # noqa: ARG001 (kept for API symmetry; unused in dry-run)
    store: QdrantStore,
    settings: Settings,
    package: str | None = None,
    top_k: int | None = None,
    knn_min_score: float = 0.55,
    scope: str = "all",
    source: str | None = None,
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
        scope: ``all`` (default), ``cross``, or ``within``.
        source: Required only when ``scope == "within"``.
        knn_min_score: Minimum score for any candidate pair, applied to both
            k-NN (cosine) and blocking (lexical Jaccard) pairs after
            generation. k-NN hits below this are dropped at retrieval time;
            blocking-only pairs below this are dropped by a universal floor
            before LLM verification. Acts as the ``--min-score`` floor in all
            scopes.
        min_title_similarity: Minimum lexical title/body similarity required
            for blocking-only candidate pairs during generation. Lower-scoring
            blocking pairs are discarded early before the universal floor
            applies. k-NN pairs keep their cosine score and are not filtered
            by this gate.
        qdrant_workers: Number of threads for concurrent Qdrant retrieve/search
            calls. Safe for local Qdrant; use 1 if you see rate-limit errors.
        progress_callback: Optional callable invoked with the number of bugs
            finished so far during k-NN retrieval.
    """
    k = top_k or settings.dedup_top_k

    with session_scope() as session:
        refs = _fetch_bug_refs(session, package, scope_source=source if scope == "within" else None)

    if not refs:
        log.info("no embedded bugs to dedup (package=%s)", package)
        return []

    # Adaptive top_k: reduce neighbor count for large packages to avoid
    # O(n × top_k) candidate explosion.
    if len(refs) > settings.dedup_adaptive_top_k_threshold:
        original_k = k
        k = min(k, settings.dedup_adaptive_top_k_value)
        log.info(
            "adaptive top_k: %d bugs > %d threshold → top_k %d → %d",
            len(refs), settings.dedup_adaptive_top_k_threshold,
            original_k, k,
        )

    by_id: dict[int, BugRef] = {r.id: r for r in refs}
    pairs: dict[tuple[int, int], CandidatePair] = {}

    scope = scope.lower()

    # Unclustered bugs are always eligible for comparison.
    unclustered_refs = [r for r in refs if r.cluster_id is None]

    # Source-specific clusters are represented by their canonical member during
    # cross-source / full comparisons to reduce redundant work.
    if scope in ("cross", "all"):
        clustered_refs: list[BugRef] = []
        for ssc in _source_specific_clusters(refs):
            ref = by_id.get(ssc.canonical_id)
            if ref is not None:
                clustered_refs.append(ref)
        work_refs = [*unclustered_refs, *clustered_refs]
    else:
        work_refs = unclustered_refs

    def _add(a: int, b: int, score: float, src: str) -> None:
        lo, hi = (a, b) if a < b else (b, a)
        if lo == hi:
            return
        ref_a = by_id.get(lo)
        ref_b = by_id.get(hi)
        if ref_a is None or ref_b is None:
            return
        # Skip pairs where both bugs are already in the same cluster —
        # they were verified as duplicates in a prior run and re-verifying
        # them wastes an LLM call. This is most impactful on re-runs with
        # --force, where k-NN may still return a clustered neighbor.
        if (
            ref_a.cluster_id is not None
            and ref_a.cluster_id == ref_b.cluster_id
        ):
            return
        if scope == "cross" and ref_a.source == ref_b.source:
            return
        key = (lo, hi)
        existing = pairs.get(key)
        if existing is not None:
            # k-NN is the primary signal: its score feeds the cosine-tuned
            # auto-accept/auto-reject gates in the CLI. A blocking hit must
            # never overwrite a k-NN entry, even if the lexical score is
            # higher, otherwise the gates would be bypassed.
            if existing.source == "knn" and src == "blocking":
                return
            if score <= existing.score:
                return
        pairs[key] = CandidatePair(lo, hi, score, src)

    # --- 1. k-NN via Qdrant (parallel over bugs) ---
    log.info("k-NN candidate gen: %d bugs, top_k=%d, workers=%d", len(work_refs), k, qdrant_workers)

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
            futures = [executor.submit(_knn_for_ref, ref) for ref in work_refs]
            for i, future in enumerate(futures, start=1):
                for a_id, b_id, score in future.result():
                    _add(a_id, b_id, score, "knn")
                if progress_callback is not None:
                    progress_callback(i)
    else:
        for i, ref in enumerate(work_refs, start=1):
            for a_id, b_id, score in _knn_for_ref(ref):
                _add(a_id, b_id, score, "knn")
            if progress_callback is not None:
                progress_callback(i)

    # --- 2. Blocking pass: every pair sharing a blocking key ---
    block_map: dict[str, list[int]] = {}
    for ref in work_refs:
        for bk in _bug_ref_blocking_keys(ref):
            block_map.setdefault(bk, []).append(ref.id)
    for ids in block_map.values():
        if len(ids) < 2:
            continue
        if len(ids) > MAX_BUCKET_SIZE:
            log.debug(
                "skipping blocking bucket of %d bugs (cap=%d)",
                len(ids), MAX_BUCKET_SIZE,
            )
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

    # --- 3. Universal floor: drop any pair below ``knn_min_score`` ---
    # k-NN pairs already passed this floor (filtered at retrieval time);
    # this catches blocking-only pairs whose lexical score is below the
    # configured minimum. Applies to all scopes.
    if knn_min_score > 0:
        pairs = {
            key: pair for key, pair in pairs.items() if pair.score >= knn_min_score
        }

    out = sorted(pairs.values(), key=lambda p: p.score, reverse=True)
    log.info(
        "candidates: %d pairs (knn=%d, blocking=%d)",
        len(out),
        sum(1 for p in out if p.source == "knn"),
        sum(1 for p in out if p.source == "blocking"),
    )
    return out

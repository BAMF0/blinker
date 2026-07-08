"""Tests for candidate pair generation (mocked QdrantStore + Embedder)."""
from __future__ import annotations

from dataclasses import dataclass

import pytest
from sqlmodel import Session, SQLModel, create_engine

from blinker.config import Settings
from blinker.dedup.candidates import CandidatePair, generate_candidates
from blinker.embed.base import Embedder, Vector
from blinker.embed.qdrant_client import Hit, QdrantStore
from blinker.models.bug import Bug, BugSource, BugStatus


# ---- fakes ------------------------------------------------------------------


@dataclass
class FakeEmbedder:
    _dim: int = 4
    name: str = "fake"

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def model_name(self) -> str:
        return self.name

    def embed_texts(self, texts: list[str]) -> list[Vector]:
        # Deterministic pseudo-embedding from first char so identical titles map close.
        return [[float(ord(t[0]) if t else 0), 0.0, 0.0, 1.0] for t in texts]

    def embed_text(self, text: str) -> Vector:
        return self.embed_texts([text])[0]


class FakeQdrantStore(QdrantStore):
    """Subclass that bypasses the real qdrant-client.

    We override ``__init__`` so we never construct a :class:`QdrantClient`.
    """

    def __init__(self, fake_vectors: dict[int, Vector], fake_hits: dict[int, list[Hit]]):
        # Do NOT call super().__init__ — we have no server.
        self.collection = "bugs"
        self._vectors = fake_vectors
        self._hits = fake_hits

    def ensure_collection(self, dim: int) -> None:  # noqa: D401, ARG002
        return None

    def retrieve_vector(self, point_id: str) -> Vector | None:
        # point_id is the bug.embedding_id we set in _make_bug ("e1" by default).
        # Look up by integer bug id via the fake vector table keyed on bug id.
        for bid, vec in self._vectors.items():
            if point_id == f"e{bid}":
                return vec
        return None

    def search_neighbors(self, query_vector, query_bug_id, top_k, package=None):  # noqa: ARG002
        return self._hits.get(query_bug_id, [])

    def close(self) -> None:  # noqa: D401
        return None


# ---- fixtures ----------------------------------------------------------------


@pytest.fixture(name="settings")
def settings_fixture() -> Settings:
    return Settings(
        dedup_top_k=5,
        dedup_confidence_threshold=0.7,
        sqlite_path=":memory:",
    )


@pytest.fixture(name="session")
def session_fixture() -> Session:
    engine = create_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)
    with Session(engine) as s:
        yield s


def _persist(session: Session, bug: Bug) -> Bug:
    session.add(bug)
    session.commit()
    session.refresh(bug)
    return bug


def _make_bug(bid: int, title: str, package: str = "foo", eid: str | None = "e1", source: BugSource = BugSource.LAUNCHPAD, cluster_id: int | None = None) -> Bug:
    return Bug(
        id=bid,
        source=source,
        source_id=str(bid),
        title=title,
        body="",
        package=package,
        status=BugStatus.OPEN,
        embedding_id=eid,
        cluster_id=cluster_id,
    )


# ---- tests -------------------------------------------------------------------


def test_no_bugs_yields_no_candidates(settings, session, monkeypatch):
    # Patch session_scope so the candidate gen sees our in-memory session.
    from blinker.dedup import candidates as cand_mod

    monkeypatch.setattr(cand_mod, "session_scope", lambda: _ctx(session))
    store = FakeQdrantStore(fake_vectors={}, fake_hits={})
    pairs = generate_candidates(FakeEmbedder(), store, settings)
    assert pairs == []


def test_knn_pairs_above_threshold(settings, session, monkeypatch):
    from blinker.dedup import candidates as cand_mod

    monkeypatch.setattr(cand_mod, "session_scope", lambda: _ctx(session))
    b1 = _persist(session, _make_bug(1, "Crash on startup"))
    b2 = _persist(session, _make_bug(2, "Crash on launch"))
    b3 = _persist(session, _make_bug(3, "Feature request: dark mode", package="bar"))

    # b1 → b2 high score, b2 → b1 high score; b3 has no hits.
    hits = {
        1: [Hit(1, 2, 0.92, "launchpad", "Crash on launch")],
        2: [Hit(2, 1, 0.92, "launchpad", "Crash on startup")],
    }
    vecs = {1: [1.0, 0, 0, 0], 2: [1.0, 0, 0, 0], 3: [0.0, 1.0, 0, 0]}
    store = FakeQdrantStore(fake_vectors=vecs, fake_hits=hits)

    pairs = generate_candidates(FakeEmbedder(), store, settings, knn_min_score=0.5)
    # (1,2) and (2,1) collapse to a single unordered pair.
    assert any(p.a == 1 and p.b == 2 for p in pairs)
    assert not any(p.a == 3 or p.b == 3 for p in pairs)


def test_blocking_pair_kept_even_without_knn(settings, session, monkeypatch):
    from blinker.dedup import candidates as cand_mod

    monkeypatch.setattr(cand_mod, "session_scope", lambda: _ctx(session))
    # Identical titles, same package → same signature blocking key.
    b1 = _persist(session, _make_bug(1, "Memory leak in daemon after long uptime"))
    b2 = _persist(session, _make_bug(2, "Memory leak in daemon after long uptime"))

    # No k-NN hits (similarity below threshold).
    store = FakeQdrantStore(fake_vectors={}, fake_hits={})

    pairs = generate_candidates(FakeEmbedder(), store, settings, knn_min_score=0.99)
    # Should still find (1,2) via blocking (signature collision).
    pair = next((p for p in pairs if p.a == 1 and p.b == 2 and p.source == "blocking"), None)
    assert pair is not None
    # Blocking score is now the lexical similarity, not 0.0.
    assert pair.score > 0.0


def test_blocking_pair_filtered_by_low_title_similarity(settings, session, monkeypatch):
    from blinker.dedup import candidates as cand_mod

    monkeypatch.setattr(cand_mod, "session_scope", lambda: _ctx(session))
    # Same first two tokens → same prefix blocking key, but the rest of the
    # title is completely unrelated so lexical similarity is below 0.10.
    title_a = "Crash report " + " ".join(f"alpha{i}" for i in range(10))
    title_b = "Crash report " + " ".join(f"bravo{i}" for i in range(10))
    _persist(session, _make_bug(1, title_a))
    _persist(session, _make_bug(2, title_b))

    store = FakeQdrantStore(fake_vectors={}, fake_hits={})
    pairs = generate_candidates(FakeEmbedder(), store, settings, knn_min_score=0.99)
    assert not any({p.a, p.b} == {1, 2} for p in pairs)


def test_pair_dedup_uses_higher_score(settings, session, monkeypatch):
    from blinker.dedup import candidates as cand_mod

    monkeypatch.setattr(cand_mod, "session_scope", lambda: _ctx(session))
    # Similar titles so both k-NN and blocking produce candidates, but not
    # identical text so the lexical blocking score stays below the k-NN score.
    _persist(session, _make_bug(1, "Crash on startup"))
    _persist(session, _make_bug(2, "Crash during startup"))

    hits = {
        1: [Hit(1, 2, 0.95, "launchpad", "Crash during startup")],
        2: [Hit(2, 1, 0.7, "launchpad", "Crash on startup")],
    }
    store = FakeQdrantStore(fake_vectors={1: [1, 0, 0, 0], 2: [1, 0, 0, 0]}, fake_hits=hits)

    pairs = generate_candidates(FakeEmbedder(), store, settings, knn_min_score=0.5)
    pair = next(p for p in pairs if {p.a, p.b} == {1, 2})
    # Higher k-NN score wins over the lexical blocking score.
    assert pair.score == 0.95
    assert pair.source == "knn"


def test_blocking_pair_below_knn_min_score_filtered(settings, session, monkeypatch):
    """A blocking pair with lexical score above --min-title-similarity but
    below --min-score must be dropped by the universal floor (reproduces
    the user's 0.413 scenario)."""
    from blinker.dedup import candidates as cand_mod

    monkeypatch.setattr(cand_mod, "session_scope", lambda: _ctx(session))
    # Same first two tokens → prefix blocking key collision, but different
    # content → lexical Jaccard lands between 0.10 and 0.65.
    _persist(session, _make_bug(1, "Crash report alpha beta gamma delta"))
    _persist(session, _make_bug(2, "Crash report zeta eta theta iota"))

    store = FakeQdrantStore(fake_vectors={}, fake_hits={})
    pairs = generate_candidates(
        FakeEmbedder(), store, settings,
        knn_min_score=0.65,
        min_title_similarity=0.10,
    )
    assert not any({p.a, p.b} == {1, 2} for p in pairs)


def test_version_mismatch_pair_filtered_end_to_end(settings, session, monkeypatch):
    """The exact user scenario: two upgrade-fails reports for different
    Ubuntu versions. Version preservation lowers the lexical score and the
    universal floor drops the pair before LLM verification."""
    from blinker.dedup import candidates as cand_mod

    monkeypatch.setattr(cand_mod, "session_scope", lambda: _ctx(session))
    _persist(session, _make_bug(1, "18.04 -20.04 upgrade fails repeatedly.  ppa -purge didn't cure it"))
    _persist(session, _make_bug(2, "upgrade from 14.04 to 16.04 fails"))

    store = FakeQdrantStore(fake_vectors={}, fake_hits={})
    pairs = generate_candidates(
        FakeEmbedder(), store, settings,
        knn_min_score=0.65,
        min_title_similarity=0.10,
    )
    assert not any({p.a, p.b} == {1, 2} for p in pairs)


def test_knn_entry_not_replaced_by_higher_blocking_score(settings, session, monkeypatch):
    """A blocking hit must never overwrite an existing k-NN entry, even if
    the lexical score is higher. Otherwise the cosine-tuned auto-accept/reject
    gates in the CLI would be bypassed."""
    from blinker.dedup import candidates as cand_mod

    monkeypatch.setattr(cand_mod, "session_scope", lambda: _ctx(session))
    # Identical titles → lexical similarity 1.0 from blocking.
    # k-NN reports a lower cosine score.
    _persist(session, _make_bug(1, "Crash on startup"))
    _persist(session, _make_bug(2, "Crash on startup"))

    hits = {
        1: [Hit(1, 2, 0.70, "launchpad", "Crash on startup")],
        2: [Hit(2, 1, 0.70, "launchpad", "Crash on startup")],
    }
    store = FakeQdrantStore(fake_vectors={1: [1, 0, 0, 0], 2: [1, 0, 0, 0]}, fake_hits=hits)

    pairs = generate_candidates(FakeEmbedder(), store, settings, knn_min_score=0.5)
    pair = next(p for p in pairs if {p.a, p.b} == {1, 2})
    # k-NN entry preserved despite blocking having a higher (1.0) score.
    assert pair.source == "knn"
    assert pair.score == 0.70


def test_self_pair_excluded(settings, session, monkeypatch):
    from blinker.dedup import candidates as cand_mod

    monkeypatch.setattr(cand_mod, "session_scope", lambda: _ctx(session))
    _persist(session, _make_bug(1, "Crash on startup"))
    # Qdrant returns the bug's own id as a neighbor (shouldn't happen but
    # guard against it).
    hits = {1: [Hit(1, 1, 0.99, "launchpad", "Crash on startup")]}
    store = FakeQdrantStore(fake_vectors={1: [1, 0, 0, 0]}, fake_hits=hits)

    pairs = generate_candidates(FakeEmbedder(), store, settings, knn_min_score=0.5)
    assert not any(p.a == p.b for p in pairs)


def test_cross_source_only_filters_same_source(settings, session, monkeypatch):
    from blinker.dedup import candidates as cand_mod

    monkeypatch.setattr(cand_mod, "session_scope", lambda: _ctx(session))
    lp = _persist(session, _make_bug(1, "Crash on startup", source=BugSource.LAUNCHPAD))
    gh = _persist(session, _make_bug(2, "Crash on startup", source=BugSource.GITHUB))
    # Same source pair
    lp2 = _persist(session, _make_bug(3, "Crash on launch", source=BugSource.LAUNCHPAD))

    hits = {
        1: [Hit(1, 2, 0.92, "github", "Crash on startup")],
        2: [Hit(2, 1, 0.92, "launchpad", "Crash on startup")],
        3: [Hit(3, 1, 0.91, "launchpad", "Crash on startup")],
    }
    vecs = {1: [1, 0, 0, 0], 2: [1, 0, 0, 0], 3: [1, 0, 0, 0]}
    store = FakeQdrantStore(fake_vectors=vecs, fake_hits=hits)

    all_pairs = generate_candidates(
        FakeEmbedder(), store, settings, knn_min_score=0.5, scope="all"
    )
    assert any({p.a, p.b} == {1, 2} for p in all_pairs)
    assert any({p.a, p.b} == {1, 3} for p in all_pairs)

    cross_pairs = generate_candidates(
        FakeEmbedder(), store, settings, knn_min_score=0.5, scope="cross"
    )
    assert any({p.a, p.b} == {1, 2} for p in cross_pairs)
    assert not any({p.a, p.b} == {1, 3} for p in cross_pairs)


def test_within_scope_filters_other_source(settings, session, monkeypatch):
    from blinker.dedup import candidates as cand_mod

    monkeypatch.setattr(cand_mod, "session_scope", lambda: _ctx(session))
    lp1 = _persist(session, _make_bug(1, "Crash on startup", source=BugSource.LAUNCHPAD))
    lp2 = _persist(session, _make_bug(2, "Crash on launch", source=BugSource.LAUNCHPAD))
    gh = _persist(session, _make_bug(3, "Crash on startup", source=BugSource.GITHUB))

    hits = {
        1: [Hit(1, 2, 0.92, "launchpad", "Crash on launch")],
        2: [Hit(2, 1, 0.92, "launchpad", "Crash on startup")],
        3: [Hit(3, 1, 0.92, "github", "Crash on startup")],
    }
    vecs = {1: [1, 0, 0, 0], 2: [1, 0, 0, 0], 3: [1, 0, 0, 0]}
    store = FakeQdrantStore(fake_vectors=vecs, fake_hits=hits)

    lp_pairs = generate_candidates(
        FakeEmbedder(), store, settings, knn_min_score=0.5, scope="within", source="launchpad"
    )
    assert any({p.a, p.b} == {1, 2} for p in lp_pairs)
    assert not any(p.a == 3 or p.b == 3 for p in lp_pairs)

    gh_pairs = generate_candidates(
        FakeEmbedder(), store, settings, knn_min_score=0.5, scope="within", source="github"
    )
    # Only one github bug → no intra-github pairs.
    assert gh_pairs == []


def test_cluster_aware_skip(settings, session, monkeypatch):
    """Pairs where both bugs are already in the same cluster should be
    skipped — they were verified as duplicates in a prior run."""
    from blinker.dedup import candidates as cand_mod

    monkeypatch.setattr(cand_mod, "session_scope", lambda: _ctx(session))
    # Both bugs in cluster 5 — a prior run already merged them.
    _persist(session, _make_bug(1, "Crash on startup", cluster_id=5))
    _persist(session, _make_bug(2, "Crash on launch", cluster_id=5))

    hits = {
        1: [Hit(1, 2, 0.92, "launchpad", "Crash on launch")],
        2: [Hit(2, 1, 0.92, "launchpad", "Crash on startup")],
    }
    store = FakeQdrantStore(fake_vectors={1: [1, 0, 0, 0], 2: [1, 0, 0, 0]}, fake_hits=hits)

    pairs = generate_candidates(FakeEmbedder(), store, settings, knn_min_score=0.5)
    assert not any({p.a, p.b} == {1, 2} for p in pairs)


def test_different_clusters_still_compared(settings, session, monkeypatch):
    """Bugs in different clusters should still be compared — they may need
    to be merged into a single cluster."""
    from blinker.dedup import candidates as cand_mod

    monkeypatch.setattr(cand_mod, "session_scope", lambda: _ctx(session))
    _persist(session, _make_bug(1, "Crash on startup", cluster_id=5))
    _persist(session, _make_bug(2, "Crash on launch", cluster_id=7))

    hits = {
        1: [Hit(1, 2, 0.92, "launchpad", "Crash on launch")],
        2: [Hit(2, 1, 0.92, "launchpad", "Crash on startup")],
    }
    store = FakeQdrantStore(fake_vectors={1: [1, 0, 0, 0], 2: [1, 0, 0, 0]}, fake_hits=hits)

    pairs = generate_candidates(FakeEmbedder(), store, settings, knn_min_score=0.5)
    assert any({p.a, p.b} == {1, 2} for p in pairs)


def test_blocking_bucket_size_cap(settings, session, monkeypatch):
    """Blocking buckets larger than MAX_BUCKET_SIZE should be skipped
    entirely to avoid O(n²) pair enumeration on huge buckets."""
    from blinker.dedup import candidates as cand_mod

    monkeypatch.setattr(cand_mod, "session_scope", lambda: _ctx(session))
    # Create MAX_BUCKET_SIZE + 1 bugs with identical titles so they all
    # share the same signature blocking key → one oversized bucket.
    from blinker.dedup.candidates import MAX_BUCKET_SIZE

    n = MAX_BUCKET_SIZE + 1
    for i in range(1, n + 1):
        _persist(session, _make_bug(i, "Crash on startup"))

    store = FakeQdrantStore(fake_vectors={}, fake_hits={})
    pairs = generate_candidates(
        FakeEmbedder(), store, settings,
        knn_min_score=0.5,
        min_title_similarity=0.10,
    )
    # No pairs should be generated — the only blocking bucket is oversized.
    assert pairs == []


def test_blocking_bucket_under_cap_still_works(settings, session, monkeypatch):
    """Blocking buckets at or under MAX_BUCKET_SIZE should still generate pairs."""
    from blinker.dedup import candidates as cand_mod

    monkeypatch.setattr(cand_mod, "session_scope", lambda: _ctx(session))
    from blinker.dedup.candidates import MAX_BUCKET_SIZE

    n = MAX_BUCKET_SIZE  # exactly at the cap
    for i in range(1, n + 1):
        _persist(session, _make_bug(i, "Crash on startup"))

    store = FakeQdrantStore(fake_vectors={}, fake_hits={})
    pairs = generate_candidates(
        FakeEmbedder(), store, settings,
        knn_min_score=0.5,
        min_title_similarity=0.10,
    )
    # Identical titles → lexical similarity 1.0 ≥ 0.5 floor.
    assert len(pairs) > 0


# ---- helper ------------------------------------------------------------------


class _Ctx:
    """Context manager that yields the same session every time (no commit)."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def __enter__(self) -> Session:
        return self.session

    def __exit__(self, *exc) -> None:
        return None


def _ctx(session: Session) -> _Ctx:
    return _Ctx(session)

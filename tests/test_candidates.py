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


def _make_bug(bid: int, title: str, package: str = "foo", eid: str | None = "e1", source: BugSource = BugSource.LAUNCHPAD) -> Bug:
    return Bug(
        id=bid,
        source=source,
        source_id=str(bid),
        title=title,
        body="",
        package=package,
        status=BugStatus.OPEN,
        embedding_id=eid,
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
        FakeEmbedder(), store, settings, knn_min_score=0.5, cross_source_only=False
    )
    assert any({p.a, p.b} == {1, 2} for p in all_pairs)
    assert any({p.a, p.b} == {1, 3} for p in all_pairs)

    cross_pairs = generate_candidates(
        FakeEmbedder(), store, settings, knn_min_score=0.5, cross_source_only=True
    )
    assert any({p.a, p.b} == {1, 2} for p in cross_pairs)
    assert not any({p.a, p.b} == {1, 3} for p in cross_pairs)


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

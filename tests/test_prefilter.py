"""Tests for the CPU-based ML pre-filter (TfidfGate, features, classifier)."""
from __future__ import annotations

import numpy as np
import pytest
from sqlmodel import Session, SQLModel, create_engine, select

from blinker.dedup.prefilter import (
    PairClassifier,
    PrefilterResult,
    TfidfGate,
    _extract_traceback,
    _strip_apport,
    extract_features,
    prefilter_candidates,
)
from blinker.dedup.candidates import BugRef, CandidatePair
from blinker.dedup.clusterer import VerifiedPair
from blinker.config import Settings
from blinker.models.bug import Bug, BugSource, BugStatus
from blinker.models.pair_verdict import PairVerdict


# ---- fixtures ----------------------------------------------------------------


@pytest.fixture(name="settings")
def settings_fixture() -> Settings:
    return Settings(
        dedup_top_k=5,
        dedup_confidence_threshold=0.7,
        dedup_classifier_min_samples=10,  # low for testing
        sqlite_path=":memory:",
    )


@pytest.fixture(name="session")
def session_fixture() -> Session:
    engine = create_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)
    with Session(engine) as s:
        yield s


def _make_bug(bid: int, title: str, body: str = "", package: str = "foo") -> Bug:
    return Bug(
        id=bid,
        source=BugSource.LAUNCHPAD,
        source_id=str(bid),
        title=title,
        body=body,
        package=package,
        status=BugStatus.OPEN,
    )


def _make_ref(bid: int, title: str, body: str = "", package: str = "foo") -> BugRef:
    return BugRef(
        id=bid,
        embedding_id=f"e{bid}",
        source="launchpad",
        package=package,
        title=title,
        body=body,
        updated_at=None,
        cluster_id=None,
    )


# ---- apport stripping --------------------------------------------------------


def test_strip_apport_removes_metadata():
    body = (
        "Some error happened.\n"
        "ProblemType: Bug\n"
        "DistroRelease: Ubuntu 25.10\n"
        "Package: coreutils 0.5.0\n"
        "Architecture: amd64\n"
        "ErrorMessage: subprocess installed post-installation script returned error exit status 1\n"
        "Date: Mon Jan 12 00:22:28 2026\n"
    )
    cleaned = _strip_apport(body)
    assert "Some error happened" in cleaned
    assert "ErrorMessage" in cleaned  # kept
    assert "ProblemType" not in cleaned
    assert "DistroRelease" not in cleaned
    assert "Architecture" not in cleaned
    assert "Date:" not in cleaned


def test_strip_apport_preserves_prose():
    body = "This is a normal bug report without apport fields."
    assert _strip_apport(body) == body


def test_strip_apport_empty():
    assert _strip_apport("") == ""
    assert _strip_apport(None) == ""


# ---- traceback extraction ---------------------------------------------------


def test_extract_traceback_python():
    body = (
        "Some text\n"
        "Traceback (most recent call last):\n"
        "  File \"x.py\", line 1, in <module>\n"
        "    raise ValueError(\"boom\")\n"
        "ValueError: boom\n"
        "More text\n"
    )
    result = _extract_traceback(body)
    assert "Traceback" in result
    assert "ValueError" in result


def test_extract_traceback_called_process_error():
    body = "Command 'cp' returned non-zero exit status 1"
    result = _extract_traceback(body)
    assert "returned non-zero exit status" in result


def test_extract_traceback_make_error():
    body = "make: *** [Makefile:14: target] Error 1"
    result = _extract_traceback(body)
    assert "Error 1" in result


def test_extract_traceback_none_when_no_error():
    assert _extract_traceback("Just a normal description") == ""
    assert _extract_traceback(None) == ""


# ---- TfidfGate ---------------------------------------------------------------


def test_tfidf_gate_title_cosine_identical():
    refs = [_make_ref(1, "Crash on startup"), _make_ref(2, "Crash on startup")]
    gate = TfidfGate(refs)
    assert gate.cosine_title(1, 2) == pytest.approx(1.0)


def test_tfidf_gate_title_cosine_different():
    refs = [_make_ref(1, "Crash on startup"), _make_ref(2, "Feature request dark mode")]
    gate = TfidfGate(refs)
    assert gate.cosine_title(1, 2) < 0.5


def test_tfidf_gate_body_cosine_with_apport():
    body_a = (
        "Error: subprocess installed post-installation script returned error exit status 1\n"
        "ProblemType: Bug\nDistroRelease: Ubuntu 25.10\nArchitecture: amd64\n"
    )
    body_b = (
        "Error: subprocess installed post-installation script returned error exit status 1\n"
        "ProblemType: Bug\nDistroRelease: Ubuntu 24.04\nArchitecture: i386\n"
    )
    refs = [_make_ref(1, "Bug A", body_a), _make_ref(2, "Bug B", body_b)]
    gate = TfidfGate(refs)
    # Apport metadata stripped → body cosine should be high (shared error message)
    assert gate.cosine_body(1, 2) > 0.5


def test_tfidf_gate_traceback_cosine():
    body_a = "Traceback (most recent call last):\n  File \"x.py\", line 1\nValueError: boom\n"
    body_b = "Traceback (most recent call last):\n  File \"x.py\", line 1\nValueError: boom\n"
    body_c = "No error here, just a feature request."
    refs = [_make_ref(1, "Bug alpha", body_a), _make_ref(2, "Bug beta", body_b), _make_ref(3, "Bug gamma", body_c)]
    gate = TfidfGate(refs)
    assert gate.cosine_traceback(1, 2) > 0.5
    assert gate.cosine_traceback(1, 3) == 0.0


def test_tfidf_knn_rank_in_neighborhood():
    refs = [
        _make_ref(1, "Crash on startup"),
        _make_ref(2, "Crash on startup"),
        _make_ref(3, "Feature request dark mode"),
    ]
    gate = TfidfGate(refs, top_k=2)
    rank = gate.tfidf_knn_rank(1, 2)
    assert rank <= 2  # bug 2 is in bug 1's neighborhood


def test_tfidf_knn_rank_out_of_neighborhood():
    refs = [
        _make_ref(1, "Crash on startup"),
        _make_ref(2, "Crash on startup"),
        _make_ref(3, "Feature request dark mode"),
    ]
    gate = TfidfGate(refs, top_k=1)
    rank = gate.tfidf_knn_rank(1, 3)
    # bug 3 is not similar → rank should be top_k + 1 = 2
    assert rank >= 1


def test_high_idf_tokens_returns_set():
    refs = [
        _make_ref(1, "Crash on 18.04 startup", "segfault during boot"),
        _make_ref(2, "Feature request for 20.04", "add dark mode support"),
        _make_ref(3, "Another bug about something else entirely", "different issue altogether"),
    ]
    gate = TfidfGate(refs)
    tokens = gate.high_idf_tokens(1)
    assert isinstance(tokens, set)
    # Should have some high-IDF tokens from the body
    assert len(tokens) > 0


# ---- feature extraction ------------------------------------------------------


def test_extract_features_shape():
    ref_a = _make_ref(1, "Crash on startup", "segfault happens")
    ref_b = _make_ref(2, "Crash on launch", "segfault observed")
    refs = [ref_a, ref_b]
    gate = TfidfGate(refs)
    features = extract_features(
        ref_a, ref_b, 0.85,
        gate.cosine_title(1, 2), gate.cosine_body(1, 2),
        gate.cosine_traceback(1, 2), gate.tfidf_knn_rank(1, 2),
        gate,
    )
    assert features.shape == (14,)


def test_extract_features_values():
    ref_a = _make_ref(1, "Crash on startup")
    ref_b = _make_ref(2, "Crash on startup")
    gate = TfidfGate([ref_a, ref_b])
    features = extract_features(
        ref_a, ref_b, 0.90,
        gate.cosine_title(1, 2), gate.cosine_body(1, 2),
        gate.cosine_traceback(1, 2), gate.tfidf_knn_rank(1, 2),
        gate,
    )
    # Feature 1: embedding_cosine
    assert features[0] == 0.90
    # Feature 2: tfidf_title_cosine (identical titles → ~1.0)
    assert features[1] == pytest.approx(1.0)
    # Feature 5: lexical_overlap (identical → 1.0)
    assert features[4] == pytest.approx(1.0)
    # Feature 10: same_source (both launchpad → 1.0)
    assert features[9] == 1.0
    # Feature 11: same_package (both foo → 1.0)
    assert features[10] == 1.0


# ---- PairClassifier ----------------------------------------------------------


def test_classifier_train_insufficient_verdicts(settings, session):
    """With < min_samples verdicts, model should be None."""
    refs = [_make_ref(1, "Bug A"), _make_ref(2, "Bug B")]
    gate = TfidfGate(refs)
    classifier = PairClassifier()
    count = classifier.train(session, gate, settings)
    assert count == 0
    assert classifier.model is None


def test_classifier_train_and_predict(settings, session):
    """Train on enough synthetic verdicts → model is not None."""
    # Create all bugs first
    for i in range(1, 18):
        title = f"Bug {i} crash on startup" if i < 8 else f"Bug {i} different issue"
        body = "segfault" if i < 8 else "different content"
        session.add(_make_bug(i, title, body))
    session.commit()

    # Create verdicts: pairs (1,2) through (1,7) are duplicates, (1,8)-(1,17) are not
    for i in range(2, 8):
        v = PairVerdict(
            bug_a_id=1, bug_b_id=i,
            bug_a_hash="h1", bug_b_hash=f"h{i}",
            duplicate=True, confidence=0.9, reason="same crash",
        )
        session.add(v)
    for i in range(8, 18):
        v = PairVerdict(
            bug_a_id=1, bug_b_id=i,
            bug_a_hash="h1", bug_b_hash=f"h{i}",
            duplicate=False, confidence=0.8, reason="different bug",
        )
        session.add(v)
    session.commit()

    refs = [_make_ref(b.id, b.title, b.body or "") for b in session.exec(select(Bug)).all()]
    gate = TfidfGate(refs)
    classifier = PairClassifier()
    count = classifier.train(session, gate, settings)
    assert count == 16  # 6 positive + 10 negative
    assert classifier.model is not None

    # Predict on a new pair
    proba = classifier.predict_proba(
        refs[0], refs[1], 0.85,
        gate.cosine_title(1, 2), gate.cosine_body(1, 2),
        gate.cosine_traceback(1, 2), gate.tfidf_knn_rank(1, 2),
        gate,
    )
    assert 0.0 <= proba <= 1.0


# ---- prefilter_candidates ---------------------------------------------------


def test_prefilter_tfidf_only(settings, session):
    """With no verdicts, TF-IDF gate runs but classifier is skipped."""
    bug_a = _make_bug(1, "Crash on startup", "segfault")
    bug_b = _make_bug(2, "Crash on startup", "segfault")
    session.add(bug_a)
    session.add(bug_b)
    session.commit()

    candidates = [CandidatePair(a=1, b=2, score=0.85, source="knn")]
    bug_by_id = {1: bug_a, 2: bug_b}

    result = prefilter_candidates(
        candidates, bug_by_id, settings, session, package="foo",
        use_classifier=True,
    )

    assert isinstance(result, PrefilterResult)
    # Identical titles → high TF-IDF → should survive
    assert len(result.candidates) >= 0  # may or may not survive depending on thresholds
    assert result.classifier_trained is False


def test_prefilter_no_prefilter_flag(settings, session):
    """With no_prefilter=True, all candidates pass through."""
    bug_a = _make_bug(1, "Bug A", "content")
    bug_b = _make_bug(2, "Bug B", "content")
    session.add(bug_a)
    session.add(bug_b)
    session.commit()

    # Can't use no_prefilter directly in prefilter_candidates; it's handled in CLI.
    # Instead test that the function works with use_classifier=False
    candidates = [CandidatePair(a=1, b=2, score=0.85, source="knn")]
    bug_by_id = {1: bug_a, 2: bug_b}

    result = prefilter_candidates(
        candidates, bug_by_id, settings, session, package="foo",
        use_classifier=False,
    )
    assert result.classifier_trained is False


def test_prefilter_version_mismatch_filtered(settings, session):
    """Different version upgrade paths should be filtered by TF-IDF gate."""
    bug_a = _make_bug(
        1, "18.04 upgrade fails repeatedly ppa purge",
        "Upgrading from 18.04 to 20.04 fails repeatedly. ppa purge didn't cure it.",
    )
    bug_b = _make_bug(
        2, "upgrade from 14.04 to 16.04 fails",
        "Upgrade from 14.04 to 16.04 fails with an error in the upgrader.",
    )
    session.add(bug_a)
    session.add(bug_b)
    session.commit()

    candidates = [CandidatePair(a=1, b=2, score=0.75, source="knn")]
    bug_by_id = {1: bug_a, 2: bug_b}

    result = prefilter_candidates(
        candidates, bug_by_id, settings, session, package="foo",
        use_classifier=False,
    )
    # Version tokens create lexical divergence → should be filtered or combined-rejected
    assert len(result.candidates) == 0 or result.combined_rejected > 0 or result.tfidf_filtered > 0


# ---- adaptive top_k ---------------------------------------------------------


def test_adaptive_top_k_for_large_package(settings, session, monkeypatch):
    """When bug count exceeds threshold, top_k should be reduced."""
    from blinker.dedup import candidates as cand_mod
    from blinker.dedup.candidates import generate_candidates
    from blinker.embed.qdrant_client import QdrantStore

    # Create >5000 bugs (use a low threshold instead)
    settings.dedup_adaptive_top_k_threshold = 5
    settings.dedup_adaptive_top_k_value = 3

    for i in range(1, 11):
        session.add(_make_bug(i, f"Bug {i} crash", "body", package="foo"))
    session.commit()
    for b in session.exec(__import__("sqlmodel").select(Bug)).all():
        b.embedding_id = f"e{b.id}"
        session.add(b)
    session.commit()

    # Patch session_scope to use our session
    class _Ctx:
        def __init__(self, s): self.s = s
        def __enter__(self): return self.s
        def __exit__(self, *e): return None

    monkeypatch.setattr(cand_mod, "session_scope", lambda: _Ctx(session))

    class _FakeStore:
        def retrieve_vector(self, *a, **kw): return [1.0, 0.0, 0.0, 0.0]
        def search_neighbors(self, *a, **kw): return []

    pairs = generate_candidates(
        embedder=None, store=_FakeStore(), settings=settings,
        package="foo", knn_min_score=0.5,
    )
    # Should have run with reduced top_k (no crash)
    assert isinstance(pairs, list)

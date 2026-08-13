"""Tests for the classify ranker and categorize agent formatting."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from sqlmodel import Session, SQLModel, create_engine, select

from blinker.classify.categorize_agent import (
    CategoryResult,
    _format_cluster_input,
    cluster_input,
)
from blinker.classify.rank import compute_rank
from blinker.models.bug import Bug, BugSource, BugStatus
from blinker.models.categorization import Categorization
from blinker.models.cluster import Cluster


def _bug(
    bid: int,
    title: str,
    severity: str | None = None,
    status: BugStatus = BugStatus.OPEN,
    updated_at: datetime | None = None,
    body: str = "body",
    source: BugSource = BugSource.LAUNCHPAD,
) -> Bug:
    return Bug(
        id=bid,
        source=source,
        source_id=str(bid),
        title=title,
        body=body,
        package="foo",
        status=status,
        severity=severity,
        updated_at=updated_at or datetime.now(timezone.utc),
    )


def test_rank_high_severity_cluster_scores_higher():
    canonical_high = _bug(1, "Crash", severity="High")
    members_high = [_bug(2, "Crash too", severity="High")]
    score_high, _ = compute_rank(canonical_high, members_high)

    canonical_low = _bug(1, "Wish", severity="Wishlist")
    members_low = [_bug(2, "Wish too", severity="Wishlist")]
    score_low, _ = compute_rank(canonical_low, members_low)

    assert score_high > score_low


def test_rank_more_members_score_higher_up_to_cap():
    canonical = _bug(1, "Crash", severity="High")
    members2 = [_bug(i, f"dup {i}", severity="High") for i in range(2, 4)]
    members5 = [_bug(i, f"dup {i}", severity="High") for i in range(2, 7)]
    score2, _ = compute_rank(canonical, members2)
    score5, _ = compute_rank(canonical, members5)
    assert score5 > score2


def test_rank_recency_penalizes_stale_bugs():
    now = datetime.now(timezone.utc)
    canonical_recent = _bug(1, "Crash", severity="High", updated_at=now)
    canonical_old = _bug(1, "Crash", severity="High", updated_at=now - timedelta(days=365))
    score_recent, _ = compute_rank(canonical_recent, [])
    score_old, _ = compute_rank(canonical_old, [])
    assert score_recent > score_old


def test_rank_open_ratio_matters():
    canonical_open = _bug(1, "Crash", severity="High", status=BugStatus.OPEN)
    members_open = [_bug(2, "Crash", severity="High", status=BugStatus.OPEN)]
    score_open, _ = compute_rank(canonical_open, members_open)

    canonical_closed = _bug(1, "Crash", severity="High", status=BugStatus.CLOSED)
    members_closed = [_bug(2, "Crash", severity="High", status=BugStatus.CLOSED)]
    score_closed, _ = compute_rank(canonical_closed, members_closed)

    assert score_open > score_closed


def test_rank_basis_contains_components():
    canonical = _bug(1, "Crash", severity="Medium")
    members = [_bug(2, "Crash", severity="Medium", status=BugStatus.OPEN)]
    _, basis = compute_rank(canonical, members)
    assert "severity=" in basis
    assert "members=" in basis
    assert "open=" in basis
    assert "recency=" in basis


def test_cluster_input_excludes_canonical_from_member_titles():
    canonical = _bug(1, "Main title")
    members = [_bug(2, "Dup one"), _bug(3, "Dup two")]
    inp = cluster_input(canonical, members)
    assert inp.canonical_title == "Main title"
    assert "Main title" not in inp.member_titles
    assert "Dup one" in inp.member_titles


def test_format_cluster_input_truncates_long_body():
    canonical = _bug(1, "T", body="x" * 3000)
    text = _format_cluster_input(cluster_input(canonical, []))
    assert "…[truncated]" in text


def test_format_cluster_input_lists_member_titles():
    canonical = _bug(1, "Main")
    members = [_bug(i, f"Dup {i}") for i in range(2, 8)]
    text = _format_cluster_input(cluster_input(canonical, members))
    for i in range(2, 7):
        assert f"Dup {i}" in text
    assert "and 1 more" in text


def test_category_result_validates_confidence():
    with pytest.raises(ValueError):
        CategoryResult(category="Crash", confidence=1.5, rationale="x")
    with pytest.raises(ValueError):
        CategoryResult(category="Crash", confidence=-0.1, rationale="x")


@pytest.fixture(name="db_session")
def db_session_fixture():
    engine = create_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)
    with Session(engine) as s:
        yield s


def _persist_bug(session: Session, bid: int, title: str, package: str = "foo") -> Bug:
    bug = Bug(
        id=bid,
        source=BugSource.LAUNCHPAD,
        source_id=str(bid),
        title=title,
        body="body",
        package=package,
        status=BugStatus.OPEN,
        updated_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    session.add(bug)
    session.commit()
    session.refresh(bug)
    return bug


def _patch_pipeline(monkeypatch, session, category: str = "Crash"):
    """Patch session_scope + LLM agent calls in the classify pipeline."""
    from blinker.classify import pipeline as pipe_mod

    class _Ctx:
        def __enter__(self):
            return session

        def __exit__(self, *a):
            return None

    monkeypatch.setattr(pipe_mod, "session_scope", lambda: _Ctx())
    monkeypatch.setattr(pipe_mod, "build_agent", lambda settings: object())
    monkeypatch.setattr(
        pipe_mod,
        "categorize_cluster",
        lambda agent, cluster, canonical, members: CategoryResult(
            category=category, confidence=0.9, rationale="test"
        ),
    )


def test_classify_rerun_not_skipped_after_scoped_dedup(monkeypatch, db_session):
    """Regression: a scoped ``cluster_pairs`` run for one package must not
    null ``Bug.cluster_id`` on another package's clusters, which previously
    made ``classify_and_rank`` skip the still-valid clusters as errors.
    """
    from blinker.classify.pipeline import classify_and_rank
    from blinker.config import Settings
    from blinker.dedup.clusterer import VerifiedPair, cluster_pairs

    # Patch session_scope for clusterer too (shares the same module attribute).
    from blinker.dedup import clusterer as cl_mod

    class _Ctx:
        def __enter__(self):
            return db_session

        def __exit__(self, *a):
            return None

    monkeypatch.setattr(cl_mod, "session_scope", lambda: _Ctx())

    # Package A cluster {1,2}.
    _persist_bug(db_session, 1, "Pkg A bug 1", package="pkgA")
    _persist_bug(db_session, 2, "Pkg A bug 2", package="pkgA")
    cluster_pairs([VerifiedPair(a=1, b=2, confidence=0.9, reason="A")])
    pkg_a_cluster = db_session.exec(select(Cluster).where(Cluster.package == "pkgA")).first()
    assert pkg_a_cluster is not None

    # Classify package A.
    _patch_pipeline(monkeypatch, db_session, category="Crash / Segfault")
    settings = Settings()  # type: ignore[call-arg]
    categorized, skipped = classify_and_rank(settings, package="pkgA")
    assert categorized == 1
    assert skipped == 0
    db_session.refresh(pkg_a_cluster)
    assert pkg_a_cluster.category == "Crash / Segfault"

    # Disjoint scoped dedup on package B {3,4}.
    _persist_bug(db_session, 3, "Pkg B bug 3", package="pkgB")
    _persist_bug(db_session, 4, "Pkg B bug 4", package="pkgB")
    cluster_pairs([VerifiedPair(a=3, b=4, confidence=0.9, reason="B")])

    # Package A bugs must still have their cluster_id set.
    bugs = {b.id: b for b in db_session.exec(select(Bug))}
    assert bugs[1].cluster_id == pkg_a_cluster.id
    assert bugs[2].cluster_id == pkg_a_cluster.id

    # Package A bugs must still have their cluster_id set.
    bugs = {b.id: b for b in db_session.exec(select(Bug))}
    assert bugs[1].cluster_id == pkg_a_cluster.id
    assert bugs[2].cluster_id == pkg_a_cluster.id

    # Re-running classify on package A skips the unchanged cluster (hash gate),
    # and force=True still re-classifies it — proving the cluster was not
    # broken by the scoped dedup run on package B.
    categorized2, skipped2 = classify_and_rank(settings, package="pkgA")
    assert categorized2 == 0
    assert skipped2 == 1
    categorized3, skipped3 = classify_and_rank(settings, package="pkgA", force=True)
    assert categorized3 == 1
    assert skipped3 == 0


def test_classify_rerun_updates_existing_categorization(monkeypatch, db_session):
    """Re-running classify on an already-classified cluster upserts the
    Categorization audit row instead of duplicating or skipping it."""
    from blinker.classify.pipeline import classify_and_rank
    from blinker.config import Settings
    from blinker.dedup.clusterer import VerifiedPair, cluster_pairs
    from blinker.dedup import clusterer as cl_mod

    class _Ctx:
        def __enter__(self):
            return db_session

        def __exit__(self, *a):
            return None

    monkeypatch.setattr(cl_mod, "session_scope", lambda: _Ctx())

    _persist_bug(db_session, 1, "Bug A")
    _persist_bug(db_session, 2, "Bug B")
    cluster_pairs([VerifiedPair(a=1, b=2, confidence=0.9, reason="A")])
    cluster = db_session.exec(select(Cluster)).first()

    _patch_pipeline(monkeypatch, db_session, category="Crash / Segfault")
    settings = Settings()  # type: ignore[call-arg]
    classify_and_rank(settings, package="foo")

    # Second run with a different category (force, since content is unchanged
    # and the hash gate would otherwise skip the LLM call).
    _patch_pipeline(monkeypatch, db_session, category="Other")
    categorized, skipped = classify_and_rank(settings, package="foo", force=True)
    assert categorized == 1
    assert skipped == 0

    db_session.refresh(cluster)
    assert cluster.category == "Other"
    cats = db_session.exec(select(Categorization)).all()
    assert len(cats) >= 1
    assert any(c.category == "Other" for c in cats)

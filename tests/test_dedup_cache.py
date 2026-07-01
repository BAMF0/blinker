"""Tests for incremental/resumable dedup with PairVerdict caching."""
from __future__ import annotations

import os
from dataclasses import dataclass

import pytest

from typer.testing import CliRunner

from blinker.cli import app
from blinker.db import _engine
from blinker.dedup.candidates import CandidatePair
from blinker.dedup.clusterer import ClusterResult, VerifiedPair
from blinker.dedup.verify_agent import Verdict
from blinker.models.bug import Bug, BugSource, BugStatus
from sqlmodel import SQLModel, Session, create_engine

runner = CliRunner()


def _seed_bugs(engine) -> None:
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        for bid, title in [(1, "Crash on startup"), (2, "Crash at startup")]:
            session.add(
                Bug(
                    id=bid,
                    source=BugSource.LAUNCHPAD,
                    source_id=str(bid),
                    title=title,
                    body="segfault",
                    package="foo",
                    status=BugStatus.OPEN,
                    content_hash=f"hash{bid}",
                    embedding_id=f"e{bid}",
                )
            )
        session.commit()


@dataclass
class _FakeAgent:
    pass


@pytest.fixture
def fake_dedup(monkeypatch):
    """Stub out the expensive parts of dedup so tests run without Qdrant/LLM."""
    # Use a fresh in-memory engine for each test so we never touch the shared DB.
    engine = create_engine("sqlite:///:memory:")
    original_engine = _engine
    monkeypatch.setattr("blinker.db._engine", engine)
    _seed_bugs(engine)

    class _FakeStore:
        def __init__(self, *args, **kwargs):
            pass

        def close(self):
            pass

    class _FakeEmbedder:
        dim = 4
        model_name = "fake"

    candidate = CandidatePair(a=1, b=2, score=0.75, source="knn")

    def _fake_candidates(*args, **kwargs):
        return [candidate]

    def _fake_build_agent(settings):
        return _FakeAgent()

    verdict = Verdict(duplicate=True, confidence=0.85, reason="same crash")

    def _fake_verify_batch(agent, pairs):
        _fake_verify_batch.call_count += 1
        return [verdict] * len(pairs)

    _fake_verify_batch.call_count = 0

    captured: list[list[VerifiedPair]] = []

    def _fake_cluster_pairs(pairs):
        captured.append(pairs)
        return ClusterResult(clusters_created=1, total_clusters=1)

    monkeypatch.setattr("blinker.embed.factory.get_embedder", lambda _settings: _FakeEmbedder())
    monkeypatch.setattr("blinker.embed.qdrant_client.QdrantStore", _FakeStore)
    monkeypatch.setattr("blinker.dedup.candidates.generate_candidates", _fake_candidates)
    monkeypatch.setattr("blinker.dedup.verify_agent.build_batch_agent", _fake_build_agent)
    monkeypatch.setattr("blinker.dedup.verify_agent.verify_batch", _fake_verify_batch)
    monkeypatch.setattr("blinker.dedup.clusterer.cluster_pairs", _fake_cluster_pairs)

    yield captured, _fake_verify_batch
    monkeypatch.setattr("blinker.db._engine", original_engine)


def test_dedup_caches_verdicts_and_skips_on_rerun(fake_dedup) -> None:
    captured, verify_batch = fake_dedup

    # First run: verifies and caches.
    result = runner.invoke(app, ["dedup", "-p", "foo", "--batch-size", "1"])
    assert result.exit_code == 0, result.output
    assert verify_batch.call_count == 1
    assert len(captured) == 1
    assert len(captured[0]) == 1

    # Second run: cache hit, no new LLM call.
    result = runner.invoke(app, ["dedup", "-p", "foo", "--batch-size", "1"])
    assert result.exit_code == 0, result.output
    assert verify_batch.call_count == 1
    assert len(captured) == 2
    assert len(captured[1]) == 1


def test_dedup_force_ignores_cache(fake_dedup) -> None:
    captured, verify_batch = fake_dedup

    # First run caches verdict.
    runner.invoke(app, ["dedup", "-p", "foo", "--batch-size", "1"])
    assert verify_batch.call_count == 1

    # --force re-verifies.
    result = runner.invoke(app, ["dedup", "-p", "foo", "--batch-size", "1", "--force"])
    assert result.exit_code == 0, result.output
    assert verify_batch.call_count == 2


def test_dedup_parallel_llm_workers(fake_dedup) -> None:
    captured, verify_batch = fake_dedup

    result = runner.invoke(
        app, ["dedup", "-p", "foo", "--batch-size", "1", "--llm-workers", "2"]
    )
    assert result.exit_code == 0, result.output
    assert verify_batch.call_count == 1
    assert len(captured) == 1
    assert len(captured[0]) == 1


def test_dedup_quiet_suppresses_candidate_table(fake_dedup) -> None:
    captured, verify_batch = fake_dedup

    result = runner.invoke(app, ["--quiet", "dedup", "-p", "foo", "--batch-size", "1"])
    assert result.exit_code == 0, result.output
    # Candidate table should not be printed in quiet mode.
    assert "Candidate pairs" not in result.output
    assert "launchpad#1" not in result.output
    # But the run should still complete and cluster.
    assert len(captured) == 1
    assert len(captured[0]) == 1

"""Tests for new API endpoints: pagination, detail pages, runs, metrics, charts."""
from __future__ import annotations

import os
import tempfile
import warnings
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, SQLModel, create_engine

_TEST_DB_DIR = tempfile.mkdtemp(prefix="blinker-api2-test-")
_TEST_DB_PATH = os.path.join(_TEST_DB_DIR, "test.db")
os.environ.setdefault("SQLITE_PATH", _TEST_DB_PATH)

from blinker.api.main import app  # noqa: E402
from blinker.db import _engine, init_db  # noqa: E402
from blinker.models.action import (  # noqa: E402
    ActionPriority,
    ActionStatus,
    ActionType,
    SuggestedAction,
)
from blinker.models.bug import Bug, BugSource, BugStatus  # noqa: E402
from blinker.models.cluster import Cluster, ClusterMembership  # noqa: E402
from blinker.models.fetch_run import FetchRun  # noqa: E402
from blinker.models.dedup_run import DedupRun  # noqa: E402
from blinker.models.pair_verdict import PairVerdict  # noqa: E402


def _reset_db() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=Warning)
        SQLModel.metadata.drop_all(_engine)
    init_db()


def _seed(session: Session) -> dict:
    bugs = [
        Bug(source=BugSource.LAUNCHPAD, source_id="1001", package="foo",
            title="Crash on startup", body="segfault here", status=BugStatus.OPEN,
            severity="High", updated_at=datetime.now(timezone.utc),
            duplicate_of_source_id=None),
        Bug(source=BugSource.GITHUB, source_id="42", package="foo",
            title="Segfault on launch", body="segfault too", status=BugStatus.OPEN,
            updated_at=datetime.now(timezone.utc)),
        Bug(source=BugSource.LAUNCHPAD, source_id="1002", package="foo",
            title="Dark mode broken", body="theme issue", status=BugStatus.CLOSED,
            updated_at=datetime.now(timezone.utc)),
    ]
    session.add_all(bugs)
    session.flush()

    cluster = Cluster(package="foo", canonical_bug_id=bugs[0].id, member_count=2,
                      category="Crash / Segfault", rank_score=80.0)
    session.add(cluster)
    session.flush()
    bugs[0].cluster_id = cluster.id
    bugs[1].cluster_id = cluster.id
    session.add(ClusterMembership(cluster_id=cluster.id, bug_id=bugs[0].id, confidence=0.95))
    session.add(ClusterMembership(cluster_id=cluster.id, bug_id=bugs[1].id, confidence=0.85))

    action = SuggestedAction(
        package="foo", cluster_id=cluster.id, action_type=ActionType.MARK_DUPLICATE,
        priority=ActionPriority.HIGH, confidence=0.9,
        rationale="Missing dup link", details='{"missing": [101]}',
        status=ActionStatus.PENDING, content_hash="abc",
    )
    session.add(action)

    verdict = PairVerdict(
        bug_a_id=bugs[0].id, bug_b_id=bugs[1].id,
        bug_a_hash="h1", bug_b_hash="h2",
        duplicate=True, confidence=0.92, reason="same crash",
    )
    session.add(verdict)

    fetch_run = FetchRun(source=BugSource.LAUNCHPAD, package="foo", status="completed",
                         bugs_fetched=10, bugs_created=3)
    session.add(fetch_run)
    dedup_run = DedupRun(package="foo", scope="all", stage="full", status="completed",
                         candidates_total=5, verified_count=3, reused_count=2)
    session.add(dedup_run)

    session.commit()
    return {
        "bugs": [{"id": b.id} for b in bugs],
        "cluster": {"id": cluster.id},
        "action": {"id": action.id},
        "verdict": {"id": verdict.id},
    }


@pytest.fixture(name="client")
def client_fixture():
    _reset_db()
    with TestClient(app) as client:
        yield client


# ---- Pagination -------------------------------------------------------------


def test_list_bugs_paginated(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)

    resp = client.get("/api/packages/foo/bugs?page=1&per_page=2")
    assert resp.status_code == 200
    data = resp.json()
    assert "data" in data
    assert data["total"] == 3
    assert data["page"] == 1
    assert data["per_page"] == 2
    assert data["total_pages"] == 2
    assert len(data["data"]) == 2


def test_list_bugs_unpaginated_backward_compat(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)

    resp = client.get("/api/packages/foo/bugs")
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, list)
    assert len(data) == 3


def test_list_bugs_filter_by_source(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)

    resp = client.get("/api/packages/foo/bugs?source=launchpad")
    assert resp.status_code == 200
    data = resp.json()
    assert all(b["source"] == "launchpad" for b in data)
    assert len(data) == 2


def test_list_bugs_filter_by_status(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)

    resp = client.get("/api/packages/foo/bugs?status=open")
    assert resp.status_code == 200
    data = resp.json()
    assert all(b["status"] == "open" for b in data)
    assert len(data) == 2


def test_list_bugs_search(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)

    resp = client.get("/api/packages/foo/bugs?search=Crash")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 1
    assert "Crash" in data[0]["title"]


# ---- Bug detail -------------------------------------------------------------


def test_get_bug_detail(client: TestClient) -> None:
    with Session(_engine) as session:
        info = _seed(session)

    bug_id = info["bugs"][0]["id"]
    resp = client.get(f"/api/packages/foo/bugs/{bug_id}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["id"] == bug_id
    assert data["title"] == "Crash on startup"
    assert data["upstream_repo"] is not None or data["upstream_repo"] is None
    assert "verdicts" in data
    assert len(data["verdicts"]) == 1
    assert data["verdicts"][0]["duplicate"] is True
    assert "actions" in data


def test_get_bug_404(client: TestClient) -> None:
    resp = client.get("/api/packages/foo/bugs/99999")
    assert resp.status_code == 404


def test_bug_detail_html(client: TestClient) -> None:
    with Session(_engine) as session:
        info = _seed(session)

    bug_id = info["bugs"][0]["id"]
    resp = client.get(f"/packages/foo/bugs/{bug_id}")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    body = resp.text
    assert "Crash on startup" in body
    assert "Verdict History" in body


# ---- Cluster detail ---------------------------------------------------------


def test_get_cluster_detail(client: TestClient) -> None:
    with Session(_engine) as session:
        info = _seed(session)

    cluster_id = info["cluster"]["id"]
    resp = client.get(f"/api/packages/foo/clusters/{cluster_id}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["id"] == cluster_id
    assert data["category"] == "Crash / Segfault"
    assert len(data["members"]) == 2
    # Members should have membership_confidence.
    for m in data["members"]:
        assert "membership_confidence" in m


def test_cluster_detail_html(client: TestClient) -> None:
    with Session(_engine) as session:
        info = _seed(session)

    cluster_id = info["cluster"]["id"]
    resp = client.get(f"/packages/foo/clusters/{cluster_id}")
    assert resp.status_code == 200
    body = resp.text
    assert "Members" in body
    assert "Crash on startup" in body


def test_cluster_detail_404(client: TestClient) -> None:
    resp = client.get("/api/packages/foo/clusters/99999")
    assert resp.status_code == 404


# ---- Verdicts ---------------------------------------------------------------


def test_list_verdicts(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)

    resp = client.get("/api/packages/foo/verdicts")
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, list)
    assert len(data) == 1
    assert data[0]["duplicate"] is True


def test_list_verdicts_filter_duplicate(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)

    resp = client.get("/api/packages/foo/verdicts?duplicate=false")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 0


# ---- Runs -------------------------------------------------------------------


def test_list_runs(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)

    resp = client.get("/api/packages/foo/runs")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 2  # 1 fetch + 1 dedup
    types = {r["type"] for r in data}
    assert "fetch" in types
    assert "dedup" in types


def test_runs_html(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)

    resp = client.get("/packages/foo/runs")
    assert resp.status_code == 200
    assert "Pipeline Runs" in resp.text


# ---- Metrics ----------------------------------------------------------------


def test_get_metrics(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)

    resp = client.get("/api/packages/foo/metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_bugs"] == 3
    assert data["total_clusters"] == 1
    assert data["verdict_stats"]["total"] == 1
    assert data["verdict_stats"]["duplicates"] == 1
    assert data["action_stats"]["total"] == 1


def test_metrics_html(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)

    resp = client.get("/packages/foo/metrics")
    assert resp.status_code == 200
    assert "Quality Metrics" in resp.text


# ---- Charts -----------------------------------------------------------------


def test_get_charts(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)

    resp = client.get("/api/packages/foo/charts")
    assert resp.status_code == 200
    data = resp.json()
    assert "bugs_by_source" in data
    assert data["bugs_by_source"]["launchpad"] == 2
    assert data["bugs_by_source"]["github"] == 1
    assert "bugs_by_status" in data
    assert "clusters_by_category" in data
    assert "rank_distribution" in data
    assert "actions_by_type" in data


# ---- HTMX partials ----------------------------------------------------------


def test_bug_table_partial(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)

    resp = client.get("/packages/foo/bugs/table?page=1&per_page=2")
    assert resp.status_code == 200
    body = resp.text
    assert "bug-table-wrapper" in body


def test_actions_table_partial(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)

    resp = client.get("/packages/foo/actions/table?status=pending")
    assert resp.status_code == 200
    body = resp.text
    assert "actions-table-wrapper" in body
    assert "mark_duplicate" in body


def test_stats_partial(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)

    resp = client.get("/packages/foo/stats")
    assert resp.status_code == 200
    body = resp.text
    assert "stats-cards" in body
    assert "Total Bugs" in body

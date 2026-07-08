"""Tests for view partial endpoints, add package, dedup substages, and search."""
from __future__ import annotations

import os
import tempfile
import warnings
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, SQLModel, create_engine

_TEST_DB_DIR = tempfile.mkdtemp(prefix="blinker-view-test-")
_TEST_DB_PATH = os.path.join(_TEST_DB_DIR, "test.db")
os.environ.setdefault("SQLITE_PATH", _TEST_DB_PATH)

from blinker.api.main import app  # noqa: E402
from blinker.db import _engine, init_db  # noqa: E402
from blinker.models.action import (  # noqa: E402
    ActionPriority, ActionStatus, ActionType, SuggestedAction,
)
from blinker.models.bug import Bug, BugSource, BugStatus  # noqa: E402
from blinker.models.cluster import Cluster, ClusterMembership  # noqa: E402


def _reset_db() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=Warning)
        SQLModel.metadata.drop_all(_engine)
    init_db()


def _seed(session: Session) -> dict:
    bugs = [
        Bug(source=BugSource.LAUNCHPAD, source_id="1001", package="foo",
            title="Crash on startup", body="segfault here", status=BugStatus.OPEN,
            severity="High", updated_at=datetime.now(timezone.utc)),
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
        priority=ActionPriority.HIGH, confidence=0.9, rationale="Missing dup link",
        status=ActionStatus.PENDING, content_hash="abc",
    )
    session.add(action)
    session.commit()
    return {"cluster_id": cluster.id, "bug_ids": [b.id for b in bugs]}


@pytest.fixture(name="client")
def client_fixture():
    _reset_db()
    with TestClient(app) as client:
        yield client


# ---- View partial endpoints -------------------------------------------------


def test_view_overview_returns_html(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)
    resp = client.get("/packages/foo/view/overview")
    assert resp.status_code == 200
    body = resp.text
    assert "Pipeline" in body
    assert "Fetch" in body
    assert "Scan" in body
    assert "Verify" in body
    assert "Audit" in body
    assert "Classify" in body


def test_view_bugs_returns_html(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)
    resp = client.get("/packages/foo/view/bugs")
    assert resp.status_code == 200
    body = resp.text
    assert "Search" in body or "search" in body.lower()


def test_view_clusters_returns_html(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)
    resp = client.get("/packages/foo/view/clusters")
    assert resp.status_code == 200
    body = resp.text
    assert "cluster-grid" in body
    assert "Crash on startup" in body


def test_view_clusters_filter_by_category(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)
    resp = client.get("/packages/foo/view/clusters?category=Crash%20%2F%20Segfault")
    assert resp.status_code == 200
    assert "Crash on startup" in resp.text


def test_view_clusters_empty_category(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)
    resp = client.get("/packages/foo/view/clusters?category=Nonexistent")
    assert resp.status_code == 200
    assert "No clusters yet" in resp.text or "col-span-full" in resp.text


def test_view_actions_returns_html(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)
    resp = client.get("/packages/foo/view/actions")
    assert resp.status_code == 200
    body = resp.text
    assert "actions-table-wrapper" in body or "Actions" in body


# ---- Bug table search + filter preservation --------------------------------


def test_bug_table_search_filters_results(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)
    resp = client.get("/packages/foo/bugs/table?page=1&per_page=25&search=Crash")
    assert resp.status_code == 200
    body = resp.text
    assert "Crash on startup" in body
    assert "Dark mode" not in body


def test_bug_table_filter_by_source(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)
    resp = client.get("/packages/foo/bugs/table?source=launchpad")
    assert resp.status_code == 200
    body = resp.text
    assert "launchpad" in body
    assert "github" not in body.lower()


def test_bug_table_pagination_preserves_search(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)
    # "a" matches all 3 titles, so with per_page=1 we get 3 pages
    resp = client.get("/packages/foo/bugs/table?page=1&per_page=1&search=a")
    assert resp.status_code == 200
    body = resp.text
    assert "search=a" in body  # pagination links should preserve search


def test_bug_table_pagination_preserves_source(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)
    resp = client.get("/packages/foo/bugs/table?page=1&per_page=1&source=launchpad")
    assert resp.status_code == 200
    body = resp.text
    assert "source=launchpad" in body


# ---- Add package -------------------------------------------------------------


def test_add_package_redirects(client: TestClient) -> None:
    resp = client.post("/packages/add", data={
        "package_name": "testpkg",
        "upstream_repo": "",
        "limit": "10",
    }, follow_redirects=False)
    assert resp.status_code == 303
    assert "/packages/testpkg" in resp.headers["location"]


def test_add_package_requires_name(client: TestClient) -> None:
    resp = client.post("/packages/add", data={
        "package_name": "",
    }, follow_redirects=False)
    assert resp.status_code == 400


# ---- Dedup substage routing -------------------------------------------------


def test_dedup_trigger_with_scan_stage(client: TestClient) -> None:
    resp = client.post("/api/packages/foo/dedup", json={
        "stage": "scan",
        "scope": "all",
        "dry_run": True,
    })
    assert resp.status_code == 202
    data = resp.json()
    assert data["stage"] == "scan"


def test_dedup_trigger_with_audit_stage(client: TestClient) -> None:
    resp = client.post("/api/packages/foo/dedup", json={
        "stage": "audit",
        "scope": "all",
    })
    assert resp.status_code == 202
    data = resp.json()
    assert data["stage"] == "audit"


def test_dedup_trigger_default_stage_is_full(client: TestClient) -> None:
    resp = client.post("/api/packages/foo/dedup", json={
        "scope": "all",
        "dry_run": True,
    })
    assert resp.status_code == 202
    data = resp.json()
    assert data["stage"] == "full"


# ---- Dashboard loads overview via HTMX --------------------------------------


def test_dashboard_html_contains_view_content(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)
    resp = client.get("/packages/foo")
    assert resp.status_code == 200
    body = resp.text
    assert "view-content" in body
    assert "overview" in body

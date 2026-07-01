"""Tests for the FastAPI endpoints."""
from __future__ import annotations

import os
import tempfile
import warnings
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, SQLModel, create_engine, select

# Use a dedicated temp DB for the API tests so the default ./blinker.db is not
# touched. The env var must be set BEFORE blinker.api.main (and therefore
# blinker.db) is imported, because db.py creates its engine at import time.
_TEST_DB_DIR = tempfile.mkdtemp(prefix="blinker-api-test-")
_TEST_DB_PATH = os.path.join(_TEST_DB_DIR, "test.db")
os.environ.setdefault("SQLITE_PATH", _TEST_DB_PATH)

from blinker.api.main import app  # noqa: E402
from blinker.db import _engine, init_db  # noqa: E402
from blinker.models.bug import Bug, BugSource, BugStatus  # noqa: E402
from blinker.models.cluster import Cluster  # noqa: E402


def _reset_db() -> None:
    """Drop and recreate all tables on the shared test engine."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=Warning)
        SQLModel.metadata.drop_all(_engine)
    init_db()


def _seed(session: Session) -> None:
    bugs = [
        Bug(
            source=BugSource.LAUNCHPAD,
            source_id="1001",
            package="foo",
            title="Crash on startup",
            body="segfault",
            status=BugStatus.OPEN,
            severity="High",
            updated_at=datetime.now(timezone.utc),
        ),
        Bug(
            source=BugSource.GITHUB,
            source_id="42",
            package="foo",
            title="Segfault on launch",
            body="segfault",
            status=BugStatus.OPEN,
            updated_at=datetime.now(timezone.utc),
        ),
        Bug(
            source=BugSource.LAUNCHPAD,
            source_id="1002",
            package="foo",
            title="Dark mode",
            body="theme",
            status=BugStatus.OPEN,
            updated_at=datetime.now(timezone.utc),
        ),
    ]
    session.add_all(bugs)
    session.flush()

    cluster = Cluster(
        package="foo",
        canonical_bug_id=bugs[0].id,
        member_count=2,
        category="Crash / Segfault",
        rank_score=120.0,
    )
    session.add(cluster)
    session.flush()
    bugs[0].cluster_id = cluster.id
    bugs[1].cluster_id = cluster.id
    session.commit()


@pytest.fixture(name="client")
def client_fixture():
    _reset_db()
    with TestClient(app) as client:
        yield client


def test_health(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_root_shows_index(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)

    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    body = resp.text
    assert "blinker dashboard" in body
    assert "foo" in body
    assert "/packages/foo" in body


def test_list_bugs(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)

    resp = client.get("/api/packages/foo/bugs")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 3
    assert data[0]["package"] == "foo"


def test_list_clusters(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)

    resp = client.get("/api/packages/foo/clusters")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 1
    assert data[0]["member_count"] == 2
    assert data[0]["category"] == "Crash / Segfault"
    assert len(data[0]["members"]) == 2


def test_report(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)

    resp = client.get("/api/packages/foo/report")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_bugs"] == 3
    assert data["total_clusters"] == 1
    assert data["by_source"]["launchpad"] == 2


def test_dashboard_html(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)

    resp = client.get("/packages/foo")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    body = resp.text
    assert "Crash on startup" in body
    assert "Crash / Segfault" in body
    assert "blinker dashboard" in body


def test_dashboard_404_for_unknown_package(client: TestClient) -> None:
    resp = client.get("/packages/nonexistent")
    assert resp.status_code == 404

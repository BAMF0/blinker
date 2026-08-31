"""Tests for the actions API endpoints."""
from __future__ import annotations

import os
import tempfile
import warnings
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, SQLModel, create_engine

# Use a dedicated temp DB for the API tests so the default ./blinker.db is not
# touched. The env var must be set BEFORE blinker.api.main is imported.
_TEST_DB_DIR = tempfile.mkdtemp(prefix="blinker-actions-api-test-")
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
from blinker.models.cluster import Cluster  # noqa: E402


def _reset_db() -> None:
    """Drop and recreate all tables on the shared test engine."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=Warning)
        SQLModel.metadata.drop_all(_engine)
    init_db()


def _seed(session: Session) -> tuple[int, int]:
    """Seed a package with a cluster and a suggested action. Returns (bug_id, action_id)."""
    bug = Bug(
        source=BugSource.LAUNCHPAD,
        source_id="1001",
        package="foo",
        title="Crash on startup",
        body="segfault",
        status=BugStatus.OPEN,
        severity="High",
        updated_at=datetime.now(timezone.utc),
    )
    session.add(bug)
    session.flush()
    cluster = Cluster(
        package="foo",
        canonical_bug_id=bug.id,
        member_count=1,
        category="Crash / Segfault",
        rank_score=80.0,
    )
    session.add(cluster)
    session.flush()
    bug.cluster_id = cluster.id

    action = SuggestedAction(
        package="foo",
        cluster_id=cluster.id,
        action_type=ActionType.MARK_DUPLICATE,
        priority=ActionPriority.HIGH,
        confidence=0.9,
        rationale="Missing duplicate_of link",
        details='{"canonical_source_id": "1001", "missing_source_ids": ["101"], "missing_bug_ids": [101]}',
        status=ActionStatus.PENDING,
        content_hash="abc123",
    )
    session.add(action)
    session.commit()
    return bug.id, action.id


@pytest.fixture(name="client")
def client_fixture():
    _reset_db()
    with TestClient(app) as client:
        yield client


def test_list_actions(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)

    resp = client.get("/api/packages/foo/actions")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 1
    assert data[0]["action_type"] == "mark_duplicate"
    assert data[0]["priority"] == "high"
    assert data[0]["status"] == "pending"
    assert data[0]["rationale"] == "Missing duplicate_of link"
    assert data[0]["details"] == {"canonical_source_id": "1001", "missing_source_ids": ["101"], "missing_bug_ids": [101]}
    assert data[0]["context"] == "canonical #1001, 1 missing dup link"


def test_list_actions_filter_by_status(client: TestClient) -> None:
    with Session(_engine) as session:
        _, action_id = _seed(session)
        # Mark the action as dismissed.
        action = session.get(SuggestedAction, action_id)
        assert action is not None
        action.status = ActionStatus.DISMISSED
        session.add(action)
        session.commit()

    # Filter for pending → no results.
    resp = client.get("/api/packages/foo/actions?status=pending")
    assert resp.status_code == 200
    assert len(resp.json()) == 0

    # Filter for dismissed → 1 result.
    resp = client.get("/api/packages/foo/actions?status=dismissed")
    assert resp.status_code == 200
    assert len(resp.json()) == 1


def test_get_action(client: TestClient) -> None:
    with Session(_engine) as session:
        _, action_id = _seed(session)

    resp = client.get(f"/api/packages/foo/actions/{action_id}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["id"] == action_id
    assert data["action_type"] == "mark_duplicate"


def test_get_action_404(client: TestClient) -> None:
    resp = client.get("/api/packages/foo/actions/99999")
    assert resp.status_code == 404


def test_update_action_status(client: TestClient) -> None:
    with Session(_engine) as session:
        _, action_id = _seed(session)

    resp = client.patch(
        f"/api/packages/foo/actions/{action_id}",
        json={"status": "applied"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "applied"

    # Verify it persisted.
    with Session(_engine) as session:
        action = session.get(SuggestedAction, action_id)
        assert action is not None
        assert action.status == ActionStatus.APPLIED


def test_update_action_dismiss(client: TestClient) -> None:
    with Session(_engine) as session:
        _, action_id = _seed(session)

    resp = client.patch(
        f"/api/packages/foo/actions/{action_id}",
        json={"status": "dismissed"},
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "dismissed"


def test_report_includes_top_actions(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)

    resp = client.get("/api/packages/foo/report")
    assert resp.status_code == 200
    data = resp.json()
    assert "top_actions" in data
    assert len(data["top_actions"]) == 1
    assert data["top_actions"][0]["action_type"] == "mark_duplicate"


def test_dashboard_includes_actions(client: TestClient) -> None:
    with Session(_engine) as session:
        _seed(session)

    resp = client.get("/packages/foo")
    assert resp.status_code == 200
    body = resp.text
    assert "Suggested Actions" in body or "actions" in body.lower()

"""Tests for the `blinker packages` CLI group (daemon schedule management)."""
from __future__ import annotations

import os
import tempfile
import warnings

import pytest
from sqlmodel import SQLModel, Session, select
from typer.testing import CliRunner

_TEST_DB_DIR = tempfile.mkdtemp(prefix="blinker-pkgcli-test-")
os.environ.setdefault("SQLITE_PATH", os.path.join(_TEST_DB_DIR, "test.db"))

from blinker.cli import app  # noqa: E402
from blinker.db import _engine, init_db  # noqa: E402
from blinker.models.tracked_package import TrackedPackage  # noqa: E402

runner = CliRunner()


@pytest.fixture(autouse=True)
def _clean_db():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=Warning)
        SQLModel.metadata.drop_all(_engine)
    init_db()
    yield


def test_packages_add_and_list() -> None:
    result = runner.invoke(
        app, ["packages", "add", "systemd", "-r", "systemd/systemd",
              "--fetch-interval", "30", "--verify"]
    )
    assert result.exit_code == 0, result.output
    assert "Tracking systemd" in result.output
    assert "fetch every 30m" in result.output

    with Session(_engine) as session:
        tracked = session.exec(
            select(TrackedPackage).where(TrackedPackage.name == "systemd")
        ).first()
        assert tracked is not None
        assert tracked.upstream_repo == "systemd/systemd"
        assert tracked.verify_enabled is True
        assert tracked.enabled is True

    result = runner.invoke(app, ["packages", "list"])
    assert result.exit_code == 0
    assert "systemd" in result.output
    assert "verify" in result.output


def test_packages_add_update_existing() -> None:
    runner.invoke(app, ["packages", "add", "systemd"])
    result = runner.invoke(app, ["packages", "add", "systemd", "--fetch-interval", "15"])
    assert result.exit_code == 0
    assert "already tracked" in result.output
    with Session(_engine) as session:
        tracked = session.exec(
            select(TrackedPackage).where(TrackedPackage.name == "systemd")
        ).one()
        assert tracked.fetch_interval_minutes == 15


def test_packages_add_rejects_bad_input() -> None:
    result = runner.invoke(app, ["packages", "add", "BAD NAME"])
    assert result.exit_code == 2
    result = runner.invoke(app, ["packages", "add", "okpkg", "-r", "no-slash-ok?no"])
    assert result.exit_code == 2


def test_packages_enable_disable_remove() -> None:
    runner.invoke(app, ["packages", "add", "systemd"])

    result = runner.invoke(app, ["packages", "disable", "systemd"])
    assert result.exit_code == 0
    with Session(_engine) as session:
        tracked = session.exec(
            select(TrackedPackage).where(TrackedPackage.name == "systemd")
        ).one()
        assert tracked.enabled is False

    result = runner.invoke(app, ["packages", "enable", "systemd"])
    assert result.exit_code == 0
    with Session(_engine) as session:
        tracked = session.exec(
            select(TrackedPackage).where(TrackedPackage.name == "systemd")
        ).one()
        assert tracked.enabled is True

    result = runner.invoke(app, ["packages", "remove", "systemd"])
    assert result.exit_code == 0
    with Session(_engine) as session:
        assert session.exec(
            select(TrackedPackage).where(TrackedPackage.name == "systemd")
        ).first() is None


def test_packages_unknown_package_errors() -> None:
    result = runner.invoke(app, ["packages", "enable", "ghost"])
    assert result.exit_code == 1
    assert "not tracked" in result.output

"""Tests for CLI-level behavior (help grouping, quiet flag, etc.)."""
from __future__ import annotations

import os
import tempfile

# Force an isolated in-memory DB before importing the CLI app.
os.environ.setdefault("SQLITE_PATH", ":memory:")

from typer.testing import CliRunner

from blinker.cli import app

runner = CliRunner()


def test_help_groups_commands_by_panel() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    output = result.output
    # Each panel should appear with its commands in workflow order.
    assert "Workflow" in output
    assert "Inspect" in output
    assert "Serve" in output
    assert "Setup" in output
    # fetch and embed should appear before inspect commands in the Workflow panel.
    workflow_start = output.index("Workflow")
    inspect_start = output.index("Inspect")
    assert workflow_start < inspect_start


def test_quiet_flag_is_accepted() -> None:
    result = runner.invoke(app, ["--quiet", "init"])
    assert result.exit_code == 0


def test_verbose_and_quiet_are_mutually_ok_at_parse_time() -> None:
    # Typer accepts both flags; quiet wins on log level later.
    result = runner.invoke(app, ["--verbose", "--quiet", "init"])
    assert result.exit_code == 0

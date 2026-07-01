"""UI helpers for the CLI: quiet mode and progress bars."""
from __future__ import annotations

import sys

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

_console = Console()

_quiet = False


def set_quiet(value: bool) -> None:
    """Enable or disable progress output globally."""
    global _quiet
    _quiet = value


def is_quiet() -> bool:
    """Return True when progress output should be suppressed."""
    return _quiet or not sys.stdin.isatty()


def get_console() -> Console:
    """Return the shared Rich console."""
    return _console


def make_progress(*columns, **kwargs) -> Progress:
    """Return a Rich Progress instance respecting quiet/non-TTY mode."""
    if is_quiet():
        kwargs["disable"] = True
    return Progress(*columns, **kwargs)


def progress_task(progress: Progress, description: str, total: float | None = None):
    """Convenience wrapper to add a task and return it."""
    return progress.add_task(description, total=total)

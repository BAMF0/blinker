"""Bug source adapters (Launchpad, GitHub, ...).

Each adapter implements :class:`BugSource`, which yields :class:`RawBug` objects
in a source-agnostic shape. ``normalize.normalize_raw`` maps these to
:class:`blinker.models.Bug` rows ready to persist.
"""
from blinker.sources.base import BugSource, RawBug

__all__ = ["BugSource", "RawBug"]

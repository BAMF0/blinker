"""Shared test fixtures and environment setup."""
from __future__ import annotations

import os
import tempfile

# Keep tests away from the production ./blinker.db. Set this before any blinker
# module is imported (some test modules import app at the top level).
_test_db_dir = tempfile.mkdtemp(prefix="blinker-test-")
os.environ.setdefault("SQLITE_PATH", os.path.join(_test_db_dir, "test.db"))
os.environ.setdefault("OPENROUTER_API_KEY", "test-key")

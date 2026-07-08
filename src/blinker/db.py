"""SQLite engine + session helpers (sqlmodel)."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import inspect
from sqlmodel import Session, SQLModel, create_engine

from blinker.config import get_settings
from blinker.models import (  # noqa: F401
    action,
    bug,
    categorization,
    cluster,
    dedup_run,
    fetch_run,
    pair_verdict,
    package_thresholds,
)

_settings = get_settings()
_engine = create_engine(
    _settings.sqlite_url,
    echo=False,
    connect_args={"check_same_thread": False},
)


def get_engine(engine_url: str | None = None):
    if engine_url:
        return create_engine(engine_url, echo=False, connect_args={"check_same_thread": False})
    return _engine



def _migrate_db() -> None:
    """Lightweight migrations for existing databases.

    SQLModel's create_all() only creates missing tables; it does not add new
    columns. This helper adds columns that were introduced after the initial
    schema.
    """
    inspector = inspect(_engine)
    tables = set(inspector.get_table_names())
    if "bugs" in tables:
        cols = {c["name"] for c in inspector.get_columns("bugs")}
        if "embedded_at" not in cols:
            with _engine.begin() as conn:
                conn.exec_driver_sql(
                    "ALTER TABLE bugs ADD COLUMN embedded_at DATETIME"
                )
        if "duplicate_of_source_id" not in cols:
            with _engine.begin() as conn:
                conn.exec_driver_sql(
                    "ALTER TABLE bugs ADD COLUMN duplicate_of_source_id VARCHAR"
                )

    if "dedup_runs" in tables:
        cols = {c["name"] for c in inspector.get_columns("dedup_runs")}
        with _engine.begin() as conn:
            if "scope" not in cols:
                conn.exec_driver_sql("ALTER TABLE dedup_runs ADD COLUMN scope VARCHAR")
            if "source" not in cols:
                conn.exec_driver_sql("ALTER TABLE dedup_runs ADD COLUMN source VARCHAR")
            if "stage" not in cols:
                conn.exec_driver_sql("ALTER TABLE dedup_runs ADD COLUMN stage VARCHAR DEFAULT 'full'")


def init_db() -> None:
    """Create all tables and run lightweight migrations. Idempotent."""
    SQLModel.metadata.create_all(_engine)
    _migrate_db()


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional session scope. Commits on success, rolls back on error."""
    with Session(_engine) as session:
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise

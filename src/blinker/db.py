"""SQLite engine + session helpers (sqlmodel)."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import event, inspect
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
    pipeline_run,
    run_lock,
    tracked_package,
)

_settings = get_settings()
_engine = create_engine(
    _settings.sqlite_url,
    echo=False,
    connect_args={"check_same_thread": False},
)


@event.listens_for(_engine, "connect")
def _sqlite_pragmas(dbapi_conn, _connection_record) -> None:
    """Tune SQLite for concurrent readers/writers (daemon + web + CLI).

    WAL lets readers proceed during a write; busy_timeout makes a second
    writer wait instead of failing immediately with 'database is locked'.
    """
    cursor = dbapi_conn.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA busy_timeout=5000")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.close()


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

    if "clusters" in tables:
        cols = {c["name"] for c in inspector.get_columns("clusters")}
        if "classification_hash" not in cols:
            with _engine.begin() as conn:
                conn.exec_driver_sql(
                    "ALTER TABLE clusters ADD COLUMN classification_hash VARCHAR"
                )

    if "pipeline_runs" in tables:
        cols = {c["name"] for c in inspector.get_columns("pipeline_runs")}
        if "upstream_repo" not in cols:
            with _engine.begin() as conn:
                conn.exec_driver_sql(
                    "ALTER TABLE pipeline_runs ADD COLUMN upstream_repo VARCHAR"
                )

    if "suggested_actions" in tables:
        # The original unique constraint (package, cluster_id, action_type)
        # wrongly rejected multiple bug-scoped actions (REQUEST_INFO) in one
        # cluster. Rebuild the table with bug_id in the constraint.
        with _engine.connect() as conn:
            row = conn.exec_driver_sql(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='suggested_actions'"
            ).first()
        table_sql = row[0] if row and row[0] else ""
        constraint_pos = table_sql.find("uq_action_package_cluster_type")
        if constraint_pos != -1:
            # Extract only the UNIQUE constraint portion (up to its closing
            # paren + comma). Don't match bug_id from FOREIGN KEY clauses.
            after = table_sql[constraint_pos:]
            end = after.index("),")
            unique_text = after[:end + 1]
            if "bug_id" not in unique_text:
                cols = (
                    "id, package, cluster_id, target_cluster_id, bug_id, "
                    "action_type, priority, confidence, rationale, details, "
                    "status, content_hash, created_at, updated_at"
                )
                with _engine.begin() as conn:
                    # Drop old secondary indexes first so the fresh table's
                    # indexes don't collide with the renamed table's.
                    for idx in inspector.get_indexes("suggested_actions"):
                        conn.exec_driver_sql(f'DROP INDEX IF EXISTS "{idx["name"]}"')
                    conn.exec_driver_sql(
                        "ALTER TABLE suggested_actions RENAME TO suggested_actions_old"
                    )
                SQLModel.metadata.create_all(_engine)
                with _engine.begin() as conn:
                    conn.exec_driver_sql(
                        f"INSERT INTO suggested_actions ({cols}) "
                        f"SELECT {cols} FROM suggested_actions_old"
                    )
                    conn.exec_driver_sql("DROP TABLE suggested_actions_old")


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

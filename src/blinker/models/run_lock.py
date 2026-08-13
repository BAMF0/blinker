"""DB-backed run locks: mutual exclusion between daemon, web, and CLI runs."""
from __future__ import annotations

import os
import socket
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy.exc import IntegrityError
from sqlmodel import Field, Session, SQLModel, UniqueConstraint, select

DEFAULT_LOCK_TTL = timedelta(hours=6)


class RunLock(SQLModel, table=True):
    """A lease on (package, stage). Presence of a row means "someone is running".

    Stale rows (past ``expires_at``) are reclaimed by the next acquirer, so a
    crashed owner never blocks a stage forever.
    """

    __tablename__ = "run_locks"
    __table_args__ = (
        UniqueConstraint("package", "stage", name="uq_run_lock_package_stage"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    package: str = Field(index=True)
    stage: str
    owner: str  # pid@host, for debugging
    acquired_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    expires_at: datetime


def default_owner() -> str:
    return f"{os.getpid()}@{socket.gethostname()}"


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def acquire_lock(
    session: Session,
    package: str,
    stage: str,
    owner: str | None = None,
    ttl: timedelta = DEFAULT_LOCK_TTL,
) -> RunLock | None:
    """Try to take the (package, stage) lock. Returns the lock or None.

    Relies on the unique constraint for atomicity: if two acquirers race, the
    loser's INSERT raises IntegrityError and we report failure. Requires the
    caller to not already hold a transaction with pending state (we commit
    here so the lock is visible to other processes immediately).
    """
    now = datetime.now(timezone.utc)
    owner = owner or default_owner()

    existing = session.exec(
        select(RunLock).where(RunLock.package == package, RunLock.stage == stage)
    ).first()
    if existing is not None:
        if _aware(existing.expires_at) > now:
            return None
        # Stale lock from a crashed owner — reclaim it.
        session.delete(existing)
        session.flush()

    lock = RunLock(
        package=package,
        stage=stage,
        owner=owner,
        acquired_at=now,
        expires_at=now + ttl,
    )
    session.add(lock)
    try:
        session.flush()
    except IntegrityError:
        session.rollback()
        return None
    # Commit immediately so other processes see the lock.
    session.commit()
    session.refresh(lock)
    return lock


def release_lock(session: Session, lock: RunLock | None) -> None:
    """Release a previously acquired lock. Safe to call with None."""
    if lock is None or lock.id is None:
        return
    row = session.get(RunLock, lock.id)
    if row is not None:
        session.delete(row)
        session.commit()

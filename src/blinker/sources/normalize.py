"""Map source :class:`RawBug` payloads to persisted :class:`Bug` rows + upsert."""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone

from sqlmodel import Session, select

from blinker.models.bug import Bug
from blinker.sources.base import RawBug


def content_hash(title: str, body: str | None) -> str:
    """Stable SHA-256 of normalized title+body for incremental re-embed skipping."""
    h = hashlib.sha256()
    h.update(title.strip().casefold().encode("utf-8"))
    h.update(b"\n")
    h.update((body or "").strip().casefold().encode("utf-8"))
    return h.hexdigest()


def raw_to_bug(raw: RawBug) -> Bug:
    """Convert a RawBug to a Bug ORM row (not yet persisted)."""
    return Bug(
        source=raw.source,
        source_id=raw.source_id,
        source_url=raw.source_url,
        package=raw.package,
        upstream_repo=raw.upstream_repo,
        title=raw.title,
        body=raw.body,
        status=raw.status,
        severity=raw.severity,
        labels=",".join(raw.labels) if raw.labels else None,
        created_at=raw.created_at,
        updated_at=raw.updated_at,
        content_hash=content_hash(raw.title, raw.body),
    )


def upsert_bug(session: Session, raw: RawBug) -> tuple[Bug, bool, bool]:
    """Insert or update a bug by (source, source_id).

    Returns ``(bug, created, changed)`` where ``changed`` is True only when the
    content_hash differs (used to decide whether to re-embed).
    """
    existing = session.exec(
        select(Bug).where(Bug.source == raw.source, Bug.source_id == raw.source_id)
    ).first()

    new_hash = content_hash(raw.title, raw.body)

    if existing is None:
        bug = raw_to_bug(raw)
        session.add(bug)
        session.flush()
        return bug, True, True

    changed = existing.content_hash != new_hash
    existing.title = raw.title
    existing.body = raw.body
    existing.status = raw.status
    existing.severity = raw.severity
    existing.source_url = raw.source_url or existing.source_url
    existing.package = raw.package or existing.package
    existing.upstream_repo = raw.upstream_repo or existing.upstream_repo
    existing.labels = ",".join(raw.labels) if raw.labels else None
    existing.created_at = raw.created_at or existing.created_at
    existing.updated_at = raw.updated_at or existing.updated_at
    existing.content_hash = new_hash
    existing.fetched_at = datetime.now(timezone.utc)
    # Content changed → the old vector is stale, force re-embed.
    if changed and existing.embedding_id is not None:
        existing.embedding_id = None
    session.add(existing)
    session.flush()
    return existing, False, changed

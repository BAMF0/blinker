"""First-class tracked package + per-package schedule configuration."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Optional

from sqlmodel import Field, SQLModel

# Ubuntu source package names: lowercase letters, digits, plus/minus/dot.
PACKAGE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9+.\-]{0,99}$")
# GitHub owner/name.
UPSTREAM_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


def validate_package_name(name: str) -> str:
    """Return the normalized package name or raise ValueError."""
    cleaned = name.strip()
    if not PACKAGE_NAME_RE.match(cleaned):
        raise ValueError(
            f"invalid package name {name!r}: must match {PACKAGE_NAME_RE.pattern}"
        )
    return cleaned


def validate_upstream_repo(repo: str | None) -> str | None:
    """Return the normalized ``owner/name`` repo or None; raise on junk."""
    if repo is None:
        return None
    cleaned = repo.strip()
    if not cleaned:
        return None
    if not UPSTREAM_REPO_RE.match(cleaned):
        raise ValueError(f"invalid upstream repo {repo!r}: expected 'owner/name'")
    return cleaned


class TrackedPackage(SQLModel, table=True):
    """A package blinker tracks, plus its daemon schedule configuration.

    The daemon iterates enabled rows; per-stage intervals are measured from
    the last successful PipelineRun of that stage for the package.
    """

    __tablename__ = "packages"

    id: Optional[int] = Field(default=None, primary_key=True)
    name: str = Field(unique=True, index=True)
    upstream_repo: str | None = None
    enabled: bool = Field(default=True, index=True)

    # Minutes between automatic runs of each stage group.
    fetch_interval_minutes: int = Field(default=60, ge=5)
    scan_interval_minutes: int = Field(default=360, ge=15)

    # LLM-spending stages are opt-in per package.
    verify_enabled: bool = Field(default=False)
    classify_enabled: bool = Field(default=False)
    actions_enabled: bool = Field(default=False)

    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

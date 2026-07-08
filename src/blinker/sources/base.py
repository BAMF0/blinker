"""Source adapter protocol + the source-agnostic RawBug payload."""
from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from blinker.models.bug import BugSource as BugSourceEnum, BugStatus


class RawBug(BaseModel):
    """A bug as emitted by a source adapter, before persistence normalization.

    Adapters must populate at minimum: ``source``, ``source_id``, ``title``.
    Everything else is best-effort.
    """

    source: BugSourceEnum
    source_id: str
    source_url: str | None = None
    package: str | None = None
    upstream_repo: str | None = None
    title: str
    body: str | None = None
    status: BugStatus = BugStatus.UNKNOWN
    severity: str | None = None
    labels: list[str] = Field(default_factory=list)
    created_at: datetime | None = None
    updated_at: datetime | None = None
    # Launchpad duplicate_of link (source_id of canonical bug, if applicable).
    duplicate_of_source_id: str | None = None

    # Allow arbitrary extra keys so tests don't fail on unknown input metadata.
    model_config: dict[str, Any] = {"extra": "allow"}  # type: ignore[assignment]


@runtime_checkable
class BugSource(Protocol):
    """Pull bugs for a given Ubuntu package and/or upstream repository."""

    source: BugSourceEnum

    def fetch(
        self,
        package: str | None = None,
        upstream_repo: str | None = None,
        since: datetime | None = None,
        **kwargs: Any,
    ) -> Iterator[RawBug]:
        """Yield :class:`RawBug` objects for the requested scope.

        Implementations should be lazy (generator) so the caller can bound
        the run via :func:`itertools.islice` or stop early.

        ``since`` requests incremental fetch: only bugs updated after it
        should be returned. Adapters that cannot honor it should return all
        bugs and let the persistence layer dedup via ``content_hash``.
        """
        ...

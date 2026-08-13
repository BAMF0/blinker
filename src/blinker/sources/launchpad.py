"""Launchpad bug source adapter using :mod:`launchpadlib`."""
from __future__ import annotations

import logging
from collections.abc import Iterator
from datetime import datetime
from typing import Any

from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from blinker.models.bug import BugSource as BugSourceEnum, BugStatus
from blinker.sources.base import RawBug

log = logging.getLogger(__name__)


def _is_transient(exc: BaseException) -> bool:
    """launchpadlib raises lazr/restful errors for both transport and HTTP
    failures; retry everything except obvious programming/permanent errors."""
    return not isinstance(exc, (KeyboardInterrupt, SystemExit, ValueError, AttributeError))


@retry(
    retry=retry_if_exception(_is_transient),
    wait=wait_exponential(multiplier=1, min=1, max=30),
    stop=stop_after_attempt(4),
    reraise=True,
)
def _raw_from_task(task: Any, package: str, upstream_repo: str | None) -> RawBug:
    """Convert one bug task to a RawBug, retrying transient LP API failures.

    ``task.bug`` and the bug attributes below are lazy launchpadlib
    properties — each can trigger HTTP requests, which are the flaky part.
    """
    bug = task.bug
    dup_of = bug.duplicate_of
    duplicate_of_source_id = str(dup_of.id) if dup_of is not None else None
    return RawBug(
        source=LaunchpadSource.source,
        source_id=str(bug.id),
        source_url=bug.web_link,
        package=package,
        upstream_repo=upstream_repo,
        title=bug.title,
        body=bug.description,
        status=_status_from_lp(task.status),
        severity=task.importance,
        labels=list(bug.tags) if bug.tags else [],
        created_at=_lp_dt(bug.date_created),
        updated_at=_lp_dt(bug.date_last_updated),
        duplicate_of_source_id=duplicate_of_source_id,
    )

# Launchpad statuses that count as "open" for our purposes.
_OPEN_STATUSES = frozenset(
    {
        "New",
        "Incomplete",
        "Confirmed",
        "Triaged",
        "In Progress",
        "Fix Committed",
    }
)


def _status_from_lp(lp_status: str | None) -> BugStatus:
    if lp_status is None:
        return BugStatus.UNKNOWN
    if lp_status in _OPEN_STATUSES:
        return BugStatus.OPEN
    if lp_status == "Fix Released":
        return BugStatus.CLOSED
    # "Won't Fix", "Invalid", "Expired", "Opinion" ...
    return BugStatus.CLOSED


def _lp_dt(value: Any) -> datetime | None:
    """launchpadlib returns lazr.datetime or isoformat strings; normalize."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


class LaunchpadSource:
    """Adapter over launchpadlib.

    Authenticates anonymously unless credentials are provided via Settings.
    Iterates bugs filed against a distribution source package, e.g.
    ``ubuntu`` distribution, source package ``foo``.

    Pass ``distribution="ubuntu"`` (default) and the ``package`` source name.
    """

    source = BugSourceEnum.LAUNCHPAD

    def __init__(
        self,
        consumer_key: str | None = None,
        access_token: str | None = None,
        service_root: str = "production",
        distribution: str = "ubuntu",
    ) -> None:
        self.consumer_key = consumer_key
        self.access_token = access_token
        self.service_root = service_root
        self.distribution = distribution
        self._lp = None

    @property
    def lp(self):
        if self._lp is None:
            self._lp = self._connect()
        return self._lp

    def _connect(self):
        # Imported lazily so the rest of the package works without launchpadlib
        # installed (e.g. during tests / unit runs of other sources).
        from launchpadlib.launchpad import Launchpad

        if self.access_token:
            return Launchpad.login(
                self.consumer_key or "blinker",
                self.access_token,
                "",
                service_root=self.service_root,
            )
        return Launchpad.login_anonymously(
            "blinker", service_root=self.service_root
        )

    def fetch(
        self,
        package: str | None = None,
        upstream_repo: str | None = None,
        since: datetime | None = None,
    ) -> Iterator[RawBug]:
        if package is None:
            raise ValueError("LaunchpadSource.fetch requires a package name")
        if since is not None:
            log.info(
                "LaunchpadSource does not honor `since`; relying on "
                "content_hash-based incremental dedup."
            )

        distro = self.lp.distributions[self.distribution]
        # Use the distribution-level source package so we get bugs filed against
        # the package regardless of which series they were first reported on.
        source_pkg = distro.getSourcePackage(name=package)
        if source_pkg is None:
            raise ValueError(
                f"Launchpad source package not found: {package!r} "
                f"(distribution {self.distribution!r})"
            )

        search_kwargs: dict[str, Any] = {"order_by": "-date_last_updated"}
        bugs = source_pkg.searchTasks(**search_kwargs)

        count = 0
        for task in bugs:
            count += 1
            yield _raw_from_task(task, package, upstream_repo)
        if count == 0:
            log.info("Launchpad returned no bugs for package %r", package)
        else:
            log.info("Launchpad fetched %d bugs for package %r", count, package)

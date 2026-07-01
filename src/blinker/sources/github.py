"""GitHub Issues bug source adapter using :mod:`github` (PyGithub)."""
from __future__ import annotations

import logging
from collections.abc import Iterator
from datetime import datetime
from typing import Any

from blinker.models.bug import BugSource as BugSourceEnum, BugStatus
from blinker.sources.base import RawBug

log = logging.getLogger(__name__)


class GitHubSource:
    """Adapter over PyGithub for upstream issue trackers.

    The repo is specified as ``upstream_repo`` in ``owner/name`` form, e.g.
    ``systemd/systemd`` or ``canonical/cloud-init``. Issues labelled "bug"
    (case-insensitive match against the common labels) are treated as bugs;
    everything else is still pulled but flagged accordingly.

    PyGithub exposes ``state`` ("open"/"closed") natively.
    """

    source = BugSourceEnum.GITHUB

    def __init__(
        self,
        token: str | None = None,
        bug_labels: tuple[str, ...] = ("bug", "kind/bug", "type:bug", "type:bug"),
        per_page: int = 100,
    ) -> None:
        self.token = token
        self.bug_labels = {lbl.casefold() for lbl in bug_labels}
        self.per_page = per_page
        self._gh = None

    @property
    def gh(self):
        if self._gh is None:
            self._gh = self._connect()
        return self._gh

    def _connect(self):
        from github import Github

        return Github(login_or_token=self.token, per_page=self.per_page)

    def _is_bug(self, labels: list[Any]) -> bool:
        names = {(lbl.name or "").casefold() for lbl in labels}
        return bool(names & self.bug_labels)

    def fetch(
        self,
        package: str | None = None,
        upstream_repo: str | None = None,
        since: datetime | None = None,
        state: str = "open",
    ) -> Iterator[RawBug]:
        if upstream_repo is None:
            raise ValueError(
                "GitHubSource.fetch requires upstream_repo in 'owner/name' form"
            )
        if "/" not in upstream_repo:
            raise ValueError(
                f"upstream_repo must be 'owner/name', got {upstream_repo!r}"
            )

        repo = self.gh.get_repo(upstream_repo)
        # `since` here is interpreted as "updated since". PyGithub only accepts
        # a datetime or its internal NotSet sentinel; ``None`` is rejected, so
        # we omit the parameter entirely when no filter is requested.
        kwargs: dict[str, Any] = {
            "state": state,
            "sort": "updated",
            "direction": "desc",
        }
        if since is not None:
            kwargs["since"] = since
        issues = repo.get_issues(**kwargs)
        for issue in issues:
            # PRs also show up via the issues endpoint; skip them.
            if getattr(issue, "pull_request", None) is not None:
                continue

            labels = list(issue.labels or [])
            yield RawBug(
                source=self.source,
                source_id=str(issue.number),
                source_url=issue.html_url,
                package=package,
                upstream_repo=upstream_repo,
                title=issue.title,
                body=issue.body,
                status=(
                    BugStatus.OPEN
                    if issue.state == "open"
                    else BugStatus.CLOSED
                ),
                severity=None,  # GitHub has no native severity
                labels=[lbl.name for lbl in labels if lbl.name],
                created_at=issue.created_at,
                updated_at=issue.updated_at,
            )

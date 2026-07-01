"""GitHub Issues bug source adapter using :mod:`httpx` for parallel fetches.

The list endpoint is fetched directly so pages can be retrieved concurrently.
PyGithub is no longer used for iteration; the repo is still validated via a
lightweight API call on first fetch.
"""
from __future__ import annotations

import logging
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any

import httpx

from blinker.models.bug import BugSource as BugSourceEnum, BugStatus
from blinker.sources.base import RawBug

log = logging.getLogger(__name__)

_GITHUB_API_BASE = "https://api.github.com"


class GitHubSource:
    """Adapter for upstream GitHub issue trackers.

    The repo is specified as ``upstream_repo`` in ``owner/name`` form, e.g.
    ``systemd/systemd`` or ``canonical/cloud-init``. Issues labelled "bug"
    (case-insensitive match against the common labels) are treated as bugs;
    everything else is still pulled but flagged accordingly.
    """

    source = BugSourceEnum.GITHUB

    def __init__(
        self,
        token: str | None = None,
        bug_labels: tuple[str, ...] = ("bug", "kind/bug", "type:bug", "type:bug"),
        per_page: int = 100,
        fetch_workers: int = 4,
    ) -> None:
        self.token = token
        self.bug_labels = {lbl.casefold() for lbl in bug_labels}
        self.per_page = per_page
        self.fetch_workers = fetch_workers
        self._headers: dict[str, str] = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if token:
            self._headers["Authorization"] = f"Bearer {token}"

    def _is_bug(self, labels: list[str]) -> bool:
        names = {lbl.casefold() for lbl in labels}
        return bool(names & self.bug_labels)

    def _format_since(self, since: datetime | None) -> str | None:
        if since is None:
            return None
        if since.tzinfo is None:
            since = since.replace(tzinfo=timezone.utc)
        return since.isoformat().replace("+00:00", "Z")

    def _validate_repo(self, upstream_repo: str) -> None:
        """Lightweight check that the repo exists and we can reach the API."""
        url = f"{_GITHUB_API_BASE}/repos/{upstream_repo}"
        response = httpx.get(url, headers=self._headers, timeout=30.0)
        if response.status_code == 404:
            raise ValueError(f"GitHub repo not found: {upstream_repo}")
        response.raise_for_status()

    def _fetch_page(
        self,
        upstream_repo: str,
        params: dict[str, Any],
        page: int,
    ) -> list[dict[str, Any]]:
        url = f"{_GITHUB_API_BASE}/repos/{upstream_repo}/issues"
        page_params = {**params, "page": page}
        response = httpx.get(url, params=page_params, headers=self._headers, timeout=60.0)
        response.raise_for_status()
        return response.json()

    def _parse_issue(
        self,
        issue: dict[str, Any],
        package: str | None,
        upstream_repo: str,
    ) -> RawBug:
        labels = [lbl.get("name") for lbl in issue.get("labels", []) if lbl.get("name")]
        return RawBug(
            source=self.source,
            source_id=str(issue.get("number")),
            source_url=issue.get("html_url"),
            package=package,
            upstream_repo=upstream_repo,
            title=issue.get("title") or "",
            body=issue.get("body"),
            status=BugStatus.OPEN if issue.get("state") == "open" else BugStatus.CLOSED,
            severity=None,
            labels=labels,
            created_at=_parse_dt(issue.get("created_at")),
            updated_at=_parse_dt(issue.get("updated_at")),
        )

    def _fetch_page_url(self, url: str) -> tuple[list[dict[str, Any]], str | None] | None:
        """Fetch a single URL and return (json, next_url)."""
        response = httpx.get(url, headers=self._headers, timeout=60.0)
        response.raise_for_status()
        next_url = _next_url_from_link(response.headers.get("link"))
        return response.json(), next_url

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

        self._validate_repo(upstream_repo)

        params: dict[str, Any] = {
            "state": state,
            "sort": "updated",
            "direction": "desc",
            "per_page": self.per_page,
        }
        since_str = self._format_since(since)
        if since_str is not None:
            params["since"] = since_str

        # Fetch page 1 directly so we can inspect the Link header for pagination.
        url = f"{_GITHUB_API_BASE}/repos/{upstream_repo}/issues"
        response = httpx.get(url, params={**params, "page": 1}, headers=self._headers, timeout=60.0)
        response.raise_for_status()
        page1 = response.json()
        for issue in page1:
            if "pull_request" in issue:
                continue
            yield self._parse_issue(issue, package, upstream_repo)

        last_page = _last_page_from_link(response.headers.get("link"))
        if last_page is not None and last_page > 1:
            log.info(
                "fetching GitHub issues for %s (%s): %d pages with %d workers",
                upstream_repo,
                state,
                last_page,
                self.fetch_workers,
            )

            # Fetch remaining pages in parallel.
            with ThreadPoolExecutor(max_workers=self.fetch_workers) as executor:
                futures = {
                    executor.submit(self._fetch_page, upstream_repo, params, page): page
                    for page in range(2, last_page + 1)
                }
                for future in as_completed(futures):
                    page = futures[future]
                    try:
                        issues = future.result()
                    except Exception:
                        log.exception("failed to fetch GitHub page %d", page)
                        continue
                    for issue in issues:
                        if "pull_request" in issue:
                            continue
                        yield self._parse_issue(issue, package, upstream_repo)
            return

        # The issues endpoint doesn't always provide a rel="last" URL, so fall
        # back to following rel="next" sequentially until there are no more.
        next_url = _next_url_from_link(response.headers.get("link"))
        while next_url:
            log.debug("following GitHub next page: %s", next_url)
            response = httpx.get(next_url, headers=self._headers, timeout=60.0)
            response.raise_for_status()
            issues = response.json()
            for issue in issues:
                if "pull_request" in issue:
                    continue
                yield self._parse_issue(issue, package, upstream_repo)
            next_url = _next_url_from_link(response.headers.get("link"))


def _parse_dt(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _last_page_from_link(link_header: str | None) -> int | None:
    """Parse the 'last' relation from a GitHub Link header, if present."""
    if not link_header:
        return None
    for part in link_header.split(","):
        section = part.strip().split(";")
        if len(section) < 2:
            continue
        url_part = section[0].strip()
        rel_part = None
        for s in section[1:]:
            s = s.strip()
            if s.startswith('rel="') or s.startswith("rel='"):
                rel_part = s
                break
        if rel_part == 'rel="last"' and url_part.startswith("<") and url_part.endswith(">"):
            url = url_part[1:-1]
            if "page=" in url:
                try:
                    return int(url.split("page=")[-1].split("&")[0])
                except ValueError:
                    pass
    return None


def _next_url_from_link(link_header: str | None) -> str | None:
    """Parse the 'next' relation URL from a GitHub Link header."""
    if not link_header:
        return None
    for part in link_header.split(","):
        section = part.strip().split(";")
        if len(section) < 2:
            continue
        url_part = section[0].strip()
        rel_part = None
        for s in section[1:]:
            s = s.strip()
            if s.startswith('rel="') or s.startswith("rel='"):
                rel_part = s
                break
        if rel_part == 'rel="next"' and url_part.startswith("<") and url_part.endswith(">"):
            return url_part[1:-1]
    return None

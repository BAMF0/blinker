"""Tests for the parallel HTTP GitHub source adapter."""
from __future__ import annotations

from datetime import datetime, timezone

import httpx
import pytest
import respx

from blinker.models.bug import BugSource as BugSourceEnum
from blinker.sources.github import (
    GitHubSource,
    _last_page_from_link,
    _next_url_from_link,
)



@pytest.fixture
def repo_api() -> str:
    return "https://api.github.com/repos/owner/repo"


def _issue_json(number: int, updated_at: str, state: str = "open") -> dict:
    return {
        "number": number,
        "title": f"Issue {number}",
        "body": f"Body {number}",
        "state": state,
        "html_url": f"https://github.com/owner/repo/issues/{number}",
        "created_at": "2024-01-01T00:00:00Z",
        "updated_at": updated_at,
        "labels": [],
    }


def _repo_ok():
    return respx.get("https://api.github.com/repos/owner/repo").mock(
        return_value=httpx.Response(200, json={"id": 1})
    )


@respx.mock
def test_fetch_single_page_skips_pull_requests(repo_api: str) -> None:
    _repo_ok()
    source = GitHubSource(token="token")
    base_url = f"{repo_api}/issues"
    data = [
        _issue_json(1, "2024-06-01T00:00:00Z"),
        {
            "number": 2,
            "title": "PR",
            "body": "PR body",
            "state": "open",
            "html_url": "https://github.com/owner/repo/pull/2",
            "created_at": "2024-01-01T00:00:00Z",
            "updated_at": "2024-06-01T00:00:00Z",
            "labels": [],
            "pull_request": {},
        },
    ]
    respx.get(base_url).mock(return_value=httpx.Response(200, json=data, headers={}))

    bugs = list(source.fetch(upstream_repo="owner/repo"))

    assert len(bugs) == 1
    assert bugs[0].source_id == "1"
    assert bugs[0].status.value == "open"


@respx.mock
def test_fetch_parallel_pages(repo_api: str) -> None:
    _repo_ok()
    source = GitHubSource(token="token", fetch_workers=2)
    base_url = f"{repo_api}/issues"
    page1 = [_issue_json(1, "2024-06-03T00:00:00Z")]
    page2 = [_issue_json(2, "2024-06-02T00:00:00Z")]
    page3 = [_issue_json(3, "2024-06-01T00:00:00Z")]

    respx.get(base_url, params={"page": 1}).mock(
        return_value=httpx.Response(
            200,
            json=page1,
            headers={
                "Link": f'<{base_url}?page=2>; rel="next", <{base_url}?page=3>; rel="last"'
            },
        )
    )
    respx.get(base_url, params={"page": 2}).mock(return_value=httpx.Response(200, json=page2))
    respx.get(base_url, params={"page": 3}).mock(return_value=httpx.Response(200, json=page3))

    bugs = list(source.fetch(upstream_repo="owner/repo"))

    assert {b.source_id for b in bugs} == {"1", "2", "3"}


@respx.mock
def test_fetch_follows_next_when_last_is_absent(repo_api: str) -> None:
    """Many GitHub endpoints only provide rel="next" and not rel="last"."""
    _repo_ok()
    source = GitHubSource(token="token")
    base_url = f"{repo_api}/issues"
    page1 = [_issue_json(1, "2024-06-03T00:00:00Z")]
    page2 = [_issue_json(2, "2024-06-02T00:00:00Z")]

    routes = [
        respx.get(base_url, params={"page": 1}).mock(
            return_value=httpx.Response(
                200,
                json=page1,
                headers={"Link": f'<{base_url}?page=2>; rel="next"'},
            )
        ),
        respx.get(base_url, params={"page": 2}).mock(
            return_value=httpx.Response(200, json=page2, headers={})
        ),
    ]

    bugs = list(source.fetch(upstream_repo="owner/repo"))

    assert all(r.called for r in routes)
    assert {b.source_id for b in bugs} == {"1", "2"}


@respx.mock
def test_fetch_uses_since_param(repo_api: str) -> None:
    _repo_ok()
    source = GitHubSource(token="token")
    base_url = f"{repo_api}/issues"
    respx.get(base_url).mock(return_value=httpx.Response(200, json=[], headers={}))

    since = datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    list(source.fetch(upstream_repo="owner/repo", since=since))

    request = respx.get(base_url).calls[0].request
    assert request.url.params["since"] == "2024-06-01T12:00:00Z"


def test_last_page_from_link_parses_last() -> None:
    header = '<https://api.github.com/repos/o/r/issues?per_page=1&page=2>; rel="next", <https://api.github.com/repos/o/r/issues?per_page=1&page=52>; rel="last"'
    assert _last_page_from_link(header) == 52


def test_last_page_from_link_parses_last_with_last_first() -> None:
    # Ensure parsing works when "last" appears before other relations.
    header = '<https://api.github.com/repos/o/r/issues?page=52>; rel="last", <https://api.github.com/repos/o/r/issues?page=2>; rel="next"'
    assert _last_page_from_link(header) == 52


def test_last_page_from_link_empty() -> None:
    assert _last_page_from_link(None) is None
    assert _last_page_from_link("") is None


def test_next_url_from_link_parses_next() -> None:
    header = '<https://api.github.com/repos/o/r/issues?page=2>; rel="next"'
    assert _next_url_from_link(header) == "https://api.github.com/repos/o/r/issues?page=2"


def test_next_url_from_link_parses_next_with_other_rels() -> None:
    header = '<https://api.github.com/repos/o/r/issues?page=3>; rel="last", <https://api.github.com/repos/o/r/issues?page=2>; rel="next"'
    assert _next_url_from_link(header) == "https://api.github.com/repos/o/r/issues?page=2"


def test_next_url_from_link_empty() -> None:
    assert _next_url_from_link(None) is None
    assert _next_url_from_link("") is None


def test_source_enum() -> None:
    assert GitHubSource(token="token").source == BugSourceEnum.GITHUB

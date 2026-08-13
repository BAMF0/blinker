"""Shared HTTP retry policy for upstream API calls (GitHub, Launchpad, LLM).

Retries transport errors and 429/5xx statuses with Retry-After-aware backoff;
4xx (other than 429) and programming errors fail immediately.
"""
from __future__ import annotations

import logging

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt

log = logging.getLogger(__name__)

_MAX_WAIT_SECONDS = 60.0

# Scales all waits; tests set this to 0 to keep the suite fast.
_WAIT_SCALE = 1.0


def is_retryable_http(exc: BaseException) -> bool:
    """True for transient network/HTTP failures worth retrying."""
    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return status == 429 or status >= 500
    return False


def _wait_http(retry_state) -> float:
    """Honor Retry-After when present, else exponential backoff."""
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    if isinstance(exc, httpx.HTTPStatusError):
        retry_after = exc.response.headers.get("retry-after")
        if retry_after:
            try:
                return _WAIT_SCALE * min(float(retry_after), _MAX_WAIT_SECONDS)
            except ValueError:
                pass
    attempt = retry_state.attempt_number
    return _WAIT_SCALE * float(min(2**attempt, 30))


def _before_sleep(retry_state) -> None:
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    log.warning(
        "transient HTTP error (attempt %d), retrying: %s",
        retry_state.attempt_number,
        exc,
    )


def http_retry(attempts: int = 5):
    """Tenacity decorator implementing the shared retry policy."""
    return retry(
        retry=retry_if_exception(is_retryable_http),
        wait=_wait_http,
        stop=stop_after_attempt(attempts),
        before_sleep=_before_sleep,
        reraise=True,
    )

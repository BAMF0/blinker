"""Logging configuration: plain text for humans, JSON for daemons/journald."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone


class JsonFormatter(logging.Formatter):
    """Minimal structured JSON formatter (one object per line)."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        # Pass through structured context (package/run_id/stage/...) when set.
        for key in ("package", "run_id", "stage", "source"):
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO", fmt: str = "plain") -> None:
    """Configure root logging. Idempotent (replaces existing handlers)."""
    handler = logging.StreamHandler()
    if fmt == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                datefmt="%H:%M:%S",
            )
        )
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())


def with_context(
    logger: logging.Logger,
    *,
    package: str | None = None,
    run_id: int | None = None,
    stage: str | None = None,
    source: str | None = None,
) -> logging.LoggerAdapter:
    """Return a LoggerAdapter that stamps package/run_id/stage on every record."""
    extra = {
        k: v
        for k, v in {
            "package": package,
            "run_id": run_id,
            "stage": stage,
            "source": source,
        }.items()
        if v is not None
    }
    return logging.LoggerAdapter(logger, extra)

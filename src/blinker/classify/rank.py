"""Rank clusters so the most impactful duplicates surface to the top.

The score is a heuristic combining severity, cluster size, recency, and the
fraction of still-open bugs. It is deterministic and bounded to [0, 100].
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from blinker.models.bug import Bug


_SEVERITY_SCORES: dict[str, float] = {
    "critical": 1.0,
    "crasher": 1.0,
    "high": 0.8,
    "medium": 0.5,
    "low": 0.3,
    "wishlist": 0.1,
    "unknown": 0.4,
    # GitHub has no native severity; use label hints if present.
    "severity:high": 0.8,
    "severity:medium": 0.5,
    "severity:low": 0.3,
    "bug": 0.5,
}


def _severity_value(bug: Bug) -> float:
    """Map a bug's severity/labels to a numeric weight."""
    candidates: list[str] = []
    if bug.severity:
        candidates.append(bug.severity.strip().casefold())
    if bug.labels:
        candidates.extend(l.strip().casefold() for l in bug.labels.split(","))
    for c in candidates:
        if c in _SEVERITY_SCORES:
            return _SEVERITY_SCORES[c]
    return _SEVERITY_SCORES["unknown"]


def _to_aware(dt: datetime) -> datetime:
    """Treat naive datetimes as UTC so they can be compared with aware ones."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def compute_rank(canonical: Bug, members: list[Bug]) -> tuple[float, str]:
    """Return (rank_score, rank_basis) for a cluster.

    Score formula (all factors bounded):
      severity_component  = max severity in cluster
      size_component      = min(member_count, 5)
      recency_component   = 1 / (1 + days_since_last_update / 30)
      open_ratio          = open_bugs / total_bugs
      score               = 100 * severity * size * recency * (0.3 + 0.7 * open_ratio)

    The rank_basis string explains the inputs so the user can audit the score.
    """
    all_bugs = [canonical] + members
    n_total = len(all_bugs)
    n_open = sum(1 for b in all_bugs if b.status.value == "open")
    open_ratio = n_open / n_total if n_total else 0.0

    max_severity = max((_severity_value(b) for b in all_bugs), default=0.4)
    severity_label = canonical.severity or "unknown"

    now = datetime.now(timezone.utc)
    last_update = max(
        (_to_aware(b.updated_at) for b in all_bugs if b.updated_at is not None),
        default=now,
    )
    age_days = (now - last_update).total_seconds() / 86400.0
    recency = 1.0 / (1.0 + age_days / 30.0)

    size_component = min(n_total, 5)

    score = 100.0 * max_severity * size_component * recency * (0.3 + 0.7 * open_ratio)

    basis = (
        f"severity={severity_label}({max_severity:.1f}), "
        f"members={n_total}(size={size_component}), "
        f"open={n_open}/{n_total}, "
        f"recency={recency:.2f}"
    )
    return round(score, 2), basis

"""Serialization helpers for the blinker API.

Detached dict builders for every SQLModel the API exposes. Centralized here so
both JSON endpoints and HTMX partials share the same serialization logic.
"""
from __future__ import annotations

from json import loads
from typing import TYPE_CHECKING

from blinker.actions.types import format_action_context

if TYPE_CHECKING:
    from blinker.models.action import SuggestedAction
    from blinker.models.bug import Bug
    from blinker.models.cluster import Cluster, ClusterMembership
    from blinker.models.dedup_run import DedupRun
    from blinker.models.fetch_run import FetchRun
    from blinker.models.pair_verdict import PairVerdict
    from blinker.models.package_thresholds import PackageThresholds
    from blinker.models.pipeline_run import PipelineRun
    from blinker.models.tracked_package import TrackedPackage


def _iso(dt: object | None) -> str | None:
    if dt is None:
        return None
    if hasattr(dt, "isoformat"):
        return dt.isoformat()  # type: ignore[return-value]
    return str(dt)


def bug_to_dict(b: Bug) -> dict[str, object]:
    return {
        "id": b.id,
        "source": b.source.value,
        "source_id": b.source_id,
        "source_url": b.source_url,
        "package": b.package,
        "upstream_repo": b.upstream_repo,
        "title": b.title,
        "body": b.body,
        "status": b.status.value,
        "severity": b.severity,
        "labels": b.labels,
        "created_at": _iso(b.created_at),
        "updated_at": _iso(b.updated_at),
        "fetched_at": _iso(b.fetched_at),
        "embedded_at": _iso(b.embedded_at),
        "content_hash": b.content_hash,
        "embedding_id": b.embedding_id,
        "cluster_id": b.cluster_id,
        "duplicate_of_source_id": b.duplicate_of_source_id,
    }


def cluster_to_dict(
    c: Cluster,
    members: list[Bug] | None = None,
    memberships: list[ClusterMembership] | None = None,
) -> dict[str, object]:
    members = members or []
    canonical = next(
        (b for b in members if b.id == c.canonical_bug_id),
        members[0] if members else None,
    )
    # Build a membership-confidence lookup.
    conf_map: dict[int, tuple[float | None, str | None]] = {}
    if memberships:
        for m in memberships:
            conf_map[m.bug_id] = (m.confidence, m.reason)

    member_dicts = []
    for b in members:
        d = bug_to_dict(b)
        conf, reason = conf_map.get(b.id, (None, None))
        d["membership_confidence"] = conf
        d["membership_reason"] = reason
        member_dicts.append(d)

    return {
        "id": c.id,
        "package": c.package,
        "member_count": c.member_count,
        "canonical_bug_id": c.canonical_bug_id,
        "canonical_title": canonical.title if canonical else None,
        "category": c.category,
        "subcategory": c.subcategory,
        "rank_score": c.rank_score,
        "rank_basis": c.rank_basis,
        "created_at": _iso(c.created_at),
        "updated_at": _iso(c.updated_at),
        "members": member_dicts,
    }


def action_to_dict(a: SuggestedAction) -> dict[str, object]:
    details = None
    if a.details:
        try:
            details = loads(a.details)
        except Exception:
            details = a.details
    return {
        "id": a.id,
        "package": a.package,
        "cluster_id": a.cluster_id,
        "target_cluster_id": a.target_cluster_id,
        "bug_id": a.bug_id,
        "action_type": a.action_type.value,
        "priority": a.priority.value,
        "confidence": a.confidence,
        "rationale": a.rationale,
        "context": format_action_context(a.action_type, details),
        "details": details,
        "status": a.status.value,
        "content_hash": a.content_hash,
        "created_at": _iso(a.created_at),
        "updated_at": _iso(a.updated_at),
    }


def verdict_to_dict(v: PairVerdict) -> dict[str, object]:
    return {
        "id": v.id,
        "bug_a_id": v.bug_a_id,
        "bug_b_id": v.bug_b_id,
        "bug_a_hash": v.bug_a_hash,
        "bug_b_hash": v.bug_b_hash,
        "duplicate": v.duplicate,
        "confidence": v.confidence,
        "reason": v.reason,
        "verified_at": _iso(v.verified_at),
    }


def fetch_run_to_dict(r: FetchRun) -> dict[str, object]:
    return {
        "id": r.id,
        "type": "fetch",
        "source": r.source.value,
        "package": r.package,
        "upstream_repo": r.upstream_repo,
        "started_at": _iso(r.started_at),
        "finished_at": _iso(r.finished_at),
        "bugs_fetched": r.bugs_fetched,
        "bugs_created": r.bugs_created,
        "bugs_updated": r.bugs_updated,
        "bugs_changed": r.bugs_changed,
        "status": r.status,
        "error": r.error,
    }


def dedup_run_to_dict(r: DedupRun) -> dict[str, object]:
    return {
        "id": r.id,
        "type": "dedup",
        "package": r.package,
        "scope": r.scope,
        "source": r.source,
        "started_at": _iso(r.started_at),
        "finished_at": _iso(r.finished_at),
        "candidates_total": r.candidates_total,
        "verified_count": r.verified_count,
        "reused_count": r.reused_count,
        "status": r.status,
        "error": r.error,
        "stage": r.stage,
    }


def pipeline_run_to_dict(r: PipelineRun) -> dict[str, object]:
    counters = r.get_counters()
    return {
        "id": r.id,
        "type": r.stage,  # stage doubles as the display "type"
        "stage": r.stage,
        "package": r.package,
        "source": r.source,
        "scope": r.scope,
        "trigger": r.trigger,
        "started_at": _iso(r.started_at),
        "finished_at": _iso(r.finished_at),
        "heartbeat_at": _iso(r.heartbeat_at),
        "status": r.status,
        "error": r.error,
        "counters": counters,
        # Flattened counters for templates that expect the legacy field names.
        "bugs_fetched": counters.get("bugs_fetched", 0),
        "bugs_created": counters.get("bugs_created", 0),
        "candidates_total": counters.get("candidates_total", 0),
        "verified_count": counters.get("verified_count", 0),
        "reused_count": counters.get("reused_count", 0),
    }


def tracked_package_to_dict(p: TrackedPackage) -> dict[str, object]:
    return {
        "id": p.id,
        "name": p.name,
        "upstream_repo": p.upstream_repo,
        "enabled": p.enabled,
        "fetch_interval_minutes": p.fetch_interval_minutes,
        "scan_interval_minutes": p.scan_interval_minutes,
        "verify_enabled": p.verify_enabled,
        "classify_enabled": p.classify_enabled,
        "actions_enabled": p.actions_enabled,
        "created_at": _iso(p.created_at),
        "updated_at": _iso(p.updated_at),
    }


def thresholds_to_dict(t: PackageThresholds) -> dict[str, object]:
    return {
        "package": t.package,
        "accept_threshold": t.accept_threshold,
        "reject_threshold": t.reject_threshold,
        "min_tfidf_similarity": t.min_tfidf_similarity,
        "combined_score_floor": t.combined_score_floor,
        "last_audit_at": _iso(t.last_audit_at),
        "last_audit_precision": t.last_audit_precision,
        "last_audit_recall": t.last_audit_recall,
        "last_audit_f1": t.last_audit_f1,
        "total_audited": t.total_audited,
        "false_positives_found": t.false_positives_found,
        "false_negatives_found": t.false_negatives_found,
    }

"""Tests for the actions rule detectors."""
from __future__ import annotations

from blinker.actions.rules import (
    detect_close_stale,
    detect_forward_upstream,
    detect_mark_duplicate,
    detect_merge_clusters,
    detect_prioritize,
    detect_request_info,
    detect_split_cluster,
    run_per_cluster_rules,
)
from blinker.actions.types import BugView, ClusterView
from blinker.config import Settings
from blinker.models.action import ActionPriority, ActionType


def _bug(
    bid: int,
    source: str = "launchpad",
    source_id: str | None = None,
    title: str = "Bug",
    body: str = "Some body text",
    status: str = "open",
    severity: str | None = None,
    package: str | None = "foo",
    upstream_repo: str | None = None,
    duplicate_of_source_id: str | None = None,
    content_hash: str | None = "hash1",
) -> BugView:
    return BugView(
        id=bid,
        source=source,
        source_id=source_id or str(bid),
        source_url=f"https://example.com/{source}/{bid}",
        title=title,
        body=body,
        status=status,
        severity=severity,
        labels=None,
        package=package,
        upstream_repo=upstream_repo,
        duplicate_of_source_id=duplicate_of_source_id,
        content_hash=content_hash,
        updated_at=None,
    )


def _cluster(
    cluster_id: int = 1,
    canonical: BugView | None = None,
    members: list[BugView] | None = None,
    rank_score: float = 50.0,
    avg_confidence: float = 0.9,
    tracked_upstream_repo: str | None = None,
) -> ClusterView:
    if canonical is None:
        canonical = _bug(1, title="Canonical")
    return ClusterView(
        cluster_id=cluster_id,
        package="foo",
        rank_score=rank_score,
        category=None,
        subcategory=None,
        rank_basis=None,
        canonical_bug_id=canonical.id,
        canonical=canonical,
        members=members or [],
        avg_confidence=avg_confidence,
        tracked_upstream_repo=tracked_upstream_repo,
    )


def _settings() -> Settings:
    return Settings(sqlite_path=":memory:")


# ---- mark_duplicate ---------------------------------------------------------


def test_mark_duplicate_triggers_when_link_missing():
    canonical = _bug(1, source_id="100", title="Canonical LP")
    member = _bug(2, source_id="101", title="Dup", duplicate_of_source_id=None)
    cluster = _cluster(canonical=canonical, members=[member])
    result = detect_mark_duplicate(cluster, _settings())
    assert result is not None
    assert result.action_type == ActionType.MARK_DUPLICATE
    assert result.rule_priority == ActionPriority.HIGH
    assert "101" in result.details["missing_source_ids"]


def test_mark_duplicate_skips_when_link_present():
    canonical = _bug(1, source_id="100", title="Canonical LP")
    member = _bug(2, source_id="101", title="Dup",
                  duplicate_of_source_id="100")
    cluster = _cluster(canonical=canonical, members=[member])
    result = detect_mark_duplicate(cluster, _settings())
    assert result is None


def test_mark_duplicate_skips_github_canonical():
    canonical = _bug(1, source="github", source_id="42", title="GH canonical")
    member = _bug(2, source_id="100", title="LP dup")
    cluster = _cluster(canonical=canonical, members=[member])
    result = detect_mark_duplicate(cluster, _settings())
    assert result is None


def test_mark_duplicate_skips_no_lp_members():
    canonical = _bug(1, source="github", source_id="42", title="GH canonical")
    member = _bug(2, source="github", source_id="43", title="GH dup")
    cluster = _cluster(canonical=canonical, members=[member])
    result = detect_mark_duplicate(cluster, _settings())
    assert result is None


# ---- forward_upstream -------------------------------------------------------


def test_forward_upstream_cross_source_cluster():
    canonical = _bug(1, source="launchpad", source_id="100", title="LP bug")
    member = _bug(2, source="github", source_id="42", title="GH issue")
    cluster = _cluster(canonical=canonical, members=[member])
    result = detect_forward_upstream(cluster, _settings())
    assert result is not None
    assert result.action_type == ActionType.FORWARD_UPSTREAM
    assert result.details["github_issue_source_id"] == "42"


def test_forward_upstream_lp_only_with_repo():
    canonical = _bug(1, source="launchpad", source_id="100", title="LP bug",
                     upstream_repo="owner/repo")
    cluster = _cluster(canonical=canonical, members=[])
    result = detect_forward_upstream(cluster, _settings())
    assert result is not None
    assert result.details["upstream_repo"] == "owner/repo"
    assert result.details["upstream_repo_source"] == "bug"


def test_forward_upstream_falls_back_to_tracked_repo():
    canonical = _bug(1, source="launchpad", source_id="100", title="LP bug",
                     upstream_repo=None)
    cluster = _cluster(
        canonical=canonical, members=[],
        tracked_upstream_repo="owner/repo",
    )
    result = detect_forward_upstream(cluster, _settings())
    assert result is not None
    assert result.action_type == ActionType.FORWARD_UPSTREAM
    assert result.details["upstream_repo"] == "owner/repo"
    assert result.details["upstream_repo_source"] == "tracked"


def test_forward_upstream_skips_when_no_upstream():
    canonical = _bug(1, source="launchpad", source_id="100", title="LP bug",
                     upstream_repo=None)
    cluster = _cluster(canonical=canonical, members=[])
    result = detect_forward_upstream(cluster, _settings())
    assert result is None


# ---- close_stale ------------------------------------------------------------


def test_close_stale_triggers_when_canonical_closed():
    canonical = _bug(1, status="closed", title="Closed canonical")
    member = _bug(2, status="open", title="Open dup")
    cluster = _cluster(canonical=canonical, members=[member])
    result = detect_close_stale(cluster, _settings())
    assert result is not None
    assert result.action_type == ActionType.CLOSE_STALE


def test_close_stale_skips_when_canonical_open():
    canonical = _bug(1, status="open", title="Open canonical")
    member = _bug(2, status="open", title="Open dup")
    cluster = _cluster(canonical=canonical, members=[member])
    result = detect_close_stale(cluster, _settings())
    assert result is None


def test_close_stale_skips_when_all_members_closed():
    canonical = _bug(1, status="closed", title="Closed canonical")
    member = _bug(2, status="closed", title="Closed dup")
    cluster = _cluster(canonical=canonical, members=[member])
    result = detect_close_stale(cluster, _settings())
    assert result is None


# ---- prioritize -------------------------------------------------------------


def test_prioritize_triggers_for_high_impact_cluster():
    canonical = _bug(1, severity="High", status="open", title="Crash")
    member = _bug(2, severity="High", status="open", title="Crash too")
    cluster = _cluster(canonical=canonical, members=[member], rank_score=80.0)
    result = detect_prioritize(cluster, _settings())
    assert result is not None
    assert result.action_type == ActionType.PRIORITIZE
    assert result.rule_priority == ActionPriority.HIGH


def test_prioritize_skips_low_rank():
    canonical = _bug(1, severity="High", status="open", title="Crash")
    member = _bug(2, severity="High", status="open", title="Crash too")
    cluster = _cluster(canonical=canonical, members=[member], rank_score=50.0)
    result = detect_prioritize(cluster, _settings())
    assert result is None


def test_prioritize_skips_when_some_closed():
    canonical = _bug(1, severity="High", status="open", title="Crash")
    member = _bug(2, severity="High", status="closed", title="Closed dup")
    cluster = _cluster(canonical=canonical, members=[member], rank_score=80.0)
    result = detect_prioritize(cluster, _settings())
    assert result is None


def test_prioritize_skips_low_severity():
    canonical = _bug(1, severity="Low", status="open", title="Minor")
    member = _bug(2, severity="Low", status="open", title="Minor too")
    cluster = _cluster(canonical=canonical, members=[member], rank_score=80.0)
    result = detect_prioritize(cluster, _settings())
    assert result is None


# ---- request_info -----------------------------------------------------------


def test_request_info_triggers_for_short_body():
    canonical = _bug(1, body="crash", title="Crash", status="open")
    cluster = _cluster(canonical=canonical, members=[])
    results = detect_request_info(cluster, _settings())
    assert len(results) == 1
    assert results[0].action_type == ActionType.REQUEST_INFO
    assert results[0].bug_id == 1


def test_request_info_triggers_for_apport_only():
    body = "\n".join([
        "ProblemType: Crash",
        "DistroRelease: Ubuntu 22.04",
        "Package: foo 1.0",
        "ProcVersion: Linux 5.15",
    ])
    canonical = _bug(1, body=body, title="Crash", status="open")
    cluster = _cluster(canonical=canonical, members=[])
    results = detect_request_info(cluster, _settings())
    assert len(results) == 1


def test_request_info_skips_closed_bugs():
    canonical = _bug(1, body="crash", title="Crash", status="closed")
    cluster = _cluster(canonical=canonical, members=[])
    results = detect_request_info(cluster, _settings())
    assert len(results) == 0


def test_request_info_skips_sufficient_content():
    canonical = _bug(1, body="x" * 300, title="Crash", status="open")
    cluster = _cluster(canonical=canonical, members=[])
    results = detect_request_info(cluster, _settings())
    assert len(results) == 0


# ---- split_cluster ----------------------------------------------------------


def test_split_cluster_triggers_for_low_confidence():
    cluster = _cluster(avg_confidence=0.5)
    result = detect_split_cluster(cluster, _settings())
    assert result is not None
    assert result.action_type == ActionType.SPLIT_CLUSTER


def test_split_cluster_skips_high_confidence():
    cluster = _cluster(avg_confidence=0.9)
    result = detect_split_cluster(cluster, _settings())
    assert result is None


def test_split_cluster_skips_zero_confidence():
    cluster = _cluster(avg_confidence=0.0)
    result = detect_split_cluster(cluster, _settings())
    assert result is None


# ---- merge_clusters ----------------------------------------------------------


def test_merge_clusters_triggers_above_threshold():
    clusters = [_cluster(cluster_id=1), _cluster(cluster_id=2)]
    neighbors = [(1, 2, 0.95)]
    results = detect_merge_clusters(clusters, _settings(), neighbor_fn=neighbors)
    assert len(results) == 1
    assert results[0].action_type == ActionType.MERGE_CLUSTERS
    assert results[0].cluster_id == 1
    assert results[0].target_cluster_id == 2


def test_merge_clusters_skips_below_threshold():
    clusters = [_cluster(cluster_id=1), _cluster(cluster_id=2)]
    neighbors = [(1, 2, 0.80)]
    results = detect_merge_clusters(clusters, _settings(), neighbor_fn=neighbors)
    assert len(results) == 0


def test_merge_clusters_deduplicates_pairs():
    clusters = [_cluster(cluster_id=1), _cluster(cluster_id=2)]
    neighbors = [(1, 2, 0.95), (2, 1, 0.95)]
    results = detect_merge_clusters(clusters, _settings(), neighbor_fn=neighbors)
    assert len(results) == 1


def test_merge_clusters_no_neighbors_returns_empty():
    clusters = [_cluster(cluster_id=1), _cluster(cluster_id=2)]
    results = detect_merge_clusters(clusters, _settings(), neighbor_fn=None)
    assert len(results) == 0


# ---- run_per_cluster_rules ---------------------------------------------------


def test_run_per_cluster_rules_collects_all_candidates():
    canonical = _bug(
        1, source="launchpad", source_id="100", title="Crash",
        body="crash", severity="High", status="open",
        duplicate_of_source_id=None,
    )
    member = _bug(
        2, source="launchpad", source_id="101", title="Crash too",
        body="x" * 300, severity="High", status="open",
    )
    cluster = _cluster(canonical=canonical, members=[member], rank_score=80.0)
    results = run_per_cluster_rules(cluster, _settings())
    types = [r.action_type for r in results]
    assert ActionType.MARK_DUPLICATE in types
    assert ActionType.PRIORITIZE in types
    assert ActionType.REQUEST_INFO in types

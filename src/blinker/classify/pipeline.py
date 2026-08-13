"""Classification + ranking pipeline for duplicate clusters.

Runs the LLM categorize agent and the deterministic ranker over every cluster
in SQLite, writes Categorization rows, and updates the Cluster table.

Cost control: each cluster's classification is gated by a content hash of its
membership (bug ids + content hashes). Unchanged clusters are skipped without
an LLM call unless ``force=True`` — this makes scheduled re-runs affordable.
"""
from __future__ import annotations

import hashlib
import logging

from sqlmodel import select

from blinker.classify.categorize_agent import CategoryResult, build_agent, categorize_cluster
from blinker.classify.rank import compute_rank
from blinker.config import Settings
from blinker.db import session_scope
from blinker.models.bug import Bug
from blinker.models.categorization import Categorization
from blinker.models.cluster import Cluster
from blinker.classify.taxonomy import CATEGORIES

log = logging.getLogger(__name__)


def cluster_content_hash(canonical: Bug, members: list[Bug]) -> str:
    """Fingerprint of cluster membership + member content (for skip logic)."""
    all_bugs = [canonical, *members]
    member_ids = sorted(str(b.id) for b in all_bugs)
    member_hashes = sorted(b.content_hash or "" for b in all_bugs)
    raw = "|".join(member_ids) + ":" + "|".join(member_hashes)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _load_cluster_ids(session, package: str | None) -> list[int]:
    stmt = select(Cluster.id)
    if package:
        stmt = stmt.where(Cluster.package == package)
    return [row for row in session.exec(stmt) if row is not None]


def _load_members(session, cluster: Cluster) -> tuple[Bug, list[Bug]]:
    bugs = list(session.exec(select(Bug).where(Bug.cluster_id == cluster.id)))  # type: ignore[arg-type]
    canonical = next(
        (b for b in bugs if b.id == cluster.canonical_bug_id),
        bugs[0] if bugs else None,  # type: ignore[return-value]
    )
    members = [b for b in bugs if b.id != canonical.id]
    return canonical, members


def classify_and_rank(
    settings: Settings,
    package: str | None = None,
    *,
    force: bool = False,
) -> tuple[int, int]:
    """Categorize and rank every cluster (or those matching ``package``).

    Clusters whose membership/content hash matches the last classification are
    skipped without an LLM call (unless ``force=True``).

    Returns ``(categorized_count, skipped_count)``.
    """
    from blinker.ui import make_progress
    from rich.progress import BarColumn, TaskProgressColumn, TextColumn

    agent = build_agent(settings)
    categorized = 0
    skipped = 0

    with session_scope() as session:
        cluster_ids = _load_cluster_ids(session, package)

    with make_progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TextColumn("({task.completed}/{task.total})"),
        transient=True,
    ) as progress:
        task = progress.add_task("Classifying clusters", total=len(cluster_ids))
        for cluster_id in cluster_ids:
            with session_scope() as session:
                # Load the cluster into this session; do not carry objects across
                # session boundaries or SQLAlchemy may raise DetachedInstanceError.
                db_cluster = session.get(Cluster, cluster_id)
                if db_cluster is None:
                    skipped += 1
                    progress.update(task, advance=1)
                    continue

                canonical, members = _load_members(session, db_cluster)
                if canonical is None:
                    skipped += 1
                    progress.update(task, advance=1)
                    continue

                # Cost gate: skip the LLM call when nothing changed.
                content_hash = cluster_content_hash(canonical, members)
                if not force and db_cluster.classification_hash == content_hash:
                    # Rank is deterministic and cheap — keep it fresh anyway.
                    score, basis = compute_rank(canonical, members)
                    db_cluster.rank_score = score
                    db_cluster.rank_basis = basis
                    session.add(db_cluster)
                    skipped += 1
                    progress.update(task, advance=1)
                    continue

                try:
                    cat: CategoryResult = categorize_cluster(agent, db_cluster, canonical, members)
                except Exception as exc:
                    log.warning("classify cluster %d failed: %s", db_cluster.id, exc)
                    skipped += 1
                    progress.update(task, advance=1)
                    continue

                # Normalize category to taxonomy; fallback to Other if the LLM
                # returns something unexpected.
                category = cat.category.strip()
                if category not in CATEGORIES:
                    log.warning(
                        "cluster %d returned unknown category %r; using Other",
                        db_cluster.id,
                        category,
                    )
                    category = "Other"

                score, basis = compute_rank(canonical, members)

                db_cluster.category = category
                db_cluster.subcategory = cat.subcategory
                db_cluster.rank_score = score
                db_cluster.rank_basis = basis
                db_cluster.classification_hash = content_hash
                session.add(db_cluster)

                # Upsert categorization audit row.
                existing = session.exec(
                    select(Categorization).where(
                        Categorization.target_type == "cluster",
                        Categorization.target_id == db_cluster.id,
                        Categorization.category == category,
                    )
                ).first()
                if existing is None:
                    session.add(
                        Categorization(
                            target_type="cluster",
                            target_id=db_cluster.id,
                            category=category,
                            subcategory=cat.subcategory,
                            confidence=cat.confidence,
                            rationale=cat.rationale,
                        )
                    )
                else:
                    existing.subcategory = cat.subcategory
                    existing.confidence = cat.confidence
                    existing.rationale = cat.rationale
                    session.add(existing)

                categorized += 1
                progress.update(task, advance=1)

    return categorized, skipped

"""FastAPI web dashboard + JSON API for blinker.

The web UI is an optional feature. Install the web extras with:
    uv sync --extra web

All endpoints are mounted under the ``app`` object. HTML routes use Jinja2
templates from ``blinker/web/templates``. JSON endpoints under ``/api`` return
structured data. HTMX partial endpoints return HTML fragments for dynamic
table updates.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from sqlmodel import func, select

from blinker.api.serializers import (
    action_to_dict,
    bug_to_dict,
    cluster_to_dict,
    dedup_run_to_dict,
    fetch_run_to_dict,
    pipeline_run_to_dict,
    thresholds_to_dict,
    tracked_package_to_dict,
    verdict_to_dict,
)
from blinker.config import get_settings
from blinker.db import init_db, session_scope
from blinker.models.action import ActionPriority, ActionStatus, ActionType, SuggestedAction
from blinker.models.bug import Bug, BugSource, BugStatus
from blinker.models.categorization import Categorization
from blinker.models.cluster import Cluster, ClusterMembership
from blinker.models.dedup_run import DedupRun
from blinker.models.fetch_run import FetchRun
from blinker.models.pair_verdict import PairVerdict
from blinker.models.package_thresholds import PackageThresholds
from blinker.models.pipeline_run import PipelineRun
from blinker.models.tracked_package import (
    TrackedPackage,
    validate_package_name,
    validate_upstream_repo,
)

log = logging.getLogger(__name__)

# ---- App setup --------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ARG001
    from blinker.runs import reap_stale_runs

    init_db()
    reap_stale_runs()
    yield
    # Shutdown: don't leave queued background runs hanging.
    from blinker.api.runs import shutdown_executor

    shutdown_executor()


app = FastAPI(
    title="blinker",
    description="Centralized bug status for Ubuntu packages",
    version="0.2.0",
    lifespan=lifespan,
)

_templates_dir = Path(__file__).resolve().parent.parent / "web" / "templates"
templates = Jinja2Templates(directory=str(_templates_dir))

_static_dir = Path(__file__).resolve().parent.parent / "web" / "static"
if _static_dir.is_dir():
    app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")


# ---- Pagination helper ------------------------------------------------------


def _paginate(rows: list, page: int | None, per_page: int) -> dict[str, object] | list:
    """If page is None, return rows as-is (backward-compatible flat list).

    If page is set, return a paginated wrapper.
    """
    if page is None:
        return rows
    total = len(rows)
    total_pages = (total + per_page - 1) // per_page if per_page > 0 else 0
    start = (page - 1) * per_page
    return {
        "data": rows[start : start + per_page],
        "total": total,
        "page": page,
        "per_page": per_page,
        "total_pages": total_pages,
    }


# ---- Pydantic request models ------------------------------------------------


class ActionStatusUpdate(BaseModel):
    status: ActionStatus


class FetchParams(BaseModel):
    upstream_repo: str | None = None
    since: str | None = None
    full: bool = False
    limit: int | None = None
    fetch_workers: int = 4


class EmbedParams(BaseModel):
    batch: int = 32
    force: bool = False


class DedupParams(BaseModel):
    stage: str = "full"  # scan|verify|full|audit
    scope: str = "all"
    source: str | None = None
    dry_run: bool = False
    top_k: int | None = None
    min_score: float = 0.65
    batch_size: int = 10
    min_title_similarity: float = 0.30
    force: bool = False
    llm_workers: int = 2
    qdrant_workers: int = 4
    no_prefilter: bool = False
    no_classifier: bool = False
    sample_clusters: int = 50
    fix: bool = False


class ClassifyParams(BaseModel):
    dry_run: bool = False


class ActionsParams(BaseModel):
    dry_run: bool = False
    no_llm: bool = False
    force: bool = False
    no_qdrant: bool = False


# ---- HTML routes ------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    with session_scope() as session:
        bug_counts = dict(
            session.exec(
                select(Bug.package, func.count(Bug.id)).group_by(Bug.package)  # type: ignore[arg-type]
            ).all()
        )
        cluster_counts = dict(
            session.exec(
                select(Cluster.package, func.count(Cluster.id)).group_by(Cluster.package)  # type: ignore[arg-type]
            )
            .all()
        )
        # Packages are known from tracked rows, any run history, or data —
        # a freshly-added package with 0 bugs must still show up.
        tracked_rows = list(session.exec(select(TrackedPackage)).all())
        for t in tracked_rows:
            session.refresh(t)
            session.expunge(t)
        tracked = {t.name: t for t in tracked_rows}
        run_packages = {
            row
            for row in session.exec(
                select(PipelineRun.package).where(PipelineRun.package.is_not(None))  # type: ignore[attr-defined]
                .group_by(PipelineRun.package)
            ).all()
            if row
        } | {
            row
            for row in session.exec(
                select(FetchRun.package).where(FetchRun.package.is_not(None))  # type: ignore[attr-defined]
                .group_by(FetchRun.package)
            ).all()
            if row
        }
        # Last fetch per package (for staleness display) — pipeline_runs plus
        # legacy fetch_runs so pre-migration history still shows.
        last_fetch: dict[str, str] = {}
        fetch_rows = session.exec(
            select(PipelineRun.package, func.max(PipelineRun.started_at))  # type: ignore[arg-type]
            .where(PipelineRun.stage == "fetch", PipelineRun.status == "completed")
            .group_by(PipelineRun.package)
        ).all()
        legacy_rows = session.exec(
            select(FetchRun.package, func.max(FetchRun.started_at))  # type: ignore[arg-type]
            .where(FetchRun.status == "completed")
            .group_by(FetchRun.package)
        ).all()
        for pkg_name, ts in list(fetch_rows) + list(legacy_rows):
            if pkg_name and ts:
                iso = ts.isoformat() if hasattr(ts, "isoformat") else str(ts)
                if pkg_name not in last_fetch or iso > last_fetch[pkg_name]:
                    last_fetch[pkg_name] = iso

    packages = sorted(
        {
            *(bug_counts.keys() if bug_counts else []),
            *(cluster_counts.keys() if cluster_counts else []),
            *tracked.keys(),
            *run_packages,
        }
    )

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "packages": [
                {
                    "name": name,
                    "bug_count": bug_counts.get(name, 0),
                    "cluster_count": cluster_counts.get(name, 0),
                    "tracked": tracked.get(name) is not None,
                    "enabled": tracked[name].enabled if name in tracked else False,
                    "last_fetched_at": last_fetch.get(name),
                }
                for name in packages
            ]
        },
    )


@app.get("/packages/{package}", response_class=HTMLResponse)
def dashboard(request: Request, package: str) -> HTMLResponse:
    with session_scope() as session:
        total_bugs = session.exec(
            select(func.count(Bug.id)).where(Bug.package == package)  # type: ignore[arg-type]
        ).one()
        total_clusters = session.exec(
            select(func.count(Cluster.id)).where(Cluster.package == package)  # type: ignore[arg-type]
        ).one()
        total_actions = session.exec(
            select(func.count(SuggestedAction.id)).where(  # type: ignore[arg-type]
                SuggestedAction.package == package,
                SuggestedAction.status == ActionStatus.PENDING,
            )
        ).one()
        open_bugs = session.exec(
            select(func.count(Bug.id)).where(  # type: ignore[arg-type]
                Bug.package == package, Bug.status == BugStatus.OPEN
            )
        ).one()
        embedded_bugs = session.exec(
            select(func.count(Bug.id)).where(  # type: ignore[arg-type]
                Bug.package == package, Bug.embedding_id.is_not(None)  # type: ignore[attr-defined]
            )
        ).one()
        has_history = (
            session.exec(
                select(func.count(FetchRun.id)).where(  # type: ignore[arg-type]
                    FetchRun.package == package
                )
            ).one()
            + session.exec(
                select(func.count(PipelineRun.id)).where(  # type: ignore[arg-type]
                    PipelineRun.package == package
                )
            ).one()
            + session.exec(
                select(func.count(TrackedPackage.id)).where(  # type: ignore[arg-type]
                    TrackedPackage.name == package
                )
            ).one()
        ) if total_bugs == 0 and total_clusters == 0 else 1

    if total_bugs == 0 and total_clusters == 0 and not has_history:
        raise HTTPException(status_code=404, detail=f"No data found for package '{package}'")

    return templates.TemplateResponse(
        request=request,
        name="package/dashboard.html",
        context={
            "package": package,
            "stats": {
                "total_bugs": total_bugs,
                "total_clusters": total_clusters,
                "total_actions": total_actions,
                "open_bugs": open_bugs,
                "embedded_bugs": embedded_bugs,
            },
        },
    )


# ---- HTMX partial endpoints (declared before {bug_id} routes to avoid conflicts) ----

_BUG_SORT_COLUMNS = {"id", "updated_at", "created_at", "title", "source", "status", "severity"}
_CLUSTER_SORT_COLUMNS = {"id", "member_count", "rank_score", "updated_at", "created_at", "category"}


def _parse_enum(value: str | None, enum_cls: type, field: str):
    """Parse a query param into an enum, raising 400 (not 500) on junk."""
    if not value:
        return None
    try:
        return enum_cls(value)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"invalid {field}: {value!r}",
        ) from None


def _sort_column(model: type, sort: str, allowed: set[str], default):
    """Resolve a sort column against an allowlist (getattr on models is unsafe)."""
    if sort not in allowed:
        return default
    return getattr(model, sort, default)


@app.get("/packages/{package}/bugs/table", response_class=HTMLResponse)
def bug_table_partial(
    request: Request,
    package: str,
    source: str | None = None,
    status: str | None = None,
    search: str | None = None,
    page: int = Query(default=1, ge=1),
    per_page: int = Query(default=25, ge=1, le=100),
    sort: str = "updated_at",
    order: str = "desc",
) -> HTMLResponse:
    source_enum = _parse_enum(source, BugSource, "source")
    status_enum = _parse_enum(status, BugStatus, "status")
    with session_scope() as session:
        stmt = select(Bug).where(Bug.package == package)
        if source_enum:
            stmt = stmt.where(Bug.source == source_enum)
        if status_enum:
            stmt = stmt.where(Bug.status == status_enum)
        if search:
            stmt = stmt.where(Bug.title.contains(search))  # type: ignore[attr-defined]
        sort_col = _sort_column(Bug, sort, _BUG_SORT_COLUMNS, Bug.updated_at)
        stmt = stmt.order_by(sort_col.desc() if order == "desc" else sort_col.asc())
        total = session.exec(
            select(func.count()).select_from(stmt.subquery())  # type: ignore[arg-type]
        ).one()
        rows = list(
            session.exec(stmt.offset((page - 1) * per_page).limit(per_page))
        )
        for b in rows:
            session.refresh(b)
            session.expunge(b)

    return templates.TemplateResponse(
        request=request,
        name="partials/bug_table.html",
        context={
            "package": package,
            "bugs": [bug_to_dict(b) for b in rows],
            "page": page,
            "per_page": per_page,
            "total": total,
            "total_pages": (total + per_page - 1) // per_page if per_page > 0 else 0,
            "search": search or "",
            "source": source or "",
            "status": status or "",
            "sort": sort,
            "order": order,
        },
    )


@app.get("/packages/{package}/actions/table", response_class=HTMLResponse)
def actions_table_partial(
    request: Request,
    package: str,
    status: str | None = None,
) -> HTMLResponse:
    status_enum = _parse_enum(status, ActionStatus, "status") or ActionStatus.PENDING
    with session_scope() as session:
        rows = list(
            session.exec(
                select(SuggestedAction)
                .where(SuggestedAction.package == package, SuggestedAction.status == status_enum)
                .order_by(SuggestedAction.priority.desc(), SuggestedAction.confidence.desc())
            )
        )
        for a in rows:
            session.refresh(a)
            session.expunge(a)

    return templates.TemplateResponse(
        request=request,
        name="partials/actions_table.html",
        context={
            "package": package,
            "actions": [action_to_dict(a) for a in rows],
            "status": status_enum.value,
        },
    )


@app.get("/packages/{package}/stats", response_class=HTMLResponse)
def stats_partial(request: Request, package: str) -> HTMLResponse:
    with session_scope() as session:
        total_bugs = session.exec(
            select(func.count(Bug.id)).where(Bug.package == package)  # type: ignore[arg-type]
        ).one()
        total_clusters = session.exec(
            select(func.count(Cluster.id)).where(Cluster.package == package)  # type: ignore[arg-type]
        ).one()
        pending_actions = session.exec(
            select(func.count(SuggestedAction.id)).where(  # type: ignore[arg-type]
                SuggestedAction.package == package,
                SuggestedAction.status == ActionStatus.PENDING,
            )
        ).one()
        open_bugs = session.exec(
            select(func.count(Bug.id)).where(  # type: ignore[arg-type]
                Bug.package == package, Bug.status == BugStatus.OPEN
            )
        ).one()
        embedded_bugs = session.exec(
            select(func.count(Bug.id)).where(  # type: ignore[arg-type]
                Bug.package == package, Bug.embedding_id.is_not(None)  # type: ignore[attr-defined]
            )
        ).one()

    return templates.TemplateResponse(
        request=request,
        name="partials/stats_cards.html",
        context={
            "package": package,
            "stats": {
                "total_bugs": total_bugs,
                "total_clusters": total_clusters,
                "pending_actions": pending_actions,
                "open_bugs": open_bugs,
                "embedded_bugs": embedded_bugs,
            },
        },
    )


# ---- View partial endpoints (HTMX tab views) --------------------------------


@app.get("/packages/{package}/view/overview", response_class=HTMLResponse)
def view_overview(request: Request, package: str) -> HTMLResponse:
    with session_scope() as session:
        total_bugs = session.exec(
            select(func.count(Bug.id)).where(Bug.package == package)  # type: ignore[arg-type]
        ).one()
        total_clusters = session.exec(
            select(func.count(Cluster.id)).where(Cluster.package == package)  # type: ignore[arg-type]
        ).one()
        total_actions = session.exec(
            select(func.count(SuggestedAction.id)).where(  # type: ignore[arg-type]
                SuggestedAction.package == package,
                SuggestedAction.status == ActionStatus.PENDING,
            )
        ).one()
        open_bugs = session.exec(
            select(func.count(Bug.id)).where(  # type: ignore[arg-type]
                Bug.package == package, Bug.status == BugStatus.OPEN
            )
        ).one()
        embedded_bugs = session.exec(
            select(func.count(Bug.id)).where(  # type: ignore[arg-type]
                Bug.package == package, Bug.embedding_id.is_not(None)  # type: ignore[attr-defined]
            )
        ).one()

    return templates.TemplateResponse(
        request=request,
        name="partials/view_overview.html",
        context={
            "package": package,
            "stats": {
                "total_bugs": total_bugs,
                "total_clusters": total_clusters,
                "pending_actions": total_actions,
                "open_bugs": open_bugs,
                "embedded_bugs": embedded_bugs,
            },
        },
    )


@app.get("/packages/{package}/view/bugs", response_class=HTMLResponse)
def view_bugs(request: Request, package: str) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="partials/view_bugs.html",
        context={"package": package},
    )


@app.get("/packages/{package}/view/clusters", response_class=HTMLResponse)
def view_clusters(
    request: Request,
    package: str,
    category: str | None = None,
    sort: str = "rank",
) -> HTMLResponse:
    from blinker.classify.taxonomy import CATEGORIES

    with session_scope() as session:
        stmt = select(Cluster).where(Cluster.package == package)
        if category:
            stmt = stmt.where(Cluster.category == category)
        if sort == "members":
            stmt = stmt.order_by(Cluster.member_count.desc())
        elif sort == "recent":
            stmt = stmt.order_by(Cluster.updated_at.desc())
        else:
            stmt = stmt.order_by(Cluster.rank_score.desc())

        cluster_rows = list(session.exec(stmt))
        cluster_ids = [c.id for c in cluster_rows if c.id is not None]
        members_map: dict[int, list[Bug]] = defaultdict(list)
        if cluster_ids:
            bugs = list(
                session.exec(select(Bug).where(Bug.cluster_id.in_(cluster_ids)))  # type: ignore[attr-defined]
            )
            for b in bugs:
                session.refresh(b)
                session.expunge(b)
                members_map[b.cluster_id].append(b)
        for c in cluster_rows:
            session.refresh(c)
            session.expunge(c)

    return templates.TemplateResponse(
        request=request,
        name="partials/view_clusters.html",
        context={
            "package": package,
            "clusters": [
                cluster_to_dict(c, members_map.get(c.id or -1, []))  # type: ignore[arg-type]
                for c in cluster_rows
            ],
            "categories": CATEGORIES,
            "selected_category": category or "",
            "sort": sort,
        },
    )


@app.get("/packages/{package}/view/actions", response_class=HTMLResponse)
def view_actions(request: Request, package: str) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="partials/view_actions.html",
        context={"package": package},
    )


# ---- Add package endpoint ---------------------------------------------------


def _acquire_stage_lock(package: str, stage: str):
    """Take the (package, stage) run lock or raise 409."""
    from blinker.models.run_lock import acquire_lock

    with session_scope() as session:
        lock = acquire_lock(session, package, stage, owner=f"web:{os.getpid()}")
        if lock is not None:
            # Detach with attributes loaded so the lock survives session close
            # (session.commit expires objects by default).
            session.expunge(lock)
    if lock is None:
        raise HTTPException(
            status_code=409,
            detail=f"A {stage} run is already active for package '{package}'",
        )
    return lock


def _release_stage_lock(lock) -> None:
    from blinker.models.run_lock import release_lock

    try:
        with session_scope() as session:
            release_lock(session, lock)
    except Exception:  # noqa: BLE001 — releasing a lock must never crash a run
        log.warning("failed to release run lock %s", lock, exc_info=True)


def _run_started_headers(run_id: int, package: str, stage: str) -> dict[str, str]:
    """HX-Trigger payload that connects the browser to the run's SSE stream."""
    return {
        "HX-Trigger": json.dumps({
            "blinker:runStarted": {
                "runId": run_id,
                "stage": stage,
                "streamUrl": f"/api/packages/{package}/runs/{run_id}/stream",
            }
        })
    }


@app.post("/packages/add", status_code=303)
def add_package(
    package_name: str = Form(default=""),
    upstream_repo: str | None = Form(default=None),
    limit: int = Form(default=100),
) -> RedirectResponse:
    from blinker.api.runs import get_registry
    from blinker.runs import create_run

    try:
        package = validate_package_name(package_name)
        repo = validate_upstream_repo(upstream_repo)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    limit = max(1, min(limit, 10_000))

    # Register as a tracked package (idempotent) so the daemon and the index
    # page know about it even before the first bug lands.
    with session_scope() as session:
        tracked = session.exec(
            select(TrackedPackage).where(TrackedPackage.name == package)
        ).first()
        if tracked is None:
            session.add(TrackedPackage(name=package, upstream_repo=repo))
        elif repo and not tracked.upstream_repo:
            tracked.upstream_repo = repo
            session.add(tracked)

    lock = _acquire_stage_lock(package, "fetch")

    settings = get_settings()
    from blinker.sources.github import GitHubSource
    from blinker.sources.launchpad import LaunchpadSource

    sources: list = [
        LaunchpadSource(
            consumer_key=settings.launchpad_consumer_key,
            access_token=settings.launchpad_access_token,
        )
    ]
    if repo:
        sources.append(GitHubSource(token=settings.github_token, fetch_workers=4))

    # Create one PipelineRun per source up front so the response can point at
    # a real run id for progress streaming.
    run_ids = [
        create_run(
            package, "fetch", source=src.source.value,
            upstream_repo=repo, trigger="web",
        )
        for src in sources
    ]

    def _do_fetch() -> None:
        from blinker.cli import _fetch_source

        try:
            for src, rid in zip(sources, run_ids, strict=True):
                try:
                    _fetch_source(
                        src,
                        package=package,
                        upstream_repo=repo,
                        limit=limit,
                        trigger="web",
                        run_id=rid,
                    )
                except Exception:
                    log.exception("web fetch failed for %s via %s", package, src.source.value)
        finally:
            _release_stage_lock(lock)

    registry = get_registry()
    registry.submit(run_ids[0], "fetch", package, _do_fetch)
    return RedirectResponse(url=f"/packages/{package}", status_code=303)


@app.get("/packages/{package}/bugs/{bug_id}", response_class=HTMLResponse)
def bug_detail_page(request: Request, package: str, bug_id: int) -> HTMLResponse:
    with session_scope() as session:
        bug = session.exec(
            select(Bug).where(Bug.id == bug_id, Bug.package == package)
        ).first()
        if bug is None:
            raise HTTPException(status_code=404, detail="Bug not found")
        bug_dict = bug_to_dict(bug)

        verdicts = list(
            session.exec(
                select(PairVerdict).where(
                    (PairVerdict.bug_a_id == bug_id) | (PairVerdict.bug_b_id == bug_id)
                )
            )
        )
        verdict_dicts = []
        for v in verdicts:
            other_id = v.bug_a_id if v.bug_b_id == bug_id else v.bug_b_id
            other_bug = session.get(Bug, other_id)
            verdict_dicts.append({
                **verdict_to_dict(v),
                "other_bug_id": other_id,
                "other_bug_title": other_bug.title if other_bug else "Unknown",
            })

        actions = list(
            session.exec(
                select(SuggestedAction).where(
                    SuggestedAction.package == package,
                    SuggestedAction.bug_id == bug_id,
                )
            )
        )
        action_dicts = [action_to_dict(a) for a in actions]

        cluster_id = bug.cluster_id

    return templates.TemplateResponse(
        request=request,
        name="package/bug_detail.html",
        context={
            "package": package,
            "bug": bug_dict,
            "verdicts": verdict_dicts,
            "actions": action_dicts,
            "cluster_id": cluster_id,
            "active_tab": "bugs",
        },
    )


@app.get("/packages/{package}/clusters/{cluster_id}", response_class=HTMLResponse)
def cluster_detail_page(request: Request, package: str, cluster_id: int) -> HTMLResponse:
    with session_scope() as session:
        cluster = session.get(Cluster, cluster_id)
        if cluster is None or cluster.package != package:
            raise HTTPException(status_code=404, detail="Cluster not found")
        session.refresh(cluster)
        session.expunge(cluster)

        members = list(
            session.exec(select(Bug).where(Bug.cluster_id == cluster_id))  # type: ignore[arg-type]
        )
        for b in members:
            session.refresh(b)
            session.expunge(b)

        memberships = list(
            session.exec(
                select(ClusterMembership).where(  # type: ignore[arg-type]
                    ClusterMembership.cluster_id == cluster_id
                )
            )
        )
        for m in memberships:
            session.refresh(m)
            session.expunge(m)

        categorizations = list(
            session.exec(
                select(Categorization).where(  # type: ignore[arg-type]
                    Categorization.target_type == "cluster",
                    Categorization.target_id == cluster_id,
                ).order_by(Categorization.created_at.desc())
            )
        )
        for c in categorizations:
            session.refresh(c)
            session.expunge(c)

        actions = list(
            session.exec(
                select(SuggestedAction).where(  # type: ignore[arg-type]
                    SuggestedAction.package == package,
                    SuggestedAction.cluster_id == cluster_id,
                )
            )
        )
        for a in actions:
            session.refresh(a)
            session.expunge(a)

        # Verdict pairs within this cluster.
        member_ids = [b.id for b in members if b.id is not None]
        verdicts: list[PairVerdict] = []
        if len(member_ids) >= 2:
            from sqlalchemy import or_

            conds = []
            for i, a_id in enumerate(member_ids):
                for b_id in member_ids[i + 1 :]:
                    conds.append(
                        (PairVerdict.bug_a_id == a_id) & (PairVerdict.bug_b_id == b_id)
                    )
            if conds:
                for i in range(0, len(conds), 500):
                    chunk = conds[i : i + 500]
                    rows = list(session.exec(select(PairVerdict).where(or_(*chunk))))
                    for v in rows:
                        session.refresh(v)
                        session.expunge(v)
                    verdicts.extend(rows)

    # Build graph data for vis-network.
    bug_map = {b.id: b for b in members}
    nodes = [
        {
            "id": b.id,
            "label": f"#{b.source_id}",
            "title": b.title,
            "source": b.source.value,
            "status": b.status.value,
        }
        for b in members
    ]
    edges = [
        {
            "from": v.bug_a_id,
            "to": v.bug_b_id,
            "confidence": v.confidence,
            "label": f"{v.confidence:.2f}",
            "duplicate": v.duplicate,
        }
        for v in verdicts
        if v.bug_a_id in bug_map and v.bug_b_id in bug_map
    ]

    cluster_dict = cluster_to_dict(cluster, members, memberships)
    # Sort members by membership confidence in Python — Jinja's sort filter
    # cannot compare None with float (NULL confidences would 500 the page).
    cluster_dict["members"] = sorted(
        cluster_dict["members"],
        key=lambda m: m.get("membership_confidence")  # type: ignore[arg-type]
        if m.get("membership_confidence") is not None  # type: ignore[union-attr]
        else -1.0,
        reverse=True,
    )

    return templates.TemplateResponse(
        request=request,
        name="package/cluster_detail.html",
        context={
            "package": package,
            "cluster": cluster_dict,
            "categorizations": [
                {
                    "category": c.category,
                    "subcategory": c.subcategory,
                    "confidence": c.confidence,
                    "rationale": c.rationale,
                    "created_at": c.created_at.isoformat() if c.created_at else None,
                }
                for c in categorizations
            ],
            "actions": [action_to_dict(a) for a in actions],
            "verdicts": [verdict_to_dict(v) for v in verdicts],
            "graph": {"nodes": nodes, "edges": edges},
            "active_tab": "clusters",
        },
    )


@app.get("/packages/{package}/runs", response_class=HTMLResponse)
def runs_page(request: Request, package: str) -> HTMLResponse:
    all_runs = _runs_for_package(package)
    has_active = any(r.get("status") == "running" for r in all_runs)
    return templates.TemplateResponse(
        request=request,
        name="package/runs.html",
        context={
            "package": package,
            "runs": all_runs[:200],
            "has_active": has_active,
            "active_tab": "runs",
        },
    )


@app.get("/packages/{package}/runs/table", response_class=HTMLResponse)
def runs_table_partial(request: Request, package: str) -> HTMLResponse:
    all_runs = _runs_for_package(package)
    has_active = any(r.get("status") == "running" for r in all_runs)
    return templates.TemplateResponse(
        request=request,
        name="partials/runs_table.html",
        context={"package": package, "runs": all_runs[:200], "has_active": has_active},
    )


@app.get("/packages/{package}/runs/{run_id}", response_class=HTMLResponse)
def run_detail_page(request: Request, package: str, run_id: int) -> HTMLResponse:
    with session_scope() as session:
        run = session.get(PipelineRun, run_id)
        if run is None or run.package != package:
            raise HTTPException(status_code=404, detail="Run not found")
        session.refresh(run)
        session.expunge(run)
    return templates.TemplateResponse(
        request=request,
        name="package/run_detail.html",
        context={
            "package": package,
            "run": pipeline_run_to_dict(run),
            "active_tab": "runs",
        },
    )


@app.get("/packages/{package}/metrics", response_class=HTMLResponse)
def metrics_page(request: Request, package: str) -> HTMLResponse:
    metrics = _compute_metrics(package)
    return templates.TemplateResponse(
        request=request,
        name="package/metrics.html",
        context={"package": package, "metrics": metrics, "active_tab": "metrics"},
    )


# ---- Schedule management -----------------------------------------------------


def _last_success_by_stage(package: str) -> dict[str, str]:
    """Map stage -> ISO timestamp of last successful run for a package."""
    with session_scope() as session:
        rows = session.exec(
            select(PipelineRun.stage, func.max(PipelineRun.started_at))  # type: ignore[arg-type]
            .where(
                PipelineRun.package == package,
                PipelineRun.status == "completed",
            )
            .group_by(PipelineRun.stage)
        ).all()
    return {
        stage: (ts.isoformat() if hasattr(ts, "isoformat") else str(ts))
        for stage, ts in rows
        if stage and ts
    }


@app.get("/packages/{package}/schedule", response_class=HTMLResponse)
def schedule_partial(request: Request, package: str) -> HTMLResponse:
    with session_scope() as session:
        tracked = session.exec(
            select(TrackedPackage).where(TrackedPackage.name == package)
        ).first()
        if tracked is not None:
            session.refresh(tracked)
            session.expunge(tracked)
    return templates.TemplateResponse(
        request=request,
        name="partials/schedule_panel.html",
        context={
            "package": package,
            "tracked": tracked_package_to_dict(tracked) if tracked else None,
            "last_success": _last_success_by_stage(package),
        },
    )


@app.post("/packages/{package}/schedule", response_class=HTMLResponse)
def schedule_update(
    request: Request,
    package: str,
    enabled: str | None = Form(default=None),
    fetch_interval_minutes: int = Form(default=60),
    scan_interval_minutes: int = Form(default=360),
    verify_enabled: str | None = Form(default=None),
    classify_enabled: str | None = Form(default=None),
    actions_enabled: str | None = Form(default=None),
    upstream_repo: str | None = Form(default=None),
) -> HTMLResponse:
    """Update the tracked-package schedule (HTML form post from the panel)."""
    try:
        repo = validate_upstream_repo(upstream_repo)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None

    with session_scope() as session:
        tracked = session.exec(
            select(TrackedPackage).where(TrackedPackage.name == package)
        ).first()
        if tracked is None:
            tracked = TrackedPackage(name=package, upstream_repo=repo)
        # Unchecked checkboxes are omitted from form data → default False.
        tracked.enabled = enabled == "on"
        tracked.fetch_interval_minutes = max(5, fetch_interval_minutes)
        tracked.scan_interval_minutes = max(15, scan_interval_minutes)
        tracked.verify_enabled = verify_enabled == "on"
        tracked.classify_enabled = classify_enabled == "on"
        tracked.actions_enabled = actions_enabled == "on"
        if repo:
            tracked.upstream_repo = repo
        tracked.updated_at = datetime.now(timezone.utc)
        session.add(tracked)
        session.flush()
        session.refresh(tracked)
        session.expunge(tracked)

    return templates.TemplateResponse(
        request=request,
        name="partials/schedule_panel.html",
        context={
            "package": package,
            "tracked": tracked_package_to_dict(tracked),
            "last_success": _last_success_by_stage(package),
            "saved": True,
        },
    )


# ---- Status page -------------------------------------------------------------


@app.get("/status", response_class=HTMLResponse)
def status_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="status.html",
        context={"status": _compute_status()},
    )


@app.get("/api/status")
def status_json() -> dict[str, object]:
    return _compute_status()


def _compute_status() -> dict[str, object]:
    """System status: DB, Qdrant, active runs, embedder identity."""
    settings = get_settings()
    status: dict[str, object] = {
        "sqlite_path": str(settings.sqlite_path),
        "log_level": settings.log_level,
        "chat_model": settings.openrouter_chat_model,
        "openrouter_configured": bool(settings.openrouter_api_key),
        "github_configured": bool(settings.github_token),
    }

    # SQLite size.
    try:
        db_path = settings.sqlite_path
        status["sqlite_size_mb"] = (
            round(db_path.stat().st_size / 1024 / 1024, 2) if db_path.exists() else 0
        )
    except OSError:
        status["sqlite_size_mb"] = None

    with session_scope() as session:
        status["total_bugs"] = session.exec(select(func.count(Bug.id))).one()  # type: ignore[arg-type]
        status["total_clusters"] = session.exec(select(func.count(Cluster.id))).one()  # type: ignore[arg-type]
        status["running_runs"] = session.exec(
            select(func.count(PipelineRun.id)).where(PipelineRun.status == "running")  # type: ignore[arg-type]
        ).one()
        status["tracked_packages"] = session.exec(
            select(func.count(TrackedPackage.id))  # type: ignore[arg-type]
        ).one()
        status["enabled_packages"] = session.exec(
            select(func.count(TrackedPackage.id)).where(TrackedPackage.enabled == True)  # type: ignore[arg-type]  # noqa: E712
        ).one()

    # Qdrant reachability + point count.
    try:
        from blinker.embed.qdrant_client import QdrantStore

        store = QdrantStore(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
        try:
            status["qdrant_points"] = store.count()
            status["qdrant_ok"] = True
        finally:
            store.close()
    except Exception as exc:
        status["qdrant_ok"] = False
        status["qdrant_error"] = str(exc)[:200]

    # Embedder identity (no network call — local model name or configured id).
    try:
        if settings.openrouter_embedding_model and settings.openrouter_api_key:
            status["embedder"] = f"openrouter:{settings.openrouter_embedding_model}"
        else:
            status["embedder"] = "local:fastembed (bge-small-en-v1.5)"
    except Exception:  # noqa: BLE001
        status["embedder"] = "unknown"

    return status


# ---- JSON API: health -------------------------------------------------------


@app.get("/health")
def health() -> dict[str, object]:
    """Liveness probe: verifies SQLite is readable."""
    try:
        with session_scope() as session:
            session.exec(select(func.count(Bug.id))).one()  # type: ignore[arg-type]
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"database unavailable: {exc}") from None
    return {"status": "ok"}


# ---- JSON API: bugs ---------------------------------------------------------


@app.get("/api/packages/{package}/bugs")
def list_bugs(
    package: str,
    source: BugSource | None = None,
    status: BugStatus | None = None,
    search: str | None = None,
    page: int | None = Query(default=None, ge=1),
    per_page: int = Query(default=50, ge=1, le=500),
    sort: str = Query(default="updated_at"),
    order: str = Query(default="desc"),
) -> dict[str, object] | list[dict[str, object]]:
    with session_scope() as session:
        stmt = select(Bug).where(Bug.package == package)
        if source:
            stmt = stmt.where(Bug.source == source)
        if status:
            stmt = stmt.where(Bug.status == status)
        if search:
            stmt = stmt.where(Bug.title.contains(search))  # type: ignore[attr-defined]

        sort_col = _sort_column(Bug, sort, _BUG_SORT_COLUMNS, Bug.updated_at)
        if order == "asc":
            stmt = stmt.order_by(sort_col.asc())
        else:
            stmt = stmt.order_by(sort_col.desc())

        if page is not None:
            # Paginate in SQL — never materialize the whole table.
            total = session.exec(
                select(func.count()).select_from(stmt.subquery())  # type: ignore[arg-type]
            ).one()
            rows = list(session.exec(stmt.offset((page - 1) * per_page).limit(per_page)))
        else:
            rows = list(session.exec(stmt.limit(10_000)))
        for b in rows:
            session.refresh(b)
            session.expunge(b)

    data = [bug_to_dict(b) for b in rows]
    if page is not None:
        total_pages = (total + per_page - 1) // per_page if per_page > 0 else 0
        return {
            "data": data,
            "total": total,
            "page": page,
            "per_page": per_page,
            "total_pages": total_pages,
        }
    return data


@app.get("/api/packages/{package}/bugs/{bug_id}")
def get_bug(package: str, bug_id: int) -> dict[str, object]:
    with session_scope() as session:
        bug = session.exec(
            select(Bug).where(Bug.id == bug_id, Bug.package == package)
        ).first()
        if bug is None:
            raise HTTPException(status_code=404, detail="Bug not found")
        bug_dict = bug_to_dict(bug)

        verdicts = list(
            session.exec(
                select(PairVerdict).where(
                    (PairVerdict.bug_a_id == bug_id) | (PairVerdict.bug_b_id == bug_id)
                )
            )
        )
        verdict_dicts = [verdict_to_dict(v) for v in verdicts]

        actions = list(
            session.exec(
                select(SuggestedAction).where(
                    SuggestedAction.package == package,
                    SuggestedAction.bug_id == bug_id,
                )
            )
        )
        action_dicts = [action_to_dict(a) for a in actions]

    return {
        **bug_dict,
        "verdicts": verdict_dicts,
        "actions": action_dicts,
    }


# ---- JSON API: clusters -----------------------------------------------------


@app.get("/api/packages/{package}/clusters")
def list_clusters(
    package: str,
    category: str | None = None,
    search: str | None = None,
    page: int | None = Query(default=None, ge=1),
    per_page: int = Query(default=50, ge=1, le=500),
    sort: str = Query(default="rank_score"),
    order: str = Query(default="desc"),
) -> dict[str, object] | list[dict[str, object]]:
    with session_scope() as session:
        stmt = select(Cluster).where(Cluster.package == package)
        if category:
            stmt = stmt.where(Cluster.category == category)
        if search:
            # Cluster has no title column; search category/subcategory text.
            stmt = stmt.where(
                (Cluster.category.contains(search))  # type: ignore[attr-defined]
                | (Cluster.subcategory.contains(search))  # type: ignore[attr-defined]
            )

        sort_col = _sort_column(Cluster, sort, _CLUSTER_SORT_COLUMNS, Cluster.rank_score)
        if order == "asc":
            stmt = stmt.order_by(sort_col.asc())
        else:
            stmt = stmt.order_by(sort_col.desc())

        cluster_rows = list(session.exec(stmt.limit(10_000)))
        cluster_ids = [c.id for c in cluster_rows if c.id is not None]
        members_map: dict[int, list[Bug]] = defaultdict(list)
        if cluster_ids:
            bugs = list(
                session.exec(select(Bug).where(Bug.cluster_id.in_(cluster_ids)))  # type: ignore[attr-defined]
            )
            for b in bugs:
                session.refresh(b)
                session.expunge(b)
                members_map[b.cluster_id].append(b)
        for c in cluster_rows:
            session.refresh(c)
            session.expunge(c)

    data = [
        cluster_to_dict(c, members_map.get(c.id or -1, []))  # type: ignore[arg-type]
        for c in cluster_rows
    ]
    return _paginate(data, page, per_page)  # type: ignore[return-value]


@app.get("/api/packages/{package}/clusters/{cluster_id}")
def get_cluster(package: str, cluster_id: int) -> dict[str, object]:
    with session_scope() as session:
        cluster = session.get(Cluster, cluster_id)
        if cluster is None or cluster.package != package:
            raise HTTPException(status_code=404, detail="Cluster not found")
        session.refresh(cluster)
        session.expunge(cluster)

        members = list(
            session.exec(select(Bug).where(Bug.cluster_id == cluster_id))  # type: ignore[arg-type]
        )
        for b in members:
            session.refresh(b)
            session.expunge(b)

        memberships = list(
            session.exec(
                select(ClusterMembership).where(  # type: ignore[arg-type]
                    ClusterMembership.cluster_id == cluster_id
                )
            )
        )
        for m in memberships:
            session.refresh(m)
            session.expunge(m)

        actions = list(
            session.exec(
                select(SuggestedAction).where(  # type: ignore[arg-type]
                    SuggestedAction.package == package,
                    SuggestedAction.cluster_id == cluster_id,
                )
            )
        )
        for a in actions:
            session.refresh(a)
            session.expunge(a)

    return {
        **cluster_to_dict(cluster, members, memberships),
        "actions": [action_to_dict(a) for a in actions],
    }


# ---- JSON API: actions ------------------------------------------------------


@app.get("/api/packages/{package}/actions")
def list_actions(
    package: str,
    status: ActionStatus | None = None,
    priority: str | None = None,
    action_type: str | None = None,
    page: int | None = Query(default=None, ge=1),
    per_page: int = Query(default=50, ge=1, le=500),
) -> dict[str, object] | list[dict[str, object]]:
    with session_scope() as session:
        stmt = select(SuggestedAction).where(SuggestedAction.package == package)
        if status:
            stmt = stmt.where(SuggestedAction.status == status)
        if priority:
            stmt = stmt.where(SuggestedAction.priority == priority)
        if action_type:
            stmt = stmt.where(SuggestedAction.action_type == action_type)
        stmt = stmt.order_by(
            SuggestedAction.priority.desc(),
            SuggestedAction.confidence.desc(),
        )
        rows = list(session.exec(stmt))
        for a in rows:
            session.refresh(a)
            session.expunge(a)

    data = [action_to_dict(a) for a in rows]
    return _paginate(data, page, per_page)  # type: ignore[return-value]


@app.get("/api/packages/{package}/actions/{action_id}")
def get_action(package: str, action_id: int) -> dict[str, object]:
    with session_scope() as session:
        action = session.exec(
            select(SuggestedAction).where(
                SuggestedAction.id == action_id,
                SuggestedAction.package == package,
            )
        ).first()
        if action is None:
            raise HTTPException(status_code=404, detail="Action not found")
        session.refresh(action)
        session.expunge(action)
    return action_to_dict(action)


@app.patch("/api/packages/{package}/actions/{action_id}")
def update_action(
    package: str, action_id: int, update: ActionStatusUpdate, response: Response
) -> dict[str, object]:
    with session_scope() as session:
        action = session.exec(
            select(SuggestedAction).where(
                SuggestedAction.id == action_id,
                SuggestedAction.package == package,
            )
        ).first()
        if action is None:
            raise HTTPException(status_code=404, detail="Action not found")
        action.status = update.status
        session.add(action)
        session.flush()
        session.refresh(action)
        session.expunge(action)
    # Tell the actions table (and any other listener) to reload.
    response.headers["HX-Trigger"] = json.dumps({
        "blinker:actionsChanged": {"actionId": action_id, "status": update.status.value}
    })
    return action_to_dict(action)


# ---- JSON API: report -------------------------------------------------------


@app.get("/api/packages/{package}/report")
def package_report(package: str) -> dict[str, object]:
    with session_scope() as session:
        bugs = list(session.exec(select(Bug).where(Bug.package == package)))
        for b in bugs:
            session.refresh(b)
            session.expunge(b)
        clusters = list(
            session.exec(
                select(Cluster)
                .where(Cluster.package == package)
                .order_by(Cluster.rank_score.desc())
            )
        )
        for c in clusters:
            session.refresh(c)
            session.expunge(c)
        pending_actions = list(
            session.exec(
                select(SuggestedAction)
                .where(SuggestedAction.package == package)
                .where(SuggestedAction.status == ActionStatus.PENDING)
                .order_by(SuggestedAction.priority.desc())
                .limit(5)
            )
        )
        for a in pending_actions:
            session.refresh(a)
            session.expunge(a)

    by_source: dict[str, int] = defaultdict(int)
    by_status: dict[str, int] = defaultdict(int)
    for b in bugs:
        by_source[b.source.value] += 1
        by_status[b.status.value] += 1

    return {
        "package": package,
        "total_bugs": len(bugs),
        "total_clusters": len(clusters),
        "by_source": dict(by_source),
        "by_status": dict(by_status),
        "top_clusters": [
            {
                "id": c.id,
                "member_count": c.member_count,
                "category": c.category,
                "subcategory": c.subcategory,
                "rank_score": c.rank_score,
            }
            for c in clusters[:10]
        ],
        "top_actions": [action_to_dict(a) for a in pending_actions],
    }


# ---- JSON API: verdicts -----------------------------------------------------


@app.get("/api/packages/{package}/verdicts")
def list_verdicts(
    package: str,
    duplicate: bool | None = None,
    page: int | None = Query(default=None, ge=1),
    per_page: int = Query(default=50, ge=1, le=500),
) -> dict[str, object] | list[dict[str, object]]:
    with session_scope() as session:
        # Get bug IDs for this package.
        bug_ids = set(
            session.exec(select(Bug.id).where(Bug.package == package))  # type: ignore[arg-type]
        )
        if not bug_ids:
            return _paginate([], page, per_page)  # type: ignore[return-value]

        stmt = select(PairVerdict).where(
            PairVerdict.bug_a_id.in_(list(bug_ids)),  # type: ignore[attr-defined]
            PairVerdict.bug_b_id.in_(list(bug_ids)),  # type: ignore[attr-defined]
        )
        if duplicate is not None:
            stmt = stmt.where(PairVerdict.duplicate == duplicate)
        stmt = stmt.order_by(PairVerdict.verified_at.desc())

        rows = list(session.exec(stmt))
        for v in rows:
            session.refresh(v)
            session.expunge(v)

    data = [verdict_to_dict(v) for v in rows]
    return _paginate(data, page, per_page)  # type: ignore[return-value]


# ---- JSON API: runs ---------------------------------------------------------


@app.get("/api/packages/{package}/runs")
def list_runs(package: str) -> list[dict[str, object]]:
    return _runs_for_package(package)


def _runs_for_package(package: str) -> list[dict[str, object]]:
    """Unified run history: pipeline_runs (new) + legacy fetch/dedup runs."""
    with session_scope() as session:
        pipeline_runs = list(
            session.exec(
                select(PipelineRun).where(  # type: ignore[arg-type]
                    PipelineRun.package == package
                ).order_by(PipelineRun.started_at.desc())
            )
        )
        for r in pipeline_runs:
            session.refresh(r)
            session.expunge(r)

        fetch_runs = list(
            session.exec(
                select(FetchRun).where(  # type: ignore[arg-type]
                    FetchRun.package == package
                ).order_by(FetchRun.started_at.desc())
            )
        )
        for r in fetch_runs:
            session.refresh(r)
            session.expunge(r)

        dedup_runs = list(
            session.exec(
                select(DedupRun).where(  # type: ignore[arg-type]
                    DedupRun.package == package
                ).order_by(DedupRun.started_at.desc())
            )
        )
        for r in dedup_runs:
            session.refresh(r)
            session.expunge(r)

    all_runs = (
        [pipeline_run_to_dict(r) for r in pipeline_runs]
        + [fetch_run_to_dict(r) for r in fetch_runs]
        + [dedup_run_to_dict(r) for r in dedup_runs]
    )
    all_runs.sort(key=lambda r: r.get("started_at") or "", reverse=True)
    return all_runs


@app.get("/api/packages/{package}/runs/{run_id}")
def get_run(package: str, run_id: int) -> dict[str, object]:
    with session_scope() as session:
        run = session.get(PipelineRun, run_id)
        if run is not None and run.package == package:
            session.refresh(run)
            session.expunge(run)
            return pipeline_run_to_dict(run)
    raise HTTPException(status_code=404, detail="Run not found")


@app.get("/api/active-runs")
def active_runs() -> dict[str, object]:
    """Runs currently in flight (DB truth) + in-process registry depth."""
    from blinker.api.runs import get_registry

    with session_scope() as session:
        rows = list(
            session.exec(
                select(PipelineRun).where(PipelineRun.status == "running")  # type: ignore[arg-type]
            )
        )
        for r in rows:
            session.refresh(r)
            session.expunge(r)
    active = get_registry().list_active()
    return {
        "running": [pipeline_run_to_dict(r) for r in rows],
        "count": len(rows),
        "executor_active": len(active),
    }


@app.get("/api/active-runs/badge", response_class=HTMLResponse)
def active_runs_badge() -> HTMLResponse:
    """Tiny nav pill showing the number of in-flight runs (empty when idle)."""
    with session_scope() as session:
        count = session.exec(
            select(func.count(PipelineRun.id)).where(  # type: ignore[arg-type]
                PipelineRun.status == "running"
            )
        ).one()
    if not count:
        return HTMLResponse("")
    return HTMLResponse(
        f'<span class="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full '
        f'bg-blue-500/15 border border-blue-500/40 text-blue-300 text-[10px] font-medium">'
        f'<span class="inline-block w-1.5 h-1.5 rounded-full bg-blue-400 animate-pulse"></span>'
        f"{count} run{'s' if count != 1 else ''} active</span>"
    )


# ---- JSON API: metrics ------------------------------------------------------


def _compute_metrics(package: str) -> dict[str, object]:
    with session_scope() as session:
        total_bugs = session.exec(
            select(func.count(Bug.id)).where(Bug.package == package)  # type: ignore[arg-type]
        ).one()
        embedded = session.exec(
            select(func.count(Bug.id)).where(  # type: ignore[arg-type]
                Bug.package == package, Bug.embedding_id.is_not(None)  # type: ignore[attr-defined]
            )
        ).one()
        total_clusters = session.exec(
            select(func.count(Cluster.id)).where(Cluster.package == package)  # type: ignore[arg-type]
        ).one()
        # Verdict stats scoped to this package's bugs (not global).
        pkg_bug_ids = select(Bug.id).where(Bug.package == package)
        total_verdicts = session.exec(
            select(func.count(PairVerdict.id)).where(  # type: ignore[arg-type]
                PairVerdict.bug_a_id.in_(pkg_bug_ids),  # type: ignore[attr-defined]
                PairVerdict.bug_b_id.in_(pkg_bug_ids),  # type: ignore[attr-defined]
            )
        ).one()
        dup_verdicts = session.exec(
            select(func.count(PairVerdict.id)).where(  # type: ignore[arg-type]
                PairVerdict.duplicate == True,  # noqa: E712
                PairVerdict.bug_a_id.in_(pkg_bug_ids),  # type: ignore[attr-defined]
                PairVerdict.bug_b_id.in_(pkg_bug_ids),  # type: ignore[attr-defined]
            )
        ).one()
        total_actions = session.exec(
            select(func.count(SuggestedAction.id)).where(  # type: ignore[arg-type]
                SuggestedAction.package == package
            )
        ).one()
        pending_actions = session.exec(
            select(func.count(SuggestedAction.id)).where(  # type: ignore[arg-type]
                SuggestedAction.package == package,
                SuggestedAction.status == ActionStatus.PENDING,
            )
        ).one()

        # Cluster stats.
        cluster_sizes = session.exec(
            select(Cluster.member_count).where(Cluster.package == package)  # type: ignore[arg-type]
        ).all()
        avg_size = sum(cluster_sizes) / len(cluster_sizes) if cluster_sizes else 0
        max_size = max(cluster_sizes) if cluster_sizes else 0
        singletons = sum(1 for s in cluster_sizes if s <= 1)

        # Rank scores.
        rank_scores = session.exec(
            select(Cluster.rank_score).where(Cluster.package == package)  # type: ignore[arg-type]
        ).all()
        avg_rank = sum(rank_scores) / len(rank_scores) if rank_scores else 0

        # Category distribution.
        cat_rows = session.exec(
            select(Cluster.category, func.count(Cluster.id))  # type: ignore[arg-type]
            .where(Cluster.package == package, Cluster.category.is_not(None))  # type: ignore[attr-defined]
            .group_by(Cluster.category)
        ).all()

        # Action breakdown.
        action_by_type: dict[str, int] = defaultdict(int)
        action_rows = session.exec(
            select(SuggestedAction.action_type, func.count(SuggestedAction.id))  # type: ignore[arg-type]
            .where(SuggestedAction.package == package)
            .group_by(SuggestedAction.action_type)
        ).all()
        for at, cnt in action_rows:
            action_by_type[str(at)] = cnt

        # Thresholds.
        thresholds = session.exec(
            select(PackageThresholds).where(PackageThresholds.package == package)
        ).first()
        if thresholds:
            session.refresh(thresholds)
            session.expunge(thresholds)

    return {
        "total_bugs": total_bugs,
        "embedded_bugs": embedded,
        "embedding_coverage": (embedded / total_bugs * 100) if total_bugs else 0,
        "total_clusters": total_clusters,
        "cluster_stats": {
            "avg_size": round(avg_size, 2),
            "max_size": max_size,
            "singletons": singletons,
            "avg_rank": round(avg_rank, 2),
            "by_category": dict(cat_rows),
        },
        "verdict_stats": {
            "total": total_verdicts,
            "duplicates": dup_verdicts,
            "non_duplicates": total_verdicts - dup_verdicts,
        },
        "action_stats": {
            "total": total_actions,
            "pending": pending_actions,
            "by_type": dict(action_by_type),
        },
        "thresholds": thresholds_to_dict(thresholds) if thresholds else None,
    }


@app.get("/api/packages/{package}/metrics")
def get_metrics(package: str) -> dict[str, object]:
    return _compute_metrics(package)


# ---- JSON API: charts -------------------------------------------------------


@app.get("/api/packages/{package}/charts")
def get_charts(package: str) -> dict[str, object]:
    with session_scope() as session:
        by_source = dict(
            session.exec(
                select(Bug.source, func.count(Bug.id))  # type: ignore[arg-type]
                .where(Bug.package == package)
                .group_by(Bug.source)
            ).all()
        )
        by_status = dict(
            session.exec(
                select(Bug.status, func.count(Bug.id))  # type: ignore[arg-type]
                .where(Bug.package == package)
                .group_by(Bug.status)
            ).all()
        )
        cat_rows = session.exec(
            select(Cluster.category, func.count(Cluster.id))  # type: ignore[arg-type]
            .where(Cluster.package == package, Cluster.category.is_not(None))  # type: ignore[attr-defined]
            .group_by(Cluster.category)
        ).all()
        rank_scores = session.exec(
            select(Cluster.rank_score).where(Cluster.package == package)  # type: ignore[arg-type]
        ).all()
        action_rows = session.exec(
            select(SuggestedAction.action_type, func.count(SuggestedAction.id))  # type: ignore[arg-type]
            .where(SuggestedAction.package == package)
            .group_by(SuggestedAction.action_type)
        ).all()

    # Rank distribution buckets.
    buckets: dict[str, int] = defaultdict(int)
    for s in rank_scores:
        bucket = f"{int(s // 10) * 10}-{int(s // 10) * 10 + 9}"
        buckets[bucket] += 1

    return {
        "bugs_by_source": {str(k): v for k, v in by_source.items()},
        "bugs_by_status": {str(k): v for k, v in by_status.items()},
        "clusters_by_category": {str(k or "Uncategorized"): v for k, v in cat_rows},
        "rank_distribution": dict(buckets),
        "actions_by_type": {str(k): v for k, v in action_rows},
    }


# ---- JSON API: workflow triggers --------------------------------------------


@app.post("/api/packages/{package}/fetch", status_code=202)
def trigger_fetch(package: str, params: FetchParams, response: Response) -> dict[str, object]:
    from blinker.api.runs import get_registry
    from blinker.runs import create_run

    try:
        repo = validate_upstream_repo(params.upstream_repo)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    if repo is None:
        # Fall back to the tracked package's configured upstream repo.
        with session_scope() as session:
            tracked = session.exec(
                select(TrackedPackage).where(TrackedPackage.name == package)
            ).first()
            if tracked is not None:
                repo = tracked.upstream_repo

    lock = _acquire_stage_lock(package, "fetch")

    settings = get_settings()
    from blinker.sources.github import GitHubSource
    from blinker.sources.launchpad import LaunchpadSource

    sources: list = [
        LaunchpadSource(
            consumer_key=settings.launchpad_consumer_key,
            access_token=settings.launchpad_access_token,
        )
    ]
    if repo:
        sources.append(
            GitHubSource(token=settings.github_token, fetch_workers=params.fetch_workers)
        )

    since_dt = None
    if params.since:
        try:
            since_dt = datetime.fromisoformat(params.since)
        except ValueError:
            _release_stage_lock(lock)
            raise HTTPException(
                status_code=400, detail=f"invalid since datetime: {params.since!r}"
            ) from None

    run_ids = [
        create_run(
            package, "fetch", source=src.source.value,
            upstream_repo=repo, trigger="web",
        )
        for src in sources
    ]

    def _do_fetch() -> None:
        from blinker.cli import _fetch_source

        try:
            for src, rid in zip(sources, run_ids, strict=True):
                try:
                    _fetch_source(
                        src,
                        package=package,
                        upstream_repo=repo,
                        since=since_dt,
                        full=params.full,
                        limit=params.limit,
                        trigger="web",
                        run_id=rid,
                    )
                except Exception:
                    log.exception("web fetch failed for %s via %s", package, src.source.value)
        finally:
            _release_stage_lock(lock)

    registry = get_registry()
    registry.submit(run_ids[0], "fetch", package, _do_fetch)
    response.headers.update(_run_started_headers(run_ids[0], package, "fetch"))
    return {"run_id": run_ids[0], "run_ids": run_ids, "status": "running", "type": "fetch"}


def _make_stage_task(run_id: int, lock, fn) -> "callable":
    """Wrap a stage callable: heartbeat + failure recording + lock release."""

    def _run() -> None:
        from blinker.runs import RunHeartbeat, complete_run

        try:
            with RunHeartbeat(run_id):
                fn()
        except Exception as exc:
            # The pipeline helpers usually mark the run failed themselves;
            # this is the backstop for ones that don't.
            complete_run(run_id, "failed", error=str(exc))
            log.exception("background stage run %d failed", run_id)
        finally:
            _release_stage_lock(lock)

    return _run


@app.post("/api/packages/{package}/embed", status_code=202)
def trigger_embed(package: str, params: EmbedParams, response: Response) -> dict[str, object]:
    from blinker.api.runs import get_registry
    from blinker.runs import complete_run, create_run

    lock = _acquire_stage_lock(package, "embed")
    run_id = create_run(package, "embed", trigger="web")

    def _do_embed() -> None:
        from blinker.cli import _embed_bugs

        settings = get_settings()
        embedded = _embed_bugs(settings, package, params.batch, params.force)
        complete_run(run_id, "completed", counters={"bugs_embedded": embedded})

    registry = get_registry()
    registry.submit(run_id, "embed", package, _make_stage_task(run_id, lock, _do_embed))
    response.headers.update(_run_started_headers(run_id, package, "embed"))
    return {"run_id": run_id, "status": "running", "type": "embed"}


@app.post("/api/packages/{package}/dedup", status_code=202)
def trigger_dedup(package: str, params: DedupParams, response: Response) -> dict[str, object]:
    from blinker.api.runs import get_registry
    from blinker.runs import create_run

    stage = params.stage if params.stage in ("scan", "verify", "full", "audit") else "full"
    # All dedup substages share one lock per package — they must not interleave.
    lock = _acquire_stage_lock(package, "dedup")
    recorded_stage = "verify" if stage in ("verify", "full") else stage
    run_id = create_run(
        package,
        recorded_stage,
        source=params.source,
        scope=params.scope,
        trigger="web",
    )

    def _do_dedup() -> None:
        settings = get_settings()

        if stage == "scan":
            from blinker.cli import _run_dedup_scan_only
            _run_dedup_scan_only(
                settings, package, params.scope, params.source,
                params.top_k, params.min_score, params.min_title_similarity,
                params.qdrant_workers, params.no_prefilter, params.no_classifier,
                run_id,
            )
        elif stage == "audit":
            from blinker.cli import _run_dedup_audit
            _run_dedup_audit(
                settings, package, params.sample_clusters, 100,
                params.batch_size, params.llm_workers, params.fix, run_id,
            )
        else:
            from blinker.cli import _run_dedup_pipeline
            _run_dedup_pipeline(
                settings, package, params.scope, params.source, params.dry_run,
                params.top_k, params.min_score, params.batch_size,
                params.min_title_similarity, params.force,
                params.llm_workers, params.qdrant_workers,
                params.no_prefilter, params.no_classifier,
                run_id,
            )

    registry = get_registry()
    registry.submit(run_id, "dedup", package, _make_stage_task(run_id, lock, _do_dedup))
    response.headers.update(_run_started_headers(run_id, package, recorded_stage))
    return {"run_id": run_id, "status": "running", "type": "dedup", "stage": stage}


@app.post("/api/packages/{package}/classify", status_code=202)
def trigger_classify(package: str, params: ClassifyParams, response: Response) -> dict[str, object]:
    from blinker.api.runs import get_registry
    from blinker.runs import complete_run, create_run

    if params.dry_run:
        # True dry-run: count clusters that would be (re)classified. No LLM.
        response.status_code = 200
        with session_scope() as session:
            total = session.exec(
                select(func.count(Cluster.id)).where(  # type: ignore[arg-type]
                    Cluster.package == package
                )
            ).one()
            stale = session.exec(
                select(func.count(Cluster.id)).where(  # type: ignore[arg-type]
                    Cluster.package == package,
                    Cluster.classification_hash.is_(None),  # type: ignore[attr-defined]
                )
            ).one()
        return {
            "status": "completed",
            "clusters": total,
            "never_classified": stale,
            "note": "dry-run: unchanged clusters are skipped without LLM calls",
        }

    lock = _acquire_stage_lock(package, "classify")
    run_id = create_run(package, "classify", trigger="web")

    def _do_classify() -> None:
        from blinker.classify.pipeline import classify_and_rank

        settings = get_settings()
        categorized, skipped = classify_and_rank(settings, package=package)
        complete_run(
            run_id, "completed",
            counters={"categorized": categorized, "skipped": skipped},
        )

    registry = get_registry()
    registry.submit(run_id, "classify", package, _make_stage_task(run_id, lock, _do_classify))
    response.headers.update(_run_started_headers(run_id, package, "classify"))
    return {"run_id": run_id, "status": "running", "type": "classify"}


@app.post("/api/packages/{package}/actions", status_code=202)
def trigger_actions(package: str, params: ActionsParams, response: Response) -> dict[str, object]:
    from blinker.api.runs import get_registry
    from blinker.runs import complete_run, create_run

    if params.dry_run:
        from blinker.actions.pipeline import generate_actions

        response.status_code = 200
        settings = get_settings()
        result = generate_actions(settings, package=package, dry_run=True)
        return {
            "status": "completed",
            "generated": result.generated,
            "candidates": [c.__dict__ for c in result.candidates],
        }

    lock = _acquire_stage_lock(package, "actions")
    run_id = create_run(package, "actions", trigger="web")

    def _do_actions() -> None:
        from blinker.actions.pipeline import generate_actions

        settings = get_settings()
        qdrant_store = None
        if not params.no_qdrant:
            try:
                from blinker.embed.qdrant_client import QdrantStore

                qdrant_store = QdrantStore(
                    url=settings.qdrant_url, api_key=settings.qdrant_api_key
                )
            except Exception:
                log.debug("qdrant unavailable for merge detection", exc_info=True)
        try:
            result = generate_actions(
                settings, package=package, dry_run=False,
                force=params.force, no_llm=params.no_llm,
                qdrant_store=qdrant_store,
            )
        finally:
            if qdrant_store is not None:
                qdrant_store.close()
        complete_run(
            run_id, "completed",
            counters={
                "generated": result.generated,
                "reused": result.reused,
                "superseded": result.superseded,
                "errors": result.errors,
            },
        )

    registry = get_registry()
    registry.submit(run_id, "actions", package, _make_stage_task(run_id, lock, _do_actions))
    response.headers.update(_run_started_headers(run_id, package, "actions"))
    return {"run_id": run_id, "status": "running", "type": "actions"}


# ---- SSE progress streaming -------------------------------------------------


def _render_run_status_html(package: str, data: dict[str, object]) -> str:
    """Render a run-status box as an HTML fragment for SSE swaps."""
    status = str(data.get("status") or "running")
    stage = str(data.get("stage") or data.get("type") or "run")
    counters = data.get("counters") if isinstance(data.get("counters"), dict) else {}
    counter_text = " · ".join(f"{k.replace('_', ' ')}: {v}" for k, v in counters.items())
    error = data.get("error")

    dot = {
        "running": "bg-blue-500 animate-pulse",
        "completed": "bg-green-500",
        "failed": "bg-red-500",
        "interrupted": "bg-yellow-500",
    }.get(status, "bg-gray-500")

    parts = [
        '<div class="flex items-center gap-2 text-xs bg-[#0b0b0d] border border-edge-dark rounded px-3 py-2">',
        f'<span class="inline-block w-2 h-2 rounded-full {dot}"></span>',
        f'<span class="font-medium text-gray-300">{stage}</span>',
        f'<span class="text-gray-500">{status}</span>',
    ]
    if counter_text:
        parts.append(f'<span class="text-gray-600 ml-auto">{counter_text}</span>')
    if error:
        parts.append(f'<span class="text-red-400 truncate ml-auto">{error}</span>')
    parts.append("</div>")
    return "".join(parts)


def _sse_html(event: str, html: str) -> str:
    """Build an SSE frame; every HTML line needs its own ``data:`` prefix."""
    lines = "\n".join(f"data: {line}" for line in html.splitlines())
    return f"event: {event}\n{lines}\n\n"


@app.get("/api/packages/{package}/runs/{run_id}/stream")
async def stream_run(package: str, run_id: int) -> StreamingResponse:
    """Stream run progress as HTML fragments (htmx-ext-sse).

    Emits ``progress`` events until the run reaches a terminal state, then a
    final ``complete`` event (clients use ``sse-close="complete"``).
    """

    async def _event_stream():
        max_iterations = 3600  # 1 hour at 1s polling
        for _ in range(max_iterations):
            with session_scope() as session:
                run = session.get(PipelineRun, run_id)
                if run is not None and run.package != package:
                    run = None
                if run is not None:
                    session.refresh(run)
                    session.expunge(run)

            if run is None:
                yield _sse_html(
                    "complete",
                    _render_run_status_html(
                        package, {"status": "failed", "stage": "run", "error": "run not found"}
                    ),
                )
                return

            data = pipeline_run_to_dict(run)
            status = str(data.get("status") or "running")
            yield _sse_html("progress", _render_run_status_html(package, data))

            if status in ("completed", "failed", "interrupted"):
                yield _sse_html("complete", _render_run_status_html(package, data))
                return

            await asyncio.sleep(1)

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---- Entry point ------------------------------------------------------------


def main() -> None:
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "blinker.api.main:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
        log_level=settings.log_level.lower(),
    )

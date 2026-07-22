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
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Query, Request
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
    thresholds_to_dict,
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

log = logging.getLogger(__name__)

# ---- App setup --------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ARG001
    init_db()
    yield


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

    packages = sorted(
        {
            *(bug_counts.keys() if bug_counts else []),
            *(cluster_counts.keys() if cluster_counts else []),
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
        has_fetch_run = session.exec(
            select(func.count(FetchRun.id)).where(  # type: ignore[arg-type]
                FetchRun.package == package
            )
        ).one() if total_bugs == 0 and total_clusters == 0 else 1

    if total_bugs == 0 and total_clusters == 0 and not has_fetch_run:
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
    source_enum = BugSource(source) if source else None
    status_enum = BugStatus(status) if status else None
    with session_scope() as session:
        stmt = select(Bug).where(Bug.package == package)
        if source_enum:
            stmt = stmt.where(Bug.source == source_enum)
        if status_enum:
            stmt = stmt.where(Bug.status == status_enum)
        if search:
            stmt = stmt.where(Bug.title.contains(search))  # type: ignore[attr-defined]
        sort_col = getattr(Bug, sort, Bug.updated_at)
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
    status_enum = ActionStatus(status) if status else ActionStatus.PENDING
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
        context={"package": package, "actions": [action_to_dict(a) for a in rows]},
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


@app.post("/packages/add", status_code=303)
def add_package(
    package_name: str = Form(default=""),
    upstream_repo: str | None = Form(default=None),
    limit: int = Form(default=100),
) -> RedirectResponse:
    from blinker.api.runs import get_registry
    from blinker.models.fetch_run import FetchRun

    package = package_name.strip()
    if not package:
        raise HTTPException(status_code=400, detail="Package name is required")

    with session_scope() as session:
        run = FetchRun(
            source=BugSource.LAUNCHPAD,
            package=package,
            upstream_repo=upstream_repo,
            status="running",
        )
        session.add(run)
        session.flush()
        run_id = run.id

    registry = get_registry()

    def _do_fetch() -> None:
        from blinker.sources.launchpad import LaunchpadSource
        from blinker.sources.github import GitHubSource

        settings = get_settings()
        sources: list = [LaunchpadSource(
            consumer_key=settings.launchpad_consumer_key,
            access_token=settings.launchpad_access_token,
        )]
        if upstream_repo:
            sources.append(GitHubSource(
                token=settings.github_token,
                fetch_workers=4,
            ))
        for src in sources:
            for raw in src.fetch(package=package, upstream_repo=upstream_repo):
                pass  # Fetching happens via the source adapter
        with session_scope() as session:
            db_run = session.get(FetchRun, run_id)
            if db_run is not None:
                db_run.status = "completed"
                db_run.finished_at = datetime.now(timezone.utc)
                session.add(db_run)

    registry.submit(run_id, "fetch", package, _do_fetch)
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

    return templates.TemplateResponse(
        request=request,
        name="package/cluster_detail.html",
        context={
            "package": package,
            "cluster": cluster_to_dict(cluster, members, memberships),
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
    with session_scope() as session:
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

    all_runs = sorted(
        [fetch_run_to_dict(r) for r in fetch_runs]
        + [dedup_run_to_dict(r) for r in dedup_runs],
        key=lambda r: r.get("started_at") or "",
        reverse=True,
    )

    return templates.TemplateResponse(
        request=request,
        name="package/runs.html",
        context={"package": package, "runs": all_runs, "active_tab": "runs"},
    )


@app.get("/packages/{package}/metrics", response_class=HTMLResponse)
def metrics_page(request: Request, package: str) -> HTMLResponse:
    metrics = _compute_metrics(package)
    return templates.TemplateResponse(
        request=request,
        name="package/metrics.html",
        context={"package": package, "metrics": metrics, "active_tab": "metrics"},
    )


# ---- JSON API: health -------------------------------------------------------


@app.get("/health")
def health() -> dict[str, str]:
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

        sort_col = getattr(Bug, sort, Bug.updated_at)
        if order == "asc":
            stmt = stmt.order_by(sort_col.asc())
        else:
            stmt = stmt.order_by(sort_col.desc())

        rows = list(session.exec(stmt))
        for b in rows:
            session.refresh(b)
            session.expunge(b)

    data = [bug_to_dict(b) for b in rows]
    return _paginate(data, page, per_page)  # type: ignore[return-value]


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
            stmt = stmt.where(Cluster.canonical_bug_id.is_not(None))  # type: ignore[attr-defined]

        sort_col = getattr(Cluster, sort, Cluster.rank_score)
        if order == "asc":
            stmt = stmt.order_by(sort_col.asc())
        else:
            stmt = stmt.order_by(sort_col.desc())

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
    package: str, action_id: int, update: ActionStatusUpdate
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
    with session_scope() as session:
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

    all_runs = [fetch_run_to_dict(r) for r in fetch_runs] + [
        dedup_run_to_dict(r) for r in dedup_runs
    ]
    all_runs.sort(key=lambda r: r.get("started_at") or "", reverse=True)
    return all_runs


@app.get("/api/packages/{package}/runs/{run_id}")
def get_run(package: str, run_id: int) -> dict[str, object]:
    with session_scope() as session:
        # Try DedupRun first, then FetchRun.
        r = session.get(DedupRun, run_id)
        if r is not None:
            session.refresh(r)
            session.expunge(r)
            return dedup_run_to_dict(r)
        r2 = session.get(FetchRun, run_id)
        if r2 is not None:
            session.refresh(r2)
            session.expunge(r2)
            return fetch_run_to_dict(r2)
    raise HTTPException(status_code=404, detail="Run not found")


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
        total_verdicts = session.exec(
            select(func.count(PairVerdict.id))  # type: ignore[arg-type]
        ).one()
        dup_verdicts = session.exec(
            select(func.count(PairVerdict.id)).where(PairVerdict.duplicate == True)  # noqa: E712  # type: ignore[arg-type]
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
def trigger_fetch(package: str, params: FetchParams) -> dict[str, object]:
    from blinker.api.runs import get_registry
    from blinker.models.fetch_run import FetchRun

    with session_scope() as session:
        run = FetchRun(
            source=BugSource.LAUNCHPAD,
            package=package,
            upstream_repo=params.upstream_repo,
            status="running",
        )
        session.add(run)
        session.flush()
        run_id = run.id

    registry = get_registry()

    def _do_fetch() -> None:
        from blinker.sources.launchpad import LaunchpadSource
        from blinker.sources.github import GitHubSource

        settings = get_settings()
        sources: list = [LaunchpadSource(
            consumer_key=settings.launchpad_consumer_key,
            access_token=settings.launchpad_access_token,
        )]
        if params.upstream_repo:
            sources.append(GitHubSource(
                token=settings.github_token,
                fetch_workers=params.fetch_workers,
            ))
        for src in sources:
            for raw in src.fetch(package=package, upstream_repo=params.upstream_repo):
                pass
        with session_scope() as session:
            db_run = session.get(FetchRun, run_id)
            if db_run is not None:
                db_run.status = "completed"
                db_run.finished_at = datetime.now(timezone.utc)
                session.add(db_run)

    registry.submit(run_id, "fetch", package, _do_fetch)
    return {"run_id": run_id, "status": "running", "type": "fetch"}


@app.post("/api/packages/{package}/embed", status_code=202)
def trigger_embed(package: str, params: EmbedParams) -> dict[str, object]:
    from blinker.api.runs import get_registry

    registry = get_registry()

    def _do_embed() -> None:
        from blinker.cli import _embed_bugs

        settings = get_settings()
        _embed_bugs(settings, package, params.batch, params.force)

    state = registry.submit(0, "embed", package, _do_embed)
    return {"run_id": 0, "status": "running", "type": "embed"}


@app.post("/api/packages/{package}/dedup", status_code=202)
def trigger_dedup(package: str, params: DedupParams) -> dict[str, object]:
    from blinker.api.runs import get_registry
    from blinker.models.dedup_run import DedupRun

    stage = params.stage if params.stage in ("scan", "verify", "full", "audit") else "full"

    with session_scope() as session:
        run = DedupRun(
            package=package,
            scope=params.scope,
            source=params.source,
            status="running",
            stage=stage,
        )
        session.add(run)
        session.flush()
        run_id = run.id

    registry = get_registry()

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

    registry.submit(run_id, "dedup", package, _do_dedup)
    return {"run_id": run_id, "status": "running", "type": "dedup", "stage": stage}


@app.post("/api/packages/{package}/classify", status_code=202)
def trigger_classify(package: str, params: ClassifyParams) -> dict[str, object]:
    from blinker.api.runs import get_registry

    if params.dry_run:
        from blinker.classify.pipeline import classify_and_rank
        settings = get_settings()
        categorized, skipped = classify_and_rank(settings, package=package)
        return {"status": "completed", "categorized": categorized, "skipped": skipped}

    registry = get_registry()

    def _do_classify() -> None:
        from blinker.classify.pipeline import classify_and_rank

        settings = get_settings()
        classify_and_rank(settings, package=package)

    state = registry.submit(0, "classify", package, _do_classify)
    return {"run_id": 0, "status": "running", "type": "classify"}


@app.post("/api/packages/{package}/actions", status_code=202)
def trigger_actions(package: str, params: ActionsParams) -> dict[str, object]:
    from blinker.api.runs import get_registry

    if params.dry_run:
        from blinker.actions.pipeline import generate_actions
        settings = get_settings()
        result = generate_actions(settings, package=package, dry_run=True)
        return {
            "status": "completed",
            "generated": result.generated,
            "candidates": [c.__dict__ for c in result.candidates],
        }

    registry = get_registry()

    def _do_actions() -> None:
        from blinker.actions.pipeline import generate_actions

        settings = get_settings()
        generate_actions(settings, package=package, dry_run=False, force=params.force)

    state = registry.submit(0, "actions", package, _do_actions)
    return {"run_id": 0, "status": "running", "type": "actions"}


# ---- SSE progress streaming -------------------------------------------------


@app.get("/api/packages/{package}/runs/{run_id}/stream")
async def stream_run(package: str, run_id: int) -> StreamingResponse:
    async def _event_stream():
        from blinker.api.runs import get_registry

        registry = get_registry()
        max_iterations = 3600  # 1 hour at 1s polling
        for _ in range(max_iterations):
            state = registry.get(run_id)
            if run_id == 0 and state is None:
                # embed/classify/actions runs use run_id 0 — check if done.
                yield _sse_event("complete", {"status": "completed"})
                return

            with session_scope() as session:
                r = session.get(DedupRun, run_id) or session.get(FetchRun, run_id)
                if r is not None:
                    session.refresh(r)
                    data = (
                        dedup_run_to_dict(r) if isinstance(r, DedupRun) else fetch_run_to_dict(r)
                    )
                elif state is not None:
                    data = {"status": "running", "type": state.run_type}
                else:
                    yield _sse_event("complete", {"status": "not_found"})
                    return

            status = data.get("status", "running")
            yield _sse_event("progress", data)

            if status in ("completed", "failed", "interrupted"):
                yield _sse_event("complete", data)
                return

            # Also check if the thread is done.
            if state and state.future is not None and state.future.done():
                yield _sse_event("complete", data)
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


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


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

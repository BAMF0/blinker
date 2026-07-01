"""FastAPI web dashboard + JSON API for blinker."""
from __future__ import annotations

from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlmodel import func, select

from blinker.config import get_settings
from blinker.db import init_db, session_scope
from blinker.models.bug import Bug, BugSource
from blinker.models.cluster import Cluster


@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ARG001
    """Ensure SQLite schema exists before serving requests."""
    init_db()
    yield


app = FastAPI(
    title="blinker",
    description="Centralized bug status for Ubuntu packages",
    version="0.1.0",
    lifespan=lifespan,
)

# Templates live next to this module under web/templates.
_templates_dir = Path(__file__).resolve().parent.parent / "web" / "templates"
templates = Jinja2Templates(directory=str(_templates_dir))

# Static files (CSS/JS) under web/static.
_static_dir = Path(__file__).resolve().parent.parent / "web" / "static"
if _static_dir.is_dir():
    app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    """Landing page listing all packages with data."""
    with session_scope() as session:
        bug_counts = dict(
            session.exec(
                select(Bug.package, func.count(Bug.id)).group_by(Bug.package)  # type: ignore[arg-type]
            ).all()
        )
        cluster_counts = dict(
            session.exec(
                select(Cluster.package, func.count(Cluster.id)).group_by(Cluster.package)  # type: ignore[arg-type]
            ).all()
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


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/packages/{package}/bugs")
def list_bugs(package: str, source: BugSource | None = None) -> list[dict[str, object]]:
    """List bugs for a package as JSON."""
    with session_scope() as session:
        stmt = select(Bug).where(Bug.package == package)
        if source:
            stmt = stmt.where(Bug.source == source)
        stmt = stmt.order_by(Bug.updated_at.desc())
        rows = list(session.exec(stmt))
        for b in rows:
            session.refresh(b)
            session.expunge(b)
    return [_bug_to_dict(b) for b in rows]


@app.get("/api/packages/{package}/clusters")
def list_clusters(package: str) -> list[dict[str, object]]:
    """List duplicate clusters for a package with member details."""
    with session_scope() as session:
        cluster_rows = list(
            session.exec(
                select(Cluster)
                .where(Cluster.package == package)
                .order_by(Cluster.rank_score.desc())
            )
        )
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

    return [
        _cluster_to_dict(c, members_map.get(c.id or -1, []))  # type: ignore[arg-type]
        for c in cluster_rows
    ]


@app.get("/api/packages/{package}/report")
def package_report(package: str) -> dict[str, object]:
    """Aggregate counts + top clusters for a package."""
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
    }


@app.get("/packages/{package}", response_class=HTMLResponse)
def dashboard(request: Request, package: str) -> HTMLResponse:
    """HTML dashboard for a package."""
    with session_scope() as session:
        bugs = list(session.exec(select(Bug).where(Bug.package == package)))
        clusters = list(
            session.exec(
                select(Cluster)
                .where(Cluster.package == package)
                .order_by(Cluster.rank_score.desc())
            )
        )
        for b in bugs:
            session.refresh(b)
            session.expunge(b)
        cluster_ids = [c.id for c in clusters if c.id is not None]
        members_map: dict[int, list[Bug]] = defaultdict(list)
        if cluster_ids:
            member_bugs = list(
                session.exec(select(Bug).where(Bug.cluster_id.in_(cluster_ids)))  # type: ignore[attr-defined]
            )
            for b in member_bugs:
                session.refresh(b)
                session.expunge(b)
                members_map[b.cluster_id].append(b)
        for c in clusters:
            session.refresh(c)
            session.expunge(c)

    if not bugs and not clusters:
        raise HTTPException(status_code=404, detail=f"No data found for package '{package}'")

    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "package": package,
            "bug_count": len(bugs),
            "cluster_count": len(clusters),
            "bugs": [_bug_to_dict(b) for b in bugs],
            "clusters": [
                _cluster_to_dict(c, members_map.get(c.id or -1, []))  # type: ignore[arg-type]
                for c in clusters
            ],
        },
    )


def _bug_to_dict(b: Bug) -> dict[str, object]:
    return {
        "id": b.id,
        "source": b.source.value,
        "source_id": b.source_id,
        "source_url": b.source_url,
        "package": b.package,
        "title": b.title,
        "body": b.body,
        "status": b.status.value,
        "severity": b.severity,
        "labels": b.labels,
        "created_at": _iso(b.created_at),
        "updated_at": _iso(b.updated_at),
        "cluster_id": b.cluster_id,
    }


def _cluster_to_dict(c: Cluster, members: list[Bug]) -> dict[str, object]:
    canonical = next(
        (b for b in members if b.id == c.canonical_bug_id),
        members[0] if members else None,
    )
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
        "members": [_bug_to_dict(b) for b in members],
    }


def _iso(dt: object | None) -> str | None:
    if dt is None:
        return None
    if hasattr(dt, "isoformat"):
        return dt.isoformat()  # type: ignore[return-value]
    return str(dt)


def main() -> None:
    """Entry point for `uvicorn blinker.api.main:app`."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "blinker.api.main:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
        log_level=settings.log_level.lower(),
    )

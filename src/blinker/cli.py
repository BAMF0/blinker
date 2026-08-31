"""blinker command-line interface (Typer)."""
from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from typing import Annotated

import typer
from rich.table import Table

from blinker.config import get_settings
from blinker.ui import get_console, set_quiet

app = typer.Typer(
    name="blinker",
    help="Centralized bug status for Ubuntu packages.",
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode="rich",
    epilog=(
        "[bold]Typical workflow order:[/bold]\n\n"
        "  1. fetch     — pull bugs from Launchpad + GitHub\n\n"
        "  2. embed     — vectorize bugs into Qdrant\n\n"
        "  3. dedup     — find + verify duplicates, then cluster (scan / verify / audit)\n\n"
        "  4. classify  — categorize + rank clusters\n\n"
        "  5. actions   — generate suggested actions\n\n"
        "  6. report    — print a summary, or 'serve' for the web dashboard\n\n"
        "Run 'blinker daemon' to automate steps 1-5 on a schedule. "
        "See 'blinker <command> --help' for per-command options."
    ),
)
console = get_console()
log = logging.getLogger("blinker")


def _configure_logging(level: str) -> None:
    from blinker.logs import configure_logging

    configure_logging(level, get_settings().log_format)


@app.callback()
def _root(
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Debug logging")] = False,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="Suppress progress bars and reduce logging")] = False,
) -> None:
    settings = get_settings()
    set_quiet(quiet)
    if quiet:
        _configure_logging("WARNING")
    else:
        _configure_logging("DEBUG" if verbose else settings.log_level)


def _resolve_sources(
    package: str | None,
    upstream_repo: str | None,
    fetch_workers: int = 4,
) -> list["BugSource"]:
    """Build source adapters enabled for this run based on provided scope."""
    from blinker.sources.base import BugSource
    from blinker.sources.github import GitHubSource
    from blinker.sources.launchpad import LaunchpadSource

    sources: list[BugSource] = []
    settings = get_settings()

    if package:
        sources.append(
            LaunchpadSource(
                consumer_key=settings.launchpad_consumer_key,
                access_token=settings.launchpad_access_token,
            )
        )

    if upstream_repo:
        sources.append(
            GitHubSource(
                token=settings.github_token,
                fetch_workers=fetch_workers,
            )
        )

    return sources


def _last_successful_fetch(
    session: "Session",
    source: "BugSource",
    package: str | None,
    upstream_repo: str | None,
) -> datetime | None:
    """Return the started_at of the most recent completed fetch for this scope.

    Considers both the legacy ``fetch_runs`` table and the unified
    ``pipeline_runs`` table so the incremental cursor survives the migration.
    """
    from blinker.models.fetch_run import FetchRun
    from blinker.models.pipeline_run import PipelineRun
    from sqlmodel import select

    started: list[datetime] = []

    stmt = (
        select(FetchRun)
        .where(FetchRun.source == source.source, FetchRun.status == "completed")
        .order_by(FetchRun.started_at.desc())
        .limit(1)
    )
    if package:
        stmt = stmt.where(FetchRun.package == package)
    if upstream_repo:
        stmt = stmt.where(FetchRun.upstream_repo == upstream_repo)
    run = session.exec(stmt).first()
    if run and run.started_at:
        started.append(run.started_at)

    p_stmt = (
        select(PipelineRun)
        .where(
            PipelineRun.stage == "fetch",
            PipelineRun.source == source.source.value,
            PipelineRun.status == "completed",
        )
        .order_by(PipelineRun.started_at.desc())
        .limit(1)
    )
    if package:
        p_stmt = p_stmt.where(PipelineRun.package == package)
    if upstream_repo:
        p_stmt = p_stmt.where(PipelineRun.upstream_repo == upstream_repo)
    p_run = session.exec(p_stmt).first()
    if p_run and p_run.started_at:
        started.append(p_run.started_at)

    return max(started) if started else None


def _dt_aware(value: datetime) -> datetime:
    """Return timezone-aware datetime, treating naive values as UTC."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


@app.command(rich_help_panel="Workflow")
def fetch(
    package: Annotated[
        str | None,
        typer.Option("--package", "-p", help="Ubuntu source package name (Launchpad)"),
    ] = None,
    upstream_repo: Annotated[
        str | None,
        typer.Option(
            "--upstream-repo", "-r",
            help="Upstream GitHub repo as 'owner/name'",
        ),
    ] = None,
    since: Annotated[
        str | None,
        typer.Option("--since", help="ISO datetime; only bugs updated after this (GitHub)"),
    ] = None,
    full: Annotated[
        bool,
        typer.Option("--full", help="Full snapshot: do not restrict by last fetch time"),
    ] = False,
    limit: Annotated[
        int | None,
        typer.Option("--limit", "-n", help="Maximum number of bugs to fetch per source"),
    ] = None,
    fetch_workers: Annotated[
        int,
        typer.Option("--fetch-workers", help="Concurrent GitHub page fetches"),
    ] = 4,
    upsert_batch_size: Annotated[
        int,
        typer.Option("--upsert-batch-size", help="Bugs per SQLite transaction"),
    ] = 100,
) -> None:
    """Fetch bugs from configured sources and persist to SQLite.

    By default this is incremental for GitHub (uses last successful fetch time
    as `since`). Launchpad fetches the complete bug list but only writes rows
    whose content actually changed, so subsequent runs are cheap.

    New or changed rows have their Qdrant embedding invalidated so the next
    `blinker embed` processes only what changed.
    """
    from blinker.db import init_db, session_scope

    if not package and not upstream_repo:
        console.print("[red]Provide --package and/or --upstream-repo[/red]")
        raise typer.Exit(code=2)

    init_db()
    since_dt = datetime.fromisoformat(since) if since else None
    sources = _resolve_sources(package, upstream_repo, fetch_workers=fetch_workers)
    if not sources:
        console.print("[yellow]No sources configured for the given scope.[/yellow]")
        raise typer.Exit(code=2)

    # Auto-register the package for daemon scheduling (if it isn't already),
    # so `blinker fetch -p foo` followed by `blinker daemon` does the obvious
    # thing. Existing schedule config is preserved.
    if package:
        from blinker.models.tracked_package import TrackedPackage
        from sqlmodel import select

        with session_scope() as session:
            tracked = session.exec(
                select(TrackedPackage).where(TrackedPackage.name == package)
            ).first()
            if tracked is None:
                session.add(TrackedPackage(name=package, upstream_repo=upstream_repo))
            elif upstream_repo and not tracked.upstream_repo:
                tracked.upstream_repo = upstream_repo
                session.add(tracked)

    failures = 0
    for source in sources:
        try:
            _fetch_source(
                source,
                package=package,
                upstream_repo=upstream_repo,
                since=since_dt,
                full=full,
                limit=limit,
                upsert_batch_size=upsert_batch_size,
                trigger="cli",
            )
        except Exception:
            # One flaky source must not starve the other.
            failures += 1
    if failures:
        raise typer.Exit(code=1)


def _fetch_source(
    source: "BugSource",
    package: str | None,
    upstream_repo: str | None,
    since: datetime | None = None,
    full: bool = False,
    limit: int | None = None,
    upsert_batch_size: int = 100,
    trigger: str = "cli",
    run_id: int | None = None,
) -> dict[str, int]:
    """Fetch bugs from one source and persist them. Reusable by CLI/web/daemon.

    Creates a ``pipeline_runs`` row (stage=fetch) unless ``run_id`` is given,
    commits per batch, and marks the run failed on error. Raises on failure —
    callers decide how to surface it (typer.Exit for CLI, error state for
    web/daemon).

    Returns a counters dict: fetched/created/updated/changed/skipped_unchanged.
    """
    session_scope = _import_session_scope()
    from blinker.models.bug import Bug, BugSource, BugStatus
    from blinker.runs import RunHeartbeat, complete_run, create_run
    from blinker.sources.normalize import upsert_bug
    from sqlmodel import select, update

    source_name = source.source.value
    if run_id is None:
        run_id = create_run(
            package,
            "fetch",
            source=source_name,
            upstream_repo=upstream_repo,
            trigger=trigger,
        )

    fetched = created = updated = changed = skipped_unchanged = reconciled_closed = 0
    try:
        from itertools import islice

        from blinker.ui import make_progress
        from rich.progress import SpinnerColumn, TextColumn

        # For GitHub, default `since` to last successful fetch unless overridden.
        # For Launchpad this value is passed through but currently ignored by the
        # adapter (it re-fetches everything and lets content_hash dedup).
        effective_since = since
        if not full and effective_since is None:
            with session_scope() as session:
                effective_since = _last_successful_fetch(
                    session, source, package, upstream_repo
                )
            if effective_since and source_name == "github":
                console.print(
                    f"  [{source_name}] incremental since {effective_since.isoformat()}"
                )

        # Pre-load existing GitHub bugs so we can skip unchanged ones quickly.
        known_bugs: dict[str, Bug] = {}
        if source_name == "github" and upstream_repo:
            with session_scope() as session:
                rows = list(
                    session.exec(
                        select(Bug).where(
                            Bug.source == "github",
                            Bug.upstream_repo == upstream_repo,
                        )
                    )
                )
                for b in rows:
                    session.refresh(b)
                    session.expunge(b)
                    known_bugs[b.source_id] = b

        def _is_unchanged(raw: "RawBug") -> bool:
            """Return True if the upstream bug has not changed since we last saw it."""
            existing = known_bugs.get(raw.source_id)
            if existing is None or existing.content_hash is None:
                return False
            if raw.updated_at is None or existing.updated_at is None:
                return False
            return _dt_aware(raw.updated_at) == _dt_aware(existing.updated_at)

        def _process_batch(raws: list["RawBug"]) -> None:
            nonlocal fetched, created, updated, changed
            if not raws:
                return
            with session_scope() as session:
                for raw in raws:
                    fetched += 1
                    _, was_created, was_changed = upsert_bug(session, raw)
                    if was_created:
                        created += 1
                    else:
                        updated += 1
                    if was_changed:
                        changed += 1

        def _drain_batch(batch: list["RawBug"]) -> None:
            if batch:
                _process_batch(batch)
                batch.clear()

        with RunHeartbeat(run_id), make_progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            transient=True,
        ) as progress:
            # 1. Open issues (default for both sources).
            raw_iter = source.fetch(
                package=package,
                upstream_repo=upstream_repo,
                since=effective_since,
            )
            if limit is not None:
                raw_iter = islice(raw_iter, limit)
            open_task = progress.add_task(
                f"[{source_name}] Fetching open issues",
                total=limit,
            )
            batch: list["RawBug"] = []
            seen_open_ids: set[str] = set()
            for raw in raw_iter:
                seen_open_ids.add(raw.source_id)
                if _is_unchanged(raw):
                    skipped_unchanged += 1
                    continue
                batch.append(raw)
                if len(batch) >= upsert_batch_size:
                    _drain_batch(batch)
                progress.update(
                    open_task,
                    advance=1,
                    description=(
                        f"[{source_name}] {fetched} fetched "
                        f"({created} new, {updated} updated, {changed} changed, "
                        f"{skipped_unchanged} unchanged)"
                    ),
                )
            _drain_batch(batch)

            # 2. For full GitHub fetches (no `since`), reconcile closures by
            #    noting which tracked OPEN bugs were *not* in the complete open
            #    set. This catches bugs that were closed between fetches without
            #    needing to pull the entire closed backlog (which the incremental
            #    path handles separately below).  Safe because a full open
            #    fetch (since=None) yields every currently-open issue — any
            #    tracked OPEN bug missing from that set must be closed.
            if (
                source_name == "github"
                and effective_since is None
                and limit is None
                and upstream_repo
                and known_bugs
            ):
                known_ids = set(known_bugs.keys())
                stale_open = known_ids - seen_open_ids
                if stale_open:
                    with session_scope() as session:
                        stmt = (
                            update(Bug)
                            .where(
                                Bug.source == BugSource.GITHUB,
                                Bug.upstream_repo == upstream_repo,
                                Bug.status == BugStatus.OPEN,
                                Bug.source_id.in_(stale_open),
                            )
                            .values(
                                status=BugStatus.CLOSED,
                                fetched_at=datetime.now(timezone.utc),
                            )
                        )
                        result = session.exec(stmt)  # type: ignore[call-overload]
                        n = result.rowcount  # type: ignore[attr-defined]
                    reconciled_closed = n
                    log.info(
                        "reconciled %d closed GitHub issues for %s "
                        "(stale OPEN bugs not in current open set)",
                        reconciled_closed,
                        upstream_repo,
                    )
                else:
                    log.info(
                        "GitHub open-set reconciliation for %s: 0 stale (all %d "
                        "tracked open bugs still open)",
                        upstream_repo,
                        len(seen_open_ids),
                    )

            # 3. For GitHub incremental runs, also fetch *closed* issues updated
            # since the last fetch, but only upsert ones we already track. This
            # keeps statuses accurate without pulling the entire closed backlog.
            if source_name == "github" and effective_since is not None and upstream_repo:
                known_ids = set(known_bugs.keys())
                if known_ids:
                    log.info(
                        "checking closed GitHub issues for %s (since=%s, %d known ids)",
                        upstream_repo,
                        effective_since.isoformat(),
                        len(known_ids),
                    )
                    closed_task = progress.add_task(
                        f"[{source_name}] Checking closed issues",
                        total=None,
                    )
                    closed_batch: list["RawBug"] = []
                    for raw in source.fetch(
                        package=package,
                        upstream_repo=upstream_repo,
                        since=effective_since,
                        state="closed",
                    ):
                        if raw.source_id not in known_ids:
                            continue
                        if _is_unchanged(raw):
                            skipped_unchanged += 1
                            continue
                        closed_batch.append(raw)
                        if len(closed_batch) >= upsert_batch_size:
                            _drain_batch(closed_batch)
                        progress.update(
                            closed_task,
                            advance=1,
                            description=(
                                f"[{source_name}] {fetched} fetched "
                                f"({created} new, {updated} updated, {changed} changed, "
                                f"{skipped_unchanged} unchanged)"
                            ),
                        )
                    _drain_batch(closed_batch)
    except Exception as exc:
        log.exception("%s fetch failed", source_name)
        complete_run(run_id, "failed", error=str(exc))
        raise

    counters = {
        "bugs_fetched": fetched,
        "bugs_created": created,
        "bugs_updated": updated,
        "bugs_changed": changed,
        "bugs_skipped_unchanged": skipped_unchanged,
        "bugs_reconciled_closed": reconciled_closed,
    }
    complete_run(run_id, "completed", counters=counters)

    console.print(
        f"[green]{source_name}[/green]: fetched={fetched} new={created} "
        f"updated={updated} changed={changed} unchanged_skipped={skipped_unchanged}"
        f" reconciled_closed={reconciled_closed}"
    )
    return counters


def _run_source(
    source: "BugSource",
    package: str | None,
    upstream_repo: str | None,
    since: datetime | None,
    full: bool = False,
    limit: int | None = None,
    upsert_batch_size: int = 100,
) -> None:
    """CLI wrapper around _fetch_source: translate failures to typer.Exit."""
    try:
        _fetch_source(
            source,
            package=package,
            upstream_repo=upstream_repo,
            since=since,
            full=full,
            limit=limit,
            upsert_batch_size=upsert_batch_size,
            trigger="cli",
        )
    except Exception:
        raise typer.Exit(code=1)


def _import_session_scope():
    from blinker.db import session_scope

    return session_scope



@app.command(rich_help_panel="Inspect")
def bugs(
    package: Annotated[str | None, typer.Option("--package", "-p")] = None,
    source: Annotated[str | None, typer.Option("--source", "-s")] = None,
    limit: Annotated[int, typer.Option("--limit", "-n")] = 50,
) -> None:
    """List bugs in the local DB."""
    from blinker.db import init_db, session_scope
    from blinker.models.bug import Bug
    from sqlmodel import select

    init_db()
    with session_scope() as session:
        stmt = select(Bug)
        if package:
            stmt = stmt.where(Bug.package == package)
        if source:
            stmt = stmt.where(Bug.source == source)
        stmt = stmt.order_by(Bug.updated_at.desc()).limit(limit)
        rows = list(session.exec(stmt))
        # Eagerly load and detach so we can render outside the session.
        for b in rows:
            session.refresh(b)
            session.expunge(b)

    table = Table(title=f"Bugs ({len(rows)})")
    table.add_column("id", justify="right")
    table.add_column("source")
    table.add_column("src_id")
    table.add_column("pkg")
    table.add_column("status")
    table.add_column("title", overflow="fold")
    for b in rows:
        table.add_row(
            str(b.id),
            b.source.value,
            b.source_id,
            b.package or "",
            b.status.value,
            b.title,
        )
    console.print(table)


@app.command(rich_help_panel="Workflow")
def embed(
    package: Annotated[str | None, typer.Option("--package", "-p")] = None,
    batch_size: Annotated[int, typer.Option("--batch", help="Embedding batch size")] = 32,
    force: Annotated[
        bool, typer.Option("--force", help="Re-embed even if content_hash unchanged")
    ] = False,
) -> None:
    """Embed bugs into Qdrant. Skips bugs already embedded unless --force."""
    from blinker.db import init_db, session_scope
    from blinker.embed.factory import get_embedder
    from blinker.embed.qdrant_client import QdrantStore
    from blinker.models.bug import Bug
    from sqlmodel import select

    init_db()
    settings = get_settings()
    embedder = get_embedder(settings)
    store = QdrantStore(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
    )
    try:
        with session_scope() as session:
            stmt = select(Bug)
            if package:
                stmt = stmt.where(Bug.package == package)
            if not force:
                stmt = stmt.where(Bug.embedding_id.is_(None))  # type: ignore[arg-type]
            bugs = list(session.exec(stmt))
            if not bugs:
                console.print("[green]No bugs need embedding.[/green]")
                return
            console.print(f"Embedding {len(bugs)} bugs (model={embedder.model_name})...")

            # Probe dimensionality then ensure collection exists.
            _ = embedder.embed_text("dimensionality probe")
            store.ensure_collection(embedder.dim)

            from blinker.ui import make_progress
            from rich.progress import BarColumn, TaskProgressColumn, TextColumn

            with make_progress(
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                TextColumn("({task.completed}/{task.total})"),
                transient=True,
            ) as progress:
                task = progress.add_task("Embedding bugs", total=len(bugs))
                for i in range(0, len(bugs), batch_size):
                    chunk = bugs[i : i + batch_size]
                    # Remove stale vectors for these bugs so re-embedding does not
                    # leave duplicate points with different embedding_id values.
                    bug_ids = [b.id for b in chunk]  # type: ignore[misc]
                    if bug_ids:
                        store.delete_by_bug_ids(bug_ids)
                    texts = [b.as_indexable_text() for b in chunk]
                    vectors = embedder.embed_texts(texts)
                    store.upsert_batch(list(zip(chunk, vectors, strict=True)))
                    # Persist embedding_id back to the bugs (set by upsert_batch).
                    now = datetime.now(timezone.utc)
                    for b in chunk:
                        b.embedded_at = now
                        session.add(b)
                    session.commit()
                    progress.update(task, advance=len(chunk))
            console.print(f"[green]Embedded {len(bugs)} bugs into Qdrant.[/green]")
    finally:
        store.close()


# ---------------------------------------------------------------------------
# dedup sub-app: scan (CPU-only) → verify (LLM) → audit (adversarial)
# ---------------------------------------------------------------------------

dedup_app = typer.Typer(
    name="dedup",
    help="Find and verify duplicate bugs across Launchpad and GitHub.",
    no_args_is_help=True,
)
app.add_typer(dedup_app, rich_help_panel="Workflow")


def _validate_scope_source(scope: str, source: str | None) -> tuple[str, str | None]:
    effective_scope = scope.lower()
    if effective_scope not in {"all", "cross", "within"}:
        console.print("[red]--scope must be one of: all, cross, within[/red]")
        raise typer.Exit(code=2)
    if effective_scope == "within" and not source:
        console.print("[red]--source is required when --scope=within[/red]")
        raise typer.Exit(code=2)
    if source and source.lower() not in {"launchpad", "github"}:
        console.print("[red]--source must be 'launchpad' or 'github'[/red]")
        raise typer.Exit(code=2)
    return effective_scope, (source.lower() if source else None)


def _run_candidate_gen(
    settings: Settings,
    store: "object",
    package: str | None,
    top_k: int | None,
    knn_min_score: float,
    scope: str,
    source: str | None,
    min_title_similarity: float,
    qdrant_workers: int,
) -> tuple[list, dict[int, "Bug"]]:
    """Generate candidates + resolve bug data. Returns (candidates, bug_by_id)."""
    from blinker.db import session_scope
    from blinker.dedup.candidates import generate_candidates
    from blinker.embed.factory import get_embedder
    from blinker.models.bug import Bug
    from blinker.ui import make_progress
    from rich.progress import SpinnerColumn, TextColumn
    from sqlmodel import select

    embedder = get_embedder(settings)
    with make_progress(
        TextColumn("[progress.description]{task.description}"),
        SpinnerColumn(),
        transient=True,
    ) as progress:
        progress.add_task("Finding candidate pairs", total=None)
        candidates = generate_candidates(
            embedder=embedder,
            store=store,
            settings=settings,
            package=package,
            top_k=top_k,
            knn_min_score=knn_min_score,
            scope=scope,
            source=source,
            min_title_similarity=min_title_similarity,
            qdrant_workers=qdrant_workers,
        )

    if not candidates:
        return [], {}

    ids = {p.a for p in candidates} | {p.b for p in candidates}
    with session_scope() as session:
        rows = list(session.exec(select(Bug).where(Bug.id.in_(ids))))  # type: ignore[attr-defined]
        for b in rows:
            session.refresh(b)
            session.expunge(b)
    bug_by_id: dict[int, Bug] = {b.id: b for b in rows}  # type: ignore[index]
    return candidates, bug_by_id


def _print_candidate_table(candidates: list, bug_by_id: dict[int, "Bug"]) -> None:
    from blinker.ui import is_quiet
    if is_quiet():
        return
    table = Table(title=f"Candidate pairs ({len(candidates)})")
    table.add_column("a", justify="right")
    table.add_column("src")
    table.add_column("title_a", overflow="fold")
    table.add_column("b", justify="right")
    table.add_column("src")
    table.add_column("title_b", overflow="fold")
    table.add_column("score", justify="right")
    table.add_column("via")
    for p in candidates:
        ba = bug_by_id.get(p.a)
        bb = bug_by_id.get(p.b)
        table.add_row(
            str(p.a),
            f"{ba.source.value}#{ba.source_id}" if ba else "?",
            ba.title if ba else "?",
            str(p.b),
            f"{bb.source.value}#{bb.source_id}" if bb else "?",
            bb.title if bb else "?",
            f"{p.score:.3f}",
            p.source,
        )
    console.print(table)


def _run_prefilter(
    candidates: list,
    bug_by_id: dict[int, "Bug"],
    settings: Settings,
    package: str | None,
    use_classifier: bool = True,
    no_prefilter: bool = False,
) -> "object | None":
    """Run TF-IDF gate + classifier. Returns PrefilterResult or None if disabled."""
    from blinker.db import session_scope
    from blinker.dedup.prefilter import prefilter_candidates
    from blinker.models.package_thresholds import PackageThresholds
    from sqlmodel import select

    if no_prefilter or not candidates:
        return None

    pt = None
    if package:
        with session_scope() as session:
            pt = session.exec(
                select(PackageThresholds).where(PackageThresholds.package == package)
            ).first()

    with session_scope() as session:
        result = prefilter_candidates(
            candidates=candidates,
            bug_by_id=bug_by_id,
            settings=settings,
            session=session,
            package=package,
            use_classifier=use_classifier,
            package_thresholds=pt,
        )

    console.print(
        f"[dim]Pre-filter: {result.tfidf_filtered} tfidf-filtered, "
        f"{result.combined_rejected} combined-rejected, "
        f"{len(result.auto_accepted)} classifier-accepted, "
        f"{result.auto_rejected} classifier-rejected, "
        f"{len(result.candidates)} remaining"
        f"{' (classifier: ' + str(result.classifier_samples) + ' samples)' if result.classifier_trained else ' (no classifier)'}[/dim]"
    )
    return result


def _run_llm_verify(
    prefilter_result: "object | None",
    candidates: list,
    bug_by_id: dict[int, "Bug"],
    settings: Settings,
    batch_size: int,
    llm_workers: int,
    force: bool,
    run_id: int | None,
) -> tuple[list, bool]:
    """Run auto-accept/reject + cache lookup + LLM batch verification."""
    from blinker.db import session_scope
    from blinker.dedup.clusterer import VerifiedPair
    from blinker.dedup.pair_verdicts import (
        is_fresh,
        load_verdicts,
        save_verdicts,
        verdict_to_verified_pair,
    )
    from blinker.dedup.verify_agent import Verdict, build_batch_agent, verify_batch
    from blinker.runs import update_run_counters
    from blinker.ui import is_quiet, make_progress
    from concurrent.futures import ThreadPoolExecutor, wait
    from rich.progress import BarColumn, SpinnerColumn, TaskProgressColumn, TextColumn
    from rich.prompt import Confirm

    AUTO_ACCEPT_SCORE = 0.90
    AUTO_REJECT_SCORE = 0.70

    # If prefilter ran, use its output; otherwise use raw candidates
    if prefilter_result is not None:
        effective_candidates = prefilter_result.candidates
        verified = list(prefilter_result.auto_accepted)
        prefilter_rejected = prefilter_result.auto_rejected
    else:
        effective_candidates = candidates
        verified = []
        prefilter_rejected = 0

    auto_accepted = len(verified)
    auto_rejected = 0
    skipped = 0
    reused = 0

    def _confirm_interrupt() -> bool:
        if not sys.stdin.isatty():
            return True
        try:
            return Confirm.ask("Stop and save progress?", default=False)
        except KeyboardInterrupt:
            return True

    cached_verdicts: dict[tuple[int, int], "object"] = {}
    if not force:
        with session_scope() as session:
            cached_verdicts = load_verdicts(
                session, [(p.a, p.b) for p in effective_candidates]
            )

    llm_candidates: list[tuple[int, int, float]] = []
    for pair in effective_candidates:
        ba = bug_by_id.get(pair.a)
        bb = bug_by_id.get(pair.b)
        if ba is None or bb is None:
            skipped += 1
            continue
        if pair.score >= AUTO_ACCEPT_SCORE:
            auto_reason = (
                "High cosine similarity (auto-accepted)"
                if pair.source == "knn"
                else "High lexical similarity (auto-accepted)"
            )
            verified.append(
                VerifiedPair(
                    a=pair.a,
                    b=pair.b,
                    confidence=0.95,
                    reason=auto_reason,
                )
            )
            auto_accepted += 1
            continue
        if pair.score <= AUTO_REJECT_SCORE:
            auto_rejected += 1
            continue

        key = (pair.a, pair.b) if pair.a < pair.b else (pair.b, pair.a)
        verdict = cached_verdicts.get(key)
        if not force and is_fresh(verdict, ba, bb):
            vp = verdict_to_verified_pair(verdict)
            if vp is not None:
                verified.append(vp)
            reused += 1
        else:
            llm_candidates.append((pair.a, pair.b, pair.score))

    console.print(
        f"\n[bold]Verifying {len(llm_candidates)} pairs via LLM[/bold] "
        f"({auto_accepted} auto-accepted, {auto_rejected + prefilter_rejected} auto-rejected, "
        f"{reused} reused, batch_size={batch_size}, llm_workers={llm_workers})..."
    )

    new_verified_count = 0
    interrupted = False
    first_interrupt = False

    def _verify_batch(batch: list[tuple[int, int, float]]) -> list[Verdict]:
        local_agent = build_batch_agent(settings)
        bug_pairs: list[tuple[Bug, Bug]] = [
            (bug_by_id[a], bug_by_id[b]) for a, b, _ in batch
        ]
        return verify_batch(local_agent, bug_pairs)

    batches = [
        llm_candidates[i : i + batch_size]
        for i in range(0, len(llm_candidates), batch_size)
    ]

    with make_progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TextColumn("({task.completed}/{task.total})"),
        transient=True,
    ) as progress:
        task = progress.add_task("Verifying pairs", total=len(llm_candidates))

        with ThreadPoolExecutor(max_workers=llm_workers) as executor:
            future_to_batch = {executor.submit(_verify_batch, b): b for b in batches}
            pending = set(future_to_batch.keys())
            while pending and not interrupted:
                try:
                    done, pending = wait(pending, return_when="FIRST_COMPLETED")
                except KeyboardInterrupt:
                    if not first_interrupt and not _confirm_interrupt():
                        first_interrupt = True
                        continue
                    interrupted = True
                    for f in pending:
                        f.cancel()
                    break

                for future in done:
                    batch = future_to_batch[future]
                    try:
                        verdicts = future.result()
                    except Exception as exc:
                        log.warning("verify_batch failed: %s", exc)
                        skipped += len(batch)
                        progress.update(task, advance=len(batch))
                        continue

                    if not is_quiet():
                        for (a, b, _score), verdict in zip(batch, verdicts, strict=True):
                            tag = "DUP" if verdict.duplicate else "no"
                            console.print(
                                f"  #{a}↔#{b} {tag} "
                                f"conf={verdict.confidence:.2f} — {verdict.reason[:80]}"
                            )

                    for (a, b, _score), verdict in zip(batch, verdicts, strict=True):
                        if (
                            verdict.duplicate
                            and verdict.confidence >= settings.dedup_confidence_threshold
                        ):
                            verified.append(
                                VerifiedPair(
                                    a=a,
                                    b=b,
                                    confidence=verdict.confidence,
                                    reason=verdict.reason,
                                )
                            )

                    with session_scope() as session:
                        save_verdicts(
                            session,
                            [(a, b) for a, b, _ in batch],
                            verdicts,
                            bug_by_id,
                        )
                        new_verified_count += len(batch)
                        if run_id is not None:
                            update_run_counters(
                                run_id,
                                candidates_total=len(candidates),
                                verified_count=new_verified_count,
                                reused_count=reused,
                            )

                    progress.update(task, advance=len(batch))

    if interrupted:
        console.print(
            "\n[yellow]Interrupted. Saving verified duplicates found so far...[/yellow]"
        )

    console.print(
        f"\nVerified: {len(verified)} duplicates, "
        f"{auto_rejected + prefilter_rejected} auto-rejected, {skipped} skipped/errored, "
        f"{reused} reused."
    )

    return verified, interrupted


def _run_clustering(verified: list, scope: str) -> None:
    from blinker.dedup.clusterer import (
        cluster_pairs,
        expand_verified_pairs_for_source_clusters,
    )
    from blinker.ui import make_progress
    from rich.progress import SpinnerColumn, TextColumn

    if not verified:
        console.print("[yellow]No verified duplicates to cluster.[/yellow]")
        return

    with make_progress(
        TextColumn("[progress.description]{task.description}"),
        SpinnerColumn(),
        transient=True,
    ) as progress:
        progress.add_task("Clustering duplicates", total=None)
        if scope in ("cross", "all"):
            verified = expand_verified_pairs_for_source_clusters(verified)
        result = cluster_pairs(verified)

    console.print(
        f"[green]Clustering done:[/green] "
        f"{result.clusters_created} created, {result.clusters_updated} updated, "
        f"{result.bugs_assigned} bugs assigned, {result.total_clusters} total clusters."
    )


# ---------------------------------------------------------------------------
# Reusable pipeline functions (used by both CLI commands and the web API)
# ---------------------------------------------------------------------------


def _embed_bugs(settings, package, batch_size=32, force=False):
    """Embed bugs into Qdrant. Reusable by the web API."""
    from blinker.db import session_scope
    from blinker.embed.factory import get_embedder
    from blinker.embed.qdrant_client import QdrantStore
    from blinker.models.bug import Bug
    from sqlmodel import select

    embedder = get_embedder(settings)
    store = QdrantStore(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
    try:
        with session_scope() as session:
            stmt = select(Bug)
            if package:
                stmt = stmt.where(Bug.package == package)
            if not force:
                stmt = stmt.where(Bug.embedding_id.is_(None))  # type: ignore[arg-type]
            bugs = list(session.exec(stmt))
            if not bugs:
                return 0
            _ = embedder.embed_text("dimensionality probe")
            store.ensure_collection(embedder.dim)
            for i in range(0, len(bugs), batch_size):
                chunk = bugs[i : i + batch_size]
                bug_ids = [b.id for b in chunk]  # type: ignore[misc]
                if bug_ids:
                    store.delete_by_bug_ids(bug_ids)
                texts = [b.as_indexable_text() for b in chunk]
                vectors = embedder.embed_texts(texts)
                store.upsert_batch(list(zip(chunk, vectors, strict=True)))
                now = datetime.now(timezone.utc)
                for b in chunk:
                    b.embedded_at = now
                    session.add(b)
                session.commit()
        return len(bugs)
    finally:
        store.close()


def _run_dedup_pipeline(
    settings, package, scope, source, dry_run,
    top_k, knn_min_score, batch_size, min_title_similarity,
    force, llm_workers, qdrant_workers,
    no_prefilter, no_classifier,
    run_id,
):
    """Run the full dedup pipeline. Reusable by the web API."""
    from blinker.embed.qdrant_client import QdrantStore
    from blinker.runs import complete_run

    effective_scope, scope_source = _validate_scope_source(scope, source)
    store = QdrantStore(url=settings.qdrant_url, api_key=settings.qdrant_api_key)

    def _complete_run(status: str, error: str | None = None) -> None:
        complete_run(run_id, status, error=error)

    try:
        candidates, bug_by_id = _run_candidate_gen(
            settings, store, package, top_k, knn_min_score,
            effective_scope, scope_source, min_title_similarity, qdrant_workers,
        )
        if not candidates:
            _complete_run("completed")
            return
        if dry_run:
            _complete_run("completed")
            return
        if not settings.openrouter_api_key:
            _complete_run("failed", error="OPENROUTER_API_KEY missing")
            return
        prefilter_result = _run_prefilter(
            candidates, bug_by_id, settings, package,
            use_classifier=not no_classifier, no_prefilter=no_prefilter,
        )
        verified, interrupted = _run_llm_verify(
            prefilter_result, candidates, bug_by_id, settings,
            batch_size, llm_workers, force, run_id,
        )
        if interrupted:
            _complete_run("interrupted")
        else:
            _complete_run("completed")
        _run_clustering(verified, effective_scope)
    except Exception as exc:
        _complete_run("failed", error=str(exc))
        raise
    finally:
        store.close()


def _run_dedup_scan_only(
    settings, package, scope, source,
    top_k, knn_min_score, min_title_similarity,
    qdrant_workers, no_prefilter, no_classifier,
    run_id,
):
    """Run scan-only (CPU candidate generation + prefilter). No LLM, no clustering."""
    from blinker.embed.qdrant_client import QdrantStore
    from blinker.runs import complete_run

    effective_scope, scope_source = _validate_scope_source(scope, source)
    store = QdrantStore(url=settings.qdrant_url, api_key=settings.qdrant_api_key)

    def _complete_run(status: str, error: str | None = None) -> None:
        complete_run(run_id, status, error=error)

    try:
        candidates, bug_by_id = _run_candidate_gen(
            settings, store, package, top_k, knn_min_score,
            effective_scope, scope_source, min_title_similarity, qdrant_workers,
        )
        if not candidates:
            _complete_run("completed")
            return
        _run_prefilter(
            candidates, bug_by_id, settings, package,
            use_classifier=not no_classifier, no_prefilter=no_prefilter,
        )
        _complete_run("completed")
    except Exception as exc:
        _complete_run("failed", error=str(exc))
        raise
    finally:
        store.close()


def _run_dedup_audit(
    settings, package, sample_clusters, sample_rejections,
    batch_size, llm_workers, fix, run_id,
):
    """Run adversarial audit of clusters + rejected pairs. Reusable by the web API."""
    from blinker.db import session_scope
    from blinker.dedup.audit_agent import audit_batch, build_audit_agent
    from blinker.dedup.pair_verdicts import save_verdicts
    from blinker.dedup.verify_agent import Verdict
    from blinker.models.bug import Bug
    from blinker.models.cluster import Cluster, ClusterMembership
    from blinker.models.pair_verdict import PairVerdict
    from blinker.models.package_thresholds import PackageThresholds
    from blinker.runs import complete_run
    from concurrent.futures import ThreadPoolExecutor, wait as futures_wait
    from sqlmodel import select
    import random

    def _complete_run(status: str, error: str | None = None) -> None:
        complete_run(run_id, status, error=error)

    try:
        agent = build_audit_agent(settings)

        # 1. Audit clusters (find false positives)
        with session_scope() as session:
            clusters = list(session.exec(
                select(Cluster).where(Cluster.package == package)
            ))
            cluster_ids = [c.id for c in clusters if c.member_count >= 2]

        random.shuffle(cluster_ids)
        cluster_ids = cluster_ids[:sample_clusters]

        fp_pairs: list[tuple[int, int]] = []
        tp_count = 0
        total_audited = 0

        if cluster_ids:
            raw_pairs: list[tuple[int, int]] = []
            with session_scope() as session:
                for cid in cluster_ids:
                    members = list(session.exec(
                        select(ClusterMembership).where(ClusterMembership.cluster_id == cid)
                    ))
                    cluster_obj = session.get(Cluster, cid)
                    if not cluster_obj or not members:
                        continue
                    canonical_id = cluster_obj.canonical_bug_id
                    if not canonical_id:
                        continue
                    for m in members:
                        if m.bug_id != canonical_id:
                            raw_pairs.append((canonical_id, m.bug_id))

            needed_ids = {a for a, _ in raw_pairs} | {b for _, b in raw_pairs}
            with session_scope() as session:
                bugs = list(session.exec(select(Bug).where(Bug.id.in_(needed_ids))))  # type: ignore[attr-defined]
                for b in bugs:
                    session.refresh(b)
                    session.expunge(b)
                bug_lookup = {b.id: b for b in bugs}

            audit_batches = []
            audit_pair_ids = []
            for canonical_id, member_id in raw_pairs:
                c = bug_lookup.get(canonical_id)
                m = bug_lookup.get(member_id)
                if c and m:
                    audit_batches.append((c, m))
                    audit_pair_ids.append((canonical_id, member_id))

            batches = [
                (audit_batches[i:i+batch_size], audit_pair_ids[i:i+batch_size])
                for i in range(0, len(audit_batches), batch_size)
            ]

            def _audit_cluster_batch(batch_data):
                bug_pairs, _ = batch_data
                return audit_batch(agent, bug_pairs, "cluster members grouped as duplicates")

            with ThreadPoolExecutor(max_workers=llm_workers) as executor:
                futures = {executor.submit(_audit_cluster_batch, b): b for b in batches}
                pending = set(futures.keys())
                while pending:
                    done, pending = futures_wait(pending, return_when="FIRST_COMPLETED")
                    for future in done:
                        batch_data = futures[future]
                        bug_batch, id_batch = batch_data
                        try:
                            verdicts = future.result()
                        except Exception as exc:
                            log.warning("audit_batch failed: %s", exc)
                            continue
                        for (a_id, b_id), verdict in zip(id_batch, verdicts):
                            total_audited += 1
                            if verdict.duplicate:
                                tp_count += 1
                            else:
                                fp_pairs.append((a_id, b_id))
                        with session_scope() as session:
                            v_list = [
                                Verdict(duplicate=v.duplicate, confidence=v.confidence,
                                        reason=f"adversarial audit: {v.reason}")
                                for v in verdicts
                            ]
                            save_verdicts(session, id_batch, v_list,
                                          {b.id: b for pair in bug_batch for b in pair})

        # 2. Audit rejected pairs (find false negatives) — scoped to this package.
        with session_scope() as session:
            pkg_bug_ids = select(Bug.id).where(Bug.package == package)
            rejected = session.exec(
                select(PairVerdict).where(
                    PairVerdict.duplicate == False,  # noqa: E712
                    PairVerdict.bug_a_id.in_(pkg_bug_ids),  # type: ignore[attr-defined]
                    PairVerdict.bug_b_id.in_(pkg_bug_ids),  # type: ignore[attr-defined]
                )
            ).all()
            rejected_ids = [(v.bug_a_id, v.bug_b_id) for v in rejected]

        random.shuffle(rejected_ids)
        rejected_ids = rejected_ids[:sample_rejections]

        fn_pairs: list[tuple[int, int]] = []
        tn_count = 0

        if rejected_ids:
            rej_batches = []
            rej_ids = []
            with session_scope() as session:
                for a_id, b_id in rejected_ids:
                    ba = session.get(Bug, a_id)
                    bb = session.get(Bug, b_id)
                    if ba and bb:
                        session.refresh(ba)
                        session.refresh(bb)
                        session.expunge(ba)
                        session.expunge(bb)
                        rej_batches.append((ba, bb))
                        rej_ids.append((a_id, b_id))

            batches_rej = [
                (rej_batches[i:i+batch_size], rej_ids[i:i+batch_size])
                for i in range(0, len(rej_batches), batch_size)
            ]

            def _audit_rej_batch(batch_data):
                bug_pairs, _ = batch_data
                return audit_batch(agent, bug_pairs, "pairs rejected as non-duplicates")

            with ThreadPoolExecutor(max_workers=llm_workers) as executor:
                futures = {executor.submit(_audit_rej_batch, b): b for b in batches_rej}
                pending = set(futures.keys())
                while pending:
                    done, pending = futures_wait(pending, return_when="FIRST_COMPLETED")
                    for future in done:
                        batch_data = futures[future]
                        bug_batch, id_batch = batch_data
                        try:
                            verdicts = future.result()
                        except Exception as exc:
                            log.warning("audit_rej failed: %s", exc)
                            continue
                        for (a_id, b_id), verdict in zip(id_batch, verdicts):
                            total_audited += 1
                            if verdict.duplicate:
                                fn_pairs.append((a_id, b_id))
                            else:
                                tn_count += 1
                        with session_scope() as session:
                            v_list = [
                                Verdict(duplicate=v.duplicate, confidence=v.confidence,
                                        reason=f"adversarial audit: {v.reason}")
                                for v in verdicts
                            ]
                            save_verdicts(session, id_batch, v_list,
                                          {b.id: b for pair in bug_batch for b in pair})

        # 3. Remove false positives (if fix)
        if fix and fp_pairs:
            with session_scope() as session:
                for canonical_id, member_id in fp_pairs:
                    memberships = session.exec(
                        select(ClusterMembership).where(ClusterMembership.bug_id == member_id)
                    ).all()
                    for m in memberships:
                        session.delete(m)
                    bug = session.get(Bug, member_id)
                    if bug:
                        bug.cluster_id = None
                        session.add(bug)

        # 4. Compute metrics + adjust thresholds
        fp_count = len(fp_pairs)
        fn_count = len(fn_pairs)
        precision = tp_count / (tp_count + fp_count) if (tp_count + fp_count) > 0 else 1.0
        recall = tp_count / (tp_count + fn_count) if (tp_count + fn_count) > 0 else 1.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        with session_scope() as session:
            pt = session.exec(
                select(PackageThresholds).where(PackageThresholds.package == package)
            ).first()
            if pt is None:
                pt = PackageThresholds(package=package)
            pt.last_audit_at = datetime.now(timezone.utc)
            pt.last_audit_precision = precision
            pt.last_audit_recall = recall
            pt.last_audit_f1 = f1
            pt.total_audited = total_audited
            pt.false_positives_found = fp_count
            pt.false_negatives_found = fn_count
            session.add(pt)

        _complete_run("completed")
    except Exception as exc:
        _complete_run("failed", error=str(exc))
        raise


@dedup_app.callback(invoke_without_command=True)
def dedup_callback(
    ctx: typer.Context,
    package: Annotated[str | None, typer.Option("--package", "-p")] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print candidate pairs; do not cluster"),
    ] = False,
    top_k: Annotated[int | None, typer.Option("--top-k")] = None,
    knn_min_score: Annotated[
        float,
        typer.Option("--min-score", help="Min score to keep a candidate (universal floor)"),
    ] = 0.65,
    scope: Annotated[
        str,
        typer.Option(
            "--scope",
            help="all: every bug; cross: only across trackers; within: only inside one tracker",
        ),
    ] = "all",
    source: Annotated[
        str | None,
        typer.Option(
            "--source",
            help="Source to scope to (launchpad/github); required when --scope=within",
        ),
    ] = None,
    batch_size: Annotated[
        int,
        typer.Option("--batch-size", help="Number of pairs per LLM call"),
    ] = 10,
    min_title_similarity: Annotated[
        float,
        typer.Option(
            "--min-title-similarity",
            help="Minimum lexical title/body similarity for blocking-only candidates",
        ),
    ] = 0.30,
    force: Annotated[
        bool,
        typer.Option("--force", help="Ignore cached verdicts and re-verify all pairs"),
    ] = False,
    llm_workers: Annotated[
        int,
        typer.Option("--llm-workers", help="Concurrent LLM verification batches"),
    ] = 2,
    qdrant_workers: Annotated[
        int,
        typer.Option("--qdrant-workers", help="Concurrent Qdrant retrieve/search calls"),
    ] = 4,
    no_prefilter: Annotated[
        bool,
        typer.Option("--no-prefilter", help="Disable TF-IDF gate + classifier"),
    ] = False,
    no_classifier: Annotated[
        bool,
        typer.Option("--no-classifier", help="Use TF-IDF gate only, skip ML classifier"),
    ] = False,
) -> None:
    """Find duplicate candidates via k-NN + blocking keys, verify with LLM, and cluster.

    Pair verdicts are cached so interrupted runs can be resumed and unchanged
    pairs are not re-verified on subsequent runs.

    The candidate table 'score' column (0-1) is cosine similarity for k-NN pairs
    and lexical Jaccard for blocking-only pairs. See the README 'Scores and what
    they mean' section for the full scoring breakdown.

    Use --dry-run to preview candidate pairs without calling the LLM or
    writing clusters. For CPU-only pre-filtering, use ``dedup scan``.
    """
    if ctx.invoked_subcommand is not None:
        return

    from blinker.db import init_db
    from blinker.embed.qdrant_client import QdrantStore
    from blinker.runs import complete_run, create_run

    init_db()
    settings = get_settings()
    effective_scope, scope_source = _validate_scope_source(scope, source)

    store = QdrantStore(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
    run_id: int | None = None

    def _complete_run(status: str, error: str | None = None) -> None:
        complete_run(run_id, status, error=error)

    try:
        run_id = create_run(
            package, "verify", source=scope_source, scope=effective_scope, trigger="cli"
        )

        candidates, bug_by_id = _run_candidate_gen(
            settings, store, package, top_k, knn_min_score,
            effective_scope, scope_source, min_title_similarity, qdrant_workers,
        )

        if not candidates:
            console.print("[yellow]No candidate pairs found.[/yellow]")
            _complete_run("completed")
            return

        _print_candidate_table(candidates, bug_by_id)

        if dry_run:
            _complete_run("completed")
            console.print("[dim]--dry-run: skipping LLM verification + clustering.[/dim]")
            return

        if not settings.openrouter_api_key:
            _complete_run("failed", error="OPENROUTER_API_KEY missing")
            console.print(
                "[red]OPENROUTER_API_KEY is required for LLM verification. "
                "Set it in .env or use --dry-run or dedup scan.[/red]"
            )
            raise typer.Exit(code=2)

        prefilter_result = _run_prefilter(
            candidates, bug_by_id, settings, package,
            use_classifier=not no_classifier, no_prefilter=no_prefilter,
        )
        verified, interrupted = _run_llm_verify(
            prefilter_result, candidates, bug_by_id, settings,
            batch_size, llm_workers, force, run_id,
        )

        if interrupted:
            _complete_run("interrupted")
        else:
            _complete_run("completed")

        _run_clustering(verified, effective_scope)
    except KeyboardInterrupt:
        if run_id is not None:
            _complete_run("interrupted")
            console.print("[yellow]Interrupted.[/yellow]")
            raise typer.Exit(code=0)
    finally:
        store.close()


@dedup_app.command(name="scan")
def dedup_scan(
    package: Annotated[str | None, typer.Option("--package", "-p")] = None,
    top_k: Annotated[int | None, typer.Option("--top-k")] = None,
    knn_min_score: Annotated[
        float,
        typer.Option("--min-score", help="Min score to keep a candidate (universal floor)"),
    ] = 0.65,
    scope: Annotated[
        str,
        typer.Option("--scope", help="all/cross/within"),
    ] = "all",
    source: Annotated[str | None, typer.Option("--source")] = None,
    min_title_similarity: Annotated[
        float, typer.Option("--min-title-similarity")
    ] = 0.30,
    qdrant_workers: Annotated[
        int, typer.Option("--qdrant-workers")
    ] = 4,
    no_prefilter: Annotated[
        bool, typer.Option("--no-prefilter", help="Disable TF-IDF gate + classifier")
    ] = False,
    no_classifier: Annotated[
        bool, typer.Option("--no-classifier", help="TF-IDF gate only, skip classifier")
    ] = False,
) -> None:
    """CPU-only candidate generation + pre-filter. No LLM, no clustering.

    Generates candidate pairs (k-NN + blocking), applies the TF-IDF gate and
    optional ML classifier, and prints the summary. Does not require
    OPENROUTER_API_KEY.
    """
    from blinker.db import init_db
    from blinker.embed.qdrant_client import QdrantStore
    from blinker.runs import complete_run, create_run

    init_db()
    settings = get_settings()
    effective_scope, scope_source = _validate_scope_source(scope, source)

    store = QdrantStore(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
    try:
        run_id = create_run(
            package, "scan", source=scope_source, scope=effective_scope, trigger="cli"
        )

        candidates, bug_by_id = _run_candidate_gen(
            settings, store, package, top_k, knn_min_score,
            effective_scope, scope_source, min_title_similarity, qdrant_workers,
        )

        if not candidates:
            console.print("[yellow]No candidate pairs found.[/yellow]")
            complete_run(run_id, "completed")
            return

        _print_candidate_table(candidates, bug_by_id)

        prefilter_result = _run_prefilter(
            candidates, bug_by_id, settings, package,
            use_classifier=not no_classifier, no_prefilter=no_prefilter,
        )

        if prefilter_result is not None:
            console.print(
                f"\n[bold]Scan complete:[/bold] "
                f"{len(prefilter_result.candidates)} pairs would go to LLM, "
                f"{len(prefilter_result.auto_accepted)} auto-accepted by classifier, "
                f"{prefilter_result.auto_rejected} auto-rejected by classifier."
            )
        else:
            console.print(f"\n[bold]Scan complete:[/bold] {len(candidates)} candidate pairs.")

        complete_run(run_id, "completed", counters={"candidates_total": len(candidates)})
    finally:
        store.close()


@dedup_app.command(name="verify")
def dedup_verify(
    package: Annotated[str | None, typer.Option("--package", "-p")] = None,
    top_k: Annotated[int | None, typer.Option("--top-k")] = None,
    knn_min_score: Annotated[
        float,
        typer.Option("--min-score", help="Min score to keep a candidate (universal floor)"),
    ] = 0.65,
    scope: Annotated[
        str,
        typer.Option("--scope", help="all/cross/within"),
    ] = "all",
    source: Annotated[str | None, typer.Option("--source")] = None,
    min_title_similarity: Annotated[
        float, typer.Option("--min-title-similarity")
    ] = 0.30,
    batch_size: Annotated[
        int, typer.Option("--batch-size", help="Number of pairs per LLM call")
    ] = 10,
    force: Annotated[
        bool, typer.Option("--force", help="Ignore cached verdicts")
    ] = False,
    llm_workers: Annotated[
        int, typer.Option("--llm-workers")
    ] = 2,
    qdrant_workers: Annotated[
        int, typer.Option("--qdrant-workers")
    ] = 4,
    no_prefilter: Annotated[
        bool, typer.Option("--no-prefilter", help="Disable TF-IDF gate + classifier")
    ] = False,
    no_classifier: Annotated[
        bool, typer.Option("--no-classifier", help="TF-IDF gate only, skip classifier")
    ] = False,
) -> None:
    """Re-run candidate generation + pre-filter, then LLM verification + clustering.

    Requires OPENROUTER_API_KEY. Re-runs the CPU-only candidate generation and
    pre-filter (fast), then verifies surviving pairs via the LLM and clusters
    verified duplicates.
    """
    from blinker.db import init_db
    from blinker.embed.qdrant_client import QdrantStore
    from blinker.runs import complete_run, create_run

    init_db()
    settings = get_settings()
    effective_scope, scope_source = _validate_scope_source(scope, source)

    if not settings.openrouter_api_key:
        console.print(
            "[red]OPENROUTER_API_KEY is required for dedup verify.[/red]"
        )
        raise typer.Exit(code=2)

    store = QdrantStore(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
    run_id: int | None = None

    def _complete_run(status: str, error: str | None = None) -> None:
        complete_run(run_id, status, error=error)

    try:
        run_id = create_run(
            package, "verify", source=scope_source, scope=effective_scope, trigger="cli"
        )

        candidates, bug_by_id = _run_candidate_gen(
            settings, store, package, top_k, knn_min_score,
            effective_scope, scope_source, min_title_similarity, qdrant_workers,
        )

        if not candidates:
            console.print("[yellow]No candidate pairs found.[/yellow]")
            _complete_run("completed")
            return

        _print_candidate_table(candidates, bug_by_id)

        prefilter_result = _run_prefilter(
            candidates, bug_by_id, settings, package,
            use_classifier=not no_classifier, no_prefilter=no_prefilter,
        )
        verified, interrupted = _run_llm_verify(
            prefilter_result, candidates, bug_by_id, settings,
            batch_size, llm_workers, force, run_id,
        )

        if interrupted:
            _complete_run("interrupted")
        else:
            _complete_run("completed")

        _run_clustering(verified, effective_scope)
    except KeyboardInterrupt:
        if run_id is not None:
            _complete_run("interrupted")
        console.print("[yellow]Interrupted.[/yellow]")
        raise typer.Exit(code=0)
    finally:
        store.close()


@dedup_app.command(name="audit")
def dedup_audit(
    package: Annotated[str | None, typer.Option("--package", "-p")] = None,
    sample_clusters: Annotated[
        int, typer.Option("--sample-clusters", help="Max clusters to audit")
    ] = 50,
    sample_rejections: Annotated[
        int, typer.Option("--sample-rejections", help="Max rejected pairs to audit")
    ] = 100,
    batch_size: Annotated[
        int, typer.Option("--batch-size")
    ] = 10,
    llm_workers: Annotated[
        int, typer.Option("--llm-workers")
    ] = 2,
    fix: Annotated[
        bool, typer.Option("--fix", help="Remove false positives from clusters")
    ] = False,
) -> None:
    """Adversarial evaluation of clusters + rejected pairs.

    Samples existing clusters (finds false positives — bugs wrongly clustered)
    and rejected pairs (finds false negatives — missed duplicates). Writes
    corrected labels to pair_verdicts and adjusts per-package thresholds.

    Use ``--fix`` to automatically remove false-positive cluster members.
    """
    from blinker.db import init_db, session_scope
    from blinker.dedup.audit_agent import AuditVerdict, audit_batch, build_audit_agent
    from blinker.dedup.pair_verdicts import save_verdicts
    from blinker.dedup.verify_agent import Verdict
    from blinker.models.bug import Bug
    from blinker.models.cluster import Cluster, ClusterMembership
    from blinker.models.pair_verdict import PairVerdict
    from blinker.models.package_thresholds import PackageThresholds
    from blinker.runs import complete_run, create_run
    from blinker.ui import make_progress
    from concurrent.futures import ThreadPoolExecutor, wait as futures_wait
    from rich.progress import BarColumn, SpinnerColumn, TaskProgressColumn, TextColumn
    from sqlmodel import select
    import random

    init_db()
    settings = get_settings()

    if not settings.openrouter_api_key:
        console.print("[red]OPENROUTER_API_KEY is required for dedup audit.[/red]")
        raise typer.Exit(code=2)

    if not package:
        console.print("[red]--package is required for dedup audit.[/red]")
        raise typer.Exit(code=2)

    run_id: int | None = None

    def _complete_run(status: str, error: str | None = None) -> None:
        complete_run(run_id, status, error=error)

    try:
        run_id = create_run(package, "audit", trigger="cli")

        agent = build_audit_agent(settings)

        # --- 1. Audit clusters (find false positives) ---
        with session_scope() as session:
            clusters = list(session.exec(
                select(Cluster).where(Cluster.package == package)
            ))
            # Filter to clusters with >=2 members
            cluster_ids = [c.id for c in clusters if c.member_count >= 2]

        random.shuffle(cluster_ids)
        cluster_ids = cluster_ids[:sample_clusters]

        fp_pairs: list[tuple[int, int]] = []  # (canonical_id, member_id) false positives
        tp_count = 0
        total_cluster_pairs_audited = 0

        if cluster_ids:
            console.print(f"[bold]Auditing {len(cluster_ids)} clusters...[/bold]")

            audit_batches: list[tuple[Bug, Bug]] = []
            audit_pair_ids: list[tuple[int, int]] = []

            # First pass: collect all (canonical_id, member_id) pairs as plain ints
            raw_pairs: list[tuple[int, int]] = []
            with session_scope() as session:
                for cid in cluster_ids:
                    members = list(session.exec(
                        select(ClusterMembership).where(ClusterMembership.cluster_id == cid)
                    ))
                    cluster_obj = session.get(Cluster, cid)
                    if not cluster_obj or not members:
                        continue
                    canonical_id = cluster_obj.canonical_bug_id
                    if not canonical_id:
                        continue
                    for m in members:
                        if m.bug_id != canonical_id:
                            raw_pairs.append((canonical_id, m.bug_id))

            # Second pass: load all needed bugs, refresh+expunge once
            needed_ids = {a for a, _ in raw_pairs} | {b for _, b in raw_pairs}
            with session_scope() as session:
                bugs = list(session.exec(select(Bug).where(Bug.id.in_(needed_ids))))  # type: ignore[attr-defined]
                for b in bugs:
                    session.refresh(b)
                    session.expunge(b)
                bug_lookup = {b.id: b for b in bugs}

            for canonical_id, member_id in raw_pairs:
                canonical = bug_lookup.get(canonical_id)
                member_bug = bug_lookup.get(member_id)
                if canonical and member_bug:
                    audit_batches.append((canonical, member_bug))
                    audit_pair_ids.append((canonical_id, member_id))

            # Batch and run
            batches = [
                (audit_batches[i:i+batch_size], audit_pair_ids[i:i+batch_size])
                for i in range(0, len(audit_batches), batch_size)
            ]

            with make_progress(
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                TextColumn("({task.completed}/{task.total})"),
                transient=True,
            ) as progress:
                task = progress.add_task("Auditing clusters", total=len(audit_batches))

                def _audit_cluster_batch(batch_data):
                    bug_pairs, _ = batch_data
                    return audit_batch(agent, bug_pairs, "cluster members that were grouped as duplicates")

                with ThreadPoolExecutor(max_workers=llm_workers) as executor:
                    futures = {executor.submit(_audit_cluster_batch, b): b for b in batches}
                    pending = set(futures.keys())
                    while pending:
                        done, pending = futures_wait(pending, return_when="FIRST_COMPLETED")
                        for future in done:
                            batch_data = futures[future]
                            bug_batch, id_batch = batch_data
                            try:
                                verdicts = future.result()
                            except Exception as exc:
                                log.warning("audit_batch failed: %s", exc)
                                progress.update(task, advance=len(bug_batch))
                                continue

                            for (a_id, b_id), verdict in zip(id_batch, verdicts):
                                total_cluster_pairs_audited += 1
                                if verdict.duplicate:
                                    tp_count += 1
                                else:
                                    fp_pairs.append((a_id, b_id))

                            # Write corrected verdicts
                            with session_scope() as session:
                                v_list = [
                                    Verdict(
                                        duplicate=v.duplicate,
                                        confidence=v.confidence,
                                        reason=f"adversarial audit: {v.reason}",
                                    )
                                    for v in verdicts
                                ]
                                save_verdicts(
                                    session,
                                    id_batch,
                                    v_list,
                                    {b.id: b for pair in bug_batch for b in pair},
                                )

                            progress.update(task, advance=len(bug_batch))

        # --- 2. Audit rejected pairs (find false negatives) — scoped to this package ---
        with session_scope() as session:
            pkg_bug_ids = select(Bug.id).where(Bug.package == package)
            rejected_verdicts = session.exec(
                select(PairVerdict).where(
                    PairVerdict.duplicate == False,  # noqa: E712
                    PairVerdict.bug_a_id.in_(pkg_bug_ids),  # type: ignore[attr-defined]
                    PairVerdict.bug_b_id.in_(pkg_bug_ids),  # type: ignore[attr-defined]
                )
            ).all()
            # Extract IDs while still in session to avoid DetachedInstanceError
            rejected_pair_ids = [(v.bug_a_id, v.bug_b_id) for v in rejected_verdicts]

        random.shuffle(rejected_pair_ids)
        rejected_pair_ids = rejected_pair_ids[:sample_rejections]

        fn_pairs: list[tuple[int, int]] = []
        tn_count = 0
        total_rejection_pairs_audited = 0

        if rejected_pair_ids:
            console.print(f"[bold]Auditing {len(rejected_pair_ids)} rejected pairs...[/bold]")

            rej_batches: list[tuple[Bug, Bug]] = []
            rej_ids: list[tuple[int, int]] = []

            with session_scope() as session:
                for a_id, b_id in rejected_pair_ids:
                    ba = session.get(Bug, a_id)
                    bb = session.get(Bug, b_id)
                    if ba and bb:
                        session.refresh(ba)
                        session.refresh(bb)
                        session.expunge(ba)
                        session.expunge(bb)
                        rej_batches.append((ba, bb))
                        rej_ids.append((a_id, b_id))

            batches_rej = [
                (rej_batches[i:i+batch_size], rej_ids[i:i+batch_size])
                for i in range(0, len(rej_batches), batch_size)
            ]

            with make_progress(
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                transient=True,
            ) as progress:
                task = progress.add_task("Auditing rejections", total=len(rej_batches))

                def _audit_rej_batch(batch_data):
                    bug_pairs, _ = batch_data
                    return audit_batch(agent, bug_pairs, "pairs that were previously rejected as non-duplicates")

                with ThreadPoolExecutor(max_workers=llm_workers) as executor:
                    futures = {executor.submit(_audit_rej_batch, b): b for b in batches_rej}
                    pending = set(futures.keys())
                    while pending:
                        done, pending = futures_wait(pending, return_when="FIRST_COMPLETED")
                        for future in done:
                            batch_data = futures[future]
                            bug_batch, id_batch = batch_data
                            try:
                                verdicts = future.result()
                            except Exception as exc:
                                log.warning("audit_rej failed: %s", exc)
                                progress.update(task, advance=len(bug_batch))
                                continue

                            for (a_id, b_id), verdict in zip(id_batch, verdicts):
                                total_rejection_pairs_audited += 1
                                if verdict.duplicate:
                                    fn_pairs.append((a_id, b_id))
                                else:
                                    tn_count += 1

                            with session_scope() as session:
                                v_list = [
                                    Verdict(
                                        duplicate=v.duplicate,
                                        confidence=v.confidence,
                                        reason=f"adversarial audit: {v.reason}",
                                    )
                                    for v in verdicts
                                ]
                                save_verdicts(
                                    session,
                                    id_batch,
                                    v_list,
                                    {b.id: b for pair in bug_batch for b in pair},
                                )

                            progress.update(task, advance=len(bug_batch))

        # --- 3. Remove false positives from clusters (if --fix) ---
        if fix and fp_pairs:
            console.print(f"[yellow]Removing {len(fp_pairs)} false positives from clusters...[/yellow]")
            with session_scope() as session:
                for canonical_id, member_id in fp_pairs:
                    session.exec(
                        select(ClusterMembership).where(
                            ClusterMembership.bug_id == member_id
                        )
                    )
                    memberships = session.exec(
                        select(ClusterMembership).where(ClusterMembership.bug_id == member_id)
                    ).all()
                    for m in memberships:
                        session.delete(m)
                    bug = session.get(Bug, member_id)
                    if bug:
                        bug.cluster_id = None
                        session.add(bug)

        # --- 4. Compute metrics + adjust thresholds ---
        fp_count = len(fp_pairs)
        fn_count = len(fn_pairs)
        total_audited = total_cluster_pairs_audited + total_rejection_pairs_audited

        precision = tp_count / (tp_count + fp_count) if (tp_count + fp_count) > 0 else 1.0
        recall = tp_count / (tp_count + fn_count) if (tp_count + fn_count) > 0 else 1.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0 else 0.0
        )

        console.print(
            f"\n[bold]Audit results:[/bold]\n"
            f"  Cluster pairs audited: {total_cluster_pairs_audited} "
            f"(TP={tp_count}, FP={fp_count})\n"
            f"  Rejection pairs audited: {total_rejection_pairs_audited} "
            f"(TN={tn_count}, FN={fn_count})\n"
            f"  Precision: {precision:.2%}, Recall: {recall:.2%}, F1: {f1:.2%}"
        )

        # --- 5. Adjust per-package thresholds ---
        with session_scope() as session:
            pt = session.exec(
                select(PackageThresholds).where(PackageThresholds.package == package)
            ).first()

            if pt is None:
                pt = PackageThresholds(package=package)

            pt.last_audit_at = datetime.now(timezone.utc)
            pt.last_audit_precision = precision
            pt.last_audit_recall = recall
            pt.last_audit_f1 = f1
            pt.total_audited = total_audited
            pt.false_positives_found = fp_count
            pt.false_negatives_found = fn_count

            # Threshold adjustment: if precision is low, raise accept_threshold
            # (be more conservative about auto-accepting). If recall is low,
            # lower reject_threshold (be less aggressive about auto-rejecting).
            old_accept = pt.accept_threshold
            old_reject = pt.reject_threshold

            if precision < 0.80:
                pt.accept_threshold = min(0.95, pt.accept_threshold + 0.05)
            if recall < 0.80:
                pt.reject_threshold = max(0.05, pt.reject_threshold - 0.05)

            if pt.accept_threshold != old_accept or pt.reject_threshold != old_reject:
                console.print(
                    f"[yellow]Threshold adjustments:[/yellow]\n"
                    f"  accept: {old_accept:.2f} → {pt.accept_threshold:.2f}\n"
                    f"  reject: {old_reject:.2f} → {pt.reject_threshold:.2f}"
                )
            else:
                console.print("[green]Thresholds unchanged (metrics within target).[/green]")

            session.add(pt)

        _complete_run("completed")
    except KeyboardInterrupt:
        _complete_run("interrupted")
        console.print("[yellow]Interrupted.[/yellow]")
        raise typer.Exit(code=0)


@app.command(rich_help_panel="Inspect")
def clusters(
    package: Annotated[str | None, typer.Option("--package", "-p")] = None,
    limit: Annotated[int, typer.Option("--limit", "-n")] = 50,
) -> None:
    """List duplicate clusters."""
    from blinker.db import init_db, session_scope
    from blinker.models.bug import Bug
    from blinker.models.cluster import Cluster, ClusterMembership
    from sqlmodel import select

    init_db()
    with session_scope() as session:
        stmt = select(Cluster)
        if package:
            stmt = stmt.where(Cluster.package == package)
        stmt = stmt.order_by(Cluster.member_count.desc()).limit(limit)
        cluster_rows = list(session.exec(stmt))

        cluster_ids = [c.id for c in cluster_rows if c.id is not None]
        # Fetch members for each cluster within the same session.
        member_rows = list(
            session.exec(
                select(ClusterMembership, Bug).where(
                    ClusterMembership.bug_id == Bug.id,  # type: ignore[arg-type]
                    ClusterMembership.cluster_id.in_(cluster_ids),  # type: ignore[attr-defined]
                )
            )
        ) if cluster_ids else []

        # Detach: collect only the plain values we need for display.
        cluster_data = [
            (c.id, c.package, c.member_count, c.canonical_bug_id)
            for c in cluster_rows
        ]
        members_by_cluster: dict[int, list[tuple[int, str, str, str, float]]] = {}
        for membership, bug in member_rows:
            members_by_cluster.setdefault(membership.cluster_id, []).append(
                (bug.id, bug.source.value, bug.source_id, bug.title, membership.confidence or 0.0)
            )

    if not cluster_data:
        console.print("[yellow]No clusters found.[/yellow]")
        return

    table = Table(title=f"Clusters ({len(cluster_data)})")
    table.add_column("cid", justify="right")
    table.add_column("pkg")
    table.add_column("members", justify="right")
    table.add_column("canonical title", overflow="fold")
    table.add_column("sources")
    for cid, cpkg, cmembers, canonical_id in cluster_data:
        members = members_by_cluster.get(cid or -1, [])
        sources = ", ".join(sorted({src for _, src, _, _, _ in members}))
        canonical_title = next(
            (title for bid, _, _, title, _ in members if bid == canonical_id),
            "?",
        )
        table.add_row(
            str(cid),
            cpkg or "",
            str(cmembers),
            canonical_title,
            sources,
        )
    console.print(table)

    # Show member details for each cluster.
    for cid, cpkg, cmembers, canonical_id in cluster_data:
        members = members_by_cluster.get(cid or -1, [])
        if not members:
            continue
        console.print(f"\n[bold]Cluster {cid}[/bold] ({cmembers} members):")
        mtable = Table()
        mtable.add_column("bug_id", justify="right")
        mtable.add_column("source")
        mtable.add_column("title", overflow="fold")
        mtable.add_column("conf", justify="right")
        for bid, src, sid, title, conf in sorted(members, key=lambda m: -m[4]):
            mtable.add_row(
                str(bid), f"{src}#{sid}",
                title, f"{conf:.2f}",
            )
        console.print(mtable)


@app.command(rich_help_panel="Workflow")
def classify(
    package: Annotated[str | None, typer.Option("--package", "-p")] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Skip LLM calls; show clusters that would be classified"),
    ] = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Reclassify even clusters whose content is unchanged"),
    ] = False,
) -> None:
    """Categorize clusters and assign rank scores.

    Requires OPENROUTER_API_KEY. Writes category + rank_score to Cluster rows
    and creates Categorization audit rows. Clusters whose membership/content is
    unchanged since the last classification are skipped unless --force.
    """
    from blinker.classify.pipeline import classify_and_rank
    from blinker.db import init_db, session_scope
    from blinker.models.cluster import Cluster
    from sqlmodel import select

    init_db()
    settings = get_settings()

    if dry_run:
        with session_scope() as session:
            stmt = select(Cluster)
            if package:
                stmt = stmt.where(Cluster.package == package)
            rows = list(session.exec(stmt.order_by(Cluster.rank_score.desc())))
            cluster_data = [(c.id, c.member_count, c.canonical_bug_id) for c in rows]
        console.print(f"[dim]Dry-run: {len(cluster_data)} clusters would be classified/ranked.[/dim]")
        for cid, members, canonical_id in cluster_data:
            console.print(f"  cluster {cid}: {members} members — canonical bug {canonical_id}")
        return

    if not settings.openrouter_api_key:
        console.print("[red]OPENROUTER_API_KEY is required for classification.[/red]")
        raise typer.Exit(code=2)

    categorized, skipped = classify_and_rank(settings, package=package, force=force)
    console.print(
        f"[green]Classified {categorized} clusters[/green] ({skipped} skipped/unchanged)."
    )


@app.command(rich_help_panel="Workflow")
def actions(
    package: Annotated[str | None, typer.Option("--package", "-p")] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Run rules only; no LLM calls or persistence"),
    ] = False,
    no_llm: Annotated[
        bool,
        typer.Option("--no-llm", help="Skip LLM refinement; persist rule-based actions directly"),
    ] = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Regenerate all actions, ignoring cached content hashes"),
    ] = False,
    no_qdrant: Annotated[
        bool,
        typer.Option("--no-qdrant", help="Skip cross-cluster merge detection (no Qdrant)"),
    ] = False,
) -> None:
    """Generate suggested actions for a package's clusters.

    Analyzes clusters and bugs to produce actionable recommendations (mark
    duplicates, forward upstream, close stale, prioritize, request info,
    split cluster, merge clusters). Uses rules + LLM refinement by default;
    use --no-llm for rule-based actions only, or --dry-run to preview without
    persisting.
    """
    from blinker.actions.pipeline import generate_actions
    from blinker.actions.types import format_action_context
    from blinker.db import init_db

    init_db()
    settings = get_settings()

    if dry_run:
        result = generate_actions(settings, package=package, dry_run=True)
        if not result.candidates:
            console.print("[dim]No candidate actions found.[/dim]")
            return
        table = Table(title=f"Candidate actions ({len(result.candidates)})")
        table.add_column("type", overflow="fold")
        table.add_column("priority")
        table.add_column("cluster", justify="right")
        table.add_column("context", overflow="fold")
        table.add_column("rationale", overflow="fold")
        for a in result.candidates:
            ctx = format_action_context(a.action_type, a.details)
            table.add_row(
                a.action_type.value,
                a.priority.value,
                str(a.cluster_id or "—"),
                ctx or "—",
                a.rationale,
            )
        console.print(table)
        return

    if not settings.openrouter_api_key:
        console.print(
            "[yellow]OPENROUTER_API_KEY not set — actions will use rule-based "
            "detection only (no LLM refinement).[/yellow]"
        )
        console.print("[dim]Set OPENROUTER_API_KEY in .env for LLM-refined rationales.[/dim]")

    qdrant_store = None
    if not no_qdrant:
        try:
            from blinker.embed.qdrant_client import QdrantStore

            qdrant_store = QdrantStore(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key,
            )
        except Exception:
            log.debug("could not connect to Qdrant for merge detection")

    try:
        result = generate_actions(
            settings, package=package, dry_run=False, force=force,
            no_llm=no_llm,
            qdrant_store=qdrant_store,
        )
    finally:
        if qdrant_store is not None:
            qdrant_store.close()

    console.print(
        f"[green]Generated {result.generated} actions[/green] "
        f"({result.reused} reused, {result.superseded} superseded, {result.errors} errors)."
    )


@app.command(rich_help_panel="Inspect")
def report(
    package: Annotated[str, typer.Option("--package", "-p")],
    top_clusters: Annotated[int, typer.Option("--top-clusters", help="Top ranked clusters to show")] = 10,
) -> None:
    """Print a summary report (counts by status/source/category).

    The cluster table shows a 'score' column (0-100) — this is the rank score,
    not the dedup candidate score. See the README 'Scores and what they mean'
    section for details.
    """
    from blinker.db import init_db, session_scope
    from blinker.models.bug import Bug
    from blinker.models.cluster import Cluster
    from sqlmodel import select

    init_db()
    with session_scope() as session:
        stmt = select(Bug).where(Bug.package == package)
        rows = list(session.exec(stmt))
        for b in rows:
            session.refresh(b)
            session.expunge(b)

    if not rows:
        console.print(f"[yellow]No bugs found for package '{package}'.[/yellow]")
        raise typer.Exit(code=0)

    by_source: dict[str, int] = {}
    by_status: dict[str, int] = {}
    for b in rows:
        by_source[b.source.value] = by_source.get(b.source.value, 0) + 1
        by_status[b.status.value] = by_status.get(b.status.value, 0) + 1

    console.print(f"[bold]Report for {package}[/bold]  (total: {len(rows)})")
    table = Table(title="By source")
    table.add_column("source")
    table.add_column("count", justify="right")
    for k, v in sorted(by_source.items()):
        table.add_row(k, str(v))
    console.print(table)

    table = Table(title="By status")
    table.add_column("status")
    table.add_column("count", justify="right")
    for k, v in sorted(by_status.items()):
        table.add_row(k, str(v))
    console.print(table)

    # Cluster ranking table (if any clusters exist).
    with session_scope() as session:
        cluster_rows = list(
            session.exec(
                select(Cluster)
                .where(Cluster.package == package)
                .order_by(Cluster.rank_score.desc())
                .limit(top_clusters)
            )
        )
        # Resolve canonical titles in the same session.
        cluster_data = []
        canonical_ids = [c.canonical_bug_id for c in cluster_rows if c.canonical_bug_id is not None]
        canonical_by_id = {}
        if canonical_ids:
            canonicals = list(session.exec(select(Bug).where(Bug.id.in_(canonical_ids))))  # type: ignore[attr-defined]
            for bug in canonicals:
                session.refresh(bug)
                session.expunge(bug)
                canonical_by_id[bug.id] = bug
        for c in cluster_rows:
            canonical = canonical_by_id.get(c.canonical_bug_id)
            cluster_data.append((
                c.id, c.member_count, c.category or "—",
                c.subcategory or "—", c.rank_score, canonical.title if canonical else "?",
            ))

    if cluster_data:
        table = Table(title=f"Top clusters (rank)  ({len(cluster_rows)} shown)")
        table.add_column("id", justify="right")
        table.add_column("members", justify="right")
        table.add_column("category")
        table.add_column("subcategory")
        table.add_column("score", justify="right")
        table.add_column("canonical title", overflow="fold")
        for cid, members, cat, sub, score, title in cluster_data:
            table.add_row(
                str(cid), str(members), cat, sub,
                f"{score:.1f}", title,
            )
        console.print(table)
    else:
        console.print("[dim]No clusters yet — run `blinker dedup` and `blinker classify`.[/dim]")

    # Suggested actions table (if any actions exist).
    with session_scope() as session:
        from blinker.models.action import ActionStatus, SuggestedAction
        action_rows = list(
            session.exec(
                select(SuggestedAction)
                .where(SuggestedAction.package == package)
                .where(SuggestedAction.status == ActionStatus.PENDING)
                .order_by(SuggestedAction.priority.desc())
                .limit(top_clusters)
            )
        )
    if action_rows:
        import json

        from blinker.actions.types import format_action_context

        atable = Table(title=f"Suggested actions  ({len(action_rows)} shown)")
        atable.add_column("id", justify="right")
        atable.add_column("type", overflow="fold")
        atable.add_column("priority")
        atable.add_column("cluster", justify="right")
        atable.add_column("context", overflow="fold")
        atable.add_column("rationale", overflow="fold")
        for a in action_rows:
            details = None
            if a.details:
                try:
                    details = json.loads(a.details)
                except Exception:
                    pass
            ctx = format_action_context(a.action_type, details)
            atable.add_row(
                str(a.id), a.action_type.value, a.priority.value,
                str(a.cluster_id or "—"),
                ctx or "—",
                a.rationale,
            )
        console.print(atable)


@app.command(rich_help_panel="Serve")
def serve(
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port")] = 8000,
) -> None:
    """Run the FastAPI web dashboard.

    Requires the optional web extras. Install them with:
      uv sync --extra web
    """
    try:
        import uvicorn  # noqa: F401
    except ImportError:
        console.print(
            "[red]Web extras not installed.[/red] "
            "Install them with: [cyan]uv sync --extra web[/cyan]"
        )
        raise typer.Exit(code=2) from None

    from blinker.db import init_db

    init_db()
    settings = get_settings()
    console.print(f"[green]Serving blinker at http://{host}:{port}[/green]")
    uvicorn.run(
        "blinker.api.main:app",
        host=host,
        port=port,
        reload=False,
        log_level=settings.log_level.lower(),
    )


@app.command(rich_help_panel="Setup")
def init() -> None:
    """Create the SQLite schema (idempotent)."""
    from blinker.db import init_db

    init_db()
    console.print("[green]Schema initialized.[/green]")


# ---------------------------------------------------------------------------
# daemon + packages: scheduled, unattended pipeline runs
# ---------------------------------------------------------------------------


@app.command(rich_help_panel="Daemon")
def daemon(
    once: Annotated[
        bool, typer.Option("--once", help="Run one scheduler tick and exit (debugging)")
    ] = False,
    tick_seconds: Annotated[
        int | None, typer.Option("--tick", help="Seconds between scheduler ticks")
    ] = None,
) -> None:
    """Run the blinker daemon: periodically fetch/embed/scan tracked packages.

    Iterates enabled packages (see ``blinker packages``), running
    fetch → embed on the fetch interval and scan (or full verify, classify,
    actions when enabled per package) on the scan interval. Coordinates with
    web/CLI runs via DB locks, so overlaps are skipped safely.
    """
    from blinker.daemon.scheduler import DaemonScheduler

    settings = get_settings()
    scheduler = DaemonScheduler(settings, tick_seconds=tick_seconds)
    if once:
        from blinker.db import init_db
        from blinker.runs import reap_stale_runs

        init_db()
        reap_stale_runs()
        scheduler.run_once()
        return
    console.print(
        f"[green]blinker daemon starting[/green] (tick={scheduler.tick_seconds}s, "
        f"Ctrl-C or SIGTERM to stop)"
    )
    scheduler.run_forever()


packages_app = typer.Typer(
    name="packages",
    help="Manage tracked packages and their daemon schedules.",
    no_args_is_help=True,
)
app.add_typer(packages_app, rich_help_panel="Daemon")


def _get_tracked(session, name: str) -> "TrackedPackage":
    from blinker.models.tracked_package import TrackedPackage
    from sqlmodel import select

    tracked = session.exec(
        select(TrackedPackage).where(TrackedPackage.name == name)
    ).first()
    if tracked is None:
        console.print(f"[red]Package '{name}' is not tracked.[/red] "
                      "Add it with: blinker packages add")
        raise typer.Exit(code=1)
    return tracked


@packages_app.command(name="add")
def packages_add(
    name: Annotated[str, typer.Argument(help="Ubuntu source package name")],
    upstream_repo: Annotated[
        str | None, typer.Option("--upstream-repo", "-r", help="GitHub 'owner/name'")
    ] = None,
    fetch_interval: Annotated[
        int, typer.Option("--fetch-interval", help="Minutes between fetches")
    ] = 60,
    scan_interval: Annotated[
        int, typer.Option("--scan-interval", help="Minutes between dedup scans")
    ] = 360,
    verify: Annotated[
        bool, typer.Option("--verify", help="Also run LLM verify on the scan interval")
    ] = False,
    classify: Annotated[
        bool, typer.Option("--classify", help="Also run classify after dedup")
    ] = False,
    actions: Annotated[
        bool, typer.Option("--actions", help="Also generate actions after dedup")
    ] = False,
) -> None:
    """Register a package for daemon scheduling (or update its schedule)."""
    from blinker.db import init_db, session_scope
    from blinker.models.tracked_package import (
        TrackedPackage,
        validate_package_name,
        validate_upstream_repo,
    )
    from sqlmodel import select

    init_db()
    try:
        name = validate_package_name(name)
        repo = validate_upstream_repo(upstream_repo)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from None

    with session_scope() as session:
        tracked = session.exec(
            select(TrackedPackage).where(TrackedPackage.name == name)
        ).first()
        created = tracked is None
        if created:
            tracked = TrackedPackage(name=name, upstream_repo=repo)
            session.add(tracked)
            console.print(f"[green]Tracking {name}[/green]")
        else:
            console.print(f"[yellow]{name} already tracked — updating schedule[/yellow]")
        if repo:
            tracked.upstream_repo = repo
        tracked.fetch_interval_minutes = max(5, fetch_interval)
        tracked.scan_interval_minutes = max(15, scan_interval)
        tracked.verify_enabled = verify
        tracked.classify_enabled = classify
        tracked.actions_enabled = actions
        tracked.enabled = True
        tracked.updated_at = datetime.now(timezone.utc)
        session.add(tracked)
        session.flush()
        fetch_iv, scan_iv = tracked.fetch_interval_minutes, tracked.scan_interval_minutes

    console.print(
        f"  fetch every {fetch_iv}m, "
        f"scan every {scan_iv}m, "
        f"verify={'on' if verify else 'off'}, classify={'on' if classify else 'off'}, "
        f"actions={'on' if actions else 'off'}"
    )


@packages_app.command(name="list")
def packages_list() -> None:
    """List tracked packages and their schedules."""
    from blinker.db import init_db, session_scope
    from blinker.models.tracked_package import TrackedPackage
    from sqlmodel import select

    init_db()
    with session_scope() as session:
        rows = list(session.exec(select(TrackedPackage).order_by(TrackedPackage.name)))
        for t in rows:
            session.refresh(t)
            session.expunge(t)

    if not rows:
        console.print("[dim]No tracked packages. Add one with: blinker packages add <name>[/dim]")
        return

    table = Table(title=f"Tracked packages ({len(rows)})")
    table.add_column("name")
    table.add_column("enabled")
    table.add_column("upstream")
    table.add_column("fetch", justify="right")
    table.add_column("scan", justify="right")
    table.add_column("LLM stages")
    for t in rows:
        llm = ", ".join(
            s
            for s, on in (
                ("verify", t.verify_enabled),
                ("classify", t.classify_enabled),
                ("actions", t.actions_enabled),
            )
            if on
        )
        table.add_row(
            t.name,
            "[green]yes[/green]" if t.enabled else "[dim]no[/dim]",
            t.upstream_repo or "—",
            f"{t.fetch_interval_minutes}m",
            f"{t.scan_interval_minutes}m",
            llm or "[dim]off[/dim]",
        )
    console.print(table)


@packages_app.command(name="remove")
def packages_remove(name: Annotated[str, typer.Argument()]) -> None:
    """Stop tracking a package (does not delete its bugs/clusters)."""
    from blinker.db import init_db, session_scope

    init_db()
    with session_scope() as session:
        tracked = _get_tracked(session, name)
        session.delete(tracked)
    console.print(f"[green]Removed {name} from tracking.[/green]")


@packages_app.command(name="enable")
def packages_enable(name: Annotated[str, typer.Argument()]) -> None:
    """Enable daemon scheduling for a package."""
    from blinker.db import init_db, session_scope

    init_db()
    with session_scope() as session:
        tracked = _get_tracked(session, name)
        tracked.enabled = True
        tracked.updated_at = datetime.now(timezone.utc)
        session.add(tracked)
    console.print(f"[green]{name} enabled.[/green]")


@packages_app.command(name="disable")
def packages_disable(name: Annotated[str, typer.Argument()]) -> None:
    """Disable daemon scheduling for a package (keeps data + schedule config)."""
    from blinker.db import init_db, session_scope

    init_db()
    with session_scope() as session:
        tracked = _get_tracked(session, name)
        tracked.enabled = False
        tracked.updated_at = datetime.now(timezone.utc)
        session.add(tracked)
    console.print(f"[yellow]{name} disabled.[/yellow]")


def main() -> None:
    app()


if __name__ == "__main__":
    main()

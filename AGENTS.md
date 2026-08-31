# Agent Guide for blinker

## Project overview
`blinker` is a Python CLI + FastAPI web app that centralizes bug status for a single Ubuntu source package. It fetches bugs from Launchpad and a GitHub upstream repo, embeds them in Qdrant, detects likely duplicates via vector similarity + an LLM judge, clusters duplicates with Union-Find, and ranks/categorizes the clusters. A daemon mode (`blinker daemon`) periodically re-runs the pipeline for tracked packages.

## Tech stack
- Python 3.12+, managed with `uv`
- FastAPI + Jinja2 for the web dashboard
- SQLModel + SQLite for relational data
- Qdrant for vector storage (HNSW / cosine)
- Pydantic-AI + OpenRouter for LLM calls
- `launchpadlib` for Launchpad, `PyGithub` for GitHub

## Setup
```bash
uv sync --extra dev --extra local           # CLI + local embeddings + tests
uv sync --extra dev --extra local --extra web  # also install web dashboard
cp .env.example .env
# fill in required credentials (see Environment variables below)
docker compose up -d qdrant
```

The web UI is **entirely optional**. Install the `[web]` extra only if you want the dashboard:
- `uv sync --extra web` installs `fastapi`, `uvicorn`, `jinja2`.
- The `serve` command guards against missing extras and prints a helpful message.
- All CLI commands work without the `[web]` extra.
- The `[web]` extra is included in `[dev]` for convenience.

## Running tests
```bash
uv run pytest
```

## Core CLI workflow
1. `uv run blinker fetch -p <package> -r owner/repo`
2. `uv run blinker embed -p <package>`
3. `uv run blinker dedup scan -p <package>` (CPU-only: candidates + pre-filter)
4. `uv run blinker dedup verify -p <package>` (LLM verification + clustering)
   — Or: `uv run blinker dedup -p <package>` (both in sequence)
5. `uv run blinker dedup audit -p <package> --fix` (adversarial evaluation, optional)
6. `uv run blinker classify -p <package>`
7. `uv run blinker actions -p <package>` (suggested actions: mark dup, forward upstream, etc.)
8. `uv run blinker report -p <package>`
9. `uv run blinker serve`

Or run it unattended: `uv run blinker daemon` (see Daemon mode below).

## Important constraints and preferences
- **Never delete `blinker.db`**. Tests use temporary DBs; production data lives in `./blinker.db`.
- **Never auto-accept a duplicate without LLM verification** (except the high-score auto-accept path, which applies to both k-NN cosine and blocking lexical scores ≥ 0.90). The lexical similarity gate only rejects obvious mismatches.
- **Auto-reject is universal**: pairs (k-NN or blocking) with `score ≤ 0.70` are auto-rejected without an LLM call. Only pairs in (0.70, 0.90) go to the LLM (or cache).
- **`--min-score` is a universal floor**: it applies to the final `CandidatePair.score` for **both** k-NN (cosine) and blocking (lexical Jaccard) pairs, in all scopes (`all`/`cross`/`within`). Blocking-only pairs below this floor are dropped before LLM verification.
- **Version tokens are preserved atomically** (`18.04`, `2.7.18`) by the shared tokenizer in `blocking.py` so upgrade-path bugs referencing different versions don't collide on blocking keys or score artificially high on lexical similarity.
- **The `prefix:` blocking key is only emitted for bugs without a package** (e.g. GitHub issues with no package mapping). Packaged bugs use the `pkg:<package>:sig:<hash>` key instead, which is package-scoped and uses 4 tokens, avoiding O(n²) bucket explosions for packages where most titles share the same first two tokens.
- **Blocking buckets are capped at 50 bugs** (`MAX_BUCKET_SIZE` in `candidates.py`). Buckets larger than this are skipped entirely — they're too coarse to produce useful signal and the O(n²) enumeration wastes CPU.
- **Cluster-aware skip**: pairs where both bugs are already in the same cluster are skipped during candidate generation, avoiding redundant LLM calls on re-runs.
- **Adaptive top_k**: for packages with >5000 bugs, `top_k` is automatically reduced from 15 to 8 to prevent candidate explosion.
- **TF-IDF cosine gate** drops pairs with low lexical specificity (default threshold 0.25) before LLM verification. Uses separate TF-IDF vectorizers for titles, bodies (apport metadata stripped), and extracted tracebacks/errors.
- **Combined score floor** drops one-metric-wonders (high embedding cosine but low TF-IDF) using `embedding × max(title_tfidf, body_tfidf, traceback_tfidf)` (default 0.20).
- **ML classifier** (logistic regression, 14 features) auto-trains on historical `pair_verdicts` + Launchpad `duplicate_of` links at the start of each dedup run when ≥50 verdicts exist. No separate training command or model files. Auto-accepts P>0.85, auto-rejects P<0.15.
- **Adversarial audit** (`dedup audit`) evaluates clusters (finds false positives) and rejected pairs (finds false negatives). Corrected labels are written to `pair_verdicts` and per-package thresholds are adjusted in `package_thresholds`. Use `--fix` to remove false-positive cluster members.
- **`dedup scan`** is CPU-only (no LLM, no API key required); **`dedup verify`** runs LLM verification + clustering; **`dedup`** (bare) runs both in sequence.
- **Unified run records**: every stage (fetch/embed/scan/verify/classify/actions/audit) writes a `pipeline_runs` row via `blinker/runs.py` (`create_run`/`complete_run`/`update_run_counters`). The legacy `fetch_runs`/`dedup_runs` tables are read-only history; the GitHub incremental cursor reads both (max `started_at` wins).
- **Run locks**: `run_locks` rows (unique per `(package, stage)`) coordinate daemon/web/CLI runs. Web triggers return 409 when a stage is locked; the daemon skips silently. Locks expire after 6h so crashes can't deadlock a stage.
- **Heartbeats + reaper**: long stages keep `PipelineRun.heartbeat_at` fresh via `RunHeartbeat` (background thread). At startup, `reap_stale_runs()` fails runs with a heartbeat older than 10 minutes.
- **Daemon mode**: `blinker daemon` ticks every `DAEMON_TICK_SECONDS` (30s) over enabled `packages` rows: fetch+embed on `fetch_interval_minutes`, scan (or full verify when `verify_enabled`) on `scan_interval_minutes`, then classify/actions when enabled. LLM stages are opt-in per package (`verify_enabled`/`classify_enabled`/`actions_enabled`, all default False). Manage via `blinker packages add/list/remove/enable/disable` or the dashboard Schedule panel. SIGTERM/SIGINT → graceful stop after the in-flight batch.
- **LLM cost gating**: `classify_and_rank` skips clusters whose `classification_hash` (member ids + content hashes) is unchanged unless `force=True`; `generate_actions` computes candidate hashes *before* LLM refinement and skips the LLM call when all stored hashes match. This makes scheduled re-runs affordable.
- **Fetch failure semantics**: GitHub page fetches retry 429/5xx with Retry-After-aware backoff (`blinker/utils/http.py`); a page that still fails fails the whole run so the incremental cursor is never advanced past a hole. Launchpad per-task lazy attribute access retries transient errors.
- **Deterministic Qdrant point ids** (`point_id_for_bug`, uuid5 of bug id) make re-embeds idempotent — a crash between Qdrant upsert and SQLite commit can't strand a bug with a zombie `embedding_id`.
- **SQLite runs in WAL mode** with `busy_timeout=5000` (event listener in `db.py`) so daemon + web + CLI can overlap. Adding a new column to an existing `blinker.db` requires a migration; add it to `src/blinker/db.py::_migrate_db()` rather than relying on `SQLModel.metadata.create_all()`. Table-rebuild example: the `suggested_actions` unique-constraint fix (now includes `bug_id`).
- **Dedup scopes:** `all` compares every embedded bug (no cluster awareness on first run), `cross` compares across trackers ( Launchpad ↔ GitHub) using source-specific clusters as representatives, and `within` compares only unclustered bugs inside a single `--source`. Use `--scope` instead of the deprecated `--cross-source-only`.
- Default dedup batch size is **10**.
- Default `--min-title-similarity` is **0.30**.
- Default `--llm-workers` is **2** and `--qdrant-workers` is **4**. Tune down if you hit OpenRouter rate limits; tune up on a fast local Qdrant instance.
- Default `--fetch-workers` is **4** and `--upsert-batch-size` is **100**. Tune up on a fast connection with plenty of memory, tune down on constrained environments.
- GitHub fetch is now backed by `httpx` with parallel page fetches; it defaults to **open** issues only, plus a bounded closed catch-up for already-tracked IDs and skips unchanged issues by `updated_at`.
- `dedup` caches every LLM verdict in the `pair_verdicts` table. Re-runs reuse unchanged pairs and can be interrupted/resumed safely.
- `dedup --scope within` only considers unclustered bugs of the requested `--source`, so it never creates duplicate clusters.
- `dedup --scope cross` uses existing source-specific clusters as representatives; if no source-specific clusters exist yet, it falls back to comparing every unclustered bug across sources.
- Use `--force` with `dedup` to ignore cached verdicts and re-verify everything.
- **Actions pipeline** (`blinker actions`) generates suggested actions using a **hybrid approach**: deterministic rules detect candidate situations (missing duplicate_of links, closed canonical with open members, low-information bodies, etc.), then an LLM agent refines rationales and may discard false positives. Actions are **persisted** in `suggested_actions` with status tracking (`pending`/`dismissed`/`applied`). **Suggest-only** — no automated execution on external trackers.
- **Action types**: `mark_duplicate` (Launchpad missing dup link), `forward_upstream` (cross-source cluster or LP with upstream_repo; falls back to the tracked package's `TrackedPackage.upstream_repo` when individual bugs don't carry one — `details["upstream_repo_source"]` is `"bug"` or `"tracked"`), `close_stale` (canonical closed, members open), `prioritize` (high-rank, all-open, high-severity), `request_info` (low-information body), `split_cluster` (low avg membership confidence), `merge_clusters` (two clusters' canonicals highly similar in Qdrant).
- **`blinker actions --dry-run`** runs rules only (no LLM, no persistence, no API key required). Cross-cluster merge detection uses Qdrant k-NN between canonicals; use `--no-qdrant` to skip it.
- Actions are content-hash invalidated (like `pair_verdicts`): re-runs reuse unchanged actions and mark stale ones as dismissed. Use `--force` to regenerate all.

## Architecture pointers
- `src/blinker/sources/launchpad.py` — uses distribution-level source package (`distro.getSourcePackage`). Imports `duplicate_of` links as `Bug.duplicate_of_source_id`.
- `src/blinker/sources/github.py` — uses direct `httpx` calls and concurrent page fetches (configurable `fetch_workers`); skips pull requests and unchanged issues.
- `src/blinker/cli.py` — batch upserts GitHub bugs with configurable `--upsert-batch-size`; skips unchanged upstream issues by comparing `updated_at`. Dedup is a sub-app with `scan`, `verify`, and `audit` subcommands.
- `src/blinker/dedup/candidates.py` — combines Qdrant k-NN and blocking keys; `--min-score` is a universal floor applied to all pairs. Cluster-aware skip, bucket-size cap (`MAX_BUCKET_SIZE=50`), and adaptive top_k reduce redundant/noisy pairs.
- `src/blinker/dedup/blocking.py` — does **not** emit a bare `pkg:<package>` key anymore; only signature/prefix/trace keys. The `prefix:` key is only emitted for bugs without a package. Tokenizer preserves version sequences (`18.04`) atomically.
- `src/blinker/dedup/similarity.py` — lexical title/body Jaccard gate for blocking pairs; shares the version-aware tokenizer from `blocking.py`.
- `src/blinker/dedup/prefilter.py` — CPU-based ML pre-filter: TfidfGate (title/body/traceback TF-IDF), 14-feature extraction, PairClassifier (logistic regression), apport stripping, traceback extraction.
- `src/blinker/dedup/audit_agent.py` — adversarial LLM agent for auditing clusters + rejected pairs. Stricter system prompt than verify agent.
- `src/blinker/dedup/pair_verdicts.py` — load/save cached LLM verdicts keyed by ordered bug-id pairs + content-hash fingerprints.
- `src/blinker/dedup/clusterer.py` — Union-Find clustering of verified duplicate pairs.
- `src/blinker/models/dedup_run.py` — tracks each `dedup` invocation (status, counters, timing, stage).
- `src/blinker/models/package_thresholds.py` — per-package threshold overrides + audit metrics, adjusted by `dedup audit`.
- `src/blinker/classify/pipeline.py` — classify and rank clusters. Always load cluster IDs and re-fetch the object inside the per-cluster session to avoid `DetachedInstanceError`.
- `src/blinker/classify/rank.py` — deterministic rank score. Treat naive datetimes as UTC before subtracting.
- `src/blinker/actions/rules.py` — deterministic rule detectors for 7 action types (mark_duplicate, forward_upstream, close_stale, prioritize, request_info, split_cluster, merge_clusters).
- `src/blinker/actions/agent.py` — Pydantic-AI agent for refining rule candidates. Mirrors the classify agent wiring.
- `src/blinker/actions/pipeline.py` — actions orchestrator: rules → LLM refinement → persistence with content-hash invalidation. Mirrors the classify pipeline's per-cluster session pattern.
- `src/blinker/models/action.py` — `SuggestedAction` table with status tracking and content-hash invalidation.
- `src/blinker/models/pipeline_run.py` — unified run record for all stages (status, trigger, heartbeat, JSON counters).
- `src/blinker/models/tracked_package.py` — `TrackedPackage` schedule config + package/repo name validation (`validate_package_name`, `validate_upstream_repo`).
- `src/blinker/models/run_lock.py` — DB-backed per-(package, stage) leases with TTL + stale reclaim.
- `src/blinker/runs.py` — shared run bookkeeping: `create_run`/`complete_run`/`update_run_counters`/`reap_stale_runs`/`RunHeartbeat`.
- `src/blinker/logs.py` — plain/JSON logging setup (`configure_logging`) + `with_context` LoggerAdapter.
- `src/blinker/daemon/scheduler.py` — `DaemonScheduler`: tick loop, due logic (last success + interval), per-stage lock + heartbeat, signal handling.
- `src/blinker/utils/http.py` — shared tenacity policy for transient HTTP failures (Retry-After aware). `_WAIT_SCALE=0` in tests.
- `src/blinker/utils/text.py` — shared apport stripping + traceback extraction (used by both `dedup/prefilter.py` and `actions/rules.py`).
- `src/blinker/ui.py` — quiet-mode state and Rich progress-bar helpers.
- `src/blinker/api/main.py` — FastAPI app: JSON API, HTML routes, HTMX partials, SSE streaming. Root `/` is a package index; dashboards at `/packages/<package>`. Bug detail at `/packages/<package>/bugs/<id>`. Cluster detail at `/packages/<package>/clusters/<id>`. Runs at `/packages/<package>/runs` (+ `/runs/<id>` detail). Metrics at `/packages/<package>/metrics`. System status at `/status` (+ `/api/status`). Actions API at `/api/packages/{package}/actions`. Workflow triggers at `/api/packages/{package}/{fetch,embed,dedup,classify,actions}` (all lock-guarded, all write `pipeline_runs`, all return an `HX-Trigger: blinker:runStarted` header the overview page uses to connect SSE). Schedule panel endpoints at `/packages/{package}/schedule` (GET/POST). Active-run badge at `/api/active-runs/badge`. View partials at `/packages/{package}/view/{overview,bugs,clusters,actions}` (HTMX tab swaps). Add package at `POST /packages/add`.
- `src/blinker/api/serializers.py` — centralized dict builders for all models (bug_to_dict, cluster_to_dict, action_to_dict, verdict_to_dict, fetch_run_to_dict, dedup_run_to_dict, thresholds_to_dict).
- `src/blinker/api/runs.py` — background task runner using ThreadPoolExecutor. Tracks active runs via RunRegistry singleton.
- `src/blinker/web/templates/base.html` — shared layout with Tailwind CSS (Grafana-inspired dark theme), HTMX, Alpine.js, Chart.js, vis-network (all via CDN, no npm build step). Dark mode toggle (defaults to dark, persisted via localStorage). Tab bar with SVG icons (inline Heroicons). HTMX-driven tab switching via `#view-content` swap target.
- `src/blinker/web/templates/partials/` — HTMX partial templates: `view_overview.html` (stats + charts + pipeline toolbar), `view_bugs.html` (filter bar + search), `view_clusters.html` (prominent cluster grid), `view_actions.html` (action management), `bug_table.html` (paginated table with filter-preserving URLs), `actions_table.html` (inline dismiss/apply), `stats_cards.html`.
- `src/blinker/cli.py` — `_embed_bugs()`, `_run_dedup_pipeline()`, `_run_dedup_scan_only()`, `_run_dedup_audit()` are reusable functions called by both CLI commands and the web API workflow triggers. The web API routes dedup substages (scan/verify/full/audit) to the appropriate helper.

## Environment variables
| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GITHUB_TOKEN` | no | — | Higher GitHub rate limits; public repos work without it. |
| `OPENROUTER_API_KEY` | yes for `dedup verify`/`dedup audit`/`classify` | — | LLM verification, audit, and categorization. `dedup scan` does NOT require it. |
| `OPENROUTER_CHAT_MODEL` | no | `openai/gpt-4o-mini` | Chat model for categorize/verify/audit agents. |
| `OPENROUTER_EMBEDDING_MODEL` | no | (falls back to local `bge-small-en-v1.5`) | Embedding model; leaving it unset enables local fallback. |
| `QDRANT_URL` | yes | `http://127.0.0.1:6333` | Vector store endpoint. |
| `QDRANT_API_KEY` | no | — | For hosted Qdrant. |
| `SQLITE_PATH` | no | `./blinker.db` | SQLite database path. |
| `LOG_LEVEL` | no | `INFO` | Logging level. |
| `LOG_FORMAT` | no | `plain` | `json` for structured logs (systemd/journald). |
| `DAEMON_TICK_SECONDS` | no | `30` | Seconds between daemon scheduler ticks. |
| `DEDUP_CONFIDENCE_THRESHOLD` | no | `0.7` | Min LLM confidence to merge a pair into a cluster. |
| `DEDUP_TOP_K` | no | `15` | k-NN neighbors per bug during candidate generation. |
| `DEDUP_MIN_TFIDF_SIMILARITY` | no | `0.25` | TF-IDF cosine gate threshold (title/body/traceback). |
| `DEDUP_COMBINED_SCORE_FLOOR` | no | `0.20` | Combined score floor (`emb × max_tfidf`). |
| `DEDUP_CLASSIFIER_ACCEPT_THRESHOLD` | no | `0.85` | Classifier P(duplicate) above which pairs are auto-accepted. |
| `DEDUP_CLASSIFIER_REJECT_THRESHOLD` | no | `0.15` | Classifier P(duplicate) below which pairs are auto-rejected. |
| `DEDUP_CLASSIFIER_MIN_SAMPLES` | no | `50` | Minimum verdicts needed to train the classifier. |
| `DEDUP_ADAPTIVE_TOP_K_THRESHOLD` | no | `5000` | Bug count above which top_k is reduced. |
| `DEDUP_ADAPTIVE_TOP_K_VALUE` | no | `8` | top_k value for large packages. |
| `ACTIONS_MERGE_COSINE_THRESHOLD` | no | `0.90` | Min cosine between canonicals to suggest MERGE_CLUSTERS. |
| `ACTIONS_PRIORITIZE_MIN_RANK` | no | `70` | Min rank_score for PRIORITIZE action. |
| `ACTIONS_SPLIT_MIN_CONFIDENCE` | no | `0.7` | Below this avg membership confidence → SPLIT_CLUSTER. |
| `ACTIONS_INFO_MIN_BODY_CHARS` | no | `200` | Below this (post-apport-strip) → REQUEST_INFO. |
| `LAUNCHPAD_CONSUMER_KEY` | no | — | Only for private Launchpad projects. |
| `LAUNCHPAD_ACCESS_TOKEN` | no | — | Only for private Launchpad projects. |

## Deployment notes
- The production artifact is the Python package plus a Qdrant instance and a persistent `SQLITE_PATH` volume.
- `docker compose up -d qdrant` is the simplest local/CI Qdrant setup.
- Example user systemd units live in `deploy/` (`blinker-daemon.service`, `blinker-web.service`) — adjust `WorkingDirectory`/`EnvironmentFile` paths, then `systemctl --user enable --now blinker-daemon`. They set `LOG_FORMAT=json` for journald.
- The FastAPI server runs single-process by default; scale horizontally if needed, with a shared SQLite file on a single node or a proper database for multi-node deployments.
- Back up `blinker.db` before schema migrations; SQLModel auto-creates tables but does not migrate.
- Keep `.env` out of version control; it contains secrets.

## Debugging tips
- Run a command with `--verbose` (or `-v`) for DEBUG logging.
- Use `--quiet` (or `-q`) to suppress progress bars and reduce logging.
- Use `blinker dedup ... --dry-run` to preview candidate pairs without LLM calls.
- Use `blinker classify ... --dry-run` to list clusters that would be processed.
- Use `blinker actions --dry-run` to preview candidate actions without LLM calls or persistence.
- If `dedup` seems to skip pairs you expect to be re-verified, use `--force` to ignore cached verdicts.
- If you see `DetachedInstanceError`, an ORM object was carried across a `session_scope()` boundary. Fix: pass IDs and reload with `session.get(Model, id)`.
- If `classify` fails on datetime math, upstream returned a naive `updated_at`. Convert with `.replace(tzinfo=timezone.utc)` before subtraction.
- If GitHub fetch fails with a type error, check that `since=None` is not being passed to `repo.get_issues()`.
- If `blinker --help` is slow, you accidentally imported a heavy module at CLI import time. Defer imports into functions.
- Adding a new column to an existing `blinker.db` requires a migration; add it to `src/blinker/db.py::_migrate_db()` rather than relying on `SQLModel.metadata.create_all()`.

## Common pitfalls
- **DetachedInstanceError**: never carry SQLModel objects across `session_scope()` boundaries. Pass IDs, then `session.get(Model, id)` in the new scope.
- **offset-naive vs offset-aware datetimes**: upstream sources may return naive `updated_at`. Convert to UTC before arithmetic.
- **GitHub `since=None`**: omit the kwarg; PyGithub rejects `None`.
- **Launchpad `bug.tags`**: list of strings, not objects.
- **Lazy imports**: heavy imports (embedders, sources, agents) are deferred so `blinker --help` stays fast.

## Style conventions
- Use type hints.
- Keep minimal changes; follow existing patterns.
- Add or update tests for dedup/classify/actions/API changes.
- Update `README.md` for user-facing CLI changes.

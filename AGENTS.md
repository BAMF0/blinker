# Agent Guide for blinker

## Project overview
`blinker` is a Python CLI + FastAPI web app that centralizes bug status for a single Ubuntu source package. It fetches bugs from Launchpad and a GitHub upstream repo, embeds them in Qdrant, detects likely duplicates via vector similarity + an LLM judge, clusters duplicates with Union-Find, and ranks/categorizes the clusters.

## Tech stack
- Python 3.12+, managed with `uv`
- FastAPI + Jinja2 for the web dashboard
- SQLModel + SQLite for relational data
- Qdrant for vector storage (HNSW / cosine)
- Pydantic-AI + OpenRouter for LLM calls
- `launchpadlib` for Launchpad, `PyGithub` for GitHub

## Setup
```bash
uv sync --extra dev --extra local
cp .env.example .env
# fill in required credentials (see Environment variables below)
docker compose up -d qdrant
```

## Running tests
```bash
uv run pytest
```

## Core CLI workflow
1. `uv run blinker fetch -p <package> -r owner/repo`
2. `uv run blinker embed -p <package>`
3. `uv run blinker dedup -p <package> --cross-source-only --dry-run`
4. `uv run blinker dedup -p <package> --cross-source-only`
5. `uv run blinker classify -p <package>`
6. `uv run blinker report -p <package>`
7. `uv run blinker serve`

## Important constraints and preferences
- **Never delete `blinker.db`**. Tests use temporary DBs; production data lives in `./blinker.db`.
- **Never auto-accept a duplicate without LLM verification** (except the high cosine auto-accept path). The lexical similarity gate only rejects obvious mismatches.
- **Cross-source-only is opt-in** (`--cross-source-only`), not the default.
- Default dedup batch size is **10**.
- Default `--min-title-similarity` is **0.10**.
- Default `--llm-workers` is **2** and `--qdrant-workers` is **4**. Tune down if you hit OpenRouter rate limits; tune up on a fast local Qdrant instance.
- Default `--fetch-workers` is **4** and `--upsert-batch-size` is **100**. Tune up on a fast connection with plenty of memory, tune down on constrained environments.
- GitHub fetch is now backed by `httpx` with parallel page fetches; it defaults to **open** issues only, plus a bounded closed catch-up for already-tracked IDs and skips unchanged issues by `updated_at`.
- `dedup` caches every LLM verdict in the `pair_verdicts` table. Re-runs reuse unchanged pairs and can be interrupted/resumed safely.
- Use `--force` with `dedup` to ignore cached verdicts and re-verify everything.

## Architecture pointers
- `src/blinker/sources/launchpad.py` — uses distribution-level source package (`distro.getSourcePackage`).
- `src/blinker/sources/github.py` — uses direct `httpx` calls and concurrent page fetches (configurable `fetch_workers`); skips pull requests and unchanged issues.
- `src/blinker/cli.py` — batch upserts GitHub bugs with configurable `--upsert-batch-size`; skips unchanged upstream issues by comparing `updated_at`.
- `src/blinker/dedup/candidates.py` — combines Qdrant k-NN and blocking keys.
- `src/blinker/dedup/blocking.py` — does **not** emit a bare `pkg:<package>` key anymore; only signature/prefix/trace keys.
- `src/blinker/dedup/similarity.py` — lexical title/body Jaccard gate for blocking pairs.
- `src/blinker/dedup/pair_verdicts.py` — load/save cached LLM verdicts keyed by ordered bug-id pairs + content-hash fingerprints.
- `src/blinker/dedup/clusterer.py` — Union-Find clustering of verified duplicate pairs.
- `src/blinker/models/dedup_run.py` — tracks each `dedup` invocation (status, counters, timing).
- `src/blinker/classify/pipeline.py` — classify and rank clusters. Always load cluster IDs and re-fetch the object inside the per-cluster session to avoid `DetachedInstanceError`.
- `src/blinker/classify/rank.py` — deterministic rank score. Treat naive datetimes as UTC before subtracting.
- `src/blinker/ui.py` — quiet-mode state and Rich progress-bar helpers.
- `src/blinker/api/main.py` — root `/` is a package index; dashboards live at `/packages/<package>`.

## Environment variables
| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GITHUB_TOKEN` | no | — | Higher GitHub rate limits; public repos work without it. |
| `OPENROUTER_API_KEY` | yes for `dedup`/`classify` | — | LLM verification and categorization. |
| `OPENROUTER_CHAT_MODEL` | no | `openai/gpt-4o-mini` | Chat model for categorize/verify agents. |
| `OPENROUTER_EMBEDDING_MODEL` | no | (falls back to local `bge-small-en-v1.5`) | Embedding model; leaving it unset enables local fallback. |
| `QDRANT_URL` | yes | `http://127.0.0.1:6333` | Vector store endpoint. |
| `QDRANT_API_KEY` | no | — | For hosted Qdrant. |
| `SQLITE_PATH` | no | `./blinker.db` | SQLite database path. |
| `LOG_LEVEL` | no | `INFO` | Logging level. |
| `DEDUP_CONFIDENCE_THRESHOLD` | no | `0.7` | Min LLM confidence to merge a pair into a cluster. |
| `DEDUP_TOP_K` | no | `15` | k-NN neighbors per bug during candidate generation. |
| `LAUNCHPAD_CONSUMER_KEY` | no | — | Only for private Launchpad projects. |
| `LAUNCHPAD_ACCESS_TOKEN` | no | — | Only for private Launchpad projects. |

## Deployment notes
- The production artifact is the Python package plus a Qdrant instance and a persistent `SQLITE_PATH` volume.
- `docker compose up -d qdrant` is the simplest local/CI Qdrant setup.
- The FastAPI server runs single-process by default; scale horizontally if needed, with a shared SQLite file on a single node or a proper database for multi-node deployments.
- Back up `blinker.db` before schema migrations; SQLModel auto-creates tables but does not migrate.
- Keep `.env` out of version control; it contains secrets.

## Debugging tips
- Run a command with `--verbose` (or `-v`) for DEBUG logging.
- Use `--quiet` (or `-q`) to suppress progress bars and reduce logging.
- Use `blinker dedup ... --dry-run` to preview candidate pairs without LLM calls.
- Use `blinker classify ... --dry-run` to list clusters that would be processed.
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
- Add or update tests for dedup/classify/API changes.
- Update `README.md` for user-facing CLI changes.

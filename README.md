# blinker

Centralized bug status for a single Ubuntu package. `blinker` pulls bugs from
Launchpad and upstream GitHub issue trackers, embeds them, detects likely
duplicates with vector similarity + an LLM judge, clusters them with a
Union-Find data structure, and ranks/categorizes the clusters so you can see
where the most important issues lie.

## What it does

1. **Fetch** — pulls bug data from Launchpad (`launchpadlib`) and/or GitHub
   (`httpx` with parallel page fetches) and stores a normalized copy in SQLite.
2. **Embed** — turns bug text into dense vectors using either OpenRouter or a
   local ONNX model (`fastembed`), stored in Qdrant.
3. **Dedup** — combines Qdrant k-NN search with cheap blocking keys to find
   candidate duplicate pairs, then uses a Pydantic-AI agent (via OpenRouter) to
   verify them.
4. **Cluster** — feeds verified duplicates into a Union-Find structure and
   persists the clusters.
5. **Classify & rank** — another agent categorizes each cluster and a
   deterministic heuristic scores it by severity, cluster size, recency, and
   open-bug ratio.
6. **Actions** — deterministic rules detect candidate actions (missing
   duplicate_of links, closed canonical with open members, low-information
   bodies, etc.), then an LLM agent refines rationales. Actions are persisted
   with status tracking (pending/dismissed/applied).
7. **Serve** — FastAPI dashboard with JSON API and an HTML report.

## Quick start

### 1. Install dependencies

This project uses [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev --extra local           # CLI + local embeddings + tests
uv sync --extra dev --extra local --extra web  # also install web dashboard
```

- `--extra local` installs `fastembed` for local embedding fallback.
- `--extra dev` installs pytest and test utilities.
- `--extra web` installs `fastapi`, `uvicorn`, `jinja2` for the web dashboard
  (optional — all CLI commands work without it).

### 2. Configure environment

Copy the example file and fill in your credentials:

```bash
cp .env.example .env
```

At minimum you need:

| Variable | Why |
|----------|-----|
| `GITHUB_TOKEN` | Higher GitHub API rate limits; read-only on public repos works without it. |
| `OPENROUTER_API_KEY` | Required for LLM duplicate verification and categorization. |
| `OPENROUTER_CHAT_MODEL` | Defaults to `openai/gpt-4o-mini`; any OpenRouter chat model works. |
| `OPENROUTER_EMBEDDING_MODEL` | Optional. If unset, `blinker` falls back to the local `bge-small-en-v1.5` model. |

Launchpad anonymous read access is enough for public bugs, so Launchpad
credentials are optional.

### 3. Start Qdrant

Vectors are stored in Qdrant. The easiest way to run it locally:

```bash
docker compose up -d qdrant
# or with podman:
podman run -d --name blinker-qdrant -p 6333:6333 -p 6334:6334 docker.io/qdrant/qdrant:latest
```

### 4. Run the pipeline

For an Ubuntu source package with a known upstream GitHub repo:

```bash
# 1. Fetch bugs (incremental by default; fetches open issues, then checks
#    recently-updated closed issues for already-tracked IDs).
uv run blinker fetch -p <package> -r owner/repo

# Tune fetch concurrency and batch size if needed:
#   --fetch-workers 8          concurrent GitHub page fetches (default 4)
#   --upsert-batch-size 50     bugs per SQLite transaction (default 100)
uv run blinker fetch -p <package> -r owner/repo --fetch-workers 8 --upsert-batch-size 50

# 2. Embed them (local fallback if no OpenRouter embedding model configured)
uv run blinker embed -p <package>

# 3. Find and verify duplicates, then cluster them
#    scope can be `all` (default), `cross` (Launchpad <-> GitHub), or `within`.
uv run blinker dedup -p <package> --scope cross

# Within a single source (e.g. GitHub-only duplicates)
uv run blinker dedup -p <package> --scope within --source github

# You can also control thresholds, batching, caching, and concurrency:
#   --scope cross              only compare Launchpad <-> GitHub (fewer LLM calls)
#   --scope within --source X  only compare bugs already inside source X
#   --min-score 0.70           keep only higher-confidence embedding neighbours
#   --min-title-similarity 0.1 lexical gate for blocking-only candidates (default 0.30)
#   --batch-size 20            verify 20 pairs per LLM prompt
#   --llm-workers 4            concurrent LLM batches (default 2)
#   --qdrant-workers 8         concurrent Qdrant searches (default 4)
#   --force                    ignore cached verdicts and re-verify everything
#   --quiet                    suppress progress bars and per-pair output
uv run blinker dedup -p <package> --scope cross --min-score 0.70 --batch-size 20

# Tighten the lexical gate if you are getting too many blocking candidates.
uv run blinker dedup -p <package> --scope cross --min-title-similarity 0.20

# Preview candidates without calling the LLM
uv run blinker dedup -p <package> --scope cross --dry-run

# Dedup is resumable: pair verdicts are cached after every batch. If you press
# Ctrl+C, you will be asked whether to stop and save progress.

# 4. Categorize and rank clusters
uv run blinker classify -p <package>

# 5. Generate suggested actions
uv run blinker actions -p <package>
# Preview actions without LLM calls or persistence:
uv run blinker actions -p <package> --dry-run

# 6. CLI report
uv run blinker report -p <package>

# 7. Web dashboard
uv run blinker serve
```

Then open:

- Package index: `http://127.0.0.1:8000/`
- Package dashboard: `http://127.0.0.1:8000/packages/<package>`
- Bug detail: `http://127.0.0.1:8000/packages/<package>/bugs/<bug_id>`
- Cluster detail: `http://127.0.0.1:8000/packages/<package>/clusters/<cluster_id>`
- Pipeline runs: `http://127.0.0.1:8000/packages/<package>/runs`
- Quality metrics: `http://127.0.0.1:8000/packages/<package>/metrics`
- System status: `http://127.0.0.1:8000/status`
- API docs: `http://127.0.0.1:8000/docs`
- Report JSON: `http://127.0.0.1:8000/api/packages/<package>/report`

The dashboard supports the full CLI workflow from the browser:

- **Fetch, embed, dedup, classify, actions** can all be triggered from the
  pipeline control panel (buttons are numbered in workflow order).
- Dedup has four substages: **Scan** (CPU-only), **Verify** (LLM), **Full**
  (scan + verify), and **Audit** (adversarial evaluation).
- Live progress is streamed via SSE (Server-Sent Events).
- The **Schedule** panel on each dashboard configures the daemon (see below).
- Bug/cluster/action tables support pagination, filtering, and search via HTMX.
- Charts show bug distribution by source, status, category, and rank score.
- Cluster detail pages include an interactive relationship graph (vis-network).
- Suggested actions can be dismissed or marked as applied inline.
- Add new packages directly from the web UI.
- Triggering a stage while one is already running for that package returns
  HTTP 409 — runs are mutually exclusive via DB-backed locks.

## Daemon mode (periodic automation)

`blinker daemon` runs a lightweight scheduler that keeps tracked packages
fresh without manual CLI runs:

```bash
# Register a package (done automatically by `blinker fetch` and the web UI's
# "Add Package"):
uv run blinker packages add systemd -r systemd/systemd --fetch-interval 60 --scan-interval 360

# Opt into the LLM-spending stages (off by default):
uv run blinker packages add systemd --verify --classify --actions

uv run blinker packages list       # show schedules
uv run blinker packages disable systemd   # pause without deleting data

# Run the scheduler (Ctrl-C or SIGTERM stops gracefully):
uv run blinker daemon
uv run blinker daemon --once       # single tick, for debugging
```

Per cycle, for each enabled package, the daemon runs:

1. **fetch** (Launchpad + GitHub) on the fetch interval, then **embed** if
   there are new/changed bugs.
2. On the scan interval: **dedup scan** (CPU-only) — or the full **verify**
   pipeline when `verify_enabled` is set — followed by **classify** and
   **actions** when those are enabled per package.

Key behaviors:

- **Coordination**: daemon, web UI, and CLI runs take per-(package, stage)
  locks in SQLite, so overlapping runs skip rather than corrupt each other.
- **Cost control**: `classify` and `actions` skip clusters whose content
  hasn't changed since the last run (no LLM calls for unchanged data).
- **Observability**: every stage writes a `pipeline_runs` row (status,
  counters, error, heartbeat) shown on the Runs page; runs whose heartbeat
  stops are marked failed ("reaped") at startup.
- **systemd** units for the daemon and the web UI ship in `deploy/`:
  `blinker-daemon.service`, `blinker-web.service`. Set `LOG_FORMAT=json` for
  structured journald logs (the units already do).

### Incremental sync

By default `fetch` is incremental:

- **GitHub** fetches only **open** issues. On subsequent runs it uses the last
  successful fetch time as `since` for open issues, and also checks recently
  updated **closed** issues for IDs it already tracks so their status is updated
  without pulling the entire closed backlog. Unchanged issues are skipped by
  comparing the upstream `updated_at` to the stored value.
- **Launchpad** re-fetches the full list but only writes rows whose content hash
  changed.

When a bug's content changes, its old Qdrant embedding is invalidated and the
next `embed` run re-embeds only the changed bugs.

Use `--full` to force a full snapshot and `--limit`/`-n` to cap the number of
bugs fetched per source:

```bash
uv run blinker fetch -p <package> -r owner/repo --full -n 200
```

## CLI commands

Commands are grouped in `--help` by workflow. The typical order is:

```text
Workflow  (run in this order)
  1. fetch     Fetch bugs from configured sources and persist to SQLite.
  2. embed     Embed bugs into Qdrant. Skips bugs already embedded unless --force.
  3. dedup     Find duplicate candidates via k-NN (Qdrant) + blocking keys.
               Subcommands: scan (CPU-only), verify (LLM), audit (adversarial).
  4. classify  Categorize clusters and assign rank scores.
  5. actions   Generate suggested actions for a package's clusters.
  6. report    Print a summary report (counts by status/source/category).

Inspect
  bugs      List bugs in the local DB.
  clusters  List duplicate clusters.
  report    Print a summary report (counts by status/source/category).

Serve
  serve     Run the FastAPI web dashboard.

Daemon
  daemon    Run the blinker daemon: periodically fetch/embed/scan tracked packages.
  packages  Manage tracked packages and their daemon schedules.

Setup
  init      Create the SQLite schema (idempotent).
```

`blinker --help` prints this order at the bottom of the help output.

## Scores and what they mean

blinker surfaces three distinct "score" columns. They measure different things
and live in different ranges — here's what each one means:

| Where you see it | Column | Range | What it means |
|---|---|---|---|
| `dedup --dry-run`, `dedup scan` candidate table | `score` | 0–1 | **Candidate similarity.** For k-NN pairs this is the cosine similarity between bug embeddings (Qdrant). For blocking-only pairs (no k-NN hit) it's the lexical Jaccard similarity of title/body tokens. `--min-score` is a universal floor on this value. |
| `report`, dashboard cluster grid | `score` | 0–100 | **Rank score.** A deterministic heuristic combining severity, cluster size, recency, and the fraction of still-open bugs. Formula: `100 × max_severity × min(members, 5) × recency × (0.3 + 0.7 × open_ratio)`. Higher = more impactful. The `rank_basis` column breaks down the inputs. |
| `clusters` member table, cluster detail page | `conf` | 0–1 | **Membership confidence.** The LLM verdict confidence that this bug is a duplicate of the cluster's canonical. Averaged across members as `avg_confidence` (used by the `split_cluster` action when it drops below `ACTIONS_SPLIT_MIN_CONFIDENCE`). |

### Auto-accept / auto-reject thresholds (dedup)

Candidate pairs never go straight to the LLM. Before verification:

- **Auto-accept** (no LLM call): k-NN cosine or blocking lexical score ≥ `0.90`.
- **Auto-reject** (no LLM call): score ≤ `0.70`.
- **LLM verification**: scores in `(0.70, 0.90)`, after passing the TF-IDF
  gate and optional ML classifier.
- **ML classifier** (when ≥ `DEDUP_CLASSIFIER_MIN_SAMPLES` verdicts exist):
  auto-accepts P > `DEDUP_CLASSIFIER_ACCEPT_THRESHOLD`, auto-rejects
  P < `DEDUP_CLASSIFIER_REJECT_THRESHOLD`.

## Architecture

- **Language**: Python 3.12+ with FastAPI, SQLModel, Pydantic-AI, Typer, Qdrant
- **Relational store**: SQLite (`blinker.db` by default)
- **Vector store**: Qdrant with HNSW/cosine indexing
- **Duplicate detection**: vector k-NN + blocking keys, lexical title/body
  similarity gate, LLM verification, Union-Find clustering
- **Ranking**: deterministic heuristic using severity, cluster size, recency,
  and open-bug ratio
- **Suggested actions**: hybrid rules + LLM agent producing persisted
  recommendations (mark duplicates, forward upstream, close stale, prioritize,
  request info, split cluster, merge clusters) with status tracking
- **Web UI**: optional `[web]` extra — Tailwind CSS, HTMX, Alpine.js, Chart.js,
  vis-network (all via CDN, no npm build step). Grafana-inspired dark theme.

## Tests

```bash
uv run pytest
```

## License

This project is licensed under the [GNU General Public License v3.0](LICENSE).

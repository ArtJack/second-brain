# second-brain

[![ci](https://github.com/ArtJack/second-brain/actions/workflows/ci.yml/badge.svg)](https://github.com/ArtJack/second-brain/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A local-first personal RAG assistant. Point it at your notes, docs and code, ask a
question, and get an answer **cited to your own sources** — with a structured verdict on
whether the answer was actually grounded in them. Free local models by default; one
environment change routes it through a gateway to a hosted model instead.

It is a CLI, an HTTP API and an **MCP server**, so Claude Code, Claude Desktop or any
other MCP client can query and teach the same brain.

## Requirements

- **Python 3.11+** and [uv](https://docs.astral.sh/uv/getting-started/installation/)
- **An OpenAI-compatible endpoint for embeddings and chat.** The default is a local
  [Ollama](https://ollama.com) on `127.0.0.1:11434` — no key, no cost:

  ```bash
  ollama pull nomic-embed-text    # embeddings (EMBED_MODEL)
  ollama pull llama3.1:8b         # answers    (CHAT_MODEL)
  ```

  Anything that speaks the OpenAI API works instead — set `OPENAI_BASE_URL`,
  `OPENAI_API_KEY`, `EMBED_MODEL` and `CHAT_MODEL` in `.env`.

## Quickstart

```bash
git clone https://github.com/ArtJack/second-brain && cd second-brain
uv sync
cp .env.example .env
sb ingest ~/Notes                       # any file or folder: md, txt, pdf, code…
sb ask "what did I decide about the gateway routing?"
```

The answer prints with the sources it used and how far each one was from the question. If
nothing relevant was retrieved, it says so instead of guessing.

Examples below use the short `sb` and `artjeck` commands. They are installed into the
project's virtualenv, so either activate it (`source .venv/bin/activate`) or prefix each
command with `uv run`.

```bash
artjeck                      # conversational mode: ask, /learn, /ingest, /task
sb learn "The example-app staging server is staging.example.com."
sb recall "staging server"   # raw retrieved chunks, no model call
sb status                    # what is indexed, where it lives, free space
sb chat                      # interactive question loop over the brain
sb overnight                 # safe nightly scan: ingest changed files + write a report
sb morning                   # daily briefing from overnight runs, tasks, and cited RAG
sb gc --dry-run              # show chunks whose source file is gone; drop the flag to remove them
sb keyword-reindex --corpus all   # one-off backfill for collections ingested before the keyword index
sb eval                      # retrieval benchmark (add --answers for chat-model checks)
sb eval --answers --trace-output data/eval-traces.json
sb eval-intake               # build a private 100-question benchmark in the terminal
SB_COLLECTION=second_brain_regression sb eval evals/regression.json --ingest-corpus
```

## Why it's built this way (the interesting decisions)

- **OpenAI-compatible everywhere.** `llm.py` talks to one OpenAI-style endpoint. Default is
  a local Ollama directly (free, no key, both models warm). Switch to `.env.gateway` and the
  *same code* routes through the LiteLLM gateway — free local embeddings + Claude for the
  answer, with a budget cap. Develop for free, ship with quality, zero code change.
- **Citations are mandatory.** The system prompt forces the model to answer *only* from
  retrieved context and cite `[n]`; the CLI prints the source files + distances. No source,
  no claim — that's the trust signal that separates a real RAG product from a demo.
- **Hybrid retrieval rescues exact lookups.** Vector search finds semantic matches; a
  persisted SQLite FTS5 index rescues the exact section and list lookups embeddings miss.
  The two ranked lists are fused by reciprocal rank rather than by score, because a cosine
  distance and a BM25-derived one share no scale and pretending otherwise is how a fusion
  quietly becomes a coin flip. Keyword hits expand to adjacent chunks, the result is capped
  at `k`, and every answer still has to be cited. `SB_HYBRID` toggles it for A/B checks.
- **Learning is explicit and inspectable.** `sb learn` and `/learn` in agent mode write
  Markdown memory files under `SB_MEMORY_DIR`, then ingest them through the same cited RAG
  pipeline. The model does not silently save its own guesses as truth.
- **Agent workflow is explicit.** Artjeck routes each console turn through a LangGraph
  workflow that can answer, learn, ingest files, and manage tasks.
- **Tasks are structured.** `SB_STATE_DB` is a SQLite database for durable tasks and
  assistant state. It is separate from semantic memory.
- **Lean, not framework-soup.** Small codebase, the OpenAI SDK + Chroma/Qdrant, no LangChain. You can
  read every step of the pipeline (chunk → embed → store → retrieve → ground → cite),
  which is the point: when an answer is wrong you can find out where.
- **Local-first, lab-ready vector store.** Chroma on disk is the default zero-infra path.
  Set `SB_STORE=qdrant` to use the AI Lab's hosted Qdrant service without changing CLI code.

## Architecture

```
files ──▶ ingest.py ──chunk──▶ llm.embed ──▶ Store (Chroma or Qdrant)
                                                  │
learn ──▶ memory.py ──markdown──▶ ingest.py ──────┤
                                                  │
question ──▶ LangGraph ──ask──▶ Store.query ──top-k──▶ llm.answer ──▶ cited answer
              │
              ├─learn──▶ memory.py
              ├─ingest─▶ ingest.py
              └─task───▶ SQLite (`SB_STATE_DB`)
```

## Roadmap

- [x] Swap Chroma → lab **Qdrant** (hosted vector DB)
- [x] Explicit learned memory (`sb learn`, `/learn` in agent mode)
- [x] LangGraph turn workflow + SQLite task store
- [x] **Hybrid search** (vector + BM25 keyword) — keyword rescue for exact section/list lookups, off via `SB_HYBRID=0`
- [x] Wrap as an **MCP server** so Claude Desktop / Claude Code can query your brain directly ([docs](docs/MCP.md))
- [x] **Eval harness**: benchmarks, rubric checks, local traces/spans, and trajectories ([docs](docs/EVALUATION.md))
- [~] **Web UI** (Next.js, in `web/`) — the public demo was retired on 2026-11-21; owner mode + sandbox in progress

## MCP server

Expose the brain to any MCP client (Claude Code, Claude Desktop, a native mobile or desktop
client) so an agent can query and teach it directly. It reuses this engine, so it inherits
the free-local-model gateway defaults — **no extra cost**. Full guide: **[docs/MCP.md](docs/MCP.md)**.

```bash
uv run sb-mcp                       # stdio (local clients launch it as a subprocess)
SB_MCP_TRANSPORT=http \
SB_MCP_HOST=0.0.0.0 SB_MCP_PORT=8848 \
SB_MCP_TOKEN=$(openssl rand -hex 24) uv run sb-mcp   # Streamable HTTP, token-protected
```

Tools: `ask` (cited answer), `recall` (raw chunks, no model call), `ingest`, `learn`,
`forget`, `list_tasks`, `add_task`, `complete_task`, `status`. Claude Code auto-loads the stdio
server from the repo's `.mcp.json` — just run `claude` here (works over SSH too).
Inspect interactively with `npx @modelcontextprotocol/inspector`.

## Config

`.env` (see `.env.example` / `.env.gateway.example`): `OPENAI_BASE_URL`, `OPENAI_API_KEY`,
`EMBED_MODEL`, `CHAT_MODEL`, `SB_STORE`, `SB_COLLECTION`, `SB_MEMORY_DIR`, `SB_STATE_DB`,
and retrieval knobs `SB_CHUNK_SIZE` / `SB_CHUNK_OVERLAP` / `SB_TOP_K` / `SB_HYBRID`.

Everything written to disk defaults to a folder inside the checkout, so a clone works with
no configuration at all. A relative value is resolved against the checkout, not against
your current directory, so a command run from anywhere opens the same store:

| Variable | Default | Holds |
|---|---|---|
| `SB_DATA` | `./data/chroma` | the Chroma vector store |
| `SB_MEMORY_DIR` | `./data/memory` | learned memories, as Markdown |
| `SB_STATE_DB` | `./data/artjeck.sqlite3` | tasks and assistant state |
| `SB_WEB_DIR` | `./data/web` | notes saved by `sb web-check` |
| `SB_BROWSER_DIR` | `./data/browser` | notes and screenshots from `sb browser-check` |
| `SB_PROJECT_CONTEXT_DIR` | `./data/project-context` | generated project notes |
| `SB_EXTRA_STORAGE_PATHS` | — | extra filesystems `sb status` reports free space for |

### Chroma default

```bash
SB_STORE=chroma
SB_DATA=./data/chroma
SB_MEMORY_DIR=./data/memory
SB_STATE_DB=./data/artjeck.sqlite3
```

### Qdrant

```bash
SB_STORE=qdrant
QDRANT_URL=http://127.0.0.1:6333
QDRANT_API_KEY=<your Qdrant API key>
```

After switching stores, ingest again because Chroma and Qdrant keep separate collections.

## Storage Policy

Split by cost, so the machine you sit at stays light:

- The host you run the CLI on keeps the code and the small SQLite state DB.
- A larger volume keeps learned Markdown memories, big source files, exports, and backups.
- Qdrant holds the heavy vector index once `QDRANT_API_KEY` is configured — on a GPU host
  if you have one, since that is usually where the embedding model already lives.

An `.env` shape that follows it (adjust the paths to your own volume):

```bash
SB_MEMORY_DIR=/path/to/volume/memory
SB_STATE_DB=./data/artjeck.sqlite3
QDRANT_URL=http://127.0.0.1:6333
```

Put large documents under that volume's inbox, then ingest from there:

```bash
artjeck
/ingest /path/to/volume/inbox
```

## Learning

Teach a fact directly:

```bash
sb learn "The example-app staging server is staging.example.com."
sb ask "Where is the example-app staging server?"
```

Use agent mode:

```bash
artjeck
/learn The AI Lab gateway is the preferred front door for shared model routing.
What is the preferred front door for shared model routing?
/ingest ~/Notes
/task Review new lease documents
/tasks
/done 1
/exit
```

Learned memories are normal Markdown files in `SB_MEMORY_DIR`, so you can inspect, edit,
delete, or re-ingest them. This keeps learning controlled: the system learns from what you
teach it, not from unverified model guesses.

## Overnight worker

The overnight worker is the safe "make him smarter while I sleep" loop. It scans configured
folders, ingests new or changed supported files, extracts likely tasks into a report, and
writes an audit trail under `data/overnight/`. It does not edit, move, delete, send, or
buy anything.

First run it manually:

```bash
sb overnight --dry-run
sb overnight
```

The first run creates `data/overnight/config.json`. Edit `targets` there to point at your
real inboxes or synced network folders. Reports land in `data/overnight/reports/`.

### Routing a target to a collection

A target is normally a string, and everything found under it is ingested into the default
collection:

```json
"targets": ["~/Projects/second-brain", "~/Projects/engineering-docs"]
```

A target may instead be an object naming the collection it belongs to:

```json
"targets": [
  "~/Projects/second-brain",
  { "path": "~/Reference", "collection": "second_brain_reference" }
]
```

Both forms can appear in the same list, so an existing config needs no changes. The report
names the collection for a file only when it is not the default.

This exists because reference material — syllabi, standards, documentation you keep but
did not write — belongs in its own collection, so a question about your own work cannot be
answered out of someone else's textbook. Without a collection on the target, the nightly
scan ingested everything back into the default collection and undid the split; the only
protection was to exclude the reference folder from the scan entirely, which left it with
no automatic refresh at all. Naming the collection on the target is the version that keeps
working.

To schedule it daily (macOS, launchd):

```bash
chmod +x deploy/install-overnight-service.sh
SB_OVERNIGHT_HOUR=3 SB_OVERNIGHT_MINUTE=15 deploy/install-overnight-service.sh
```

Launchd runs `deploy/run-nightly.sh`, which refreshes project-context notes, performs
`sb overnight`, syncs tasks, runs health checks, and then writes `sb morning`. Logs land
in `data/overnight/logs/`. Keep the first few runs read-only and review the reports before
giving Artjeck any action permissions beyond ingesting and reporting.

## Morning briefing

After the overnight worker runs, generate a daily briefing:

```bash
sb morning
```

It writes a Markdown briefing under `data/morning/` with the latest overnight run, open
tasks, possible follow-ups found in recent reports, and a project inventory from configured
scan targets. To also ask the indexed brain with model calls:

```bash
sb morning --rag
```

Refresh source-backed project notes any time:

```bash
sb project-context --ingest
```

Sync explicit follow-ups into the durable task store. Only lines the owner
marked (`TODO:`, `FIXME:`, `ACTION:`, `FOLLOW-UP:`) are imported — an unchecked
checklist box stays in the report. The overnight report is a machine reading of
files the scan walked read-only, so it is imported only when asked for:

```bash
sb task-sync
sb task-sync --dry-run
sb task-sync --include-overnight
```

Run read-only health checks for lab services and projects:

```bash
sb health
```

Fetch a website into the brain as a cited source:

```bash
sb web-check https://example.com
sb web-check https://example.com --no-ingest
```

For JavaScript-rendered pages, use a real browser capture:

```bash
sb browser-check https://example.com
sb browser-check https://example.com --no-screenshot --no-ingest
```

`sb agent` starts the same conversation loop. The `artjeck` command is just the named
shortcut intended for daily use.

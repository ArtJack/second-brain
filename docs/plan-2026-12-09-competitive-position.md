# second-brain: where it stands against the field, and the work that follows

Written 2026-12-09. Proposed, not approved. It does not replace the correctness plan of
2026-11-21 (`engineering-docs/audits/2026-11-21-second-brain/PLAN.md`), whose batches 1–4 still
run first; this is the separate question of whether a stranger can use this project at all, and
whether it is better than what they would otherwise install.

Every star count and date below was read from the GitHub API on 2026-12-09. Claims about *this*
repo were verified by reading this checkout at `cbe5319`. Claims about other projects carry a
link; where only their own code was read and not re-checked here, the row says so.

## 1. The field

The dangerous competitor is not a 30k-star framework. It is a project in almost exactly this
niche:

| Project | Stars | License | Last push | What it is |
|---|---|---|---|---|
| [eugeniughelbur/obsidian-second-brain](https://github.com/eugeniughelbur/obsidian-second-brain) | 5,617 | MIT | 2026-12-06 | Claude Code skill + MCP server over a plain-Markdown vault, key-free core, **reproducible retrieval benchmark** |
| [StarTrail-org/LEANN](https://github.com/StarTrail-org/LEANN) | 13,864 | MIT | 2026-12-08 | Local RAG over files/email/browser history, MLSys-2026 paper, MCP, Ollama default |
| [Future-House/paper-qa](https://github.com/Future-House/paper-qa) | 9,754 | Apache-2.0 | 2026-11-30 | The closest on citations: refusal sentinel + enumerated valid citation keys. No MCP |
| [basicmachines-co/basic-memory](https://github.com/basicmachines-co/basic-memory) | 4,890 | AGPL-3.0 | 2026-12-09 | Markdown knowledge base over MCP; the most rigorous benchmark suite in the field |
| [doobidoo/mcp-memory-service](https://github.com/doobidoo/mcp-memory-service) | 2,200 | Apache-2.0 | 2026-12-09 | MCP memory service; the only project that **blocks** an uncited answer |
| [khoj-ai/khoj](https://github.com/khoj-ai/khoj) | 38,398 | AGPL-3.0 | **2026-08-02** | The name competitor — effectively dormant, four months without a commit |

## 2. What this project is actually ahead on

One thing, and it is a pair that nothing else in the survey has on both sides:

- **A structured grounding verdict, identical across CLI, HTTP and MCP** —
  `{citations_present, sources_retrieved, cited, invalid, refused, unsupported}` — with a refusal
  marker that separates an honest abstention from an ungrounded claim, **and** an eval rubric that
  grades answer-level citation correctness (`cites_expected_sources`, `citations_in_bounds`,
  `citation_present`) and abstention, not just retrieval recall.
- Each half exists elsewhere. doobidoo enforces harder but grades retrieval only. basic-memory
  grades the best but never generates an answer. paper-qa generates cited answers but ships no MCP
  server and drops an unresolvable citation key silently, where we surface it.

Everything else we advertise is commodity: hybrid vector+BM25 with RRF (six comparables have it,
four fuse more cleverly), local-first and keyless (basic-memory, doobidoo, txtai, LEANN and
anything-llm all match it), MCP exposure (our 8 tools are the small end — doobidoo 31,
basic-memory 17), explicit memory writes (the field norm; only mem0 differs), LangGraph routing
(an implementation detail nobody chooses a tool for).

## 3. What we are behind on — verified in this checkout

1. **`sb ingest` has no skip-unchanged at all.** `ingest_paths()` in `src/secondbrain/ingest.py`
   discovers every supported file, re-reads it, re-chunks it, calls `delete_source()` and
   re-embeds — every run, unconditionally. `mtime` is written into the chunk payload
   (`_payload()`) and never compared. The machinery already exists one module away:
   `overnight.py`'s `file_changed(path, sha256, size, mtime)`. Only `sb overnight` uses it.
   A 28-star Go project ([notebrain-cli](https://github.com/nmdra/notebrain-cli)) does this better
   than we do.
2. **No reranker, anywhere.** `grep -rin "rerank\|cross-encoder" src/ docs/ README.md evals/` → 0
   hits. basic-memory, doobidoo, graphiti, mem0, khoj, anything-llm and agentset all have one;
   doobidoo measured **+24pp** pairwise accuracy on negation pairs from theirs. This is the
   largest single retrieval-quality gap.
3. **The benchmark is a smoke test.** 50 cases total (`evals/retrieval.json` 4, `hard.json` 20,
   `regression.json` 26) over a 30-file hand-written corpus. obsidian-second-brain ships a
   **generated 300-note corpus with a fixed seed and a manifest hash** so a third party can prove
   they have the identical corpus, four query sets each isolating one failure mode, and gold
   answers known by construction
   ([BENCHMARK.md](https://github.com/eugeniughelbur/obsidian-second-brain/blob/main/scripts/eval/BENCHMARK.md)).
   A direct rival owns the ground we most want.
4. **The slogan overstates the code.** "No source, no claim" is the project's identity, but
   `citations.py` flags and returns the answer anyway — its own docstring says `unsupported` "is an
   observation, not a verdict". Two projects go further: doobidoo raises and falls back to raw
   sources, ragflow's agentic path discards the answer.
5. **Fusion is the textbook form.** `RRF_K = 60`, both legs fetched at `k`. txtai over-fetches each
   leg at `limit*10` and picks the fusion rule from the score space; onyx fuses at two levels.
6. **Fixed-size chunking.** No heading-tree or AST chunking, where ragflow's `TitleChunker` makes
   body chunks carry their ancestor headings.

## 4. The work, in proposed order

**Batch A — distribution (about a day).** Nothing here touches the engine; without it nobody can
install this project, which is why no stranger ever has.

1. `.mcp.json` hardcodes `/Users/artjack/Projects/second-brain` while the README tells strangers to
   run `claude` in the repo. Make it relative. *(15 minutes; worst first impression in the repo.)*
2. Publish to PyPI as `second-brain` (the name is free; `secondbrain` is taken) and cut `v0.1.0`,
   so the install line is `uv tool install second-brain`. Today it is `uv sync` + copying an
   `.env`, after which bare `sb` is not even on PATH.
3. Publish to the official MCP registry as `io.github.ArtJack/second-brain`
   (`io.github.ArtJack/gitdone` and `io.github.ArtJack/verdict` are already there — this one was
   just skipped), then list in `punkpeye/awesome-mcp-servers`, mcpservers.org, Glama, LobeHub.
   Five other "second-brain" servers are already registered, all Obsidian-vault ones.
4. Rewrite README lines 1–14: lead with what it does for the reader, drop "Runs on the home AI
   lab" from sentence two, drop the "Roadmap (each item maps to a JD checkbox)" heading and "it
   shows you understand RAG", cut the 16-command dump to three commands that actually work, and
   add the missing `ollama pull nomic-embed-text && ollama pull llama3.1:8b` — Ollama is named once
   in the whole README and never installed.
5. Move the private infrastructure out of the README (the Storage Policy section,
   `/Volumes/DISK/AI/artjeck/reference`, the ISTQB corpus post-mortem) and move
   `docs/concierge-corpus.md` — a client price list — to the site repo where it belongs.
6. One terminal GIF of `ingest` → `ask` → a cited answer, and a badge row (CI is already green on
   three jobs). The repo currently contains no image of any kind.
7. Clear the 22 open dependabot PRs and group future updates.

**Batch B — retrieval parity (about a week).** In value order:

1. Wire `overnight.py`'s `file_changed()` into `ingest_paths()`, and take basic-memory's
   refinement: a content hash at a different path is a **move**, not a delete-and-recreate, so a
   rename keeps the note's identity instead of re-embedding it
   ([change_detector.py](https://github.com/basicmachines-co/basic-memory/blob/main/src/basic_memory/indexing/change_detector.py)).
   Hash the deterministic pre-enrichment content only, the way
   [onyx](https://github.com/onyx-dot-app/onyx/blob/main/backend/onyx/connectors/models.py) does,
   or every run looks changed.
2. A local cross-encoder reranker, off by default (basic-memory uses
   `jinaai/jina-reranker-v1-tiny-en` via FastEmbed; doobidoo `Xenova/bge-reranker-base` int8 ONNX).
   Their discipline is worth copying too: an enabled reranker that fails must surface the error,
   not silently fall back to retrieval order.
3. A `--strict` flag, and `strict: true` over MCP, that refuses rather than flags an uncited
   answer — falling back to raw sources the way doobidoo does. This makes the slogan true.
4. Over-fetch each leg before RRF (`k*10`), ~3 lines, often the difference between hybrid helping
   and doing nothing.
5. Cite chunk ids, not positions: `[3]` is position-dependent today, so a second search re-points
   the same marker at different text.
6. A cascading fallback that reports its match method (`[fallback: exact+tag]`) when semantic
   returns too little — the contract rule that a failure must never look like "empty".

**Later, each with its own plan.** A generated benchmark corpus with a manifest hash (item 3 of
§3 — the strategic one); per-chunk hashing so an edited paragraph re-embeds one chunk; a file
watcher so `sb overnight` becomes continuous; heading-tree chunking; decay with type-selected
retention that archives instead of deleting, as a better `sb gc`; and conflict handling when two
sources disagree, which `evals/corpus-hard/qa-verdict-old.md` vs `qa-verdict-current.md` already
shows we recognise and no code resolves.

**Explicitly not worth copying.** LEANN's pruned-graph storage (their own CLI now defaults
`--compact` to false because compact indices cannot be updated incrementally, and at personal-corpus
scale storage is not our problem); anything-llm's filename-keyed embedding cache (stale hits);
agentset's RRF with `k = topK` (fusion drifts as you change `topK`).

## 5. What this does not change

The correctness work comes first. Run 18 (Opus, 2026-12-09) is `pass with risks` with one Major
open — SB-F-65, re-ingest deletes before it writes — and batch 1 of the 2026-11-21 plan already
covers it. Publishing to PyPI before that lands would ship a known data-loss path to strangers.
Batch A item 1 (the `.mcp.json` path) is the exception: it is 15 minutes and blocks nothing.

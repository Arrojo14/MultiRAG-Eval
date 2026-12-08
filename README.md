# MultiRAG-Eval

A learning benchmark that compares three ways of answering questions over real financial filings:

- **Hybrid RAG + Vertex reranker** (`hybrid_vertex`): hybrid retrieval (`gemini-embedding-2`
  vectors and BM25 in LanceDB, fused by semantic-weighted reciprocal rank fusion (90% semantic by
  default), top 10) reranked by Vertex AI Search Ranking, top 5 sent to the answer model.
- **Hybrid RAG + Decisions reranker** (`hybrid_decisions`): the same 10 candidates reranked by
  Gemini Decisions relevance (P(yes) that the passage holds what the question needs), top 5 sent
  to the answer model.
- **4M context window** (`full_context`): no retrieval; the whole 2.8M-token corpus in one cached
  SubQ prompt.

Every answer comes from SubQ Savant 1.4 with the same system prompt, so retrieval is the variable.
The questions are FinanceBench's: 95 questions over 38 filings (10-K, 10-Q, 8-K and earnings
releases). Answers are graded by blind LLM judges, every model call is recorded in a cost and
latency ledger (one SQLite table), and a local dashboard shows the results.

Method and analysis: [explainer](https://claude.ai/artifact/2ZwZFpHAJAb1RRkboZKE3R).

## Results

Strict accuracy (partial answers count as wrong), all 95 questions:

| Arm | Corrected key | Original key |
|---|---|---|
| 4M context window | 88.4% | 84.2% |
| Hybrid RAG + Decisions reranker | 84.2% | 80.0% |
| Hybrid RAG + Vertex reranker | 82.1% | 77.9% |

Hybrid systems: best of six semantic-weight runs (0.65–0.90).

The corrected key fixes 5 questionable FinanceBench gold answers, chosen because every arm missed
them, so the correction can only raise scores. The differences between the three arms are within
noise at n = 95.

The 4M context window costs about $0.028 per question after a $0.28 warm-up, against about
$0.0013–0.0015 for the hybrid arms; its median latency is about 18 s against about 3–5 s.

Two retrieval approaches built on a vector of Decisions probabilities (JEV) were also tried and
removed: they were clearly worse.

## Quickstart

From a clone to a first small result for a few dollars at most. The pilot below uses 3 filings and
5 questions; every step prints what it does and is resumable.

**Prerequisites**

- Python 3.14 and [uv](https://docs.astral.sh/uv/); Node.js and npm for the dashboard; Claude Code
  for the judging step.
- A SubQ account and API key. The 4M context window on the full corpus needs at least 5M input
  tokens per minute; the pilot is small.
- A Google Cloud project with billing on and the Vertex AI and Discovery Engine APIs enabled, and
  these logins (if the first rank call returns 403, the account also needs a Discovery Engine IAM
  role on the project):

  ```sh
  gcloud auth login
  gcloud auth application-default login
  gcloud auth application-default set-quota-project <YOUR_GCP_PROJECT>
  gcloud services enable aiplatform.googleapis.com discoveryengine.googleapis.com --project <YOUR_GCP_PROJECT>
  ```

- A Gemini Developer API (AI Studio) key with prepaid credit; it serves only the Decisions
  reranker (`gemini-decision-1`), which Vertex AI does not offer.

**1. Install and configure (free)**

```sh
uv sync
cp .env.example .env     # then fill in SUBQ_API_KEY, GEMINI_API_KEY and GCP_PROJECT
uv run multirag-eval preflight
```

`preflight` makes free GET calls only and prints one `PASS` or `FAIL` line per check (SubQ, Vertex
embeddings, Decisions key, ADC); fix every `FAIL` before going on.

**2. Build the corpus (free, about 40 minutes the first time)**

```sh
uv run multirag-eval corpus
```

Downloads FinanceBench and the 84 PDFs from GitHub, parses them (about 36 minutes), selects the
38-filing subset and chunks it. Each step is skipped when its output exists, and the committed
`benchmark/manifest.json` is reused, so a rerun takes seconds.

**3. Embed the pilot filings (paid, about $0.02, under a minute)**

```sh
PILOT=AMD_2022_10K,ULTABEAUTY_2023Q4_EARNINGS,FOOTLOCKER_2022_8K_dated-2022-05-20
uv run multirag-eval prepare --filings "$PILOT"
```

That is 196 chunks on Vertex AI. `prepare` with no flag embeds the whole manifest: 5,349 chunks,
about $0.63, about 1 to 2 minutes.

**4. Answer five questions with two arms (paid, about $0.01 each arm)**

```sh
uv run multirag-eval run --run demo --arm hybrid_vertex --filings "$PILOT" --limit 5
uv run multirag-eval run --run demo --arm hybrid_decisions
```

The first `run` of a name fixes its scope (`--filings`, `--limit`); later calls for the same name
omit both and read the stored scope. Hybrid RAG + Vertex reranker costs about $0.0015 per question
(SubQ and Vertex ranking) and Hybrid RAG + Decisions reranker about $0.0013, a few seconds each;
the Decisions arm needs the Vertex arm's run first.

Optional and the expensive arm, the 4M context window:

```sh
uv run multirag-eval run --run demo --arm full_context
```

On the 3 pilot filings the context is about 100k tokens: the warm-up costs about $0.01 and each
question about $0.001 once cached, plus a fixed 120 s cache-settle wait. On the full corpus it is
about $0.28 for the warm-up plus about $0.028 per question, the same 120 s wait and 65 s pacing
between questions (SubQ's rate limit): about 2 hours and $3 for 95 questions.

**5. Judge (free of API calls)**

```sh
uv run multirag-eval judge export --run demo --round primary
```

This writes, in `data/judging/demo/primary/`, each `batch_NNN.jsonl` and beside it one ready
brief per judge: `batch_NNN.opus.brief.txt` and `batch_NNN.sonnet.brief.txt`, with the batch and
verdict paths filled in (the template is `src/multirag_eval/prompts/judge_brief.txt`). For each
batch, start two fresh zero-context Claude Code sub-agents, one Opus and one Sonnet (both at high
effort), and give each its brief as the whole prompt. Each writes
`batch_NNN.{judge}.verdicts.jsonl` in the same folder. A judge must see nothing else: no other
file, no run name, no arm. Then:

```sh
uv run multirag-eval judge ingest --run demo --round primary    # lists any rejected file
uv run multirag-eval judge export --run demo --round tiebreak   # disagreements only
# one Haiku sub-agent (max effort) per tiebreak batch, given batch_NNN.haiku.brief.txt
uv run multirag-eval judge ingest --run demo --round tiebreak
uv run multirag-eval judge resolve --run demo
```

If the tie-break export holds 0 items there is nothing to tie-break. Claude sub-agent usage is not
priced here.

**6. Report and dashboard (free)**

```sh
uv run multirag-eval report --run demo          # prints a summary table, writes data/reports/results_demo.md
uv run python -m dashboard.api                  # API on 127.0.0.1:8000 (--port, --db)
cd dashboard/frontend && npm ci && npm run dev  # Vite on http://localhost:5173, proxies /api
```

The dashboard reads `data/benchmark.sqlite`; set `DASHBOARD_API` when the API runs on another
port. It has two views: the run dashboard (arm comparison and per-question drill-down with
answers, verdicts, retrieved chunks and timed calls) and the document preparation view.

**Cost of the whole pilot above:** about $0.04 for steps 3 and 4 without the 4M context window.

## Corrected answer key

The corrections in `benchmark/gold_corrections.json` concern questions of the full run. To score a
run under them, copy its answers to a new run, judge that run as above, and report both keys:

```sh
uv run multirag-eval judge correct --run full --corrections benchmark/gold_corrections.json --as full_corrected
uv run multirag-eval judge export --run full_corrected --round primary   # then ingest, tiebreak, resolve
uv run multirag-eval report --run full --corrected-run full_corrected
```

The last command prints the accuracy under both keys and writes
`data/reports/results_full_corrected.md`.

## Commands

Every command is `uv run multirag-eval <command>`. Paid commands are resumable: a rerun skips
chunks already embedded and questions already answered without error.

| Command | Does | Paid |
|---|---|---|
| `preflight` | free checks: SubQ model list, embedding model on Vertex AI, Decisions key, ADC token | no |
| `corpus [--trim-ratio R]` | fetch, parse, select and chunk; with `--trim-ratio`, trim and finalise the manifest | no |
| `prepare [--filings A,B,C]` | embed missing chunks (default: the whole manifest), rebuild the LanceDB table | yes |
| `run --run NAME --arm ARM [--filings A,B,C] [--limit N] [--semantic-weight W]` | answer the run's questions with `hybrid_vertex`, `full_context` or `hybrid_decisions`; `--semantic-weight` is the vector share of the hybrid fusion (default 0.9, fixed on the run's first call) | yes |
| `judge export\|ingest --run NAME --round primary\|tiebreak` | write blind batches and briefs, or validate and store verdict files | no |
| `judge resolve --run NAME` | resolve the final labels | no |
| `judge correct --run NAME --corrections PATH --as NAME` | copy a run's answers to a corrected-key run | no |
| `report --run NAME [--corrected-run NAME]` | print a summary table and write `data/reports/results_{NAME}.md` | no |

With `--limit N`, the first `run` of a name takes N questions round-robin across the filings in
the order given. Exit codes: 0 success, 1 error, 3 a 401 or 403 from a provider, 4 an arm aborted
(zero cached tokens after the warm-up, window guard, or errors on more than 20% of the questions).

`.env.example` lists every setting; `DATA_DIR` and `BENCHMARK_DIR` are optional overrides.

## Tests

```sh
uv run pytest -q
uv run ruff check src tests && uv run ruff format --check src tests
```

Tests cover pure logic only (chunker, selection, metrics, judge resolution, costs, report) and make
no network calls.

## Repository layout

```
benchmark/              tracked: manifest, gold corrections, parameters, mining report
data/                   git-ignored: PDFs, parses, chunks, SQLite, LanceDB, judging files, reports
dashboard/api/          read-only FastAPI over data/benchmark.sqlite
dashboard/frontend/     Vite + React dashboard
src/multirag_eval/
  __main__.py           composition root and CLI
  model_calls.py        every model request, written out in full
  arms.py, runner.py    the arm flows and the resumable run
  preparation.py        embedding and the LanceDB table
  corpus/               FinanceBench, parsing, rendering, tokens, selection, chunking
  retrieval/            LanceDB index and hybrid search
  evaluation/           judging (with the judge brief), corrections, report
tests/                  pure-logic unit tests
```

## Licensing

- **Code:** MIT (see `LICENSE`).
- **Data:** FinanceBench is CC-BY-NC-4.0. `benchmark/manifest.json` and
  `benchmark/gold_corrections.json` hold short excerpts and identifiers (question ids, answers,
  short filing quotes) used under that licence with attribution to
  [FinanceBench](https://github.com/patronus-ai/financebench) (Patronus AI). The dataset and the
  filings are not redistributed; `corpus` downloads them.
- **Dependency:** the PDF parser `pymupdf4llm` is AGPL-3.0.

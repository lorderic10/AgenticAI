# Benchmark API test harness

Runs **Direct**, **Std RAG**, **Agentic RAG**, **Search-o1**, and **Search-o1 without a refiner** on questions from the unified
[`benchmarks/`](../../benchmarks) catalog through DeepInfra's OpenAI-compatible
raw-completion endpoint.

The catalog covers:

| Dataset | Task type | Retrieval pool |
|---|---|---|
| `hotpotqa`, `2wiki` | short answer | 10 provided paragraphs |
| `musique` | short answer | 2 gold-support paragraphs only |
| `bamboogle`, `nq`, `triviaqa` | short answer | none |
| `gpqa` | multiple choice | none |
| `math500`, `amc2023`, `aime2024` | math | none |
| `livecodebench` | code generation | none |

`auto` methods are:

- **Direct** for every question.
- With `--retrieval-backend pool` (default), retrieval methods run when the
  record provides documents.
- With `--retrieval-backend web`, all five methods are available for every
  dataset, including questions with no provided documents.
- Explicitly selecting a retrieval method without documents in pool mode
  writes `not_applicable` instead of silently changing the experiment.

Choose the evidence source separately from the method:

| Backend | Evidence source | Purpose |
|---|---|---|
| `pool` | Provided benchmark documents, ranked with deterministic BM25 | Controlled evidence handling |
| `web` | Yahoo, DuckDuckGo, or Brave search and fetched web pages | End-to-end search experiments |

| Method | Retrieval policy | Information entering the main context |
|---|---|---|
| `direct` | None | No external evidence |
| `std_rag` | Original question, one search before generation | Retrieved page excerpts |
| `agentic_rag` | Model-generated queries; snippets first, selected URLs on demand | Unrefined snippets and fetched excerpts |
| `search_o1` | Model-generated queries; fetch and refine results | Context-dependent `Final Information` |
| `search_o1_raw` | Same Search-o1 controller, queries chosen by the model | Raw document blocks in the same search-result markers |

Agentic RAG follows the paper's RAG Agent baseline: it has no refiner.
Search-o1 delegates document analysis to a separate call of the same model.

## Setup

```bash
pip install -r experiments/search_o1_api/requirements.txt
export DEEPINFRA_API_KEY="..."
# or put DEEPINFRA_API_KEY=... into .env (already gitignored)
```

The default model is `Qwen/Qwen3-32B`; the default endpoint is
`https://api.deepinfra.com/v1/openai` (raw `/completions`, not chat).
The default catalog root is [`benchmarks/`](../../benchmarks); use
`--benchmarks-root` for another copy.

`tests/` is gitignored. Force-add a specific run if you want to commit it.

## Run a benchmark batch

Run from the repository root. The expanded seminar sample covers 30 AIME 2024
questions and 40 from each of the other ten benchmarks. The 430 questions
have 2,150 planned method results. The frozen sample records the five methods
and question IDs. The carry-in file names each eligible historical result.

```bash
export PYENV_VERSION=search-o1 HF_HUB_OFFLINE=1
pyenv exec python -m experiments.search_o1_api batch --max 40 --workers 4 \
  --sample-plan tests/_plans/seminar_040.json --carry-in tests/_plans/seminar_040_carry_in.json \
  --series seminar_web_040 --retrieval-backend web --paper-defaults \
  --timeout 600 --max-retries 2 --max-attempts 2 --job-timeout 10800
```

Append `--plan-only` for an offline preview. The command uses the cached
tokenizer, Qwen3-32B via DeepInfra and Yahoo web retrieval. A valid final
answer counts even if incorrect. Repeating the command resumes missing
question–method results. The older `seminar_001.json` retains its four methods.
Count all calls when measuring usage, including retries and refiner calls.

Each worker writes `tests/_runs/<benchmark>/<split_question>/<run_id>/`.
Follow `tests/_batches/seminar_web_040/status.md` for the overall quota and
`workers/*.json` in the same directory for individual jobs.
The final central import writes all completed workers' results to SQLite.
Without `--sample-plan`, selection uses the catalog.

The expanded series has a live monitor and a separate repair process.
The monitor refreshes `tests/_batches/seminar_web_040/monitor.md` and the
canonical evaluation. The repair process waits for the main batch, checks
the recorded failures and reuses the same sample and model settings.
Each process acquires its own lock. Start or resume them from the repository root.

```bash
pyenv exec python -m experiments.search_o1_api.monitor_series \
  --series seminar_web_040 --follow --interval 30 \
  --evaluation-output tests/_evaluation/seminar_web_040.json

pyenv exec python -m experiments.search_o1_api.complete_series \
  --series seminar_web_040 --workers 4
```

`tests/_evaluation/seminar_web_040.results.csv` contains one row per planned
question and method. The `final_available` field identifies filled slots.
The first table in the Markdown report compares accuracy and mean input/output
tokens on the same questions across methods within each benchmark. It uses
original main-series attempts with complete provider usage. The subsequent
tables include role-specific tokens, failed attempts, repairs and the paired
Search-o1/Raw comparison. A controller can recover from a tool error and
still return a valid answer. Use the per-attempt search-error, cache-hit
and snippet-fallback fields to inspect those cases.

### Extend the seminar sample to 60

`seminar_web_060` adds 20 questions in each of nine benchmarks to the existing sample.
AIME 2024 contains 30 questions and AMC 2023 contains 40. Together the two samples
cover 610 questions. The expansion dispatches only the 900 new question–method pairs.

```bash
PYENV_VERSION=search-o1 HF_HUB_OFFLINE=1 pyenv exec python -m experiments.search_o1_api.expand_series --run
watch -n 5 cat tests/_batches/seminar_web_060/progress.md
```

Run the progress command in a second terminal. The journal supports resuming the same
registration. Up to 392 tasks share 196 provider request slots, including retries.
For LiveCodeBench, a measured 16,384-token transport cutoff can continue from its exact
text within the same 32,768-token main turn. Other new questions retain their original
16,384-token budget. Each physical request records its billed input and output.

The batch publishes `results.csv` for the extension and `coverage.csv` for the cumulative
sample. For a live snapshot, run `python -m experiments.search_o1_api.expanded_report tests/_batches/seminar_web_060`.

### Read or rebuild the results database

Single live `run` commands in the project archive also index their results.
For a custom `--out-root`, pass `--db PATH` to choose a database. Raw
manifests and call logs remain available to audit or rebuild the index.
Repeating the import preserves attempt IDs and avoids duplicate rows:

```bash
python -m experiments.search_o1_api import-db
sqlite3 -header -column tests/_db/benchmark_results.db \
  'SELECT benchmark, method, COUNT(*) AS attempts FROM benchmark_results GROUP BY benchmark, method;'
```

The `benchmark_results` view exposes question, method, answer, reasoning,
input/output tokens, status and scores. Its `ext_calls` column links Search-o1
refiner requests to their exact inputs and outputs in `calls`. Search queries
and URL fetches are recorded separately in `tool_events`.

### Archived runs and selective retries

The active index excludes runs moved to
`tests/_runs/_trash/<benchmark>/<question>/<run>`. Frozen batches can
explicitly reuse an audited method result from a mixed run. SQLite preserves all attempts in
`benchmark_results_all`, with an `archived` flag. An explicit historical
series evaluation includes retired attempts. To check the archive after a move:

```bash
python -m experiments.search_o1_api rebuild-index
python -m experiments.search_o1_api import-db
python -m experiments.search_o1_api audit-archive
```

For the interrupted November series, `tests/_plans/seminar_web_001_nachholplan.json`
lists the outstanding methods per question. Its selection counts technically
clean responses already saved in mixed run directories. Incorrect answers
stay in the comparison. The following example retries two methods on one
selected question and saves the original sample hash:

```bash
PYENV_VERSION=search-o1 pyenv exec python -m experiments.search_o1_api run \
  --sample-plan tests/_plans/seminar_001.json --plan-member \
  --dataset hotpotqa --ids dev_167 --methods std_rag,agentic_rag \
  --retrieval-backend web --paper-defaults --timeout 600 --max-retries 2 \
  --run-id seminar_repair_001
```

This pilot runs one question at a time. Review its manifest and tool events
before increasing parallelism. New manifests record protocol revision 2 for
the updated client retries, web diagnostics, tool parsing and code prompts.
The results can be reported separately from the original first attempts.

## Web search

Yahoo is the default web provider and requires no search API key. Install
the optional search dependency in the project environment:

```bash
pip install -r experiments/search_o1_api/requirements-web.txt

python -m experiments.search_o1_api run \
  --dataset bamboogle --ids test_0 \
  --retrieval-backend web \
  --methods direct,std_rag,agentic_rag,search_o1 \
  --run-id web_001
```

Model calls still use `DEEPINFRA_API_KEY`. Search does not invoke an answering
model: the backend finds links and extracts their text. Yahoo and DuckDuckGo
use [`ddgs`](https://github.com/deedy5/ddgs) with the explicitly selected
backend; there is no automatic switch to other engines. Use
`--web-provider duckduckgo` to select DuckDuckGo. Availability, bot checks, and
rate limits depend on the service. The live smoke check succeeded with Yahoo;
DuckDuckGo returned HTTP 202 instead of search results in the test environment.

Alternatively, use [Brave Search](https://api-dashboard.search.brave.com/api-reference/web/search/get):

```bash
export BRAVE_SEARCH_API_KEY="..."
python -m experiments.search_o1_api run \
  --dataset gpqa --ids diamond_0 \
  --retrieval-backend web --web-provider brave \
  --run-id brave_001
```

Brave uses its REST API and needs no `ddgs` dependency. Set
`--web-api-key-env NAME` to use a different environment variable. Only its name
is recorded, never its value.

Brave returns at most 20 results per query here; its query limit is 600
characters and 75 words. Overlong queries are logged as errors rather than
silently rewritten.

Web runs save search/fetch events in each method's `retrieval_calls.jsonl` and
cache query results and page snapshots under `tests/_web_cache`. These are
shared across methods to reuse the same fetched evidence. Select a new
`--web-cache-dir` for fresh searches; use separate run IDs for pool and web
experiments.

### Paper-style web evidence and replay

```bash
python -m experiments.search_o1_api run \
  --dataset bamboogle --ids test_106 \
  --retrieval-backend web --web-provider yahoo --paper-defaults \
  --web-cache-dir tests/_paper_web_cache --run-id paper_web_001
```

This run populates a local cache of ranked results and extracted pages.
Agentic RAG sees snippets and can request public page URLs explicitly.
Standard RAG and Search-o1 fetch their ranked hits automatically.
With `--paper-defaults`, the methods share a ranked top-10 search snapshot
for the same query and receive their configured number of hits. Standard RAG
and Search-o1 use a passage around the closest matching snippet, while Agentic
RAG's explicit URL tool can return up to 8,000 characters of the page.

Use the same provider, profile and cache directory with a fresh `--run-id`
and `--web-cache-only` to repeat a run using stored evidence. A query or URL
without a matching snapshot is logged as a cache miss. New agent queries may
need a live retrieval run to populate the cache. Model calls still use the
configured model endpoint during replay.

The original paper used Bing and Jina. These adapters therefore reproduce the
workflow with different retrieval services, rather than the paper's exact
search results. Supporting-title recall is reported as not applicable for web
results: web page titles are not the benchmark's paragraph identifiers.

Pages are extracted locally from HTML or plain text. In the standard web
configuration they are capped by `--max-doc-chars`. If a page is blocked, unsupported (e.g. PDF), or cannot be
fetched, a known search snippet is used with an explicit `snippet_fallback`
status in the retrieval log. Search-provider failures are recorded as errors.

## Inspect the catalog

```bash
python -m experiments.search_o1_api run --list-benchmarks
python -m experiments.search_o1_api run --dataset gpqa --list-ids
python -m experiments.search_o1_api run --dataset livecodebench --list-ids --limit 5
```

Without `--ids`, `--limit` defaults to 1; use `--limit N` or `--all` to widen
the selection. `--ids` accepts normalized IDs, original source IDs, or row
numbers. Commas and spaces both work:

```bash
--ids dev_0 dev_3
--ids dev_0,dev_3
--ids diamond_2
--ids 0,3
```

## Dry run (no API key, no cost)

```bash
python -m experiments.search_o1_api run \
  --dataset hotpotqa \
  --ids dev_3 \
  --dry-run \
  --run-id dry_001
```

This writes the folder tree and rendered prompts. It does not write model
outputs or generated-query files. In web mode, dry runs make no search/fetch
requests; Std RAG records the planned query without inventing retrieved text.
The prompt template still requires the model's tokenizer, which must be
available locally or downloaded from its model repository.

## Real runs

```bash
# A QA question with provided documents: all five methods
python -m experiments.search_o1_api run \
  --dataset hotpotqa --ids dev_3 --run-id pilot_001

# A multiple-choice question: auto selects Direct only
python -m experiments.search_o1_api run \
  --dataset gpqa --ids diamond_0 --run-id pilot_gpqa

# A math question
python -m experiments.search_o1_api run \
  --dataset math500 --ids test_0 --run-id pilot_math

# A code-generation question: generation only, no execution
python -m experiments.search_o1_api run \
  --dataset livecodebench --ids test_0 --run-id pilot_code

# Agentic RAG alone, using the provided local pool
python -m experiments.search_o1_api run \
  --dataset hotpotqa --ids dev_3 --methods agentic_rag --run-id agent_001

# Several questions, or a filtered slice
python -m experiments.search_o1_api run --dataset 2wiki --ids dev_0 dev_1 --run-id pilot_2wiki
python -m experiments.search_o1_api run --dataset gpqa --subject Physics --limit 3 --run-id physics_3
python -m experiments.search_o1_api run --dataset bamboogle --all --run-id all_bamboogle

# One question from every dataset (a cheap smoke test across all task types)
python -m experiments.search_o1_api run --dataset all --limit 1 --run-id smoke_all
```

Useful controls:

- `--methods auto|direct,std_rag,agentic_rag,search_o1` — `auto` is the default.
- `--retrieval-backend pool|web` — local evidence or web search.
- `--web-provider yahoo|duckduckgo|brave`, `--web-timeout 30`, `--web-cache-dir PATH`.
- `--web-cache-only` — use stored web queries and pages with the web backend.
- `--split` — choose another catalog split, e.g. `gpqa --split extended`.
- `--task-type`, `--subject`, `--difficulty` — filters from the catalog.
- `--paper-defaults` — paper sampling and the released retrieval budgets by
  method. Standard RAG uses top 10. Agentic RAG uses top 5 for open-domain QA
  and top 10 elsewhere, with up to 5 searches, 5 page fetches and 10 main turns.
  Search-o1 uses top 10 and up to 15 main turns, with 5 searches for single-hop
  QA and 10 elsewhere. Output caps still follow the model configuration. The
  manifest records each method's settings under `method_budgets`.
- `--top-k-docs 3` — own controlled default.
- `--max-search-limit 4`, `--max-fetch-limit 4` (Agentic RAG), `--max-turns 8`.
- `--max-tokens-per-call 16384`, `--max-refiner-tokens 4096`.
- `--max-total-output-tokens 60000` — hard per-method completion budget.
- `--require-gold-in-pool` — abort if a supporting title is absent from the
  provided pool. Some records have this data quirk (e.g. `hotpotqa/dev_0`).
- `--force` — repeat a run under a numbered sibling ID when the requested ID
  already exists, preserving the earlier manifest and call logs.
- `--no-thinking` — compare Qwen3 with the thinking channel disabled.

## Probe first

One small call checks stop-string stripping, usage fields, and the Qwen3
thinking format:

```bash
python -m experiments.search_o1_api probe --dataset hotpotqa --id dev_3
```

The probe writes `tests/_probe/<timestamp>/probe.md` and `probe.json`.

## Output tree

```text
tests/
  _db/benchmark_results.db         # SQLite index of attempts and model calls
  _batches/                        # batch selection, per-worker progress and summaries
  _plans/                          # frozen samples and original provenance
  _web_cache/                      # search results and page snapshots
  _probe/                          # single-call connection/format probes
  _evaluation/                     # cross-run scoring reports
  _runs/                           # original per-question files
    index.md                       # links to recorded runs
    runs.jsonl                     # paths relative to _runs/
    hotpotqa__dev__dev_3/
      pilot_001/
        question.md                  # question, gold, choices, pool, links
        pool.md                      # full provided paragraphs, if any
        summary.md                   # answer, EM/F1, tokens, links
        manifest.json                # catalog hashes, config, statuses
        record.json                  # full normalized benchmark record
        direct/
          main_reasoner.md           # exact prompt + raw output + thinking
          calls.jsonl
        std_rag/
          retrieval.md               # question query, ranked docs, recall
          retrieval.json
          main_reasoner.md           # RAG prompt + raw output
          calls.jsonl
        agentic_rag/
          main_reasoner.md           # search/URL requests and raw evidence injections
          calls.jsonl                # main calls only; no refiner
          tool_events.jsonl          # executed or rejected tool requests
          tNN_<tool>_*.json / *.md    # requests, results, and exact context injections
        search_o1/
          main_reasoner.md           # turns, links to qNN files, final answer
          q01_<slug>.md              # query, docs, refiner prompt/output/thinking
          q01_<slug>.json            # full machine-readable record
          calls.jsonl                # main + refiner calls
        # In web mode, retrieval methods also contain retrieval_calls.jsonl.
```

Every model call is recorded with its exact raw prompt, stop list, response,
`finish_reason`, usage, latency, attempts, and dropped parameters. The Markdown
files are views over those records.

## Important implementation choices

- **Task-specific prompts.** Short answer uses `get_task_instruction_openqa`;
  GPQA uses `get_task_instruction_multi_choice` with the catalog's choices;
  math uses `get_task_instruction_math`; code uses
  `get_task_instruction_code`. Search-o1 uses the matching GPQA/math/code
  search instruction when applicable.
- **Evidence source.** In pool mode, the prompt identifies the stored passages
  and Agentic RAG copies an exact URL from its search results to fetch a passage.
  In web mode, the manifest records the search provider and whether retrieval
  is limited to stored query and page snapshots.
- **Agentic RAG uses separate search and URL tools.** Search injects snippets;
  URL requests fetch evidence without a refinement model. It has independent
  search and fetch limits. The paper profile also sets method-specific turn
  limits.
- **Raw completion, not chat.** The Qwen3 chat template is rendered locally and
  the model output is appended to the same assistant string, mirroring the
  vLLM continuation used by the original code.
- **Stop strings are stripped by the API.** If the text contains a begin marker
  but no end marker and `finish_reason == "stop"`, the controller appends the
  end marker. The raw response and the repaired continuation are both stored.
- **Qwen3 may search from inside `<think>`.** The harness records
  `thinking_open_at_search` and a note in the main file. If this happens often,
  compare `--no-thinking`; do not silently rewrite the model output.
- **Refiner thinking is stripped before `**Final Information**` extraction.**
  The raw refiner output is kept; a missing marker becomes
  `No helpful information found.` and is flagged.
- **Refiner history is truncated** like the released code: first step, last
  four steps, and steps containing search markers. Both full and truncated text
  are stored.
- **Task-specific grading.** The run summary and manifest report QA EM/F1,
  GPQA choice accuracy, mathematical equivalence using the original scorer,
  and LiveCodeBench public-test pass@1. The latter requires all public cases
  for the one submitted program to pass. The isolated evaluator supports
  stdin and functional tasks on Linux with Bubblewrap. Infrastructure failures
  yield a missing grade and are visible in the evaluation details.
- **No fabricated outputs.** `--dry-run` makes no calls; offline tests use a
  scripted `FakeClient`.

## Frozen sample and evaluation

The seminar plan at `tests/_plans/seminar_001.json` selects ten questions
per default benchmark split, with seed 20261127. Each method receives the
same IDs. The plan records catalog and record hashes, sampling strata and
historical exclusions. Its primary comparison uses web retrieval. Use a
different run ID for an additional pool series on a split with documents.
List the selection before running any model:

```bash
python -m experiments.search_o1_api run --sample-plan tests/_plans/seminar_001.json --list-ids
python -m experiments.search_o1_api run --sample-plan tests/_plans/seminar_001.json \
  --dataset hotpotqa --paper-defaults --run-id seminar_single_web_001
```

Regrade saved answers offline. For a batch, select the series so each
question and method contributes its first attempt. The report lists retries
and outstanding questions separately. For a regular run, use its run ID.

```bash
python -m experiments.search_o1_api evaluate --output tests/_evaluation/historical.json
python -m experiments.search_o1_api evaluate --batch-series seminar_web_001 \
  --output tests/_evaluation/seminar_web_001.json
python -m experiments.search_o1_api evaluate --sample-plan tests/_plans/seminar_001.json \
  --run-id seminar_single_web_001 --output tests/_evaluation/seminar_single_web_001.json
```

Each command writes a JSON report and a Markdown summary. Raw scores include
zero for an attempted question with a missing or invalid final answer.
The separate backoff score substitutes the same question's Direct answer
from the same run in that case. Wrong valid answers retain their score.
Terminal infrastructure errors have no score and their counts are reported
separately. Each metric has a denominator. The frozen-plan report also counts
outstanding attempts, including questions only seen in dry runs. Paired
differences use common scored question IDs within one configuration and split,
with a 95% question-bootstrap interval where at least two pairs exist.

To persist the official selected grid alongside the attempt index, add
`--export-db-grid` to `evaluate --batch-series`. This imports saved artifacts
and atomically stores every planned slot, including selected carry-ins and
links to selected/original attempts; unattempted links remain `NULL`.
The campaign's terminal report also exports this grid. Regular evaluation
and the status monitor remain read-only. Repeated exports of the same grid
are idempotent; a series cannot be rebound to a different plan/profile.

```sql
SELECT id, category, benchmark, qid, method, question, metric, score,
       input_tokens, output_tokens, original_score,
       original_logged_input_tokens, original_logged_output_tokens, original_usage_status,
       selected_attempt_uid, original_attempt_uid,
       json_array_length(ext_calls) AS recorded_refiner_calls
FROM benchmark_series_results
WHERE series = 'seminar_web_040'
ORDER BY benchmark, split, qid, method;
```

`input_tokens`/`output_tokens` contain complete, non-estimated provider usage
from returned calls; otherwise they are `NULL`. `returned_*_tokens` retain
the evaluator's descriptive totals with their usage flags. Unknown extra
usage from transport replays is never imputed. Existing `benchmark_results`
views still contain individual attempts; the grid view joins their answers,
run paths and `ext_calls` without copying prompt/output blobs.

## Separate Std-RAG empty-document measurement

After the main campaign and registered repair waves finish, preview eligible
questions offline. Omit `--plan-only` to register the selection and run it.

```bash
python -m experiments.search_o1_api std-rag-empty-sensitivity --series seminar_web_040 --plan-only
```

Each selected question must still lack a valid Std-RAG answer after its
original retry allowance and have recorded evidence of a Yahoo page containing
only the answer module. An incorrect but well-formed answer already counts
as answered. Each measurement uses the existing Std-RAG prompt builder with
an empty document list and makes zero search requests. A durable reservation
precedes each question dispatch. Repeating the command reconciles finished
manifests and leaves uncertain dispatches for inspection.

The registration, per-question status, and separate `results.md` and
`results.json` are under
`tests/_sensitivities/seminar_web_040/std_rag_empty_documents_v1/`.
The shared SQLite index stores these attempts with their own profile and a
source-attempt reference in the manifest. The primary series grid retains its
original rows and denominators. To locate the additional measurements:

```sql
SELECT b.dataset, b.qid, b.attempt_uid, b.outcome,
       json_extract(r.manifest_json, '$.sensitivity.source_attempt_uid') AS source_attempt_uid
FROM benchmark_results AS b JOIN runs AS r ON r.id = b.run_uid
WHERE json_extract(b.run_config, '$.sensitivity_condition') = 'std_rag_empty_documents_v1';
```

## Refiner ablation

Select both branches to capture retrieved evidence and compare their ordered
queries and document contents. Use a fresh run ID for each pair:

```bash
python -m experiments.search_o1_api run --dataset hotpotqa --ids dev_51 \
  --methods search_o1,search_o1_raw --retrieval-backend pool --top-k-docs 3 \
  --run-id refiner_pair_001
```

The branches have identical initial prompts and search budgets. The raw
branch injects the exact document block that would otherwise go to the
refiner. The per-question `ablation_comparison.json` identifies divergent
queries, changed evidence and incomplete pairs. To replay saved evidence,
add `--ablation-replay-from PATH_TO_SOURCE_METHOD_DIR` and use the original
backend and retrieval depth. The controller checks each query and top-k before
returning the captured documents. Replay still requires model inference.

To pair an older successful Search-o1 trial with a new raw trial, pass
`--pair-with PATH_TO_BASELINE_RUN` and `--methods search_o1_raw` for one
question. The runner reproduces the recorded initial prompt before calling
the model. The two branches can subsequently choose different queries.
The supplemental historical cohort uses `tests/_plans/historical_refiner_pairs_20261201.json`.

The November archive contained 124 refined trials with final answers. Of
these, 71 supply refined baselines in the expanded sample. The historical
reports cover 51 earlier QA trials and one LiveCodeBench replication with
its original code interface. The expanded sample includes a replacement for
one earlier GPQA question. The corrected functional LiveCodeBench prompt is
used in the main series. The legacy code replication stays in its own report
at `tests/_evaluation/historical_lcb_interface_20261201.md`.

For a fully offline token comparison, use
`python -m experiments.search_o1_api.ablation_analysis --help`. It reconstructs
both versions of the next main prompt from recorded calls. This measures the
immediate effect of injecting raw or refined evidence at the same decision
point. Final answers and subsequent search decisions require new generations.

## Offline tests

```bash
python -m experiments.search_o1_api selftest
```

The suite covers catalog loading for all datasets and splits, prompt selection
per task type, query parsing, final-information and answer extraction, BM25,
recall, all five methods, tool limits and stop handling, `not_applicable`, web
provider adapters and caches, and complete scripted runs for HotpotQA and GPQA.
Search and HTTP responses are mocked; the suite makes no live provider calls.

"""Markdown views for benchmark questions, calls, retrievals, and summaries."""

from __future__ import annotations

import os
import re
import json
from pathlib import Path
from typing import Any, Iterable

from .client import usage_numbers
from .config import RunConfig
from .data import BenchmarkQuestion, Document
from .prompting import RefinerExtraction, split_thinking


def fence_for(text: str) -> str:
    runs = re.findall(r"`+", text or "")
    longest = max([len(r) for r in runs] + [2])
    return "`" * max(3, longest + 1)


def code_block(text: str, lang: str = "text") -> str:
    f = fence_for(text)
    return f"{f}{lang}\n{text.rstrip()}\n{f}"


def details(summary: str, text: str, lang: str = "text") -> str:
    return (
        f"<details><summary>{summary}</summary>\n\n"
        f"{code_block(text, lang)}\n\n"
        f"</details>"
    )


def cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").strip()


def link(target: Path, label: str, start: Path) -> str:
    rel = os.path.relpath(target, start=start).replace(os.sep, "/")
    return f"[{label}]({rel})"


def usage_table(usage: dict[str, Any] | None, *, calls: int | None = None) -> str:
    prompt, completion, total = usage_numbers(usage)
    rows = [
        ("prompt tokens", prompt),
        ("completion tokens", completion),
        ("total tokens", total),
    ]
    if calls is not None:
        rows.insert(0, ("calls", calls))
    out = ["| metric | value |", "|---|---:|"]
    out += [f"| {k} | {v} |" for k, v in rows]
    return "\n".join(out)


def output_section(raw: str, *, heading: str = "Output") -> str:
    thinking, answer = split_thinking(raw)
    parts = [f"## {heading}", ""]
    parts.append(details("Raw output including thinking", raw))
    if thinking:
        parts += ["", details("Thinking extracted from this output", thinking)]
    parts.append("")
    parts.append("### Answer part")
    parts.append("")
    parts.append(code_block(answer if answer.strip() else "(no answer part)", "text"))
    return "\n".join(parts)


def answer_section(answer: str, score: dict[str, Any] | None) -> str:
    out = ["## Extracted answer", "", code_block(answer or "(empty)", "text")]
    if score is not None:
        rows = [("evaluated at generation", score.get("evaluated", False))]
        if score.get("evaluated"):
            rows.extend((label, score[key]) for key, label in (
                ("em", "EM"), ("f1", "F1"), ("substring_acc", "substring accuracy"),
                ("math_equiv", "math equivalence"),
            ) if score.get(key) is not None)
        if score.get("choice_text"):
            rows.append(("choice text", score["choice_text"]))
        out += ["", "| metric | value |", "|---|---:|"]
        out += [f"| {k} | {cell(v)} |" for k, v in rows]
    return "\n".join(out)


def document_table(docs: Iterable[Document]) -> str:
    out = [
        "| rank | score | gold | title | url |",
        "|---:|---:|:---:|---|---|",
    ]
    for d in docs:
        out.append(
            f"| {d.rank} | {d.score:.4f} | {'✓' if d.gold else ''} | "
            f"{cell(d.title)} | `{cell(d.url)}` |"
        )
    return "\n".join(out)


def pool_table(docs: Iterable[Document]) -> str:
    out = [
        "| # | gold | title | url |",
        "|---:|:---:|---|---|",
    ]
    for i, d in enumerate(docs, start=1):
        out.append(
            f"| {i} | {'✓' if d.gold else ''} | {cell(d.title)} | `{cell(d.url)}` |"
        )
    return "\n".join(out)


def choices_table(q: BenchmarkQuestion) -> str:
    if not q.choices:
        return "_No answer choices._"
    out = ["| label | choice |", "|---|---|"]
    for label in sorted(q.choices):
        mark = " **← gold**" if label in q.gold_answers else ""
        out.append(f"| {label} | {cell(q.choices[label])}{mark} |")
    return "\n".join(out)


def test_cases_table(q: BenchmarkQuestion) -> str:
    if not q.test_cases:
        return "_No public test cases in this benchmark copy._"
    out = [
        "| # | type | input | expected output |",
        "|---:|---|---|---|",
    ]
    for i, case in enumerate(q.test_cases, start=1):
        out.append(
            f"| {i} | {cell(case.get('type', ''))} | "
            f"`{cell(case.get('input', ''))}` | `{cell(case.get('output', ''))}` |"
        )
    return "\n".join(out)


def source_line(q: BenchmarkQuestion) -> str:
    src = q.source or {}
    parts = [f"source id `{src.get('id', '?')}`", f"row `{src.get('row', '?')}`"]
    if src.get("url"):
        parts.append(f"<{src['url']}>")
    return ", ".join(parts)


def question_markdown(
    q: BenchmarkQuestion,
    cfg: RunConfig,
    paths: Any,
    method_links: dict[str, Path],
) -> str:
    lines = [
        f"# {q.dataset}/{q.split} — {q.qid}",
        "",
        f"**Question:** {q.question}",
        "",
        f"**Category / task type:** {q.category} / `{q.task_type}`",
        "",
        f"**Subject / difficulty:** {q.subject or '—'} / {q.difficulty or '—'}",
        "",
        f"**Gold answer(s):** {', '.join(q.gold_answers) if q.gold_answers else '(none)'}",
        "",
        f"**Retrieval pool:** `{q.retrieval_pool}` ({len(q.documents)} documents)",
        "",
        f"**Selected retrieval backend:** `{cfg.retrieval_backend}` (provided pool shown separately below)",
        "",
        f"**Source:** {source_line(q)}",
        "",
    ]
    if q.choices:
        lines += ["## Answer choices", "", choices_table(q), ""]
    if q.test_cases:
        lines += [
            "## Public test cases",
            "",
            test_cases_table(q),
            "",
            "> The final run summary reports the isolated public-test grade.",
            "",
        ]
    if q.supporting_facts:
        lines += [
            "## Supporting facts",
            "",
            "| title | sentence id |",
            "|---|---:|",
        ]
        for fact in q.supporting_facts:
            lines.append(
                f"| {cell(fact.get('title', ''))} | {cell(fact.get('sentence_id', ''))} |"
            )
        lines.append("")
    missing = q.missing_gold_titles
    if missing:
        lines += [
            f"> **Provided-pool caveat:** supporting title(s) {', '.join(missing)} are absent "
            "from the provided document pool. Retrieval recall against the full "
            "supporting set is capped below 1.0 for pool retrieval; this is not a web-retrieval score.",
            "",
        ]
    lines += ["## Methods", ""]
    for method, path in method_links.items():
        lines.append(f"- **{method}**: {link(path, 'open run', paths.run_dir)}")
        if method == "std_rag" and q.has_documents:
            lines.append(
                f"  · {link(paths.method_dir('std_rag') / 'retrieval.md', 'retrieval', paths.run_dir)}"
            )
    lines.append("")
    if q.documents:
        lines += [
            "## Provided documents",
            "",
            pool_table(q.documents),
            "",
            "Full paragraph texts: [pool.md](pool.md)",
            "",
        ]
    if q.reference_solution:
        lines += [
            "## Reference solution",
            "",
            "> Evaluation material. It is **not** part of the model prompt.",
            "",
            details("Show reference solution", q.reference_solution),
            "",
        ]
    lines += [
        "## Provenance",
        "",
        f"- Loaded through `benchmarks/` (`{cfg.dataset}` / `{q.split}`).",
        "- The full normalized record is stored in [record.json](record.json).",
        f"- Prompt family: `{cfg.prompt_family}`; thinking: `{cfg.thinking}`.",
        "- Raw calls are in each method's `calls.jsonl`.",
        "",
    ]
    return "\n".join(lines)


def pool_markdown(q: BenchmarkQuestion) -> str:
    lines = [
        f"# Provided retrieval pool — {q.dataset}/{q.split}/{q.qid}",
        "",
        f"**Question:** {q.question}",
        "",
        f"**Retrieval pool:** `{q.retrieval_pool}`",
        "",
        pool_table(q.documents),
        "",
    ]
    for i, d in enumerate(q.documents, start=1):
        lines += [
            f"## {i}. {d.title}",
            "",
            f"- **Gold paragraph:** {'yes' if d.gold else 'no'}",
            f"- **Pool URL:** `{d.url}`",
            "",
            details("Paragraph text", d.text),
            "",
            details("Context passed to a method", d.context),
            "",
        ]
    return "\n".join(lines)


def direct_markdown(
    q: BenchmarkQuestion,
    cfg: RunConfig,
    *,
    user_content: str,
    rendered_prompt: str,
    raw_output: str,
    usage: dict[str, Any],
    answer: str,
    prompt_tokens_estimate: int | None = None,
    score: dict[str, Any] | None,
    status: str,
    error: str | None = None,
    method_label: str = "Direct reasoning",
) -> str:
    lines = [
        f"# {method_label} — {q.dataset}/{q.split}/{q.qid}",
        "",
        f"**Status:** `{status}`  ·  **Task type:** `{q.task_type}`",
        "",
        "## Input",
        "",
        "### User content (before the chat template)",
        "",
        code_block(user_content, "text"),
        "",
        (
            f"**Estimated prompt tokens (local tokenizer):** {prompt_tokens_estimate}"
            if prompt_tokens_estimate is not None
            else ""
        ),
        "",
        details("Rendered raw prompt (with chat-template tokens)", rendered_prompt),
        "",
        output_section(raw_output),
        "",
        answer_section(answer, score),
        "",
        "## Usage",
        "",
        usage_table(usage),
        "",
        "## Files",
        "",
        "- `calls.jsonl` — one record with the exact prompt, response, usage, latency.",
        "",
    ]
    if q.is_code:
        lines += [
            "## Evaluation",
            "",
            "> See the post-generation public-test grade in the run summary.",
            "",
        ]
    if error:
        lines += ["## Error", "", code_block(error, "text"), ""]
    if method_label != "Direct reasoning":
        lines += ["## Retrieval backend", "", f"`{cfg.retrieval_backend}`", ""]
        if cfg.retrieval_backend == "web":
            lines += ["Backend requests and fallback decisions: [retrieval_calls.jsonl](retrieval_calls.jsonl)", ""]
    return "\n".join(lines)


def retrieval_markdown(
    q: BenchmarkQuestion,
    *,
    query: str,
    docs: list[Document],
    recall: float | None,
    back_label: str = "main_reasoner.md",
    backend: str = "pool",
    status: str = "ok",
    error: str | None = None,
) -> str:
    lines = [
        f"# Standard RAG retrieval — {q.dataset}/{q.split}/{q.qid}",
        "",
        f"[Back to the main reasoner]({back_label})",
        "",
        f"**Backend:** `{backend}` · **Status:** `{status}`",
        "",
        "## Query",
        "",
        code_block(query, "text"),
        "",
        "## Ranked documents",
        "",
        document_table(docs),
        "",
        recall_line(docs, recall),
        "",
        "## Document contents",
        "",
    ]
    for d in docs:
        lines += [
            f"### {d.rank}. {d.title}",
            "",
            details("Context passed to the reasoner", d.context),
            "",
        ]
    lines += [
        "## Notes",
        "",
        "- Std RAG uses one retrieval call with the original question as query.",
        "- There is no Refiner in this condition; documents go directly into the prompt.",
        "",
    ]
    if error:
        lines += ["## Error", "", code_block(error), ""]
    return "\n".join(lines)


def recall_line(docs: Iterable[Document], recall: float | None) -> str:
    if recall is None:
        return "**Supporting-title recall:** n/a (not comparable or not measured)."
    return f"**Supporting-title recall@{len(list(docs))}:** {recall:.3f}"


def search_o1_markdown(
    q: BenchmarkQuestion,
    cfg: RunConfig,
    *,
    user_content: str,
    initial_prompt: str,
    turns: list[dict[str, Any]],
    final_output: str,
    answer: str,
    score: dict[str, Any] | None,
    status: str,
    usage: dict[str, Any],
    query_links: dict[int, str],
    initial_prompt_tokens: int | None = None,
    error: str | None = None,
    method_label: str = "Search-o1",
    backend: str = "pool",
) -> str:
    lines = [
        f"# {method_label} main reasoner — {q.dataset}/{q.split}/{q.qid}",
        "",
        f"**Status:** `{status}`  ·  **Task type:** `{q.task_type}`",
        "",
        f"**Retrieval backend:** `{backend}`",
        "",
        "## Initial input",
        "",
        "### User content (before the chat template)",
        "",
        code_block(user_content, "text"),
        "",
        (
            f"**Estimated initial prompt tokens (local tokenizer):** {initial_prompt_tokens}"
            if initial_prompt_tokens is not None
            else ""
        ),
        "",
        details("Rendered initial prompt (with chat-template tokens)", initial_prompt),
        "",
        "## Turns",
        "",
    ]
    for turn in turns:
        n = turn["turn"]
        lines += [f"### Turn {n}", ""]
        if turn.get("input_delta"):
            lines += [
                "**Input delta since the previous call** (injected search result or limit message):",
                "",
                code_block(turn["input_delta"], "text"),
                "",
            ]
        else:
            lines += ["**Input:** the initial prompt above.", ""]
        raw_output = turn.get("raw_output", turn["output"])
        lines += [details("Raw model output for this turn", raw_output), ""]
        turn_thinking, _ = split_thinking(raw_output)
        if turn_thinking:
            lines += [details("Thinking extracted from this turn", turn_thinking), ""]
        if raw_output != turn["output"]:
            lines += [
                details("Output used in the continuation (controller repair)", turn["output"]),
                "",
            ]
        req = turn.get("request")
        if req:
            label = "URL request" if req.get("tool") == "fetch" else "Search query"
            lines.append(f"**{label}:** `{req.get('query', req.get('content', ''))}`")
            if req.get("complete") is False:
                lines.append(
                    "**Note:** the request has no end marker and was not executed."
                )
            if n in query_links:
                lines.append(f"**Query documentation:** {query_links[n]}")
            lines.append("")
        for note in turn.get("notes", []):
            lines += [f"> {note}", ""]
        if turn.get("injected"):
            lines += ["**Tool result appended after this turn:**", "", code_block(turn["injected"]), ""]
    lines += [
        "## Final accumulated output",
        "",
        details("Full assistant text accumulated over all turns", final_output),
        "",
        answer_section(answer, score),
        "",
        "## Usage",
        "",
        usage_table(usage, calls=len(turns) + int(usage.get("refiner_calls", 0) or 0)),
        "",
        "## Files",
        "",
        "- [calls.jsonl](calls.jsonl) — every model call with exact prompts and responses.",
        "- [main_reasoner.json](main_reasoner.json) — turns, controller changes, and accumulated output.",
        ("- `tNN_*.md` — one file per requested tool operation." if method_label.startswith("Agentic")
         else "- `qNN_*.md` — one file per executed search query."),
        "",
    ]
    if backend == "web":
        lines += ["- [retrieval_calls.jsonl](retrieval_calls.jsonl) — backend requests, responses, and fallbacks.", ""]
    if error:
        lines += ["## Error", "", code_block(error, "text"), ""]
    return "\n".join(lines)


def query_markdown(
    q: BenchmarkQuestion,
    *,
    index: int,
    query: str,
    docs: list[Document],
    recall: float | None,
    prev_full: str,
    prev_truncated: str,
    refiner_user: str,
    refiner_prompt: str,
    refiner_raw: str,
    extraction: RefinerExtraction,
    usage: dict[str, Any],
    refiner_prompt_tokens: int | None = None,
    status: str,
    main_anchor: str,
    backend: str = "pool",
) -> str:
    turn_number = main_anchor.partition("#turn-")[2] or str(index)
    lines = [
        f"# Search query {index:02d} — {q.dataset}/{q.split}/{q.qid}",
        "",
        f"[Back to the main reasoner, turn {turn_number}]({main_anchor})",
        "",
        "## Query",
        "",
        code_block(query, "text"),
        "",
        "## Retrieval",
        "",
        f"**Backend:** `{backend}`",
        "",
        document_table(docs),
        "",
        recall_line(docs, recall),
        "",
        "## Refiner input",
        "",
        "### Previous reasoning (full)",
        "",
        details("Full main-chain text up to and including this query", prev_full),
        "",
        "### Previous reasoning (truncated as in the released code)",
        "",
        details("First step, last four steps, and steps with search markers", prev_truncated),
        "",
        "### Refiner user content",
        "",
        code_block(refiner_user, "text"),
        "",
        (
            f"**Estimated refiner prompt tokens (local tokenizer):** {refiner_prompt_tokens}"
            if refiner_prompt_tokens is not None
            else ""
        ),
        "",
        details("Rendered refiner prompt (with chat-template tokens)", refiner_prompt),
        "",
        "## Refiner output",
        "",
        f"**Parser status:** `{extraction.status}`",
        "",
        details("Raw refiner output including thinking", refiner_raw),
        "",
        "### Answer part",
        "",
        code_block(extraction.answer_text or "(no answer part)", "text"),
        "",
        "## Final Information",
        "",
        code_block(extraction.info, "text"),
        "",
        "## Usage",
        "",
        usage_table(usage),
        "",
        "## Documents",
        "",
    ]
    for d in docs:
        lines += [
            f"### {d.rank}. {d.title}",
            "",
            details("Context passed to the refiner", d.context),
            "",
        ]
    lines += ["## Status", "", f"`{status}`", ""]
    return "\n".join(lines)


def not_applicable_markdown(
    q: BenchmarkQuestion,
    *,
    method: str,
    reason: str,
) -> str:
    return "\n".join(
        [
            f"# {method} — {q.dataset}/{q.split}/{q.qid}",
            "",
            "**Status:** `not_applicable`",
            "",
            "## Reason",
            "",
            code_block(reason, "text"),
            "",
            "## Dataset facts",
            "",
            f"- **Task type:** `{q.task_type}`",
            f"- **Retrieval pool:** `{q.retrieval_pool}`",
            f"- **Provided documents:** {len(q.documents)}",
            "",
            "No retriever is available for this method. Select a configured web "
            "backend or a benchmark with a provided document pool.",
            "",
        ]
    )


def tool_event_markdown(q: BenchmarkQuestion, event: dict[str, Any]) -> str:
    """Show the exact tool request and returned context, including failures."""
    lines = [
        f"# Agentic RAG tool {event['index']:02d} — {q.dataset}/{q.split}/{q.qid}", "",
        f"[Back to the main reasoner, turn {event['turn']}](main_reasoner.md#turn-{event['turn']})", "",
        f"**Tool:** `{event['tool']}` · **Backend:** `{event['backend']}` · **Status:** `{event['status']}`", "",
        "## Request", "", code_block(event["request"]), "",
        "## Result appended to the main context", "", code_block(event.get("injected", "") or "(none)"), "",
        "## Full event", "", code_block(json.dumps(event, ensure_ascii=False, indent=2), "json"), "",
        "This condition has no Reason-in-Documents call. Search payloads expose "
        "snippets and URLs; page contents require a separate URL request.", "",
    ]
    return "\n".join(lines)


def summary_markdown(
    q: BenchmarkQuestion,
    cfg: RunConfig,
    paths: Any,
    results: dict[str, dict[str, Any]],
    methods: list[str],
    *,
    started_at: str,
    duration_s: float,
) -> str:
    lines = [
        f"# Run summary — {q.dataset}/{q.split}/{q.qid}",
        "",
        f"**Question:** {q.question}",
        "",
        f"**Gold answer(s):** {', '.join(q.gold_answers) if q.gold_answers else '(none)'}",
        "",
        f"**Task type:** `{q.task_type}`  ·  **Retrieval pool:** `{q.retrieval_pool}` "
        f"({len(q.documents)} documents)",
        "",
        f"**Selected retrieval backend:** `{cfg.retrieval_backend}`",
        "",
    ]
    if q.missing_gold_titles:
        lines += [
            "> **Provided-pool caveat:** supporting title(s) "
            f"{', '.join(q.missing_gold_titles)} are absent from the pool; "
            "this is not an assessment of web retrieval.",
            "",
        ]
    lines += [
        f"**Run:** `{paths.run_id}` · **Started:** {started_at} · "
        f"**Duration:** {duration_s:.1f}s",
        "",
        "## Results",
        "",
        "| method | status | answer | raw scores | scores with Direct backoff | backoff source | calls | prompt tokens | completion tokens | total tokens |",
        "|---|---|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    def display(scores):
        return ", ".join(f"{metric}={value:.3f}" for metric, value in scores.items() if value is not None) or "—"

    for method in methods:
        r = results.get(method, {})
        status = r.get("status", "not run")
        assessment = r.get("evaluation", {})
        lines.append(
            f"| {method} | {status} | {cell(r.get('answer', ''))} | "
            f"{display(assessment.get('raw', {}))} | {display(assessment.get('backoff', {}))} | "
            f"{assessment.get('backoff_source', '—')} | {r.get('calls', '')} | "
            f"{r.get('prompt_tokens', '')} | {r.get('completion_tokens', '')} | {r.get('total_tokens', '')} |"
        )
    if q.is_code:
        lines += ["", "### Public test execution", "",
                  "| Method | Grade status | Passed / total | Detail |", "|---|---|---:|---|"]
        for method in methods:
            grading = results[method]["evaluation"]
            tests = grading.get("code_tests") or {}
            count = f"{tests['tests_passed']} / {tests['tests_total']}" if tests else "—"
            lines.append(f"| {method} | {tests.get('status', grading['outcome'])} | {count} | {cell(tests.get('reason', ''))} |")
    if (paths.run_dir / "ablation_comparison.md").is_file():
        lines += ["", "[Refiner ablation and evidence matching](ablation_comparison.md)"]
    lines += [
        "",
        "## Links",
        "",
        f"- {link(paths.run_dir / 'question.md', 'question.md', paths.run_dir)}",
    ]
    for method in methods:
        method_dir = paths.method_dir(method)
        main_path = method_dir / "main_reasoner.md"
        lines.append(
            f"- **{method}**: {link(main_path, 'main_reasoner.md', paths.run_dir)}"
            f" · {link(method_dir / 'calls.jsonl', 'calls.jsonl', paths.run_dir)}"
        )
        if method == "std_rag" and (method_dir / "retrieval.md").exists():
            lines.append(
                f"  · {link(method_dir / 'retrieval.md', 'retrieval.md', paths.run_dir)}"
            )
        if (method_dir / "retrieval_calls.jsonl").exists():
            lines.append(f"  · {link(method_dir / 'retrieval_calls.jsonl', 'retrieval_calls.jsonl', paths.run_dir)}")
    lines += [
        "",
        "## Configuration",
        "",
        code_block(
            "\n".join(f"{k}: {v}" for k, v in cfg.public_dict().items()),
            "text",
        ),
        "",
        "## Provenance",
        "",
        "- Loaded through the unified `benchmarks/` catalog.",
        "- All model calls are recorded verbatim in each method's `calls.jsonl`.",
        "- Code grades use the public benchmark tests when the isolated evaluator is available.",
        "",
    ]
    return "\n".join(lines)


def index_markdown(rows: list[dict[str, Any]], out_root: Path) -> str:
    lines = [
        "# Search-o1 API test runs",
        "",
        "| started | dataset | split | question | run | methods | summary |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        summary = out_root / row["summary"]
        lines.append(
            f"| {cell(row.get('started', ''))} | {cell(row.get('dataset', ''))} | "
            f"{cell(row.get('split', ''))} | {cell(row.get('qid', ''))} | "
            f"`{cell(row.get('run_id', ''))}` | {cell(row.get('methods', ''))} | "
            f"{link(summary, 'summary.md', out_root)} |"
        )
    lines.append("")
    return "\n".join(lines)

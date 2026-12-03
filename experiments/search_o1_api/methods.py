"""Direct reasoning, standard RAG, the RAG Agent baseline, and Search-o1."""

from __future__ import annotations

import time
import traceback
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .ablation import control_settings, evidence_step, question_identity, raw_query_markdown
from .client import ModelClient, usage_numbers
from .config import EMPTY_DOCUMENTS_CONDITION, RunConfig
from .data import BenchmarkQuestion, Document, slugify
from .markdown import (
    direct_markdown,
    not_applicable_markdown,
    query_markdown,
    retrieval_markdown,
    search_o1_markdown,
    tool_event_markdown,
)
from .prompting import (
    BEGIN_SEARCH_RESULT,
    BEGIN_FULL_PAGE,
    END_FULL_PAGE,
    END_URL,
    END_SEARCH_RESULT,
    END_SEARCH_QUERY,
    PromptBuilder,
    extract_answer,
    extract_final_information,
    parse_search_request,
    prepare_agentic_tool_request,
    score_answer,
    search_result_block,
    truncate_prev_reasoning,
)
from .records import CallRecorder, RunPaths, append_jsonl, sha256_text, utc_now, write_json, write_text
from .retrieval import (
    RetrievalBackend,
    format_documents_for_rag,
    format_documents_for_refiner,
    retrieval_recall,
)


class BudgetExceeded(RuntimeError):
    pass


class ContextExceeded(RuntimeError):
    pass


@dataclass
class MethodResult:
    method: str
    status: str
    answer: str = ""
    evaluated: bool = True
    em: float = 0.0
    f1: float = 0.0
    substring_acc: float = 0.0
    math_equiv: float = 0.0
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    duration_s: float = 0.0
    files: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TokenTracker:
    def __init__(self, cfg: RunConfig):
        self.cfg = cfg
        self.calls = 0
        self.prompt = 0
        self.completion = 0
        self.total = 0
        self.refiner_calls = 0

    def add(self, usage: dict[str, Any], *, refiner: bool = False) -> None:
        p, c, t = usage_numbers(usage)
        self.calls += 1
        self.prompt += p
        self.completion += c
        self.total += t
        if refiner:
            self.refiner_calls += 1

    def usage_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt,
            "completion_tokens": self.completion,
            "total_tokens": self.total,
            "refiner_calls": self.refiner_calls,
        }


def _eos(builder: PromptBuilder) -> str:
    return str(getattr(builder.tokenizer, "eos_token", "") or "<|im_end|>")


def _call(
    client: ModelClient,
    builder: PromptBuilder,
    cfg: RunConfig,
    *,
    prompt: str,
    stop: list[str] | None,
    max_tokens: int,
    role: str,
    turn: int,
    qid: str,
    method: str,
    recorder: CallRecorder,
    tracker: TokenTracker,
) -> Any:
    prompt_tokens = builder.count_tokens(prompt)
    available = cfg.max_context_tokens - prompt_tokens
    if available < 128:
        raise ContextExceeded(
            f"context exhausted: prompt={prompt_tokens}, limit={cfg.max_context_tokens}"
        )
    remaining = cfg.max_total_output_tokens - tracker.completion
    if remaining <= 0:
        raise BudgetExceeded(
            f"completion budget already reached: {tracker.completion}"
        )
    effective_max = min(int(max_tokens), available, remaining)
    try:
        generation = client.generate(
            prompt,
            stop=stop,
            max_tokens=effective_max,
            role=role,
        )
    except Exception as exc:
        recorder.record_error(
            qid=qid,
            method=method,
            role=role,
            turn=turn,
            prompt=prompt,
            stop=stop,
            error=str(exc),
            error_type=type(exc).__name__,
            transport=getattr(exc, "search_o1_transport", None) or getattr(client, "last_transport_diagnostics", None),
        )
        raise
    if not generation.usage:
        completion = builder.count_tokens(generation.text)
        generation.usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion,
            "total_tokens": prompt_tokens + completion,
            "estimated": True,
        }
    tracker.add(generation.usage, refiner=(role == "refiner"))
    recorder.record(
        qid=qid,
        method=method,
        role=role,
        turn=turn,
        prompt=prompt,
        stop=stop,
        generation=generation,
        extra={"effective_max_tokens": effective_max, "retrieval_backend": cfg.retrieval_backend},
    )
    if tracker.completion > cfg.max_total_output_tokens:
        raise BudgetExceeded(
            f"completion budget exceeded: {tracker.completion} > "
            f"{cfg.max_total_output_tokens}"
        )
    return generation


def _score(
    q: BenchmarkQuestion, answer: str
) -> dict[str, Any]:
    return score_answer(
        answer,
        q.gold_answers,
        task_type=q.task_type,
        choices=q.choices,
    )


def _status_for_answer(q: BenchmarkQuestion, answer: str) -> str:
    if answer:
        return "finished"
    return "missing_code" if q.is_code else "missing_boxed"


def _finish_result(
    method: str,
    status: str,
    answer: str,
    score: dict[str, Any],
    tracker: TokenTracker,
    started: float,
    files: list[Path],
    run_dir: Path,
    error: str | None = None,
) -> MethodResult:
    retrieval_log = run_dir / method / "retrieval_calls.jsonl"
    if retrieval_log.exists() and retrieval_log not in files:
        files.append(retrieval_log)
    return MethodResult(
        method=method,
        status=status,
        answer=answer,
        evaluated=bool(score.get("evaluated", False)),
        em=float(score.get("em", 0.0) or 0.0),
        f1=float(score.get("f1", 0.0) or 0.0),
        substring_acc=float(score.get("substring_acc", 0.0) or 0.0),
        math_equiv=float(score.get("math_equiv", 0.0) or 0.0),
        calls=tracker.calls,
        prompt_tokens=tracker.prompt,
        completion_tokens=tracker.completion,
        total_tokens=tracker.total,
        duration_s=time.monotonic() - started,
        files=[str(p.relative_to(run_dir)) for p in files],
        error=error,
    )


def _not_applicable(
    q: BenchmarkQuestion,
    paths: RunPaths,
    method: str,
) -> MethodResult:
    reason = (
        f"No retriever is available for {method} on {q.dataset}/{q.split}/{q.qid}; "
        f"has retrieval_pool={q.retrieval_pool!r} with {len(q.documents)} "
        "provided documents. Configure a web backend or supply a document pool."
    )
    method_dir = paths.method_dir(method)
    method_dir.mkdir(parents=True, exist_ok=True)
    main_path = method_dir / "main_reasoner.md"
    write_text(main_path, not_applicable_markdown(q, method=method, reason=reason))
    calls_path = method_dir / "calls.jsonl"
    calls_path.touch(exist_ok=True)
    return MethodResult(
        method=method,
        status="not_applicable",
        evaluated=False,
        files=[
            str(main_path.relative_to(paths.run_dir)),
            str(calls_path.relative_to(paths.run_dir)),
        ],
        error=reason,
    )


def _recall(cfg: RunConfig, q: BenchmarkQuestion, docs: list[Document]) -> float | None:
    if cfg.retrieval_backend == "web" or not q.supporting_titles:
        return None
    return retrieval_recall(docs, q.supporting_titles)


def _prepare_retrieval_log(method_dir: Path, cfg: RunConfig) -> None:
    if cfg.retrieval_backend == "web":
        (method_dir / "retrieval_calls.jsonl").touch(exist_ok=True)


def _write_chain(
    method_dir: Path, *, method: str, cfg: RunConfig, user: str, prompt: str,
    turns: list[dict[str, Any]], output: str, status: str, error: str | None,
) -> Path:
    path = method_dir / "main_reasoner.json"
    write_json(path, {
        "method": method, "backend": cfg.retrieval_backend, "status": status,
        "initial_user": user, "initial_prompt": prompt, "turns": turns,
        "accumulated_output": output, "error": error,
        "dry_run": cfg.dry_run or status == "dry_run",
        "tool_plan": {
            "queries_generated_at_runtime": True,
            "top_k": cfg.top_k_docs,
            "max_search_limit": cfg.max_search_limit,
            "max_fetch_limit": cfg.max_fetch_limit if method == "agentic_rag" else None,
        },
    })
    return path


def run_direct(
    client: ModelClient | None,
    builder: PromptBuilder,
    cfg: RunConfig,
    q: BenchmarkQuestion,
    paths: RunPaths,
    recorder: CallRecorder,
) -> MethodResult:
    method = "direct"
    started = time.monotonic()
    tracker = TokenTracker(cfg)
    method_dir = paths.method_dir(method)
    method_dir.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    user = builder.direct_user(q)
    rendered = builder.render_user(user)
    raw = ""
    answer = ""
    score: dict[str, Any] = {"evaluated": False, "em": 0.0, "f1": 0.0, "substring_acc": 0.0, "math_equiv": 0.0}
    status = "dry_run"
    error: str | None = None

    if client is not None and not cfg.dry_run:
        try:
            gen = _call(
                client, builder, cfg,
                prompt=rendered,
                stop=[_eos(builder)],
                max_tokens=cfg.max_tokens_per_call,
                role="main",
                turn=1,
                qid=q.qid,
                method=method,
                recorder=recorder,
                tracker=tracker,
            )
            raw = gen.text
            answer = extract_answer(raw, q.task_type, q.choices)
            score = _score(q, answer)
            status = _status_for_answer(q, answer)
            if gen.finish_reason == "length":
                status = "length"
        except Exception:
            status = "error"
            error = traceback.format_exc()

    md = direct_markdown(
        q, cfg,
        user_content=user,
        rendered_prompt=rendered,
        raw_output=raw,
        usage=tracker.usage_dict(),
        answer=answer,
        prompt_tokens_estimate=builder.count_tokens(rendered),
        score=score if status not in {"dry_run", "error"} else None,
        status=status,
        error=error,
    )
    main_path = method_dir / "main_reasoner.md"
    write_text(main_path, md)
    files.append(main_path)
    files.append(_write_calls_footer(paths, method))
    return _finish_result(method, status, answer, score, tracker, started, files, paths.run_dir, error)


def run_std_rag(
    client: ModelClient | None,
    builder: PromptBuilder,
    cfg: RunConfig,
    q: BenchmarkQuestion,
    retriever: RetrievalBackend | None,
    paths: RunPaths,
    recorder: CallRecorder,
) -> MethodResult:
    method = "std_rag"
    empty_documents = cfg.public_dict().get("sensitivity_condition") == EMPTY_DOCUMENTS_CONDITION
    if retriever is None and not empty_documents:
        return _not_applicable(q, paths, method)
    started = time.monotonic()
    tracker = TokenTracker(cfg)
    method_dir = paths.method_dir(method)
    method_dir.mkdir(parents=True, exist_ok=True)
    _prepare_retrieval_log(method_dir, cfg)
    files: list[Path] = []

    docs: list[Document] = []
    recall = None
    retrieval_status = "planned"
    retrieval_error = None
    query = q.question
    if cfg.paper_defaults and cfg.retrieval_backend == "web" and q.dataset == "livecodebench":
        query = query[:500]
    if empty_documents:
        retrieval_status = "omitted_sensitivity"
        append_jsonl(method_dir / "retrieval_calls.jsonl", {
            "at": utc_now(), "operation": "sensitivity_condition", "status": "applied",
            "condition": EMPTY_DOCUMENTS_CONDITION, "search_performed": False, "document_count": 0})
    elif cfg.retrieval_backend == "pool" or (not cfg.dry_run and client is not None):
        try:
            docs = retriever.search(query, cfg.top_k_docs)
            recall = _recall(cfg, q, docs)
            retrieval_status = "ok"
        except Exception:
            retrieval_status = "error"
            retrieval_error = traceback.format_exc()
    retrieval_path = method_dir / "retrieval.md"
    write_text(
        retrieval_path,
        retrieval_markdown(
            q, query="Search omitted for the registered empty-document condition." if empty_documents else query,
            docs=docs, recall=recall,
            backend=cfg.retrieval_backend, status=retrieval_status, error=retrieval_error,
        ),
    )
    retrieval_json = method_dir / "retrieval.json"
    write_json(
        retrieval_json,
        {
            "dataset": q.dataset,
            "split": q.split,
            "qid": q.qid,
            "query": None if empty_documents else query,
            "backend": cfg.retrieval_backend,
            "status": retrieval_status,
            "error": retrieval_error,
            "top_k": cfg.top_k_docs,
            "recall": recall,
            "documents": [d.to_prompt_dict() for d in docs],
            "scores": [d.score for d in docs],
            **({"condition": EMPTY_DOCUMENTS_CONDITION, "search_performed": False,
                "document_source": "explicit_empty_list"} if empty_documents else {}),
        },
    )
    files += [retrieval_path, retrieval_json]

    documents = format_documents_for_rag(docs)
    if retrieval_status == "planned":
        documents = "[Retrieval planned; no documents requested in this dry-run.]"
    user = builder.std_rag_user(q, documents)
    rendered = builder.render_user(user)
    raw = ""
    answer = ""
    score: dict[str, Any] = {"evaluated": False, "em": 0.0, "f1": 0.0, "substring_acc": 0.0, "math_equiv": 0.0}
    status = "error" if retrieval_error else "dry_run"
    error: str | None = retrieval_error

    if client is not None and not cfg.dry_run and retrieval_error is None:
        try:
            gen = _call(
                client, builder, cfg,
                prompt=rendered,
                stop=[_eos(builder)],
                max_tokens=cfg.max_tokens_per_call,
                role="main",
                turn=1,
                qid=q.qid,
                method=method,
                recorder=recorder,
                tracker=tracker,
            )
            raw = gen.text
            answer = extract_answer(raw, q.task_type, q.choices)
            score = _score(q, answer)
            status = _status_for_answer(q, answer)
            if gen.finish_reason == "length":
                status = "length"
        except Exception:
            status = "error"
            error = traceback.format_exc()

    md = direct_markdown(
        q, cfg,
        user_content=user,
        rendered_prompt=rendered,
        raw_output=raw,
        usage=tracker.usage_dict(),
        answer=answer,
        prompt_tokens_estimate=builder.count_tokens(rendered),
        score=score if status not in {"dry_run", "error"} else None,
        status=status,
        error=error,
        method_label="Standard RAG",
    )
    md = md.replace(
        "## Files\n",
        "## Retrieval\n\n"
        f"See [retrieval.md](retrieval.md) for the query, ranked documents, "
        f"and supporting-title recall ({'n/a' if recall is None else f'{recall:.3f}'}).\n\n"
        "## Files\n",
        1,
    )
    main_path = method_dir / "main_reasoner.md"
    write_text(main_path, md)
    files.insert(0, main_path)
    files.append(_write_calls_footer(paths, method))
    return _finish_result(method, status, answer, score, tracker, started, files, paths.run_dir, error)


def run_search_o1(
    client: ModelClient | None,
    builder: PromptBuilder,
    cfg: RunConfig,
    q: BenchmarkQuestion,
    retriever: RetrievalBackend | None,
    paths: RunPaths,
    recorder: CallRecorder,
    *,
    use_refiner: bool = True,
    paired_user: str | None = None,
) -> MethodResult:
    """Shared controller; the ablation changes only the evidence injection path."""
    method = "search_o1" if use_refiner else "search_o1_raw"
    if retriever is None:
        return _not_applicable(q, paths, method)
    started = time.monotonic()
    tracker = TokenTracker(cfg)
    method_dir = paths.method_dir(method)
    method_dir.mkdir(parents=True, exist_ok=True)
    _prepare_retrieval_log(method_dir, cfg)
    files: list[Path] = []

    user = paired_user if paired_user is not None else builder.search_o1_user(
        q, cfg.max_search_limit, local_pool=cfg.retrieval_backend == "pool"
    )
    initial_prompt = builder.render_user(user)
    evidence_path = method_dir / "evidence.jsonl"
    write_text(evidence_path, "")
    ablation_path = method_dir / "ablation.json"
    ablation_metadata = {
        "schema_version": 1, "method": method, "refiner_enabled": use_refiner,
        "question_identity": question_identity(q), "control_settings": control_settings(cfg),
        "initial_prompt_sha256": sha256_text(initial_prompt),
        "evidence_file": evidence_path.name, "replay_source": cfg.ablation_replay_from,
        "budget_note": "The shared total output budget includes refiner output only in the refined variant.",
    }
    files += [evidence_path, ablation_path]
    turns: list[dict[str, Any]] = []
    query_links: dict[int, str] = {}
    accumulated = ""
    last_append = ""
    search_count = 0
    captured_steps = 0
    executed: set[str] = set()
    status = "dry_run"
    error: str | None = None
    last_main_output = ""

    if client is not None and not cfg.dry_run:
        status = "max_turns"
        try:
            for turn_no in range(1, cfg.max_turns + 1):
                prompt = initial_prompt + accumulated
                gen = _call(
                    client, builder, cfg,
                    prompt=prompt,
                    stop=[END_SEARCH_QUERY, _eos(builder)],
                    max_tokens=cfg.max_tokens_per_call,
                    role="main",
                    turn=turn_no,
                    qid=q.qid,
                    method=method,
                    recorder=recorder,
                    tracker=tracker,
                )
                text = gen.text
                raw_text = text
                notes: list[str] = []
                req = parse_search_request(text)
                if "<think>" in text and "</think>" not in text:
                    notes.append(
                        "The search marker occurred inside an open <think> block; "
                        "the stop interrupted the thinking channel."
                    )
                if req is not None and not req.complete and gen.finish_reason == "stop":
                    text += END_SEARCH_QUERY
                    notes.append(
                        "End marker was missing from the API response and was appended "
                        "by the controller (stop strings are stripped by the API)."
                    )
                    req = parse_search_request(text)

                last_main_output = text
                accumulated += text
                turns.append(
                    {
                        "turn": turn_no,
                        "input_delta": last_append,
                        "raw_output": raw_text,
                        "output": text,
                        "finish_reason": gen.finish_reason,
                        "request": (
                            {"query": req.query, "complete": req.complete}
                            if req is not None
                            else None
                        ),
                        "notes": notes,
                    }
                )

                if gen.finish_reason == "length":
                    status = "length"
                    break
                if req is not None and not req.complete:
                    status = "incomplete_tool_request"
                    turns[-1]["notes"].append("Incomplete query was not executed.")
                    break
                if req is None or not req.query:
                    status = "finished"
                    break

                query = req.query
                if search_count >= cfg.max_search_limit:
                    note = (
                        "The maximum search limit is exceeded. "
                        "You are not allowed to search."
                    )
                    last_append = (
                        f"\n\n{BEGIN_SEARCH_RESULT}\n{note}\n{END_SEARCH_RESULT}\n\n"
                    )
                    accumulated += last_append
                    turns[-1]["injected"] = last_append
                    turns[-1]["notes"].append(
                        "Search limit reached; injected the original limit message."
                    )
                    continue

                if query in executed:
                    note = "You have searched this query. Please refer to previous results."
                    last_append = (
                        f"\n\n{BEGIN_SEARCH_RESULT}\n{note}\n{END_SEARCH_RESULT}\n\n"
                    )
                    accumulated += last_append
                    turns[-1]["injected"] = last_append
                    turns[-1]["notes"].append(
                        "Repeated query; injected the original repeat message."
                    )
                    continue

                search_count += 1
                docs = retriever.search(query, cfg.top_k_docs)
                evidence = evidence_step(
                    q, method=method, query=query, index=search_count, turn=turn_no,
                    top_k=cfg.top_k_docs, backend=cfg.retrieval_backend, documents=docs,
                )
                # Persist before refining, including evidence from a failed refiner call.
                append_jsonl(evidence_path, evidence)
                captured_steps += 1
                recall = _recall(cfg, q, docs)
                prev_full = accumulated
                prev_truncated = truncate_prev_reasoning(prev_full)
                raw_documents = format_documents_for_refiner(docs)
                refiner_user = refiner_prompt = None
                refiner_gen = extraction = None
                refiner_usage = {}
                information = raw_documents
                if use_refiner:
                    refiner_user = builder.refiner_user(prev_truncated, query, raw_documents)
                    refiner_prompt = builder.render_user(refiner_user)
                    refiner_gen = _call(
                        client, builder, cfg,
                        prompt=refiner_prompt,
                        stop=[_eos(builder)],
                        max_tokens=cfg.max_refiner_tokens,
                        role="refiner",
                        turn=search_count,
                        qid=q.qid,
                        method=method,
                        recorder=recorder,
                        tracker=tracker,
                    )
                    extraction = extract_final_information(refiner_gen.text)
                    refiner_usage = refiner_gen.usage
                    information = extraction.info

                filename = f"q{search_count:02d}_{slugify(query)}"
                query_md_path = method_dir / f"{filename}.md"
                query_json_path = method_dir / f"{filename}.json"
                query_links[turn_no] = f"[{filename}.md]({filename}.md)"
                if use_refiner:
                    query_md = query_markdown(
                        q,
                        index=search_count,
                        query=query,
                        docs=docs,
                        recall=recall,
                        prev_full=prev_full,
                        prev_truncated=prev_truncated,
                        refiner_user=refiner_user,
                        refiner_prompt=refiner_prompt,
                        refiner_raw=refiner_gen.text,
                        extraction=extraction,
                        usage=refiner_usage,
                        refiner_prompt_tokens=builder.count_tokens(refiner_prompt),
                        status=("ok" if extraction.status == "ok" else extraction.status),
                        main_anchor=f"main_reasoner.md#turn-{turn_no}",
                        backend=cfg.retrieval_backend,
                    )
                else:
                    query_md = raw_query_markdown(
                        q, query=query, index=search_count, evidence=evidence,
                        information=information, main_turn=turn_no,
                    )
                write_text(query_md_path, query_md)
                write_json(
                    query_json_path,
                    {
                        "dataset": q.dataset,
                        "split": q.split,
                        "qid": q.qid,
                        "query_index": search_count,
                        "turn": turn_no,
                        "query": query,
                        "method": method,
                        "refiner_enabled": use_refiner,
                        "evidence_sha256": evidence["evidence_sha256"],
                        "injected_information": information,
                        "retrieval": {
                            "backend": cfg.retrieval_backend,
                            "top_k": cfg.top_k_docs,
                            "recall": recall,
                            "documents": [d.to_prompt_dict() for d in docs],
                            "scores": [d.score for d in docs],
                        },
                        "prev_reasoning_full": prev_full,
                        "prev_reasoning_truncated": prev_truncated,
                        "refiner_user": refiner_user,
                        "refiner_prompt": refiner_prompt,
                        "refiner_raw": refiner_gen.text if refiner_gen else None,
                        "refiner_extraction": {
                            "info": extraction.info,
                            "status": extraction.status,
                            "marker": extraction.marker,
                            "answer_text": extraction.answer_text,
                            "thinking": extraction.thinking,
                        } if extraction else None,
                        "usage": refiner_usage,
                        "finish_reason": refiner_gen.finish_reason if refiner_gen else None,
                        "thinking_open_at_search": (
                            "<think>" in raw_text and "</think>" not in raw_text
                        ),
                    },
                )
                files += [query_md_path, query_json_path]
                executed.add(query)
                last_append = search_result_block(information)
                accumulated += last_append
                turns[-1]["injected"] = last_append
                if extraction is not None and extraction.status != "ok":
                    turns[-1]["notes"].append(
                        f"Refiner parser status: {extraction.status}"
                    )
        except Exception:
            status = "error"
            error = traceback.format_exc()

    answer = extract_answer(
        last_main_output or accumulated, q.task_type, q.choices
    )
    if status == "finished" and not answer:
        status = _status_for_answer(q, answer)
    score = _score(q, answer) if status not in {"dry_run", "error"} else {
        "evaluated": False,
        "em": 0.0,
        "f1": 0.0,
        "substring_acc": 0.0,
        "math_equiv": 0.0,
    }

    md = search_o1_markdown(
        q, cfg,
        user_content=user,
        initial_prompt=initial_prompt,
        turns=turns,
        final_output=accumulated,
        answer=answer,
        score=score if status not in {"dry_run", "error"} else None,
        status=status,
        usage={**tracker.usage_dict(), "refiner_calls": tracker.refiner_calls},
        query_links=query_links,
        initial_prompt_tokens=builder.count_tokens(initial_prompt),
        error=error,
        backend=cfg.retrieval_backend,
        method_label="Search-o1" if use_refiner else "Search-o1 without refiner",
    )
    md = md.replace(
        "## Files\n",
        "## Refiner ablation\n\n"
        f"Refiner enabled: **{use_refiner}**. "
        "The same search controller, initial prompt and configured limits are used. "
        "Matching evidence must be checked explicitly; generated queries can diverge.\n\n"
        "- [evidence.jsonl](evidence.jsonl) — exact ordered queries and prompt-visible documents.\n"
        "- [ablation.json](ablation.json) — controls, identity and replay completion.\n\n"
        "## Files\n",
        1,
    )
    main_path = method_dir / "main_reasoner.md"
    write_text(main_path, md)
    files.insert(0, main_path)
    files.append(_write_chain(
        method_dir, method=method, cfg=cfg, user=user, prompt=initial_prompt,
        turns=turns, output=accumulated, status=status, error=error,
    ))
    files.append(_write_calls_footer(paths, method))
    ablation_metadata.update(status=status, search_steps=captured_steps, search_requests=search_count,
                             refiner_calls=tracker.refiner_calls, usage=tracker.usage_dict(),
                             replay=getattr(retriever, "replay_status", None))
    write_json(ablation_path, ablation_metadata)
    return _finish_result(method, status, answer, score, tracker, started, files, paths.run_dir, error)


def run_search_o1_raw(
    client: ModelClient | None, builder: PromptBuilder, cfg: RunConfig,
    q: BenchmarkQuestion, retriever: RetrievalBackend | None,
    paths: RunPaths, recorder: CallRecorder, *, paired_user: str | None = None,
) -> MethodResult:
    """Search-o1 ablation: inject retrieved documents without Reason-in-Documents."""
    return run_search_o1(client, builder, cfg, q, retriever, paths, recorder,
                         use_refiner=False, paired_user=paired_user)


def run_agentic_rag(
    client: ModelClient | None,
    builder: PromptBuilder,
    cfg: RunConfig,
    q: BenchmarkQuestion,
    retriever: RetrievalBackend | None,
    paths: RunPaths,
    recorder: CallRecorder,
) -> MethodResult:
    """Run the upstream RAG Agent pattern: search snippets, optionally fetch URLs.

    Every generation continues the same assistant string. Retrieved material is
    appended directly; this baseline never calls Reason-in-Documents.
    """
    method = "agentic_rag"
    if retriever is None:
        return _not_applicable(q, paths, method)
    started = time.monotonic()
    tracker = TokenTracker(cfg)
    method_dir = paths.method_dir(method)
    method_dir.mkdir(parents=True, exist_ok=True)
    _prepare_retrieval_log(method_dir, cfg)
    files: list[Path] = []
    user = builder.agentic_rag_user(
        q, cfg.max_search_limit, cfg.max_fetch_limit, local_pool=cfg.retrieval_backend == "pool"
    )
    initial_prompt = builder.render_user(user)
    turns: list[dict[str, Any]] = []
    tool_links: dict[int, str] = {}
    accumulated = ""
    last_append = ""
    last_main_output = ""
    search_count = fetch_count = event_count = 0
    last_main_is_final = False
    executed_queries: set[str] = set()
    fetched_urls: set[str] = set()
    status = "dry_run"
    error = None
    events_path = method_dir / "tool_events.jsonl"
    events_path.touch(exist_ok=True)
    files.append(events_path)

    def record_event(event: dict[str, Any]) -> None:
        filename = f"t{event['index']:02d}_{event['tool']}_{slugify(event['request'])}"
        event_path = method_dir / f"{filename}.json"
        markdown_path = method_dir / f"{filename}.md"
        write_json(event_path, event)
        write_text(markdown_path, tool_event_markdown(q, event))
        append_jsonl(events_path, event)
        files.extend([markdown_path, event_path])
        tool_links[event["turn"]] = f"[{filename}.md]({filename}.md)"

    if client is not None and not cfg.dry_run:
        status = "max_turns"
        try:
            for turn_no in range(1, cfg.max_turns + 1):
                generation = _call(
                    client, builder, cfg,
                    prompt=initial_prompt + accumulated,
                    stop=[END_SEARCH_QUERY, END_URL, _eos(builder)],
                    max_tokens=cfg.max_tokens_per_call, role="main", turn=turn_no,
                    qid=q.qid, method=method, recorder=recorder, tracker=tracker,
                )
                raw = generation.text
                text, request, notes, protocol_error = prepare_agentic_tool_request(raw, generation.finish_reason)
                turns.append({
                    "turn": turn_no, "input_delta": last_append,
                    "raw_output": raw, "output": text,
                    "finish_reason": generation.finish_reason,
                    "request": asdict(request) if request is not None else None,
                    "notes": notes,
                })
                accumulated += text
                last_main_output = text
                last_main_is_final = request is None
                if request is None:
                    status = "length" if generation.finish_reason == "length" else "finished"
                    break

                event_count += 1
                event: dict[str, Any] = {
                    "index": event_count, "turn": turn_no, "backend": cfg.retrieval_backend,
                    "tool": request.tool, "request": request.content,
                    "complete": request.complete, "status": "ok", "injected": "",
                }
                if protocol_error:
                    event["status"] = "malformed_request"
                    last_append = f"\n{BEGIN_SEARCH_RESULT}\n{protocol_error}\n{END_SEARCH_RESULT}\n"
                    event["injected"] = last_append
                    record_event(event)
                    accumulated += last_append
                    turns[-1]["injected"] = last_append
                    continue
                if generation.finish_reason == "length" or not request.complete:
                    status = "length" if generation.finish_reason == "length" else "incomplete_tool_request"
                    event["status"] = "not_executed_" + status
                    record_event(event)
                    notes.append("Incomplete or length-limited tool request was not executed.")
                    break

                begin_result, end_result = (
                    (BEGIN_SEARCH_RESULT, END_SEARCH_RESULT) if request.tool == "search"
                    else (BEGIN_FULL_PAGE, END_FULL_PAGE)
                )
                content = ""
                if not request.content:
                    event["status"] = "empty_request"
                    content = "No query or URL was provided."
                elif request.tool == "search":
                    query = request.content
                    if search_count >= cfg.max_search_limit:
                        event["status"] = "search_limit"
                        content = "The maximum search limit is exceeded. You are not allowed to search."
                    elif query in executed_queries:
                        event["status"] = "repeated_query"
                        content = "You have searched this query. Please refer to previous results."
                    else:
                        search_count += 1
                        executed_queries.add(query)
                        event["search_index"] = search_count
                        event["top_k"] = cfg.top_k_docs
                        try:
                            docs = retriever.search_snippets(query, cfg.top_k_docs)
                            # Explicitly omit body/context and all evaluation annotations.
                            snippets = [{
                                "id": document.rank,
                                "title": document.title,
                                "url": document.url,
                                "snippet": document.snippet,
                            } for document in docs]
                            content = json.dumps(snippets, ensure_ascii=False, indent=2)
                            event["documents"] = [asdict(document) for document in docs]
                            event["payload"] = snippets
                            event["recall"] = _recall(cfg, q, docs)
                        except Exception as exc:
                            event.update(status="error", error=str(exc), error_type=type(exc).__name__)
                            content = f"Error during search: {type(exc).__name__}: {exc}"
                else:
                    urls = list(dict.fromkeys(url.strip() for url in request.content.split(",") if url.strip()))
                    fresh = [url for url in urls if url not in fetched_urls]
                    remaining = max(0, cfg.max_fetch_limit - fetch_count)
                    selected = fresh[:remaining]
                    event["urls"] = urls
                    event["skipped_urls"] = [url for url in urls if url not in selected]
                    if not remaining:
                        event["status"] = "fetch_limit"
                        content = "The maximum number of URL fetches has been reached. You are not allowed to fetch more URLs."
                    elif not selected:
                        event["status"] = "repeated_url"
                        content = "These URLs have already been fetched. Please refer to previous results."
                    else:
                        pages = {}
                        documents = []
                        failures = []
                        for url in selected:
                            fetch_count += 1
                            fetched_urls.add(url)
                            try:
                                document = retriever.fetch(url)
                                pages[url] = document.context or document.text
                                documents.append(asdict(document))
                            except Exception as exc:
                                message = f"Error fetching URL: {type(exc).__name__}: {exc}"
                                pages[url] = message
                                failures.append({"url": url, "error": str(exc), "error_type": type(exc).__name__})
                        event["documents"] = documents
                        event["payload"] = pages
                        event["fetches_used"] = fetch_count
                        if failures:
                            event["status"] = "partial_error" if documents else "error"
                            event["failures"] = failures
                        content = json.dumps(pages, ensure_ascii=False, indent=2)
                last_append = f"\n{begin_result}\n{content}\n{end_result}\n"
                event["injected"] = last_append
                record_event(event)
                accumulated += last_append
                turns[-1]["injected"] = last_append
        except Exception:
            status = "error"
            error = traceback.format_exc()

    answer = extract_answer(last_main_output, q.task_type, q.choices) if last_main_is_final else ""
    if status == "finished" and not answer:
        status = _status_for_answer(q, answer)
    score = _score(q, answer) if status not in {"dry_run", "error"} else {"evaluated": False}
    main_path = method_dir / "main_reasoner.md"
    markdown = search_o1_markdown(
        q, cfg, user_content=user, initial_prompt=initial_prompt,
        turns=turns, final_output=accumulated, answer=answer,
        score=score if status not in {"dry_run", "error"} else None,
        status=status, usage=tracker.usage_dict(), query_links=tool_links,
        initial_prompt_tokens=builder.count_tokens(initial_prompt), error=error,
        method_label="Agentic RAG (RAG Agent)", backend=cfg.retrieval_backend,
    )
    markdown += (
        "\n## Tool protocol\n\nSearches return snippets and URLs; only explicit URL "
        "requests fetch page contents. No refiner is called.\n\n"
        "- [tool_events.jsonl](tool_events.jsonl) records every requested operation, "
        "including blocked requests, errors, and the exact appended result.\n"
    )
    write_text(main_path, markdown)
    files.insert(0, main_path)
    files.append(_write_chain(
        method_dir, method=method, cfg=cfg, user=user, prompt=initial_prompt,
        turns=turns, output=accumulated, status=status, error=error,
    ))
    files.append(_write_calls_footer(paths, method))
    return _finish_result(method, status, answer, score, tracker, started, files, paths.run_dir, error)


def _write_calls_footer(paths: RunPaths, method: str) -> Path:
    path = paths.method_dir(method) / "calls.jsonl"
    path.touch(exist_ok=True)
    return path

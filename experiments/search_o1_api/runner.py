"""CLI orchestration for the benchmark test harness."""

from __future__ import annotations

import argparse
from contextlib import closing, nullcontext
import re
import subprocess
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

from benchmarks import load_questions
from transformers import AutoTokenizer

from .client import DeepInfraClient
from .config import RunConfig
from .evaluation import add_parser as add_evaluation_parser, evaluate_methods
from .data import (
    benchmark_catalog,
    build_question,
    record_fingerprint,
    sha256_file,
)
from .markdown import (
    code_block,
    pool_markdown,
    question_markdown,
    summary_markdown,
)
from .methods import MethodResult, run_agentic_rag, run_direct, run_search_o1, run_std_rag
from .prompting import REPO_ROOT, PromptBuilder
from .records import CallRecorder, RunPaths, atomic_write_text, utc_now, write_json, write_text
from .archive_paths import TRASH
from .run_index import rebuild_index
from .retrieval import BM25Retriever
from .web_retrieval import WebRetriever


BENCHMARKS_ROOT = REPO_ROOT / "benchmarks"
DEFAULT_RUNS_ROOT = REPO_ROOT / "tests" / "_runs"
DEFAULT_DB = REPO_ROOT / "tests" / "_db" / "benchmark_results.db"


def _run_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _safe_run_id(value: str | None) -> str:
    if not value:
        return _run_id()
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    return value or _run_id()


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def _load_tokenizer(cfg: RunConfig):
    path = cfg.tokenizer_path or cfg.model
    return AutoTokenizer.from_pretrained(path, trust_remote_code=True)


def _methods(value: str) -> tuple[str, ...]:
    allowed = {"auto", "direct", "std_rag", "agentic_rag", "search_o1", "search_o1_raw"}
    methods = tuple(x.strip() for x in value.split(",") if x.strip())
    unknown = [m for m in methods if m not in allowed]
    if unknown:
        raise SystemExit(f"Unknown method(s): {unknown}. Choose from {sorted(allowed)}")
    if not methods:
        raise SystemExit("At least one method is required.")
    if "auto" in methods and methods != ("auto",):
        raise SystemExit("Use auto by itself, or list explicit methods.")
    if len(set(methods)) != len(methods):
        raise SystemExit("Each method may only be selected once.")
    return methods


def _build_cfg(args: argparse.Namespace) -> RunConfig:
    from .std_rag_sensitivity import EmptyDocumentsConfig
    config_type = EmptyDocumentsConfig if getattr(args, "std_rag_empty_documents", False) else RunConfig
    cfg = config_type(
        model=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        tokenizer_path=args.tokenizer_path,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        seed=None if args.no_seed else args.seed,
        max_tokens_per_call=args.max_tokens_per_call,
        max_refiner_tokens=args.max_refiner_tokens,
        max_context_tokens=args.max_context_tokens,
        max_total_output_tokens=args.max_total_output_tokens,
        max_search_limit=args.max_search_limit,
        max_fetch_limit=args.max_fetch_limit,
        max_turns=args.max_turns,
        top_k_docs=args.top_k_docs,
        max_doc_chars=args.max_doc_chars,
        retrieval_backend=args.retrieval_backend or ("web" if args.sample_plan else "pool"),
        web_provider=args.web_provider,
        web_api_key_env=args.web_api_key_env,
        web_cache_dir=args.web_cache_dir,
        web_cache_only=args.web_cache_only,
        ablation_replay_from=args.ablation_replay_from,
        web_timeout_s=args.web_timeout,
        prompt_family=args.prompt_family,
        thinking=args.thinking,
        timeout_s=args.timeout,
        max_retries=args.max_retries,
        dataset=args.dataset or ("all" if args.sample_plan else "hotpotqa"),
        split=args.split,
        benchmarks_root=args.benchmarks_root,
        out_root=args.out_root,
        run_id=args.run_id,
        methods=_methods(args.methods),
        force=args.force,
        dry_run=args.dry_run,
        verbose=args.verbose,
    )
    if args.paper_defaults:
        cfg.apply_paper_defaults()
    for name in (
        "max_tokens_per_call", "max_refiner_tokens", "max_context_tokens",
        "max_total_output_tokens", "max_turns", "top_k_docs", "max_doc_chars",
        "web_timeout_s", "timeout_s",
    ):
        if getattr(cfg, name) <= 0:
            raise SystemExit(f"{name} must be greater than zero.")
    if cfg.max_search_limit < 0 or cfg.max_fetch_limit < 0:
        raise SystemExit("Search and fetch limits must be nonnegative.")
    if cfg.web_cache_only and cfg.retrieval_backend != "web":
        raise SystemExit("--web-cache-only requires --retrieval-backend web.")
    if cfg.ablation_replay_from and not set(cfg.methods) <= {"search_o1", "search_o1_raw"}:
        raise SystemExit("Evidence replay requires explicit search_o1 and/or search_o1_raw methods.")
    return cfg


def _write_error(path: Path, text: str) -> None:
    write_text(path, "# Error\n\n" + code_block(text, "text") + "\n")


def _publish_manifest(paths, header, results, started, *, partial):
    manifest = dict(header, methods=results, partial=partial, finished_at=utc_now(),
                    duration_s=round(time.monotonic() - started, 3))
    manifest["files"] = [str(p.relative_to(paths.run_dir)) for p in sorted(paths.run_dir.rglob("*"))
                         if p.is_file() and p.name != "manifest.json"]
    write_json(paths.run_dir / "manifest.json", manifest)


def _attach_evaluation(question, results, evaluation):
    """Keep checkpoint and final score fields identical; backoff is recalculated."""
    for method, scores in evaluation.items():
        result = results[method]
        result["evaluation"] = scores
        result["evaluated"] = any(v is not None for v in scores["raw"].values())
        if question.task_type != "short_answer":
            result["f1"] = result["substring_acc"] = None
        if question.task_type != "math":
            result["math_equiv"] = None
        if question.is_code:
            result["em"] = None
            result["public_pass_at_1"] = scores["raw"]["public_pass_at_1"]
        if not result["evaluated"]:
            for metric in ("em", "f1", "substring_acc", "math_equiv"):
                result[metric] = None


def _print_benchmarks(catalog: dict[str, dict[str, Any]]) -> None:
    print("DATASET\tTASK\tDEFAULT SPLIT\tSPLITS (COUNT)")
    for dataset, entry in catalog.items():
        splits = ", ".join(
            f"{name} ({meta['count']})" for name, meta in entry["splits"].items()
        )
        print(f"{dataset}\t{entry['task_type']}\t{entry['default_split']}\t{splits}")


def _split_ids(values: list[str] | None) -> list[str] | None:
    if values is None:
        return None
    out: list[str] = []
    for value in values:
        out.extend(x for x in value.split(",") if x.strip())
    return out or None


def _methods_for_question(q, cfg: RunConfig) -> list[str]:
    if cfg.methods == ("auto",):
        if q.has_documents or cfg.retrieval_backend == "web":
            return ["direct", "std_rag", "agentic_rag", "search_o1", "search_o1_raw"]
        return ["direct"]
    return list(cfg.methods)


def _make_retriever(cfg: RunConfig, q, log_path: Path):
    """Keep tool state per method; only web cache entries are shared."""
    if cfg.ablation_replay_from:
        from .ablation import EvidenceReplayRetriever
        replay = EvidenceReplayRetriever.from_method_dir(Path(cfg.ablation_replay_from), question=q, log_path=log_path)
        if any(step.get("backend") != cfg.retrieval_backend for step in replay.steps):
            raise ValueError("Set --retrieval-backend to the source run's backend to preserve its prompt.")
        return replay
    if cfg.retrieval_backend == "web":
        return WebRetriever(cfg, log_path=log_path)
    return BM25Retriever(q.documents) if q.has_documents else None


def run(args: argparse.Namespace, *, tokenizer=None, model_client=None, registered_slot=None,
        selected_record=None, web_search_gate=None, grading_gate=None) -> int:
    cfg = _build_cfg(args)
    if args.std_rag_empty_documents != bool(args.sensitivity_registration):
        raise ValueError("Empty-document generation requires both sensitivity flags and a registered cell.")
    bench_root = (
        Path(args.benchmarks_root).expanduser().resolve()
        if args.benchmarks_root
        else BENCHMARKS_ROOT
    )
    catalog = benchmark_catalog(bench_root)
    if args.list_benchmarks:
        _print_benchmarks(catalog)
        return 0
    if args.batch_plan_member and not args.defer_index:
        raise SystemExit("--batch-plan-member needs --defer-index.")
    single_member = args.plan_member or args.batch_plan_member
    if single_member and (not args.sample_plan or cfg.dataset == "all" or len(_split_ids(args.ids) or []) != 1):
        raise SystemExit("--plan-member needs --sample-plan and one dataset/ID.")
    plan = None
    if args.sample_plan:
        from .sample import load_sample_plan, plan_ids
        if ((args.ids is not None and not single_member) or args.limit is not None or args.all or args.task_type
                or args.subject or args.difficulty or args.require_gold_in_pool):
            raise SystemExit("The frozen sample defines the IDs. Remove the other question filters.")
        plan = getattr(args, "_validated_plan", None) or load_sample_plan(args.sample_plan, root=bench_root)
        if cfg.methods == ("auto",):
            cfg.methods = tuple(plan["scope"]["methods"])
        if cfg.ablation_replay_from:
            raise SystemExit("A replay directory belongs to one question. Select it with --ids.")
    if cfg.dataset == "all":
        if args.ids:
            raise SystemExit("--dataset all cannot be combined with --ids; select one dataset.")
        if args.split:
            raise SystemExit("--dataset all cannot be combined with --split; select one dataset.")
        if args.list_ids and plan is None:
            raise SystemExit("--dataset all with --list-ids is ambiguous; list one dataset.")
        if cfg.ablation_replay_from:
            raise SystemExit("A replay directory belongs to one question. Select its dataset and ID.")
        exit_code = 0
        groups = [(e["dataset"], e["split"]) for e in plan["benchmarks"]] if plan else [(d, None) for d in catalog]
        batch_id = _safe_run_id(cfg.run_id)
        for dataset, selected_split in groups:
            sub = argparse.Namespace(**vars(args))
            sub.dataset = dataset
            sub.split = selected_split
            sub.run_id = batch_id
            sub._validated_plan = plan
            exit_code = max(exit_code, run(sub))
        return exit_code
    if cfg.dataset not in catalog:
        raise SystemExit(
            f"Unknown dataset {cfg.dataset!r}. Available: {', '.join(catalog)}"
        )
    entry = catalog[cfg.dataset]
    planned_splits = [e["split"] for e in plan["benchmarks"] if e["dataset"] == cfg.dataset] if plan else []
    split = args.split or (planned_splits[0] if len(planned_splits) == 1 else entry["default_split"])
    cfg.split = split
    if split not in entry["splits"]:
        raise SystemExit(
            f"Unknown split {split!r} for {cfg.dataset}. "
            f"Available: {', '.join(entry['splits'])}"
        )

    ids = plan_ids(plan, cfg.dataset, split) if plan else _split_ids(args.ids)
    if single_member:
        member = _split_ids(args.ids)[0]
        if member not in ids:
            raise SystemExit(f"Question {member!r} is outside the frozen sample for {cfg.dataset}/{split}.")
        ids = [member]
    limit = args.limit
    if ids is None and limit is None and not args.all:
        limit = 30 if args.list_ids else 1

    if registered_slot is not None:
        if (not single_member or not plan or cfg.methods != (registered_slot["method"],)
                or (cfg.dataset, split, ids) != (registered_slot["dataset"], registered_slot["split"], [registered_slot["qid"]])
                or selected_record is None or record_fingerprint(selected_record) != registered_slot["record_sha256"]
                or selected_record["id"] != ids[0]):
            raise ValueError("Registered task does not match the selected method, record or sample.")
    records = [selected_record] if registered_slot is not None else load_questions(
        cfg.dataset,
        split=split,
        ids=ids,
        limit=limit,
        task_type=args.task_type,
        subject=args.subject,
        difficulty=args.difficulty,
        root=bench_root,
    )
    if args.list_ids:
        for record in records:
            print(f"{cfg.dataset}/{split}/{record['id']}" if getattr(args, "_validated_plan", None) else record["id"])
        return 0
    if not records:
        raise SystemExit("No questions selected.")
    if args.pair_with and (len(records) != 1 or cfg.methods != ("search_o1_raw",) or cfg.ablation_replay_from):
        raise SystemExit("--pair-with needs one question and --methods search_o1_raw.")
    if cfg.ablation_replay_from and len(records) != 1:
        raise SystemExit("--ablation-replay-from requires exactly one selected question.")
    if (plan and cfg.retrieval_backend == "pool" and any(m != "direct" for m in cfg.methods)
            and any(not r.get("documents") for r in records)):
        raise SystemExit("This planned split includes questions without a local pool. Use web retrieval or select a split with documents.")

    requested_run_id = _safe_run_id(cfg.run_id)
    out_root = Path(cfg.out_root).expanduser().resolve()
    if out_root == DEFAULT_RUNS_ROOT.parent:
        out_root = DEFAULT_RUNS_ROOT
    db_path = args.db if args.db is not None else (DEFAULT_DB if out_root == DEFAULT_RUNS_ROOT else None)

    sensitivity = None
    if args.std_rag_empty_documents:
        from .std_rag_sensitivity import validate_registration
        if len(records) != 1:
            raise ValueError("Sensitivity requires one registered cell.")
        sensitivity = validate_registration(args, cfg, records[0], plan)

    if (not sensitivity and cfg.retrieval_backend == "web" and not cfg.dry_run and not cfg.ablation_replay_from
            and any(method != "direct" for method in cfg.methods)):
        try:
            WebRetriever.validate_config(cfg)
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc

    client = model_client
    if not cfg.dry_run and client is None:
        try:
            client = DeepInfraClient(cfg)
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc

    if tokenizer is None:
        tokenizer = _load_tokenizer(cfg)
    builder = PromptBuilder(
        tokenizer, prompt_family=cfg.prompt_family, thinking=cfg.thinking
    )
    catalog_sha = sha256_file(bench_root / "catalog.json")

    exit_code = 0
    for record in records:
        q_started = utc_now()
        q_t0 = time.monotonic()
        q = build_question(record, cfg)
        paired_user = None
        if args.pair_with:
            from .ablation import historical_raw_prompt
            from .archive_paths import resolve_artifact
            source_run = resolve_artifact(Path(args.pair_with).resolve(), out_root)
            paired_user = historical_raw_prompt(source_run, q, builder, cfg.for_method("search_o1_raw"))
        if (args.require_gold_in_pool and cfg.retrieval_backend == "pool"
                and q.has_documents and q.missing_gold_titles):
            raise SystemExit(
                f"{q.dataset}/{q.split}/{q.qid}: supporting title(s) missing from "
                f"the pool: {', '.join(q.missing_gold_titles)}. Choose another id "
                "or omit --require-gold-in-pool."
            )
        run_id = requested_run_id
        attempt_number = 1
        while True:
            paths = RunPaths(out_root, q.question_key, run_id)
            archived = out_root / TRASH / paths.run_dir.relative_to(out_root)
            try:
                if archived.exists():
                    raise FileExistsError
                paths.run_dir.mkdir(parents=True, exist_ok=False)
                break
            except FileExistsError:
                if not cfg.force:
                    raise SystemExit(
                        f"Run directory already exists: {archived if archived.exists() else paths.run_dir}\n"
                        "Use a new --run-id or --force for a separate repeat attempt."
                    ) from None
                attempt_number += 1
                run_id = f"{requested_run_id}__retry_{attempt_number}"

        methods = _methods_for_question(q, cfg)
        method_configs = {method: cfg.for_method(method) for method in methods}
        method_links = {
            method: paths.method_dir(method) / "main_reasoner.md"
            for method in methods
        }
        write_text(
            paths.run_dir / "question.md",
            question_markdown(q, cfg, paths, method_links),
        )
        if q.has_documents:
            write_text(paths.run_dir / "pool.md", pool_markdown(q))
        write_json(paths.run_dir / "record.json", record)

        cfg.benchmarks_root = str(bench_root)
        cfg.out_root = str(out_root)
        cfg.run_id = run_id
        manifest = {
            "run_id": run_id,
            "started_at": q_started,
            "git_commit": _git_commit(),
            "config": {**cfg.public_dict(), **({"paired_historical_prompt": True} if args.pair_with else {})},
            **({"sensitivity": sensitivity} if sensitivity else {}),
            **({"refined_baseline": str(source_run)} if args.pair_with else {}),
            "method_budgets": {
                method: {
                    "top_k_docs": settings.top_k_docs if method != "direct" else None,
                    "max_search_limit": (
                        settings.max_search_limit if method in {"agentic_rag", "search_o1", "search_o1_raw"}
                        else int(method == "std_rag" and not sensitivity)
                    ),
                    "max_fetch_limit": settings.max_fetch_limit if method == "agentic_rag" else None,
                    "max_main_turns": settings.max_turns if method in {"agentic_rag", "search_o1", "search_o1_raw"} else 1,
                    "max_tokens_per_call": settings.max_tokens_per_call,
                    "max_refiner_tokens": settings.max_refiner_tokens if method == "search_o1" else None,
                }
                for method, settings in method_configs.items()
            },
            "tokenizer": cfg.tokenizer_path or cfg.model,
            "retrieval": {
                "backend": cfg.retrieval_backend,
                "provider": cfg.web_provider if cfg.retrieval_backend == "web" else "bm25",
                "cache_dir": str(Path(cfg.web_cache_dir).expanduser().resolve())
                if cfg.retrieval_backend == "web" else None,
                "cache_only": cfg.web_cache_only,
                "replay_source": cfg.ablation_replay_from,
                **({"status": "omitted_sensitivity", "search_performed": False, "documents": []} if sensitivity else {}),
                "frozen_pool": cfg.retrieval_backend == "pool",
                "supporting_title_recall_applicable": cfg.retrieval_backend == "pool"
                and bool(q.supporting_titles),
            },
            "benchmark": {
                "dataset": q.dataset,
                "split": q.split,
                "id": q.qid,
                "category": q.category,
                "task_type": q.task_type,
                "subject": q.subject,
                "difficulty": q.difficulty,
                "retrieval_pool": q.retrieval_pool,
                "declared_retrieval_pool": q.metadata.get("retrieval_pool"),
                "source": q.source,
                "catalog_sha256": catalog_sha,
                "record_sha256": record_fingerprint(record),
                "document_count": len(q.documents),
                "missing_gold_titles": q.missing_gold_titles,
            },
            "question": {
                "question": q.question,
                "gold_answers": q.gold_answers,
                "choices": q.choices,
                "supporting_facts": q.supporting_facts,
                "test_case_count": len(q.test_cases),
            },
            "sample_plan": {"id": plan["plan_id"], "sha256": plan["sha256"],
                            "file": str(args.sample_plan)} if plan else None,
        }
        results: dict[str, dict[str, Any]] = {}
        if registered_slot is not None:
            manifest["high_limit_trial"] = registered_slot
        for method, method_cfg in method_configs.items():
            recorder = CallRecorder(paths.method_dir(method) / "calls.jsonl")
            arm_client = client
            continuation = None
            try:
                retriever = (
                    _make_retriever(method_cfg, q, paths.method_dir(method) / "retrieval_calls.jsonl")
                    if method != "direct" and not sensitivity else None
                )
                if web_search_gate is not None and isinstance(retriever, WebRetriever):
                    retriever.provider_gate = web_search_gate
                if registered_slot and registered_slot["action"] == "continue":
                    from .continuation import Continuation
                    source = registered_slot["source"]
                    continuation = Continuation(Path(source["calls"]), cfg=method_cfg, qid=q.qid, method=method,
                                                builder=builder, client=client, recorder=recorder,
                                                record_sha256=record_fingerprint(record), sample_plan_sha256=plan["sha256"],
                                                source_sha256=source["call_sha256"])
                    arm_client = recorder = continuation
                    retriever = continuation.retriever(retriever)
                elif registered_slot and "continue_at_provider_cap" in registered_slot:
                    from .segmented import SegmentedMain
                    if registered_slot["action"] != "fresh":
                        raise ValueError("Provider-cap segmentation requires a fresh task.")
                    continuation = SegmentedMain(cap=registered_slot["continue_at_provider_cap"],
                                                 cfg=method_cfg, qid=q.qid, method=method, builder=builder,
                                                 client=client, recorder=recorder)
                    arm_client = recorder = continuation
                if method == "direct":
                    result = run_direct(arm_client, builder, method_cfg, q, paths, recorder)
                elif method == "std_rag":
                    result = run_std_rag(
                        arm_client, builder, method_cfg, q, retriever, paths, recorder
                    )
                elif method == "agentic_rag":
                    result = run_agentic_rag(
                        arm_client, builder, method_cfg, q, retriever, paths, recorder
                    )
                elif method == "search_o1":
                    result = run_search_o1(
                        arm_client, builder, method_cfg, q, retriever, paths, recorder
                    )
                elif method == "search_o1_raw":
                    from .methods import run_search_o1_raw
                    result = run_search_o1_raw(
                        arm_client, builder, method_cfg, q, retriever, paths, recorder, paired_user=paired_user
                    )
                else:
                    raise ValueError(method)
            except Exception:
                err = traceback.format_exc()
                method_dir = paths.method_dir(method)
                method_dir.mkdir(parents=True, exist_ok=True)
                _write_error(method_dir / "error.md", err)
                result = MethodResult(
                    method=method,
                    status="error",
                    evaluated=False,
                    error=err,
                    files=["error.md"],
                )
            if continuation is not None:
                continuation.finalize(result)
            results[method] = result.to_dict()
            if result.status == "error":
                exit_code = 1
            calls_path = paths.method_dir(method) / "calls.jsonl"
            calls_path.parent.mkdir(parents=True, exist_ok=True)
            calls_path.touch(exist_ok=True)
            if args.defer_index:
                if q.is_code:
                    # Preserve a completed arm's grade even if a later arm or
                    # the coordinator stops. Saved input hashes prevent grading
                    # the same candidate again at subsequent checkpoints/final.
                    with grading_gate or nullcontext():
                        _attach_evaluation(q, results, evaluate_methods(record, results))
                summary = [f"# Batch in progress — {q.dataset}/{q.split}/{q.qid}", "",
                           "| Completed method | Status |", "|---|---|"]
                summary.extend(f"| [{m}]({m}/main_reasoner.md) | {r['status']} |" for m, r in results.items())
                atomic_write_text(paths.run_dir / "summary.md", "\n".join(summary) + "\n")
                _publish_manifest(paths, manifest, results, q_t0, partial=True)
            if registered_slot is None:
                print(
                    f"[{q.dataset}/{q.split}/{q.qid} :: {method}] {result.status}  "
                    f"answer={result.answer!r}  calls={result.calls}  "
                    f"completion_tokens={result.completion_tokens}"
                )

        with grading_gate if q.is_code and grading_gate is not None else nullcontext():
            evaluation = evaluate_methods(record, results)
        _attach_evaluation(q, results, evaluation)
        comparison = None
        if {"search_o1", "search_o1_raw"} <= set(methods):
            from .ablation import write_ablation_comparison
            comparison = write_ablation_comparison(paths.run_dir)
        duration = time.monotonic() - q_t0
        summary_path = paths.run_dir / "summary.md"
        write_text(
            summary_path,
            summary_markdown(
                q, cfg, paths, results, methods,
                started_at=q_started,
                duration_s=duration,
            ),
        )
        manifest["refiner_ablation"] = comparison
        _publish_manifest(paths, manifest, results, q_t0, partial=False)
        if not args.defer_index:
            if db_path and not cfg.dry_run:
                from .database import connect_database, import_manifest
                with closing(connect_database(db_path)) as conn, conn:
                    import_manifest(conn, paths.run_dir / "manifest.json", out_root)
            rebuild_index(out_root)
        print(f"  summary: {summary_path}")

    return exit_code


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m experiments.search_o1_api",
        description="Run Direct, Std RAG, Agentic RAG, and Search-o1 on unified benchmarks.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="Run one or more benchmark questions.")
    r.add_argument(
        "--dataset",
        default=None,
        help="catalog id (hotpotqa, 2wiki, gpqa, math500, livecodebench, ...) or all",
    )
    r.add_argument("--split", default=None, help="split name; defaults to the catalog default")
    r.add_argument("--sample-plan", type=Path, help="Use a validated frozen question sample (all planned datasets and web by default).")
    r.add_argument("--ids", nargs="+", default=None, help="question ids, e.g. dev_0 test_3")
    r.add_argument("--plan-member", action="store_true", help="Run the given --ids member of a frozen --sample-plan, keeping its sample identity.")
    r.add_argument("--limit", type=int, default=None, help="maximum number of questions")
    r.add_argument("--all", action="store_true", help="run all selected questions")
    r.add_argument("--task-type", default=None, help="filter: short_answer, multiple_choice, math, code_generation")
    r.add_argument("--subject", default=None, help="case-insensitive subject filter")
    r.add_argument("--difficulty", default=None, help="case-insensitive difficulty filter")
    r.add_argument("--benchmarks-root", default=None, help="directory containing catalog.json")
    r.add_argument("--out-root", default="tests/_runs", help="Archive root for per-question manifests and logs.")
    r.add_argument("--db", type=Path, help="SQLite index (default for the project archive: tests/_db/benchmark_results.db).")
    r.add_argument("--defer-index", action="store_true", help=argparse.SUPPRESS)
    r.add_argument("--batch-plan-member", action="store_true", help=argparse.SUPPRESS)
    r.add_argument("--std-rag-empty-documents", action="store_true", help=argparse.SUPPRESS)
    r.add_argument("--sensitivity-registration", type=Path, help=argparse.SUPPRESS)
    r.add_argument("--run-id", default=None)
    r.add_argument("--methods", default="auto", help="Comma-separated methods. Auto includes the raw refiner ablation when retrieval is available.")
    r.add_argument("--pair-with", type=Path, help="Pair one raw run with this saved successful Search-o1 run directory and verify identical initial prompts.")
    r.add_argument("--ablation-replay-from", metavar="METHOD_DIR",
                   help="Strictly replay the ordered search evidence from a Search-o1 method directory.")
    r.add_argument("--paper-defaults", action="store_true",
                   help="Use paper sampling and the released methods' retrieval budgets.")
    r.add_argument("--dry-run", action="store_true", help="Build the tree and prompts; no API calls.")
    r.add_argument("--force", action="store_true", help="Keep an existing run and save a repeat in a numbered sibling directory.")
    r.add_argument("--list-ids", action="store_true", help="Print selected ids and exit.")
    r.add_argument("--list-benchmarks", action="store_true", help="Print datasets and splits and exit.")
    r.add_argument(
        "--require-gold-in-pool",
        action="store_true",
        help="Abort if a supporting title is absent from the provided pool.",
    )

    r.add_argument("--model", default="Qwen/Qwen3-32B")
    r.add_argument("--base-url", default="https://api.deepinfra.com/v1/openai")
    r.add_argument("--api-key-env", default="DEEPINFRA_API_KEY")
    r.add_argument("--tokenizer-path", default=None)
    r.add_argument("--prompt-family", choices=["generic", "qwq"], default="generic")
    g = r.add_mutually_exclusive_group()
    g.add_argument("--thinking", dest="thinking", action="store_true", default=True)
    g.add_argument("--no-thinking", dest="thinking", action="store_false")

    r.add_argument("--temperature", type=float, default=0.7)
    r.add_argument("--top-p", type=float, default=0.8)
    r.add_argument("--top-k", type=int, default=20, help="Sampling top-k (not retrieval).")
    r.add_argument("--repetition-penalty", type=float, default=1.05)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--no-seed", action="store_true")

    r.add_argument("--max-tokens-per-call", type=int, default=16384)
    r.add_argument("--max-refiner-tokens", type=int, default=4096)
    r.add_argument("--max-context-tokens", type=int, default=40960)
    r.add_argument("--max-total-output-tokens", type=int, default=60000)
    r.add_argument("--max-search-limit", type=int, default=4)
    r.add_argument("--max-fetch-limit", type=int, default=4, help="Maximum page fetches for Agentic RAG.")
    r.add_argument("--max-turns", type=int, default=8)
    r.add_argument("--top-k-docs", type=int, default=3)
    r.add_argument("--max-doc-chars", type=int, default=3000)
    r.add_argument("--retrieval-backend", choices=["pool", "web"], default=None,
                   help="Rank provided benchmark paragraphs, or search the live web.")
    r.add_argument("--web-provider", choices=["yahoo", "duckduckgo", "brave"], default="yahoo")
    r.add_argument("--web-api-key-env", default="BRAVE_SEARCH_API_KEY",
                   help="Environment variable containing the Brave search key (never its value).")
    r.add_argument("--web-cache-dir", default="tests/_web_cache",
                   help="Persistent query and fetched-page snapshots; use a fresh directory to refresh.")
    r.add_argument("--web-cache-only", action="store_true",
                   help="Replay stored web searches and pages without live retrieval.")
    r.add_argument("--web-timeout", type=float, default=30.0, help="Timeout per web request in seconds.")
    r.add_argument("--timeout", type=float, default=180.0)
    r.add_argument("--max-retries", type=int, default=4)
    r.add_argument("--verbose", action="store_true")
    r.set_defaults(func=run)

    pr = sub.add_parser("probe", help="One small DeepInfra call to test stop/usage behaviour.")
    pr.add_argument("--dataset", default="hotpotqa")
    pr.add_argument("--split", default=None)
    pr.add_argument("--id", default=None, help="question id; defaults to the first record")
    pr.add_argument("--benchmarks-root", default=None)
    pr.add_argument("--out-root", default="tests")
    pr.add_argument("--model", default="Qwen/Qwen3-32B")
    pr.add_argument("--base-url", default="https://api.deepinfra.com/v1/openai")
    pr.add_argument("--api-key-env", default="DEEPINFRA_API_KEY")
    pr.add_argument("--tokenizer-path", default=None)
    pr.add_argument("--max-tokens", type=int, default=1024)
    pr.add_argument("--timeout", type=float, default=180.0)
    pr.add_argument("--max-retries", type=int, default=2)
    pr.add_argument("--thinking", dest="thinking", action="store_true", default=True)
    pr.add_argument("--no-thinking", dest="thinking", action="store_false")
    pr.set_defaults(func=probe)
    from .batch import add_parser as add_batch_parser
    from .database import add_parser as add_database_parser
    from .run_index import add_parser as add_archive_parsers
    from .archive_migration import add_parser as add_migration_parser
    from .std_rag_sensitivity import add_parser as add_sensitivity_parser
    add_evaluation_parser(sub)
    add_batch_parser(sub)
    add_database_parser(sub)
    add_archive_parsers(sub)
    add_migration_parser(sub)
    add_sensitivity_parser(sub)

    st = sub.add_parser("selftest", help="Run the offline unittest suite.")
    st.set_defaults(func=selftest)
    return p


def probe(args: argparse.Namespace) -> int:
    from .probe import run_probe

    return run_probe(args)


def selftest(args: argparse.Namespace) -> int:
    import unittest

    suite = unittest.defaultTestLoader.discover(
        str(Path(__file__).resolve().parent / "tests"),
        pattern="test_*.py",
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

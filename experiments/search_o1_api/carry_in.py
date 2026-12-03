"""Freeze named historical answers eligible to fill slots in an expanded sample.

Selection is independent of gold scores. The original source profile stays
attached to each row. Transport changes are audited separately from content,
and every admitted initial prompt is reproduced from the current question.
"""
import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sqlite3

from benchmarks import load_questions
from .ablation import _document, control_settings
from .config import RunConfig
from .data import build_question, record_fingerprint
from .database import profile_fingerprint, settings_profile
from .prompting import PromptBuilder
from .retrieval import format_documents_for_rag
from .sample import load_sample_plan


def _json_lines(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _origin_prompt(method, builder, q, cfg, directory):
    if method == "direct":
        user = builder.direct_user(q)
    elif method == "std_rag":
        evidence = json.loads((directory / "retrieval.json").read_text())
        if evidence["status"] != "ok":
            return None
        docs = [_document(row) for row in evidence["documents"]]
        user = builder.std_rag_user(q, format_documents_for_rag(docs))
    elif method == "agentic_rag":
        user = builder.agentic_rag_user(q, cfg.max_search_limit, cfg.max_fetch_limit,
                                        local_pool=cfg.retrieval_backend == "pool")
    elif method in ("search_o1", "search_o1_raw"):
        user = builder.search_o1_user(q, cfg.max_search_limit, local_pool=cfg.retrieval_backend == "pool")
    else:
        raise ValueError(f"Unknown comparison method {method}")
    return builder.render_user(user)


def _eligible(row, source, target, builder, q, directory):
    method = row["method"]
    scientific = control_settings(source)
    if method == "direct":
        keys = ("model", "tokenizer_path", "prompt_family", "thinking", "temperature", "top_p",
                "top_k", "repetition_penalty", "seed", "max_tokens_per_call", "max_context_tokens",
                "max_total_output_tokens")
    else:
        keys = scientific.keys()
        if (settings_profile(source).get("web_cache_identity") != settings_profile(target).get("web_cache_identity")
                or source.web_cache_only != target.web_cache_only):
            return "evidence_source"
    expected = control_settings(target)
    if source.base_url != target.base_url or any(scientific[k] != expected[k] for k in keys):
        return "settings"
    for name in ("retrieval_calls.jsonl", "tool_events.jsonl"):
        if (directory / name).is_file():
            events = _json_lines(directory / name)
            if (method == "direct" and events) or any(r.get("status") in {"error", "partial_error"} for r in events):
                return "tool_errors"
    logs = _json_lines(directory / "calls.jsonl")
    if not logs or logs[0]["role"] != "main":
        return "missing_calls"
    if any(r["response"].get("error") or r["response"].get("dropped_params")
           or not r["response"].get("usage") or r["response"]["usage"].get("estimated")
           for r in logs):
        return "call_quality"
    if method == "direct" and (len(logs) != 1 or any(r["role"] != "main" for r in logs)):
        return "extra_calls"
    prompt = _origin_prompt(method, builder, q, target, directory)
    if not prompt or logs[0]["prompt"] != prompt or logs[0]["prompt_sha256"] != hashlib.sha256(prompt.encode()).hexdigest():
        return "prompt_mismatch"
    return None


def build_carry_in(plan_file, target, builder, database, runs_root):
    plan = load_sample_plan(plan_file)
    records = {(g["dataset"], g["split"], r["id"]): r for g in plan["benchmarks"]
               for r in load_questions(g["dataset"], split=g["split"], ids=g["ids"])}
    with sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(
            "SELECT dataset,split,qid,method,attempt_uid,profile_sha256,record,source_path,config,archived "
            "FROM benchmark_results_all WHERE valid_final=1 AND config_verified=1 AND origin='manifest' "
            "ORDER BY started_at, attempt_uid")
        selected, skips = {}, Counter()
        for row in rows:
            question = (row["dataset"], row["split"], row["qid"])
            key = (*question, row["method"])
            if question not in records or row["method"] not in plan["scope"]["methods"] or key in selected:
                continue
            saved = json.loads(row["config"])
            if saved.get("ablation_replay_from") or saved.get("paired_historical_prompt"):
                continue
            record = records[question]
            if record_fingerprint(json.loads(row["record"])) != record_fingerprint(record):
                skips["different_record"] += 1
                continue
            source_cfg = RunConfig(**{k: v for k, v in saved.items() if k in RunConfig.__dataclass_fields__})
            cfg = replace(target, dataset=question[0], split=question[1]).for_method(row["method"])
            q = build_question(record, cfg)
            directory = (Path(runs_root) / row["source_path"]).parent / row["method"]
            problem = _eligible(row, source_cfg.for_method(row["method"]), cfg, builder, q, directory)
            if problem:
                skips[problem] += 1
                continue
            selected[key] = dict(dataset=question[0], split=question[1], qid=question[2], method=row["method"],
                                 attempt_uid=row["attempt_uid"], source_profile_sha256=row["profile_sha256"],
                                 record_sha256=record_fingerprint(record))
    payload = {"sample_plan_sha256": plan["sha256"], "target_profile_sha256": profile_fingerprint(target),
               "slots": [selected[k] for k in sorted(selected)]}
    payload["sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    return payload, skips


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sample-plan", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--db", type=Path, default=Path("tests/_db/benchmark_results.db"))
    p.add_argument("--runs-root", type=Path, default=Path("tests/_runs"))
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--max-retries", type=int, default=2)
    args = p.parse_args()
    from .runner import _load_tokenizer
    cfg = RunConfig(retrieval_backend="web", timeout_s=args.timeout, max_retries=args.max_retries)
    cfg.apply_paper_defaults()
    builder = PromptBuilder(_load_tokenizer(cfg), prompt_family=cfg.prompt_family, thinking=cfg.thinking)
    data, skips = build_carry_in(args.sample_plan, cfg, builder, args.db, args.runs_root)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(data, out, indent=2)
        out.write("\n")
    print(json.dumps({"slots":len(data["slots"]), "rejected_by_check":dict(skips), "output":str(args.output)}))


if __name__ == "__main__":
    main()

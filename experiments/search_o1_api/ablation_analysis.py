"""Offline token comparison at historical Search-o1 refinement steps.

Each step fixes the saved main prefix and retrieved documents. It measures the
next input once with the saved refinement and once with raw document blocks.
It never executes the raw branch or infers its later answers/output tokens.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .ablation import build_paired_inputs
from .client import usage_numbers
from .records import write_json, write_text
from .sample import resolve_provenance_path
from .archive_paths import iter_manifests


METHODS = ("direct", "std_rag", "agentic_rag", "search_o1")


def measure_paired_inputs(source_method_dir: str | Path, tokenizer: Any) -> dict[str, Any]:
    source_method_dir = resolve_provenance_path(source_method_dir)
    paired = build_paired_inputs(source_method_dir)
    rows = []
    for pair in paired["pairs"]:
        refined = len(tokenizer.encode(pair["refined_prompt"], add_special_tokens=False))
        raw = len(tokenizer.encode(pair["raw_prompt"], add_special_tokens=False))
        refiner_prompt = pair["refiner_prompt"]
        refiner_local = (len(tokenizer.encode(refiner_prompt, add_special_tokens=False))
                         if isinstance(refiner_prompt, str) else None)
        refiner_input, refiner_output, _ = usage_numbers(pair["refiner_usage"])
        next_usage = pair["saved_next_main_usage"]
        next_input = usage_numbers(next_usage)[0] if next_usage is not None else None
        observed = pair["refined_matches_saved_next_main_call"]
        rows.append({
            "query_index": pair["query_index"], "query": pair["query"],
            "source_file": pair["source_file"], "evidence_sha256": pair["evidence_sha256"],
            "source_file_sha256": pair["source_file_sha256"],
            "shared_prefix_sha256": pair["shared_prefix_sha256"],
            "refined_prompt_sha256": pair["refined_prompt_sha256"], "raw_prompt_sha256": pair["raw_prompt_sha256"],
            "refined_matches_saved_next_main_call": observed,
            "eligible_observed_next_input": (observed is True and pair["refiner_matches_saved_call"] is True
                                             and pair["raw_documents_match_refiner_input"] is True),
            "raw_documents_match_refiner_input": pair["raw_documents_match_refiner_input"],
            "refiner_matches_saved_call": pair["refiner_matches_saved_call"],
            "refiner_model": pair["refiner_model"], "next_main_model": pair["next_main_model"],
            "next_main_input_refined_local_tokens": refined,
            "next_main_input_raw_local_tokens": raw,
            "next_main_input_saved_tokens": next_input,
            "next_main_input_saved_matches_local": next_input == refined if next_input is not None else None,
            "raw_minus_refined_next_main_input_tokens": raw - refined,
            "refiner_input_saved_tokens": refiner_input,
            "refiner_output_saved_tokens": refiner_output,
            "refiner_usage_estimated": bool(pair["refiner_usage"].get("estimated")),
            "next_main_usage_estimated": bool(next_usage and next_usage.get("estimated")),
            "refiner_input_local_tokens": refiner_local,
            "refiner_plus_refined_next_input_local_tokens": refiner_local + refined if refiner_local is not None else None,
            "raw_minus_refiner_plus_refined_next_input_local_tokens": raw - refiner_local - refined if refiner_local is not None else None,
            "raw_status": pair["raw_status"],
        })
    return {"source_method_dir": str(source_method_dir), "steps": rows,
            "limitations": paired["limitations"]}


def analyze_cohort(tests_root: str | Path, tokenizer: Any, *,
                   run_id: str = "kandidaten_pool_001") -> dict[str, Any]:
    """Match the cost-slide pool cohort: all four attempts report some usage."""
    tests_root = resolve_provenance_path(tests_root)
    included, excluded, rows, failures = [], [], [], []
    refiner_calls = 0
    for manifest_path in iter_manifests(tests_root, include_archived=True):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("run_id") != run_id:
            continue
        if manifest.get("config", {}).get("retrieval_backend") != "pool":
            continue
        methods = manifest.get("methods", {})
        benchmark = manifest.get("benchmark", {})
        identity = {key: benchmark.get(key) for key in ("dataset", "split", "id")}
        missing = [method for method in METHODS if method not in methods or not (
            methods[method].get("prompt_tokens", 0) or methods[method].get("completion_tokens", 0))]
        if missing:
            excluded.append({**identity, "manifest": str(manifest_path), "missing_usage_methods": missing})
            continue
        included.append({**identity, "manifest": str(manifest_path),
                         "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                         "method_statuses": {method: methods[method]["status"] for method in METHODS}})
        source = manifest_path.parent / "search_o1"
        calls_path = source / "calls.jsonl"
        if calls_path.is_file():
            refiner_calls += sum(1 for line in calls_path.read_text(encoding="utf-8").splitlines()
                                 if line.strip() and json.loads(line).get("role") == "refiner")
        try:
            measurement = measure_paired_inputs(source, tokenizer)
            rows.extend({**identity, "run_id": run_id, "source_method_dir": str(source), **row}
                        for row in measurement["steps"])
        except (KeyError, ValueError, OSError, TypeError) as exc:
            failures.append({**identity, "source_method_dir": str(source),
                             "error_type": type(exc).__name__, "error": str(exc)})
    eligible = [row for row in rows if row["eligible_observed_next_input"]]
    fields = (
        "next_main_input_refined_local_tokens", "next_main_input_raw_local_tokens",
        "raw_minus_refined_next_main_input_tokens", "refiner_input_saved_tokens",
        "refiner_output_saved_tokens", "refiner_input_local_tokens",
        "refiner_plus_refined_next_input_local_tokens",
        "raw_minus_refiner_plus_refined_next_input_local_tokens",
    )
    totals = {key: sum(row[key] for row in eligible if row[key] is not None) for key in fields}
    means = {key: value / len(eligible) if eligible else None for key, value in totals.items()}
    return {
        "schema_version": 1, "status": "offline_input_token_comparison_only", "run_id": run_id,
        "selection": "Pool run manifests with positive reported usage for all four original methods; retain attempts without final answers.",
        "included_questions": len(included), "included_by_dataset": dict(Counter(row["dataset"] for row in included)),
        "included": included, "excluded_questions": excluded, "analysis_failures": failures,
        "recorded_refiner_calls": refiner_calls, "reconstructable_steps": len(rows),
        "eligible_observed_next_steps": len(eligible),
        "questions_with_eligible_steps": len({(row["dataset"], row["split"], row["id"]) for row in eligible}),
        "steps_without_next_main_call": sum(row["refined_matches_saved_next_main_call"] is None for row in rows),
        "steps_with_next_prompt_mismatch": sum(row["refined_matches_saved_next_main_call"] is False for row in rows),
        "steps_with_refiner_record_mismatch": sum(row["refiner_matches_saved_call"] is False for row in rows),
        "steps_without_refiner_call_record": sum(row["refiner_matches_saved_call"] is None for row in rows),
        "steps_with_same_recorded_model": sum(bool(row["refiner_model"]) and row["refiner_model"] == row["next_main_model"] for row in rows),
        "steps_with_raw_documents_matching_refiner_input": sum(row["raw_documents_match_refiner_input"] for row in rows),
        "next_usage_matches_local": sum(row["next_main_input_saved_matches_local"] is True for row in eligible),
        "next_usage_differs_local": sum(row["next_main_input_saved_matches_local"] is False for row in eligible),
        "estimated_refiner_usage_steps": sum(row["refiner_usage_estimated"] for row in rows),
        "estimated_next_main_usage_steps": sum(row["next_main_usage_estimated"] for row in rows),
        "eligible_step_totals": totals, "eligible_step_means": means, "steps": rows,
        "limitations": [
            "Raw next inputs are measured locally and have not been submitted to a model.",
            "Each step fixes its actual historical prefix/evidence and changes only the newly injected information.",
            "This is one next-main-input comparison per step, not a simulated full raw-document run.",
            "Provider-reported refiner input/output usage is kept separate from local input token counts.",
            "Refiner input can offset the saved next-main input; this does not establish total cost or answer-quality effects.",
            "A missing next main call is not included in the observed-next-input aggregate.",
        ],
    }


def report_markdown(report: dict[str, Any]) -> str:
    totals, means = report["eligible_step_totals"], report["eligible_step_means"]
    lines = ["# Offline refiner input-token comparison", "", report["selection"], "",
             f"- Included questions: {report['included_questions']}",
             f"- Recorded refiner calls: {report['recorded_refiner_calls']}",
             f"- Reconstructable steps: {report['reconstructable_steps']}",
             f"- Verified next-input steps: {report['eligible_observed_next_steps']} on {report['questions_with_eligible_steps']} questions",
             f"- Missing next main call: {report['steps_without_next_main_call']}",
             f"- Next-prompt mismatch: {report['steps_with_next_prompt_mismatch']}",
             f"- Analysis failures: {len(report['analysis_failures'])}", "",
             "| Quantity | Sum over verified steps | Mean per verified step |",
             "| --- | ---: | ---: |"]
    for key, label in (
        ("next_main_input_refined_local_tokens", "Next main input with recorded refinement, local"),
        ("next_main_input_raw_local_tokens", "Next main input with raw documents, local counterfactual"),
        ("raw_minus_refined_next_main_input_tokens", "Raw minus refined next main input, local"),
        ("refiner_input_saved_tokens", "Recorded refiner input, provider usage"),
        ("refiner_output_saved_tokens", "Recorded refiner output, provider usage"),
        ("refiner_input_local_tokens", "Refiner input, local"),
        ("refiner_plus_refined_next_input_local_tokens", "Refiner plus refined next input, local"),
        ("raw_minus_refiner_plus_refined_next_input_local_tokens", "Raw minus refiner plus refined next input, local"),
    ):
        mean = f"{means[key]:.2f}" if means[key] is not None else "n/a"
        lines.append(f"| {label} | {totals[key]} | {mean} |")
    lines += ["", "## Limits", ""] + [f"- {line}" for line in report["limitations"]]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tests-root", type=Path, default=Path("tests/_runs"))
    parser.add_argument("--run-id", default="kandidaten_pool_001")
    parser.add_argument("--tokenizer-path", required=True,
                        help="Already cached tokenizer name/path; loaded with local_files_only=True.")
    parser.add_argument("--out", type=Path, required=True, help="JSON report; Markdown is written beside it.")
    args = parser.parse_args(argv)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True,
                                             trust_remote_code=False)
    report = analyze_cohort(args.tests_root, tokenizer, run_id=args.run_id)
    report["tokenizer"] = {"path": args.tokenizer_path, "class": type(tokenizer).__name__,
                           "local_files_only": True, "add_special_tokens": False}
    source = Path(args.tokenizer_path)
    if source.is_dir():
        report["tokenizer"]["file_sha256"] = {
            name: hashlib.sha256((source / name).read_bytes()).hexdigest()
            for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
            if (source / name).is_file()}
    write_json(args.out, report)
    write_text(args.out.with_suffix(".md"), report_markdown(report))
    print(json.dumps({key: report[key] for key in (
        "included_questions", "recorded_refiner_calls", "reconstructable_steps",
        "eligible_observed_next_steps", "analysis_failures", "eligible_step_totals")}, ensure_ascii=False))
    return 1 if report["analysis_failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

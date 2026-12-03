"""Read paired first attempts and available final answers from a series evaluation."""

import csv
import json
from collections import defaultdict
from math import isclose
from pathlib import Path


METHODS = ["direct", "std_rag", "agentic_rag", "search_o1", "search_o1_raw"]


def _index(rows):
    index = {}
    for row in rows:
        key = row["dataset"], row["split"], row["qid"], row["method"]
        if key in index:
            raise ValueError(f"Duplicate question/method slot: {key}")
        index[key] = row
    return index


def _summarize(rows, metric):
    if not rows:
        return {"n": 0, "correct": 0, "input": None, "output": None}
    for row in rows:
        if (row["raw"][metric] not in (0, 1)
                or row.get("provider_usage_complete") is not True
                or row.get("estimated_usage_calls") != 0
                or any(type(row[k]) is not int or row[k] < 0 for k in ("input_tokens", "output_tokens"))):
            raise ValueError(f"Missing measured token usage or binary {metric}: {row['qid']} / {row['method']}")
    return {
        "n": len(rows),
        "correct": sum(int(row["raw"][metric]) for row in rows),
        "input": sum(row["input_tokens"] for row in rows) / len(rows),
        "output": sum(row["output_tokens"] for row in rows) / len(rows),
    }


def load_results(path):
    """Return one count and mean provider input/output tokens per benchmark and method.

    The paired cohort includes measured first attempts with a zero score for a
    missing model answer. The descriptive cohort counts one selected valid
    final per slot, including registered retries and historical carry-ins.
    """
    with Path(path).open(encoding="utf-8") as file:
        report = json.load(file)
    if report["methods"] != METHODS:
        raise ValueError(f"Unexpected methods in the series: {report['methods']}")
    first = _index(report["new_first_attempts"])
    grid = _index(report["result_grid"])
    coverage = report["result_grid_coverage"]
    if set(first) != set(grid) or len(grid) != coverage["slots"]:
        raise ValueError("First attempts and result grid have different question/method slots")

    matched, available = {}, {}
    for group in report["matched_first_attempts"]:
        dataset, split, metric = group["dataset"], group["split"], group["metric"]
        ids = group["matched_ids"]
        if dataset in matched or len(set(ids)) != len(ids) or len(ids) != group["n"]:
            raise ValueError(f"Ambiguous split or paired cohort: {dataset}")
        matched[dataset], available[dataset] = {}, {}
        for method in METHODS:
            rows = [first[dataset, split, qid, method] for qid in ids]
            if any(row["source_kind"] != "batch_job" or row["supplement_wave"] for row in rows):
                raise ValueError(f"Paired cohort contains an ineligible attempt for {dataset} / {method}")
            pair = _summarize(rows, metric)
            expected = group["methods"][method]
            if rows and not all(isclose(a, b) for a, b in (
                    (pair["correct"] / pair["n"], expected["score"]),
                    (pair["input"], expected["input_tokens"]),
                    (pair["output"], expected["output_tokens"]))):
                raise ValueError(f"Paired results disagree with the official evaluation: {dataset} / {method}")
            matched[dataset][method] = pair
            finals = [row for (d, s, _, m), row in grid.items()
                      if (d, s, m) == (dataset, split, method) and row["final_available"]]
            available[dataset][method] = _summarize(finals, metric)
    selected_count = sum(cell["n"] for group in available.values() for cell in group.values())
    if selected_count != coverage["valid_answers"]:
        raise ValueError("Available final-answer counts disagree with the official coverage")

    costs = report["token_summaries"]["all_new_attempts"]
    if any(row["provider_only"] is not True or row["method"] not in METHODS for row in costs):
        raise ValueError("Expected measured provider usage from the new series attempts")
    recorded_cost = {}
    for method in METHODS:
        rows = [row for row in costs if row["method"] == method]
        cost = {"n": sum(row["entries"] for row in rows),
                "logged_calls": sum(row["logged_calls"] for row in rows)}
        for direction in ("input", "output"):
            known_key = "provider_" + direction + "_known_calls"
            measured = [row["totals"][direction + "_tokens"]["sum"] for row in rows if row[known_key] > 0]
            cost[direction + "_known_calls"] = sum(row[known_key] for row in rows)
            cost[direction] = sum(measured) if measured else None
        recorded_cost[method] = cost

    model_names = {row["model"] for row in first.values() if row.get("model")}
    if len(model_names) != 1:
        raise ValueError(f"Expected a single target model, found {model_names}")
    providers = {(row.get("source_settings") or {}).get("web_provider") for row in first.values()
                 if row.get("source_kind") == "batch_job"}
    return {
        "methods": list(METHODS),
        "model": model_names.pop(),
        "retrieval_backend": report["primary_backend"],
        "web_providers": sorted(p for p in providers if p),
        "benchmarks": list(matched),
        "matched": matched,
        "available": available,
        "recorded_cost": recorded_cost,
        "coverage": coverage,
        "evaluated_at": report["evaluated_at"],
        "plan_id": report["plan_id"],
        "batch_plan_sha256": report["batch_plan_sha256"],
        "profile_sha256": report["profile_sha256"],
    }


def load_high_limit(directory):
    """Aggregate the frozen 32K primary grid by first-attempt score and token basis."""
    directory = Path(directory)
    plan = json.loads((directory / "plan.json").read_text())
    progress = json.loads((directory / "progress.json").read_text())
    planned = {(s["dataset"], s["split"], s["qid"], s["method"]) for s in plan["slots"]}
    with (directory / "results.csv").open(newline="", encoding="utf-8") as file:
        all_rows = list(csv.DictReader(file))
    rows = _index(r for r in all_rows if r["cohort"] == "primary")
    if planned != set(rows) or plan["methods"] != METHODS:
        raise ValueError("High-limit primary grid differs from the frozen selection")
    by_question = defaultdict(dict)
    for (dataset, split, qid, method), row in rows.items():
        by_question[dataset, split, qid][method] = row
    fields = [f"first_{basis}_{side}_tokens" for basis in ("new", "logical") for side in ("input", "output")]
    results = {}
    for dataset, count in plan["questions_per_benchmark"].items():
        questions = [group for (ds, _, _), group in by_question.items() if ds == dataset]
        if len(questions) != count or any(set(group) != set(METHODS) for group in questions):
            raise ValueError(f"Incomplete registered method set for {dataset}")
        common = [group for group in questions if all(row["first_raw_score"] != "" and all(row[k] != "" for k in fields)
                                                      for row in group.values())]
        matched, graded = {}, {}
        for method in METHODS:
            graded_rows = [g[method] for g in questions if g[method]["first_raw_score"] != ""]
            if any(float(row["first_raw_score"]) not in (0., 1.) for row in graded_rows):
                raise ValueError("Non-binary first-attempt score")
            graded[method] = {"n": len(graded_rows), "correct": sum(int(float(r["first_raw_score"])) for r in graded_rows)}
            paired = [g[method] for g in common]
            matched[method] = {"n": len(paired), "correct": sum(int(float(r["first_raw_score"])) for r in paired)}
            for key in fields:
                matched[method][key] = sum(int(r[key]) for r in paired)
        results[dataset] = {"planned": count, "matched": matched, "graded": graded}
    continuations = {}
    seen_sources = set()
    for row in all_rows:
        if row["action"] != "continue":
            continue
        signature = row["source_calls_sha256"]
        if not signature or signature in seen_sources:
            raise ValueError("Missing or repeated cutoff source")
        seen_sources.add(signature)
        cohort = continuations.setdefault(row["cohort"], {})
        counts = cohort.setdefault(row["method"], dict(correct=0, wrong=0, no_answer=0, ungraded=0))
        if row["first_raw_score"] == "":
            category = "ungraded"
        elif row["first_status"] != "answered":
            category = "no_answer"
        else:
            category = "correct" if float(row["first_raw_score"]) == 1 else "wrong"
        counts[category] += 1
    return {"series": plan["series"], "plan_sha256": plan["sha256"], "main_limit": plan["main_limit"],
            "evaluated_at": progress["updated_at"], "results": results, "continuations": continuations}

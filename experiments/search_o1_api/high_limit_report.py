"""Publish a live, offline snapshot of a frozen high-limit series."""

import argparse
import csv
import fcntl
import io
import json
from pathlib import Path

from .batch import _hash
from .evaluation import METRICS
from .records import atomic_write_text, utc_now


def _read(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def _calls(log):
    if not log.is_file():
        return []
    with log.open("rb") as stream:
        # A writer may have appended only part of its last JSON line.
        return [json.loads(line) for line in stream if line.endswith(b"\n")]


def _attempt(folder, task, plan, cohort, seen):
    scheduler = _read(folder / "scheduler_attempt.json")
    if scheduler.get("id") != task["id"] or folder.name != f"attempt-{scheduler['attempt']:02d}":
        raise ValueError(f"Attempt journal identity mismatch at {folder}")
    path = _read(folder / "location.json").get("manifest")
    attempt = {"number": scheduler["attempt"], "state": scheduler["status"], "manifest": path,
               "outcome": None, "score": None, "valid": False, "result": False,
               "known_input": 0, "known_output": 0, "logged_calls": 0, "measured_calls": 0,
               "main_length": 0, "refiner_length": 0, "logical_main_length": 0, "context_constrained": 0, "context_exceeded": False,
               "logical_input": None, "logical_output": None}
    if not path:
        return attempt
    path = Path(path).resolve()
    if path in seen:
        raise ValueError(f"More than one registered attempt references {path}")
    seen.add(path)
    manifest = _read(path)
    method = task["method"]
    result = {}
    if manifest:
        trial = manifest.get("high_limit_trial") or {}
        if trial != {**task, "cohort": cohort, "plan_sha256": plan["sha256"]}:
            raise ValueError(f"Manifest does not belong to registered trial {task['id']}.")
        result = manifest["methods"].get(method, {})
        evaluation = result.get("evaluation") or {}
        task_type = task.get("task_type") or (manifest.get("benchmark") or {}).get("task_type")
        # Older 32K registrations cover only LiveCodeBench and three math benchmarks.
        score_name = METRICS[task_type][0] if task_type else ("public_pass_at_1" if task["dataset"] == "livecodebench" else "math_equiv")
        score = (evaluation.get("raw") or {}).get(score_name)
        outcome = evaluation.get("outcome")
        attempt.update(result=bool(result), outcome=outcome, score=score,
                       valid=outcome == "answered" and bool((result.get("answer") or "").strip()) and score is not None,
                       context_exceeded=evaluation.get("error_type") == "ContextExceeded")

    calls = _calls(path.parent / method / "calls.jsonl")
    config = manifest.get("config", {})
    source = task.get("source") or {}
    spent = source.get("output_tokens", 0)
    last_main_finish, segment_output = {}, {}
    for call in calls:
        if call["method"] != method or call["qid"] != task["qid"]:
            raise ValueError(f"Unexpected call identity in {path.parent / method}")
        role = call["role"]
        response = call["response"]
        usage = response.get("usage") or {}
        i = usage.get("prompt_tokens", usage.get("input_tokens"))
        o = usage.get("completion_tokens", usage.get("output_tokens"))
        if type(i) is int and type(o) is int and not usage.get("estimated"):
            attempt["known_input"] += i
            attempt["known_output"] += o
            attempt["measured_calls"] += 1
        attempt["logged_calls"] += 1
        if response.get("finish_reason") == "length":
            attempt[role + "_length"] += 1

        extra = call.get("extra") or {}
        turn = extra.get("logical_turn", call.get("turn", attempt["logged_calls"]))
        if role == "main":
            last_main_finish[turn] = response.get("finish_reason")
        cap = extra.get("effective_max_tokens")
        dataset_cfg = plan.get("dataset_settings", {}).get(task["dataset"], {})
        nominal = (dataset_cfg.get("max_tokens_per_call", plan["main_limit"]) if role == "main"
                   else config.get("max_refiner_tokens"))
        if role == "main" and extra.get("segment_index", 1) > 1:
            nominal -= segment_output.get(turn, 0)
        if extra.get("prefix_source_calls_sha256"):
            if extra["prefix_source_calls_sha256"] != source.get("call_sha256"):
                raise ValueError(f"Wrong historical prefix in {path}")
            nominal -= source["output_tokens"]
        total_budget = config.get("max_total_output_tokens")
        if total_budget is not None and nominal is not None and cap is not None:
            if cap < min(nominal, total_budget - spent):
                attempt["context_constrained"] += 1
        emitted = (call.get("tokens") or {}).get("completion") or 0
        spent += emitted
        if role == "main":
            segment_output[turn] = segment_output.get(turn, 0) + emitted
    if not result and task.get("continue_at_provider_cap") and last_main_finish:
        # A first segment can be on disk while its suffix is still being generated.
        last_main_finish.pop(max(last_main_finish))
    attempt["logical_main_length"] = sum(finish == "length" for finish in last_main_finish.values())

    # Logical usage is meaningful only for a completed response sequence with all provider counts.
    if result and calls and attempt["measured_calls"] == len(calls):
        if task.get("continue_at_provider_cap"):
            audit = _read(path.parent / method / "segmented.json")
            if (audit.get("usage_complete") and audit["new_input_tokens"] == attempt["known_input"]
                    and audit["new_output_tokens"] == attempt["known_output"]):
                attempt.update(logical_input=audit["logical_input_tokens"], logical_output=audit["logical_output_tokens"])
        elif task["action"] == "fresh":
            attempt.update(logical_input=attempt["known_input"], logical_output=attempt["known_output"])
        else:
            audit = _read(path.parent / method / "continuation.json")
            if (audit.get("phase") == "extended" and audit.get("source_calls_sha256") == source["call_sha256"]
                    and audit.get("new_input_tokens") == attempt["known_input"]
                    and audit.get("new_output_tokens") == attempt["known_output"]):
                attempt.update(logical_input=audit["logical_input_tokens"], logical_output=audit["logical_output_tokens"])
    return attempt


def _row(directory, plan, task, cohort, seen):
    parent = directory / "jobs" / task["id"]
    folders = [record.parent for record in parent.glob("attempt-*/scheduler_attempt.json")]
    attempts = sorted((_attempt(folder, task, plan, cohort, seen) for folder in folders), key=lambda a: a["number"])
    first = attempts[0] if attempts and attempts[0]["number"] == 1 else {}
    last = attempts[-1] if attempts else {}
    valid = next((a for a in attempts if a["valid"]), {})
    source = task.get("source") or {}
    row = {k: task[k] for k in ("id", "dataset", "split", "qid", "method", "action")}
    row.update(cohort=cohort, primary_id=task.get("primary_id", task["id"]), source_run_id=source.get("run_id"),
               source_calls_sha256=source.get("call_sha256"),
               source_input_tokens=source.get("input_tokens"), source_output_tokens=source.get("output_tokens"),
               attempts_registered=len(attempts), latest_attempt_state=last.get("state", "pending"),
               method_result_available=any(a["result"] for a in attempts), valid_final_available=bool(valid),
               first_manifest=first.get("manifest"), first_status=first.get("outcome"), first_raw_score=first.get("score"),
               first_valid_attempt=valid.get("number"), valid_raw_score=valid.get("score"), valid_manifest=valid.get("manifest"))
    for label, chosen in (("first", first), ("valid", valid)):
        measured = chosen.get("logged_calls") and chosen["logged_calls"] == chosen["measured_calls"]
        for side in ("input", "output"):
            row[f"{label}_new_{side}_tokens"] = chosen["known_" + side] if measured else None
            row[f"{label}_logical_{side}_tokens"] = chosen.get("logical_" + side)
    for key in ("known_input", "known_output", "logged_calls", "measured_calls", "main_length", "logical_main_length",
                "refiner_length", "context_constrained", "context_exceeded"):
        row["all_attempts_" + key] = sum(a[key] for a in attempts)
    return row


def _score(rows):
    graded = [row["first_raw_score"] for row in rows if row["first_raw_score"] is not None]
    return f"{sum(graded):g} / {len(graded)}" if graded else "–"


def publish(directory: Path):
    """Write results.csv and results.md with atomic replacements. No model or grader is run."""
    directory = Path(directory).resolve()
    plan = _read(directory / "plan.json")
    if not plan or _hash({k:v for k,v in plan.items() if k != "sha256"}) != plan["sha256"]:
        raise ValueError(f"Missing or invalid high-limit plan at {directory}")
    with (directory / "report.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        seen = set()
        rows = [_row(directory, plan, task, cohort, seen)
                for cohort, tasks in (("primary", plan["slots"]), ("additional", plan["additional_continuations"]))
                for task in tasks]
        progress = _read(directory / "progress.json")
        buf = io.StringIO(newline="")
        writer = csv.DictWriter(buf, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
        now = utc_now()
        lines = ["# Registered benchmark trials", "",
                 f"{directory.name} · {now} · scheduler {progress.get('status', 'pending')}", "",
                 "Raw first-attempt scores use the benchmark metric (mathematical equivalence, correct option, Exact Match or public Pass@1). "
                 "Only published numeric raw scores enter the denominator, including explicit graded zeros for missing finals. "
                 "Pending work, unavailable scores and infrastructure failures have empty scores.", "",
                 "| Cohort | Method | Planned | Method result available | Valid final incl. retries | First-attempt correct / graded |",
                 "|---|---|---:|---:|---:|---:|"]
        for cohort in ("primary", "additional"):
            for method in plan["methods"]:
                group = [r for r in rows if r["cohort"] == cohort and r["method"] == method]
                if group:
                    lines.append(f"| {cohort} | {method} | {len(group)} | {sum(r['method_result_available'] for r in group)} | "
                                 f"{sum(r['valid_final_available'] for r in group)} | {_score(group)} |")
        lines += ["", "## Usage and effective limits", "",
                  "| Cohort | Observed new input | Observed new output | Provider-measured / logged calls | "
                  "Logical first-attempt input / output (n) | Physical main / logical main / refiner length stops | Context-reduced calls / exhausted attempts |",
                  "|---|---:|---:|---:|---|---:|---:|"]
        for cohort in ("primary", "additional"):
            group = [r for r in rows if r["cohort"] == cohort]
            if not group:
                continue
            logical = [r for r in group if r["first_logical_input_tokens"] is not None]
            def total(key):
                return sum(r["all_attempts_" + key] for r in group)
            logical_text = (f"{sum(r['first_logical_input_tokens'] for r in logical):,} / "
                            f"{sum(r['first_logical_output_tokens'] for r in logical):,} ({len(logical)})" if logical else "– (0)")
            lines.append(f"| {cohort} | {total('known_input'):,} | {total('known_output'):,} | "
                         f"{total('measured_calls')} / {total('logged_calls')} | {logical_text} | "
                         f"{total('main_length')} / {total('logical_main_length')} / {total('refiner_length')} | {total('context_constrained')} / {total('context_exceeded')} |")
        lines += ["", "Observed new tokens sum provider-reported usage across all attempts, including retries. "
                  "These totals are lower bounds when a provider omits usage or a request is interrupted. "
                  "A continuation resends the generated prefix as chargeable input. Logical first-attempt totals "
                  "count the original prompt and joined output once per measured trajectory. "
                  "Per-trial results and usage are available in [results.csv](results.csv).", ""]
        atomic_write_text(directory / "results.csv", buf.getvalue())
        atomic_write_text(directory / "results.md", "\n".join(lines))
        return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    publish(parser.parse_args().directory)

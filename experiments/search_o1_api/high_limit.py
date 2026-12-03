"""Run the registered 32K LiveCodeBench and math follow-up in parallel."""

import argparse
import json
import os
import threading
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
from dataclasses import fields, replace
from pathlib import Path

from benchmarks import load_questions
from . import batch, runner
from .archive_paths import question_relative_path
from .client import DeepInfraClient
from .complete_series import _lock, _main_plan
from .config import RunConfig
from .data import record_fingerprint
from .database import connect_database, import_manifest
from .high_limit_plan import build_plan
from .high_limit_scheduler import ModelRequestGate, notify_pressure, run_schedule
from .records import write_json
from .sample import load_sample_plan

ROOT = runner.REPO_ROOT
SERIES = "seminar_highlimit_032k"
DIRECTORY = ROOT / "tests" / "_batches" / SERIES
# Allow four concurrent requests for the existing seminar_web_040 campaign.
MAX_WORKERS = 196


def registration(directory):
    path = directory / "plan.json"
    with _lock(directory / "registration.lock", blocking=True):
        if not path.exists():
            plan = build_plan(ROOT)
            # Include transport settings in the immutable registration.
            plan["selection_sha256"] = plan.pop("sha256")
            plan["timeout_s"] = 1800
            plan["series"] = SERIES
            plan["sha256"] = batch._hash(plan)
            write_json(path, plan)
        plan = json.loads(path.read_text())
        if batch._hash({k:v for k,v in plan.items() if k != "sha256"}) != plan["sha256"] or plan["series"] != SERIES:
            raise ValueError("High-limit registration checksum or series mismatch.")
        return plan


def observed(task, folder):
    location = folder / "location.json"
    if not location.exists():
        return "pending"
    path = Path(json.loads(location.read_text())["manifest"])
    if not path.is_file():
        return "pending"
    manifest = json.loads(path.read_text())
    if manifest.get("high_limit_trial") != task:
        raise ValueError("Result does not belong to this registered task.")
    result = manifest["methods"].get(task["method"])
    if not result or not result.get("evaluation"):
        return "pending"
    grade = result["evaluation"]
    if grade["outcome"] in {"answered", "missing_answer", "budget_exhausted", "invalid_choice"}:
        return "complete"
    error_type = grade.get("error_type")
    if batch._model_access_failure(path.parent, [task["method"]]):
        return "auth"
    if error_type in {"RateLimitError", "APITimeoutError", "APIConnectionError", "InternalServerError", "APIStatusError"}:
        log = path.parent / task["method"] / "calls.jsonl"
        statuses = []
        if log.exists():
            for line in log.read_text().splitlines():
                response = json.loads(line)["response"]
                if response.get("error_type"):
                    statuses.extend(e.get("http_status") for e in response.get("transport_events", []))
        if {401, 402, 403}.intersection(statuses):
            return "auth"
        if error_type == "RateLimitError" or 429 in statuses:
            return "rate_limited"
        return "retry"
    if error_type == "SearchError":
        log = path.parent / task["method"] / "retrieval_calls.jsonl"
        if log.exists():
            for line in log.read_text().splitlines():
                event = json.loads(line)
                if (event.get("diagnostics") or {}).get("retryable"):
                    return "retry"
    return "failed"


def task_list(plan):
    return [dict(slot, cohort=cohort, plan_sha256=plan["sha256"])
            for cohort, slots in (("primary", plan["slots"]), ("additional", plan["additional_continuations"]))
            for slot in slots]


def run_campaign(plan, workers, *, directory=None, model_request_limit=None):
    from .code_eval import sandbox_status

    directory = Path(directory or DIRECTORY)
    if plan.get("series", directory.name) != directory.name:
        raise ValueError("The registration and the scheduler directory differ.")
    parent = _main_plan(directory.parent / plan["source_series"])
    if parent["sha256"] != plan["source_plan_sha256"]:
        raise ValueError("Source batch plan changed.")
    settings = parent["run_settings"]
    cfg = RunConfig(**{f.name:settings[f.name] for f in fields(RunConfig) if f.name in settings})
    cfg.timeout_s = plan["timeout_s"]
    cfg.max_tokens_per_call = plan["main_limit"]
    sample = load_sample_plan(plan["sample_plan"], root=cfg.benchmarks_root)
    if sample["sha256"] != plan["sample_plan_sha256"]:
        raise ValueError("Source sample changed.")
    tasks = task_list(plan)
    by_split = defaultdict(set)
    for task in tasks:
        by_split[task["dataset"], task["split"]].add(task["qid"])
    records = {}
    for (dataset, split), ids in by_split.items():
        for record in load_questions(dataset, split=split, ids=sorted(ids), root=cfg.benchmarks_root):
            records[dataset, split, record["id"]] = record
    for task in tasks:
        if record_fingerprint(records[task["dataset"],task["split"],task["qid"]]) != task["record_sha256"]:
            raise ValueError("Frozen record fingerprint mismatch.")
    grade_runtime = sandbox_status()
    if not grade_runtime.get("available"):
        raise RuntimeError(f"Code grading unavailable: {grade_runtime.get('reason')}")
    runner.WebRetriever.validate_config(cfg)
    tokenizer = runner._load_tokenizer(cfg)
    parser = runner.build_parser()
    gate = threading.BoundedSemaphore(4)
    grade_gate = threading.BoundedSemaphore(4)
    index_lock = threading.Lock()
    out = Path(parent["storage"]["runs_root"])
    db_file = Path(parent["storage"]["database"])
    model_gate = ModelRequestGate(model_request_limit) if model_request_limit else None
    with ExitStack() as stack:
        # Connections share the same SDK only when their transport timeouts match.
        sdks = {}
        dataset_configs = {}
        for dataset, _ in by_split:
            overrides = plan.get("dataset_settings", {}).get(dataset, {})
            settings = replace(cfg, **overrides)
            if settings.timeout_s not in sdks:
                sdks[settings.timeout_s] = stack.enter_context(closing(DeepInfraClient(settings)._client))
            dataset_configs[dataset] = (settings, batch._run_arguments(settings), sdks[settings.timeout_s])

        def run_one(task, folder):
            settings, flags, sdk = dataset_configs[task["dataset"]]
            method = task["method"]
            run_id = f"{directory.name}-{method}-{batch._hash(task['id'])[:14]}-{folder.name}"
            manifest = out / question_relative_path(task["dataset"], task["split"], task["qid"]) / run_id / "manifest.json"
            write_json(folder / "location.json", {"manifest": str(manifest)})
            args = parser.parse_args(["run", "--sample-plan", plan["sample_plan"], "--plan-member",
                "--dataset", task["dataset"], "--split", task["split"], "--ids", task["qid"],
                "--methods", method, "--run-id", run_id, "--out-root", str(out), "--defer-index", *flags])
            args._validated_plan = sample
            record = records[task["dataset"],task["split"],task["qid"]]
            client = DeepInfraClient(settings, sdk_client=sdk, request_gate=model_gate,
                                     on_rate_limit=model_gate.on_rate_limit if model_gate else notify_pressure)
            runner.run(args, tokenizer=tokenizer, model_client=client, selected_record=record,
                       registered_slot=task, web_search_gate=gate, grading_gate=grade_gate)
            return inspect(task, folder)

        def inspect(task, folder):
            outcome = observed(task, folder)
            if outcome != "pending":
                path = Path(json.loads((folder/"location.json").read_text())["manifest"])
                with index_lock, closing(connect_database(db_file)) as conn:
                    import_manifest(conn, path, out)
            return outcome

        return run_schedule(directory, tasks, run_one, inspect, start_workers=min(16, workers),
                            max_workers=workers, max_attempts=2, ramp_s=16, request_gate=model_gate)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Dispatch registered tasks. Default only freezes and shows the plan.")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= MAX_WORKERS:
        parser.error(f"--workers must be between 1 and {MAX_WORKERS}.")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    plan = registration(DIRECTORY)
    print(f"{SERIES}: {plan['questions_per_benchmark']}, {dict(Counter(t['action'] for t in plan['slots']))}, "
          f"{len(plan['additional_continuations'])} additional continuations. {DIRECTORY/'plan.json'}", flush=True)
    if not args.run:
        return 0
    code = run_campaign(plan, args.workers)
    from .high_limit_report import publish
    publish(DIRECTORY)
    return code


if __name__ == "__main__":
    raise SystemExit(main())

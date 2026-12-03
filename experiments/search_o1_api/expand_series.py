"""Run only the new question IDs in the n=60 seminar sample."""
import argparse
import json
import os
from collections import Counter

from . import batch, high_limit
from .complete_series import _lock, _main_plan
from .data import benchmark_catalog
from .records import write_json
from .sample import load_sample_plan

SERIES = "seminar_web_060"
DIRECTORY = high_limit.ROOT / "tests" / "_batches" / SERIES
MAX_TASKS = 2 * high_limit.MAX_WORKERS


def register(directory=DIRECTORY):
    path = directory / "plan.json"
    with _lock(directory / "registration.lock", blocking=True):
        if path.exists():
            plan = json.loads(path.read_text())
            if (plan.get("series") != directory.name or plan.get("sha256") !=
                    batch._hash({k:v for k,v in plan.items() if k != "sha256"})):
                raise ValueError("Invalid n=60 registration.")
            return plan
        base = _main_plan(directory.parent / "seminar_web_040")
        settings = base["run_settings"]
        root = settings["benchmarks_root"]
        sample_path = high_limit.ROOT / "tests" / "_plans" / "seminar_060.json"
        sample = load_sample_plan(sample_path, root=root)
        catalog = benchmark_catalog(root)
        if (sample["safety_review"]["status"] != "approved"
                or sample["scope"]["methods"] != base["selection"]["methods"]
                or not any(p["sha256"] == base["selection"]["sample_plan"]["sha256"]
                           for p in sample["lineage"]["source_plans"])):
            raise ValueError("The expansion is not bound to the approved five-method parent.")
        groups = {(g["dataset"], g["split"]):g for g in base["selection"]["groups"]}
        before, after, slots = {}, {}, []
        followup = json.loads((directory.parent / "seminar_highlimit_032k" / "plan.json").read_text())
        if (followup["sha256"] != batch._hash({k:v for k,v in followup.items() if k != "sha256"})
                or followup["source_plan_sha256"] != base["sha256"]):
            raise ValueError("Changed LiveCodeBench reference experiment.")
        for group in sample["benchmarks"]:
            dataset, split = group["dataset"], group["split"]
            original = groups[dataset, split]
            retained = original["ids"]
            if group["ids"][:len(retained)] != retained or group["selected_count"] != min(60, group["population_count"]):
                raise ValueError(f"Unexpected question coverage for {dataset}.")
            before[dataset], after[dataset] = len(retained), len(group["ids"])
            for record in group["questions"]:
                qid = record["id"]
                if qid in original["record_sha256"]:
                    if record["record_sha256"] != original["record_sha256"][qid]:
                        raise ValueError("A retained question has changed.")
                    continue
                for method in sample["scope"]["methods"]:
                    task = dict(id=f"{dataset}__{split}__{qid}__{method}", dataset=dataset, split=split, qid=qid,
                                record_sha256=record["record_sha256"], method=method, action="fresh", source=None,
                                task_type=catalog[dataset]["task_type"])
                    if dataset == "livecodebench":
                        task["continue_at_provider_cap"] = 16384
                    slots.append(task)
        if (sum(before.values()), sum(after.values()), len(slots)) != (430, 610, 900):
            raise ValueError("Expanded experiment differs from the intended cohort.")
        plan = dict(schema_version=1, series=directory.name, source_series=base["series"],
                    source_plan_sha256=base["sha256"], source_profile_sha256=base["profile_sha256"],
                    sample_plan=str(sample_path), sample_plan_sha256=sample["sha256"],
                    livecodebench_reference_sha256=followup["sha256"], methods=sample["scope"]["methods"],
                    questions_before=before, questions_per_benchmark=after,
                    main_limit=settings["max_tokens_per_call"], timeout_s=settings["timeout_s"],
                    dataset_settings={"livecodebench":{"max_tokens_per_call":followup["main_limit"],
                                                       "timeout_s":followup["timeout_s"]}},
                    slots=slots, additional_continuations=[])
        plan["sha256"] = batch._hash(plan)
        write_json(path, plan)
        return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Execute or resume the registered new questions.")
    parser.add_argument("--workers", type=int, default=MAX_TASKS)
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= MAX_TASKS:
        parser.error(f"--workers must be between 1 and {MAX_TASKS}")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    plan = register()
    print(f"{SERIES}: {len(plan['slots'])} new method runs. "
          f"{dict(Counter(t['dataset'] for t in plan['slots']))}", flush=True)
    if not args.run:
        return 0
    code = high_limit.run_campaign(plan, args.workers, directory=DIRECTORY,
                                   model_request_limit=min(high_limit.MAX_WORKERS, args.workers))
    from .expanded_report import publish as publish_coverage
    from .expanded_failures import publish as publish_failures
    publish_coverage(DIRECTORY)
    publish_failures(DIRECTORY)
    return code


if __name__ == "__main__":
    raise SystemExit(main())

"""Reproduce the 60-question frame from the parent and its reviewed additions."""

from pathlib import Path
import json

from . import sample


def freeze(root=sample.REPO_ROOT):
    root = Path(root).resolve()
    plans = root / "tests" / "_plans"
    parent_path = plans / "seminar_040.json"
    review_path = plans / "seminar_060_safety.json"
    output = plans / "seminar_060.json"
    benchmark_root = root / "benchmarks"
    parent = sample.load_sample_plan(parent_path, root=benchmark_root)
    review = json.loads(review_path.read_text())
    if review["parent_sample_sha256"] != parent["sha256"]:
        raise ValueError("The expansion review belongs to a different parent.")
    quotas = {entry["dataset"]: min(60, entry["population_count"]) for entry in parent["benchmarks"]}
    plan = sample.build_extended_sample_plan(
        parent_path, root=benchmark_root, quota=60, quotas=quotas, seed=review["selection_seed"],
        safety_review=review_path, exclude_roots=(),
    )
    exposed = {tuple(key) for key in review["prior_exposure"]}
    for previous, current in zip(parent["benchmarks"], plan["benchmarks"], strict=True):
        retained = previous["ids"]
        if current["ids"][:len(retained)] != retained or previous["dataset"] != current["dataset"]:
            raise ValueError("A parent ID or its order changed.")
        if any((current["dataset"], current["split"], qid) in exposed for qid in current["ids"][len(retained):]):
            raise ValueError("An added question was already exposed at registration.")
    if sum(g["selected_count"] for g in plan["benchmarks"]) != len(review["approved"]):
        raise ValueError("The reviewed and selected sets have different sizes.")
    plan["selection"].update(
        algorithm="retain-parent-then-unexposed-stratum-deficit-hash",
        representativeness="Retained parent questions plus reviewed additions. New IDs were hash-ranked within dataset strata. Prior outcomes were not consulted.",
    )
    plan["history"].update(
        seen=review["prior_exposure"],
        policy="Keep the parent frame. Exclude prior or archived exposure, including equivalent question stems and same-source IDs, from additions.",
        roots=review["exposure_locations"],
        sources=[{"path": sample._display(review_path), "sha256": sample._file_hash(review_path)}],
    )
    del plan["sha256"], plan["plan_id"]
    plan["sha256"] = sample._hash(plan)
    plan["plan_id"] = "sample_" + plan["sha256"][:16]
    if output.exists():
        existing = sample.load_sample_plan(output, root=benchmark_root)
        if existing["sha256"] != plan["sha256"]:
            raise ValueError(f"A different sample is already frozen at {output}.")
        return existing
    sample.write_sample_plan(plan, output)
    return sample.load_sample_plan(output, root=benchmark_root)


if __name__ == "__main__":
    frozen = freeze()
    print(frozen["plan_id"], {g["dataset"]: g["selected_count"] for g in frozen["benchmarks"]})

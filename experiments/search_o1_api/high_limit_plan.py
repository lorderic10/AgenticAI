"""Freeze the higher-limit LiveCodeBench and math cohort from the original seminar run."""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from .batch import ALL_METHODS, _hash
from .complete_series import _main_plan
from .data import record_fingerprint
from .database import profile_fingerprint
from .sample import load_sample_plan

SOURCE_SERIES = "seminar_web_040"
CUTOFF_REPORT_SHA256 = "2a9e53bdd152815fa3f6b1c30aecf470a81bc28ce74fbeacbe97933d9b330b72"
MATH_COUNTS = {"aime2024": 19, "math500": 5, "amc2023": 3}


def _math_selection(report: Path) -> dict[str, set[str]]:
    data = report.read_bytes()
    if sha256(data).hexdigest() != CUTOFF_REPORT_SHA256:
        raise ValueError("The cited 16:05 cutoff report differs from the original snapshot.")
    counts = Counter()
    ids = defaultdict(set)
    for line in data.decode("utf-8").splitlines():
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) == 9 and cells[0] in MATH_COUNTS and cells[4] == "main":
            dataset, qid = cells[:2]
            counts[dataset] += 1
            ids[dataset].add(qid)
    if counts != MATH_COUNTS:
        raise ValueError("The cutoff report did not yield the cited math counts.")
    return ids


def _read_cutoff(manifest, path, method, frozen, record_sha):
    """Only turn-one raw main completions with verified source identity can be resumed."""
    result = manifest["methods"].get(method, {})
    if result.get("status") != "length" or result.get("answer"):
        return None
    log = path.parent / method / "calls.jsonl"
    raw = log.read_bytes()
    lines = raw.splitlines()
    if len(lines) != 1 or result["calls"] != 1:
        return None
    call = json.loads(lines[0])
    response = call["response"]
    config = frozen["run_settings"]
    old_limit = config["max_tokens_per_call"]
    if (call["qid"] != manifest["benchmark"]["id"] or call["method"] != method
            or call["role"] != "main" or call["turn"] != 1
            or response.get("finish_reason") != "length" or response.get("model") != config["model"]
            or response.get("dropped_params") or response["usage"].get("estimated")
            or call["extra"]["effective_max_tokens"] != old_limit
            or call["tokens"]["completion"] != old_limit):
        return None
    for value, digest in [(call["prompt"], call["prompt_sha256"]), (response["text"], call["text_sha256"])]:
        if not value or sha256(value.encode("utf-8")).hexdigest() != digest:
            raise ValueError(f"Recorded text checksum mismatch in {log}")
    if (response["usage"]["prompt_tokens"] != call["tokens"]["prompt"]
            or response["usage"]["completion_tokens"] != old_limit
            or record_fingerprint(json.loads((path.parent / "record.json").read_bytes())) != record_sha):
        raise ValueError(f"Recorded usage or benchmark record mismatch in {log}")
    return {
        "run_id": manifest["run_id"], "started_at": manifest["started_at"],
        "manifest": str(path), "method_result_sha256": _hash(result),
        "calls": str(log), "call_sha256": sha256(raw).hexdigest(),
        "prompt_sha256": call["prompt_sha256"], "text_sha256": call["text_sha256"],
        "input_tokens": call["tokens"]["prompt"], "output_tokens": old_limit,
    }


def _sources(group, questions, frozen, parent, runs_root):
    dataset, split = group["dataset"], group["split"]
    journal = json.loads((parent / "workers" / f"{dataset}__{split}.json").read_bytes())
    if (journal["plan_sha256"], journal["dataset"], journal["split"]) != (frozen["sha256"], dataset, split):
        raise ValueError(f"Worker journal does not belong to the source plan for {dataset}/{split}.")
    sources = defaultdict(list)
    for job in journal["attempts"]:
        qid = job["qid"]
        if qid not in questions:
            continue
        path = Path(job["manifest"]).resolve()
        if not path.is_relative_to(runs_root) or path.parent.name != job["run_id"]:
            raise ValueError(f"Unexpected manifest path in registered job {job['run_id']}.")
        if not path.exists():
            continue
        manifest = json.loads(path.read_bytes())
        benchmark = manifest["benchmark"]
        record_sha = group["record_sha256"][qid]
        if (manifest["run_id"] != job["run_id"]
                or (benchmark["dataset"], benchmark["split"], benchmark["id"]) != (dataset, split, qid)
                or benchmark["record_sha256"] != record_sha
                or manifest["sample_plan"]["sha256"] != frozen["selection"]["sample_plan"]["sha256"]
                or profile_fingerprint(manifest["config"]) != frozen["profile_sha256"]):
            raise ValueError(f"Registered job differs from the source plan at {path}.")
        for method in job["methods"]:
            source = _read_cutoff(manifest, path, method, frozen, record_sha)
            if source:
                sources[qid, method].append(source)
    return sources


def build_plan(root: Path, *, main_limit: int = 32768) -> dict:
    """Read the journals once. Persist the returned plan before starting any jobs."""
    root = Path(root).resolve()
    parent = root / "tests" / "_batches" / SOURCE_SERIES
    report = root / "tests" / "_evaluation" / f"{SOURCE_SERIES}_tokenlimits.md"
    math = _math_selection(report)
    frozen = _main_plan(parent)
    sample_path = Path(frozen["selection"]["sample_plan"]["file"])
    sample = load_sample_plan(sample_path, root=root / "benchmarks")
    if (sample["sha256"] != frozen["selection"]["sample_plan"]["sha256"]
            or sample["scope"]["methods"] != list(ALL_METHODS)
            or sample["scope"]["methods"] != frozen["selection"]["methods"]
            or sample["safety_review"]["status"] != "approved"):
        raise ValueError("The registered, approved five-method source sample is required.")
    if main_limit <= frozen["run_settings"]["max_tokens_per_call"]:
        raise ValueError("The new main output limit must be larger than the original limit.")

    sample_rows = {(g["dataset"], g["split"], row["id"]): row["record_sha256"]
                   for g in sample["benchmarks"] for row in g["questions"]}
    counts = {}
    slots, replicas = [], []
    for group in frozen["selection"]["groups"]:
        dataset, split = group["dataset"], group["split"]
        if dataset == "livecodebench" and split == "test":
            questions = set(group["ids"])
            if len(questions) != 40:
                raise ValueError("The frozen LiveCodeBench test split must contain 40 distinct questions.")
        elif dataset in math and split == "test":
            questions = math[dataset]
            if not questions.issubset(group["ids"]):
                raise ValueError(f"Reported math questions are outside the registered sample for {dataset}.")
        else:
            continue
        counts[dataset] = len(questions)
        sources = _sources(group, questions, frozen, parent, Path(frozen["storage"]["runs_root"]).resolve())
        for qid in group["ids"]:
            if qid not in questions:
                continue
            record_sha = sample_rows[dataset, split, qid]
            if group["record_sha256"][qid] != record_sha:
                raise ValueError(f"Sample record differs from the original batch for {dataset}/{qid}.")
            for method in ALL_METHODS:
                key = f"{dataset}__{split}__{qid}__{method}"
                base = {"id": key, "dataset": dataset, "split": split, "qid": qid, "method": method,
                        "record_sha256": record_sha}
                variants = {}
                for source in sorted(sources[qid, method], key=lambda s: (s["started_at"], s["run_id"])):
                    hashes = (source["prompt_sha256"], source["text_sha256"])
                    if hashes in variants:
                        variants[hashes]["identical_sources"].append(source)
                    else:
                        variants[hashes] = {**base, "action": "continue", "source": source, "identical_sources": []}
                primary, *others = list(variants.values()) or [{**base, "action": "fresh", "source": None}]
                slots.append(primary)
                for extra in others:
                    replicas.append({**extra, "id": f"{key}__{extra['source']['run_id']}", "primary_id": key})
    if set(counts) != {"livecodebench", *MATH_COUNTS}:
        raise ValueError("Not all requested benchmarks were found in the frozen frame.")
    plan = {
        "schema_version": 1, "source_series": SOURCE_SERIES, "source_plan_sha256": frozen["sha256"],
        "source_profile_sha256": frozen["profile_sha256"], "sample_plan": str(sample_path),
        "sample_plan_sha256": sample["sha256"], "cutoff_report": str(report), "cutoff_report_sha256": CUTOFF_REPORT_SHA256,
        "main_limit": main_limit, "source_main_limit": frozen["run_settings"]["max_tokens_per_call"],
        "methods": list(ALL_METHODS), "questions_per_benchmark": counts, "snapshot_math_main_cutoffs": MATH_COUNTS.copy(),
        "slots": slots, "additional_continuations": replicas,
    }
    return {**plan, "sha256": _hash(plan)}

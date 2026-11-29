"""Score model outcomes and Direct backoff separately from infrastructure failures."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from statistics import mean

from .data import record_fingerprint
from .prompting import score_answer
from .records import write_json, write_text

METRICS = {
    "short_answer": ("em", "f1"),
    "multiple_choice": ("choice_accuracy",),
    "math": ("math_equiv",),
    "code_generation": ("public_pass_at_1",),
}
NO_GENERATION = {"dry_run", "not_applicable", "not_run"}


def evaluate_methods(record, methods):
    """Score raw attempts, then apply Direct backoff within this exact question/run."""
    task = record["task_type"]
    metrics = METRICS[task]
    scores = {}
    for method, result in methods.items():
        status = result["status"]
        answer = result.get("answer") or ""
        raw = dict.fromkeys(metrics)
        details = None
        error_type = None
        if status in NO_GENERATION:
            outcome = status
        elif status == "error":
            # Generation budgets belong to the method, server/retrieval failures do not.
            last_line = (result.get("error") or "").strip().rpartition("\n")[2]
            error_type = last_line.partition(":")[0].rsplit(".", 1)[-1] or "unknown"
            if error_type in {"BudgetExceeded", "ContextExceeded"}:
                outcome = "budget_exhausted"
            elif error_type == "EvidenceMismatchError":
                outcome = "evidence_mismatch"
            else:
                outcome = "execution_error"
        elif not answer.strip():
            outcome = "missing_answer"
        elif task == "multiple_choice" and answer not in record["choices"]:
            outcome = "invalid_choice"
        else:
            outcome = "answered"
        if outcome in {"missing_answer", "invalid_choice", "budget_exhausted"}:
            raw = dict.fromkeys(metrics, 0.0)
        elif outcome == "answered" and task == "code_generation":
            from .code_eval import grade_code
            details = grade_code(answer, record["test_cases"], fn_name=record["metadata"].get("fn_name"))
            raw = {"public_pass_at_1": details["public_pass_at_1"]}
        elif outcome == "answered":
            scored = score_answer(answer, record["gold_answers"], task_type=task, choices=record["choices"])
            raw = {m: scored["em" if m == "choice_accuracy" else m] for m in metrics}
        scores[method] = {"status": status, "outcome": outcome, "raw": raw,
                          "backoff": raw, "backoff_source": "self" if any(v is not None for v in raw.values()) else None,
                          "error_type": error_type, "code_tests": details}

    direct = scores.get("direct")
    for method, row in scores.items():
        if method != "direct" and row["outcome"] in {"missing_answer", "invalid_choice", "budget_exhausted"}:
            if direct and direct["outcome"] == "answered":
                row.update(backoff=direct["raw"], backoff_source="direct")
            elif direct and direct["outcome"] in {"missing_answer", "invalid_choice", "budget_exhausted"}:
                row["backoff_source"] = "direct_without_valid_answer"
            else:
                row.update(backoff=dict.fromkeys(metrics), backoff_source="direct_unavailable")
    return scores


def _record_for_manifest(path, manifest):
    record_path = path.with_name("record.json")
    if record_path.exists():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        benchmark = manifest.get("benchmark", {})
        expected = benchmark.get("record_sha256")
        if expected and expected != record_fingerprint(record):
            raise ValueError(f"Saved record disagrees with its manifest fingerprint: {record_path}")
        for key in ("dataset", "split", "id", "task_type"):
            if key in benchmark and record.get(key) != benchmark[key]:
                raise ValueError(f"Saved {key} disagrees with its manifest: {record_path}")
        return record
    # The two original HotpotQA pilots predate normalized record snapshots.
    if manifest.get("data", {}).get("question_id") and manifest.get("config", {}).get("dataset") == "hotpotqa":
        q = manifest["question"]
        return {"id": q["qid"], "dataset": "hotpotqa", "split": "dev", "task_type": "short_answer",
                "question": q["question"], "gold_answers": q["gold_answers"], "choices": {}}
    raise ValueError(f"Missing benchmark record for {path}")


def _configuration_key(config):
    ignored = {"run_id", "dataset", "split", "methods", "benchmarks_root", "out_root",
               "force", "verbose", "api_key_env", "web_api_key_env"}
    settings = {k: v for k, v in config.items() if k not in ignored}
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]


def _paired_interval(deltas):
    """Percentile bootstrap of paired question differences within one split/series."""
    if len(deltas) < 2:
        return None
    rng = random.Random(12345)
    n = len(deltas)
    resamples = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(2000))
    return [resamples[49], resamples[1949]]


def aggregate(rows):
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        key = (row["series"], row["dataset"], row["split"], row["backend"], row["model"], row["settings"])
        by_id = groups[key][row["method"]]
        if row["qid"] in by_id:
            raise ValueError(f"Duplicate attempt in evaluation stratum: {key} {row['method']} {row['qid']}")
        by_id[row["qid"]] = row

    summaries, paired = [], []
    for (series, dataset, split, backend, model, settings), methods in sorted(groups.items()):
        group = dict(series=series, dataset=dataset, split=split, backend=backend, model=model, settings=settings)
        for method, by_id in sorted(methods.items()):
            outcomes = list(by_id.values())
            totals = {}
            for view in ("raw", "backoff"):
                totals[view] = {}
                for metric in outcomes[0][view]:
                    values = [r[view][metric] for r in outcomes if r[view][metric] is not None]
                    totals[view][metric] = {"n": len(values), "mean": mean(values) if values else None}
            summaries.append(dict(group, method=method, registered=len(outcomes),
                                  outcomes=dict(Counter(r["outcome"] for r in outcomes)),
                                  execution_errors=dict(Counter(r["error_type"] for r in outcomes if r["outcome"] == "execution_error")),
                                  grading_unavailable=sum(r["outcome"] == "answered" and
                                      all(v is None for v in r["raw"].values()) for r in outcomes),
                                  used_direct=sum(r["backoff_source"] == "direct" for r in outcomes), **totals))
        for a, b in combinations(sorted(methods), 2):
            common = sorted(methods[a].keys() & methods[b].keys())
            if not common:
                continue
            for metric in methods[a][common[0]]["raw"]:
                diffs = [methods[b][qid]["raw"][metric] - methods[a][qid]["raw"][metric] for qid in common
                         if all(methods[m][qid]["raw"][metric] is not None for m in (a, b))]
                paired.append(dict(group, first=a, second=b, metric=metric, matched=len(diffs),
                                   mean_second_minus_first=mean(diffs) if diffs else None,
                                   bootstrap_95=_paired_interval(diffs)))
    return summaries, paired


def evaluate_archive(root, series=None, plan=None):
    if plan and not series:
        raise ValueError("A frozen sample needs one --run-id for its coverage report.")
    rows, warnings = [], []
    assigned = {(e["dataset"], e["split"], q["id"]): q["record_sha256"]
                for e in (plan or {}).get("benchmarks", []) for q in e["questions"]}
    for path in sorted(root.glob("*/*/manifest.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if series and manifest["run_id"] != series:
            continue
        record = _record_for_manifest(path, manifest)
        config = manifest["config"]
        if plan:
            if (manifest.get("sample_plan") or {}).get("sha256") != plan["sha256"]:
                raise ValueError(f"Run does not declare this frozen sample: {path}")
            key = (record["dataset"], record["split"], record["id"])
            if assigned.get(key) != record_fingerprint(record):
                raise ValueError(f"Question outside or changed since the frozen sample: {path}")
        scores = evaluate_methods(record, manifest["methods"])
        for method, s in scores.items():
            if method == "direct" and s["outcome"] == "execution_error":
                log = path.parent / method / "calls.jsonl"
                if log.is_file() and any(json.loads(line)["response"].get("usage") for line in log.read_text().splitlines() if line):
                    warnings.append(f"{path.relative_to(root)}: Direct has a successful call in the log after/alongside a manifest error. Report uses the recorded manifest attempt.")
            rows.append(dict(series=manifest["run_id"], dataset=record["dataset"], split=record["split"],
                             backend=config.get("retrieval_backend", "pool"), model=config["model"],
                             settings=_configuration_key(config), qid=record["id"], method=method,
                             manifest=str(path.relative_to(root)), **s))
    if not rows and not plan:
        raise ValueError(f"No matching method attempts under {root} for series {series!r}")
    groups, paired = aggregate(rows)
    report = {"attempts": rows, "groups": groups, "paired": paired, "warnings": warnings}
    if plan:
        scope = plan["scope"]
        report.update(plan_id=plan["plan_id"], series=series, primary_backend=scope["primary_retrieval_backend"], coverage=[])
        for entry in plan["benchmarks"]:
            for method in scope["methods"]:
                present = {r["qid"] for r in rows if r["outcome"] not in NO_GENERATION
                           and (r["dataset"], r["split"], r["method"], r["backend"]) == (
                    entry["dataset"], entry["split"], method, scope["primary_retrieval_backend"])}
                missing = [qid for qid in entry["ids"] if qid not in present]
                report["coverage"].append(dict(dataset=entry["dataset"], split=entry["split"], method=method,
                                               planned=len(entry["ids"]), recorded=len(present), not_run=missing))
    return report


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def _timestamp(value):
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed
    except (TypeError, ValueError):
        return None


def evaluate_batch(root, series, *, batch_root=Path("tests/_batches"),
                   database=Path("tests/_db/benchmark_results.db"), benchmarks_root=None,
                   sample_plan=None):
    """Evaluate first attempts in a frozen batch frame, never quota-selected successes.

    The journal establishes new attempts even when a child left no manifest.
    A temporary in-memory database combines saved index rows and raw artifacts;
    the persisted database and all run/journal files remain unchanged. Earlier
    compatible attempts are identified separately from this series' jobs.
    """
    from benchmarks import list_benchmarks, load_questions
    from .database import connect_database, ensure_schema, import_runs, profile_fingerprint
    from .sample import load_sample_plan, resolve_provenance_path

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", series):
        raise ValueError("Invalid batch series name")
    root, directory = Path(root).resolve(), Path(batch_root).resolve() / series
    plan_path = directory / "plan.json"
    frozen = json.loads(plan_path.read_text(encoding="utf-8"))
    digest = _json_hash({key: frozen[key] for key in (
        "profile_sha256", "selection", "target_per_split", "max_attempts_per_method")})
    if frozen.get("sha256") != digest or frozen.get("series") != series:
        raise ValueError("Batch plan hash/series mismatch")
    profile, cfg = frozen["profile_sha256"], frozen["run_settings"]
    if profile_fingerprint(cfg) != profile:
        raise ValueError("Batch settings disagree with their frozen profile")
    selected, warnings = frozen["selection"], []
    bench_root = Path(benchmarks_root or cfg.get("benchmarks_root") or
                      Path(__file__).resolve().parents[2] / "benchmarks").resolve()
    if hashlib.sha256((bench_root / "catalog.json").read_bytes()).hexdigest() != selected["catalog_sha256"]:
        raise ValueError("Batch benchmark catalog changed since selection")
    catalog = {entry["id"]: entry for entry in list_benchmarks(bench_root)}
    frame = {}
    groups_seen = set()
    for group in selected["groups"]:
        key = group["dataset"], group["split"]
        if key in groups_seen or len(group["ids"]) != len(set(group["ids"])):
            raise ValueError("Duplicate batch split/question IDs")
        groups_seen.add(key)
        if catalog[key[0]]["splits"][key[1]]["sha256"] != group["file_sha256"]:
            raise ValueError("Batch split file changed since selection")
        for record in load_questions(key[0], split=key[1], ids=group["ids"], root=bench_root):
            frame[(*key, record["id"])] = record
    source_plan = selected.get("sample_plan")
    if sample_plan and not source_plan:
        raise ValueError("This batch was not selected from a frozen sample plan")
    if source_plan:
        sample = load_sample_plan(sample_plan or source_plan["file"], root=bench_root)
        if sample["sha256"] != source_plan["sha256"] or sample["plan_id"] != source_plan["plan_id"]:
            raise ValueError("Batch sample plan identity mismatch")
        assigned = {(e["dataset"], e["split"], q["id"]): q["record_sha256"]
                    for e in sample["benchmarks"] for q in e["questions"]}
        if any(assigned.get(key) != record_fingerprint(record) for key, record in frame.items()):
            raise ValueError("Batch frame is outside its frozen sample")
    sample_sha = source_plan["sha256"] if source_plan else None
    journal, jobs = [], {}
    for path in sorted((directory / "workers").glob("*.json")):
        worker = json.loads(path.read_text(encoding="utf-8"))
        if (worker["dataset"], worker["split"]) not in groups_seen:
            raise ValueError("Worker journal is outside the frozen batch scope")
        if worker.get("plan_sha256", digest) != digest:
            raise ValueError("Worker journal belongs to another batch plan")
        for number, job in enumerate(worker["attempts"]):
            key = worker["dataset"], worker["split"], job["qid"]
            if key not in frame or len(set(job["methods"])) != len(job["methods"]) or any(
                    method not in {"direct", "std_rag", "agentic_rag", "search_o1"} for method in job["methods"]):
                raise ValueError("Worker attempt is outside the frozen batch scope")
            if (key, job["run_id"]) in jobs:
                raise ValueError("Duplicate batch journal attempt")
            item = {**job, "dataset": key[0], "split": key[1],
                    "journal": str(path.relative_to(directory)), "journal_order": number}
            jobs[key, job["run_id"]] = item
            journal.append(item)
            saved = Path(job["manifest"])
            try:
                manifest_path = resolve_provenance_path(saved)
            except FileNotFoundError:
                manifest_path = root / f"{key[0]}__{key[1]}__{key[2]}" / job["run_id"] / "manifest.json"
            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                record = _record_for_manifest(manifest_path, manifest)
                actual = record["dataset"], record["split"], record["id"]
                if (actual != key or record_fingerprint(record) != record_fingerprint(frame[key])
                        or manifest["run_id"] != job["run_id"]
                        or profile_fingerprint(manifest["config"]) != profile
                        or (manifest.get("sample_plan") or {}).get("sha256") != sample_sha):
                    raise ValueError(f"Journal manifest violates the batch profile/frame: {manifest_path}")
    cutoff = _timestamp(frozen.get("created_at"))
    if cutoff is None:
        timestamps = [t for item in journal if (t := _timestamp(item.get("started_at"))) is not None]
        cutoff = min(timestamps) if timestamps else datetime.fromtimestamp(plan_path.stat().st_mtime, timezone.utc)
        warnings.append("Legacy batch creation time is unavailable; earliest journal time or plan-file mtime bounds historical reuse.")
    connection = connect_database(":memory:")
    try:
        db_path = Path(database).resolve() if database is not None else None
        if db_path is not None and db_path.is_file():
            persisted = sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)
            try:
                persisted.backup(connection)
            finally:
                persisted.close()
            ensure_schema(connection)
        imported = import_runs(connection, root) if root.is_dir() else {"warnings": []}
        warnings.extend(imported["warnings"])
        stored = [dict(row) for row in connection.execute(
            "SELECT * FROM benchmark_results WHERE "
            "(profile_sha256=? OR (config_verified=0 AND inherited_profile_sha256=?)) "
            "AND sample_plan_sha256 IS ?", (profile, profile, sample_sha))]
    finally:
        connection.close()
    attempts, located = [], set()
    for row in stored:
        key = row["dataset"], row["split"], row["qid"]
        if key not in frame or row["method"] not in {"direct", "std_rag", "agentic_rag", "search_o1"}:
            continue
        job = jobs.get((key, row["run_id"]))
        started = _timestamp(row.get("started_at"))
        if not job and (started is None or started > cutoff):
            continue
        record = json.loads(row["record"])
        if record_fingerprint(record) != record_fingerprint(frame[key]):
            raise ValueError("Indexed attempt uses a different version of the selected question")
        if profile_fingerprint(json.loads(row["config"])) != profile:
            raise ValueError("Indexed attempt settings disagree with their stored profile")
        if job and row["method"] not in job["methods"]:
            raise ValueError("Indexed method is absent from its batch journal")
        scores = json.loads(row["scores"])
        if job and row["origin"] == "manifest":
            located.add((key, row["run_id"], row["method"]))
        verified = bool(row.get("config_verified", row["origin"] == "manifest"))
        attempts.append(dict(series=series, dataset=key[0], split=key[1], qid=key[2],
            method=row["method"], backend=cfg.get("retrieval_backend", "pool"), model=cfg["model"],
            settings=profile, attempt_id=row["id"], run_uid=row["run_uid"], run_id=row["run_id"],
            attempt_uid=row.get("attempt_uid"),
            source_kind="batch_job" if job else "historical", manifest=row["source_path"],
            started_at=row.get("started_at"), journal=job["journal"] if job else None,
            journal_order=job["journal_order"] if job else None, origin=row["origin"],
            config_verified=verified, answer=row["answer"], **scores))
    for job in journal:
        key = job["dataset"], job["split"], job["qid"]
        for method in job["methods"]:
            if (key, job["run_id"], method) in located:
                continue
            pending = job["status"] == "running"
            result = {"status": "not_run" if pending else "error", "answer": "",
                      "error": "MissingArtifactError: Journaled attempt has no imported method manifest"}
            scores = evaluate_methods(frame[key], {method: result})[method]
            attempts.append(dict(series=series, dataset=key[0], split=key[1], qid=key[2], method=method,
                backend=cfg.get("retrieval_backend", "pool"), model=cfg["model"], settings=profile,
                attempt_id="journal_" + _json_hash([job["journal"], job["journal_order"], method]),
                run_uid=None, run_id=job["run_id"], source_kind="batch_job_missing_artifact",
                manifest=job["manifest"], started_at=job.get("started_at"), journal=job["journal"],
                journal_order=job["journal_order"], journal_status=job["status"], origin="journal",
                config_verified=True, answer="", **scores))
    def first_key(row):
        # Earlier history precedes new journal jobs; neither order uses outcomes.
        return (row["source_kind"] != "historical", _timestamp(row.get("started_at")) or cutoff,
                row.get("journal_order") or 0, row["manifest"], str(row.get("attempt_uid") or row["attempt_id"]))
    first = {}
    for row in sorted(attempts, key=first_key):
        if row["config_verified"] and row["outcome"] not in NO_GENERATION:
            first.setdefault((row["dataset"], row["split"], row["qid"], row["method"]), row)
    first_rows, coverage = [], []
    methods = ("direct", "std_rag", "agentic_rag", "search_o1")
    for group in selected["groups"]:
        for method in methods:
            unattempted, historical = [], 0
            for qid in group["ids"]:
                key = group["dataset"], group["split"], qid
                row = first.get((*key, method))
                if row is None:
                    unattempted.append(qid)
                    scores = evaluate_methods(frame[key], {method: {"status":"not_run", "answer":""}})[method]
                    row = dict(series=series, dataset=key[0], split=key[1], qid=qid, method=method,
                        backend=cfg.get("retrieval_backend", "pool"), model=cfg["model"], settings=profile,
                        attempt_id=None, source_kind="not_run", **scores)
                historical += row["source_kind"] == "historical"
                first_rows.append(row)
            coverage.append(dict(dataset=group["dataset"], split=group["split"], method=method,
                planned=len(group["ids"]), recorded=len(group["ids"])-len(unattempted),
                historical_first=historical, not_run=unattempted))
    status_path = directory / "status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
    if (status.get("series", series) != series or status.get("profile_sha256", profile) != profile
            or status.get("plan_sha256", digest) != digest):
        raise ValueError("Batch status belongs to a different frozen profile/plan")
    quota_selection = []
    for group in status.get("groups", []):
        if (group["dataset"], group["split"]) not in groups_seen:
            raise ValueError("Batch quota status contains an unplanned split")
        for question in group.get("complete", []) + group.get("partial", []):
            if (group["dataset"], group["split"], question["qid"]) not in frame:
                raise ValueError("Batch quota status contains an unplanned question")
            for method, item in question["methods"].items():
                if method not in methods:
                    raise ValueError("Batch quota status contains an unplanned method")
                quota_selection.append(dict(dataset=group["dataset"], split=group["split"], qid=question["qid"],
                                            method=method, **item))
    summaries, paired = aggregate(first_rows)
    return {"mode":"batch_first_attempts", "batch_series":series, "series":series,
        "batch_plan_sha256":digest, "profile_sha256":profile,
        "plan_id":source_plan["plan_id"] if source_plan else "catalog_"+selected["catalog_sha256"][:16],
        "primary_backend":cfg.get("retrieval_backend", "pool"), "selection":selected,
        "first_attempt_rule":"First recorded attempt per question/method under this profile and sample scope, regardless of correctness or valid_final. Earlier compatible history is labelled separately; unverified log retries are excluded from primary scores.",
        "attempts":attempts, "first_attempts":first_rows, "groups":summaries, "paired":paired,
        "coverage":coverage, "quota_selection_not_used_for_accuracy":quota_selection,
        "source_counts":dict(Counter(row["source_kind"] for row in attempts)),
        "batch_status":status.get("status", "unknown"), "warnings":warnings,
        "sources":{"plan":str(plan_path), "plan_file_sha256":hashlib.sha256(plan_path.read_bytes()).hexdigest(),
                   "status":str(status_path) if status_path.is_file() else None,
                   "database":str(db_path) if db_path and db_path.is_file() else None,
                   "database_import":"In-memory snapshot only; source database and artifacts unchanged."}}


def render_report(report):
    lines = ["# Benchmark evaluation", "",
             "Each row covers one run series, split, configuration and method. Scores range from 0 to 1. "
             "Model attempts with a missing answer score zero. Execution failures and unavailable grades "
             "have no score. The denominator accompanies each mean. Direct backoff uses the same question and run.",
             "", "| Series | Dataset / split | Backend | Settings | Method | Attempts | Missing / invalid / budget | Execution errors | Direct used | Raw score (n) | With backoff (n) |",
             "|---|---|---|---|---|---:|---:|---:|---:|---|---|"]
    if report.get("mode") == "batch_first_attempts":
        lines = [line.replace("| Attempts |", "| Planned slots |") for line in lines]
        lines.insert(2, report["first_attempt_rule"] + " Retry successes and quota-selected answers do not replace first attempts. "
                     "The table registers the entire frozen frame, including unattempted slots; scores use the shown scored denominator. "
                     "The JSON retains every attempt, historical source, and unattempted ID.")
    def metrics(view):
        return ", ".join(f"{k} {v['mean']:.3f} ({v['n']})" if v["n"] else f"{k} — (0)" for k,v in view.items())
    for row in report["groups"]:
        counts = row["outcomes"]
        missing = sum(counts.get(k, 0) for k in ("missing_answer","invalid_choice","budget_exhausted"))
        lines.append(f"| {row['series']} | {row['dataset']} / {row['split']} | {row['backend']} | {row['settings']} | {row['method']} | {row['registered']} | {missing} | {counts.get('execution_error', 0)} | {row['used_direct']} | {metrics(row['raw'])} | {metrics(row['backoff'])} |")
    lines += ["", "The companion JSON contains individual outcomes and paired raw-score differences "
              "with 95% question-bootstrap intervals (2,000 draws). Historical candidate series are descriptive."]
    if "coverage" in report:
        lines += ["", "## Batch frame" if report.get("mode") == "batch_first_attempts" else "## Frozen sample", "",
                  f"Plan `{report['plan_id']}`, series `{report['series']}`, primary backend `{report['primary_backend']}`.",
                  "", "| Dataset / split | Method | Planned | Attempted | Outstanding |", "|---|---|---:|---:|---:|"]
        for row in report["coverage"]:
            lines.append(f"| {row['dataset']} / {row['split']} | {row['method']} | {row['planned']} | {row['recorded']} | {len(row['not_run'])} |")
    if report["warnings"]:
        lines += ["", "## Log discrepancies", ""] + [f"- {w}" for w in report["warnings"]]
    return "\n".join(lines) + "\n"


def add_parser(sub):
    p = sub.add_parser("evaluate", help="Grade saved attempts and report raw and Direct-backoff scores.")
    p.add_argument("--runs-root", type=Path, default=Path("tests/_runs"))
    scope = p.add_mutually_exclusive_group()
    scope.add_argument("--run-id", help="Restrict evaluation to one exact run ID.")
    scope.add_argument("--batch-series", help="Evaluate a batch journal with first-attempt scoring, retaining retries and missing slots.")
    p.add_argument("--batch-root", type=Path, default=Path("tests/_batches"))
    p.add_argument("--database", type=Path, default=Path("tests/_db/benchmark_results.db"))
    p.add_argument("--sample-plan", type=Path, help="Frozen coverage for --run-id, or an explicit sample identity check for --batch-series (normally loaded from the batch plan).")
    p.add_argument("--benchmarks-root", type=Path, help="Benchmark catalog used to verify the sample plan.")
    p.add_argument("--output", required=True, type=Path, help="JSON report, with Markdown alongside.")
    p.set_defaults(func=run_evaluation)


def run_evaluation(args):
    if args.output.suffix != ".json":
        raise SystemExit("--output must name a .json report.")
    if getattr(args, "batch_series", None):
        report = evaluate_batch(args.runs_root, args.batch_series, batch_root=args.batch_root,
                                database=args.database, benchmarks_root=args.benchmarks_root,
                                sample_plan=args.sample_plan)
    else:
        if args.run_id and (args.batch_root / args.run_id / "plan.json").is_file() and not any(
                args.runs_root.glob(f"*/{args.run_id}/manifest.json")):
            raise SystemExit("This name identifies a batch. Use --batch-series instead of --run-id.")
        from .sample import load_sample_plan
        plan = load_sample_plan(args.sample_plan, root=args.benchmarks_root) if args.sample_plan else None
        report = evaluate_archive(args.runs_root, args.run_id, plan)
    write_json(args.output, report)
    write_text(args.output.with_suffix(".md"), render_report(report))
    print(f"{len(report['attempts'])} method attempts: {args.output}")
    return 0

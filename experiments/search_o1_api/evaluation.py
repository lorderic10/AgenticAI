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
from .records import atomic_write_text, write_json

METRICS = {
    "short_answer": ("em", "f1"),
    "multiple_choice": ("choice_accuracy",),
    "math": ("math_equiv",),
    "code_generation": ("public_pass_at_1",),
}
NO_GENERATION = {"dry_run", "not_applicable", "not_run"}
LEGACY_METHODS = ("direct", "std_rag", "agentic_rag", "search_o1")
SUPPORTED_METHODS = (*LEGACY_METHODS, "search_o1_raw")


def _role_usage(connection, *, attempt_id=None):
    """Aggregate logged usage without loading stored prompts or model outputs."""
    by_attempt = defaultdict(dict)
    provider = "COALESCE(json_extract(usage_json,'$.estimated'),0)=0"
    input_known = "(json_type(usage_json,'$.prompt_tokens')='integer' OR json_type(usage_json,'$.input_tokens')='integer')"
    output_known = "(json_type(usage_json,'$.completion_tokens')='integer' OR json_type(usage_json,'$.output_tokens')='integer')"
    total_known = f"(json_type(usage_json,'$.total_tokens')='integer' OR ({input_known} AND {output_known}))"
    provider_sql = ",".join(
        f"sum(CASE WHEN {provider} AND {condition} THEN {column} END) AS provider_{column},"
        f"sum(CASE WHEN {provider} AND {condition} THEN 1 ELSE 0 END) AS provider_{label}_known_calls"
        for column, condition, label in (("input_tokens",input_known,"input"),
            ("output_tokens",output_known,"output"),("total_tokens",total_known,"total")))
    for row in connection.execute(
        "SELECT attempt_id,CASE WHEN COALESCE(role,'main') IN ('main','refiner') "
        "THEN COALESCE(role,'main') ELSE 'other' END AS role,count(*) AS calls,"
        "sum(input_tokens) AS input_tokens,sum(output_tokens) AS output_tokens,sum(total_tokens) AS total_tokens,"
        "count(input_tokens) AS input_known_calls,count(output_tokens) AS output_known_calls,"
        "sum(CASE WHEN error_type IS NULL AND length(output)>0 THEN 1 ELSE 0 END) AS completed_calls,"
        "sum(CASE WHEN json_extract(usage_json,'$.estimated')=1 THEN 1 ELSE 0 END) AS estimated_calls,"
        "sum(CASE WHEN json_extract(usage_json,'$.__transport_attempts')>=1 "
        "THEN CAST(json_extract(usage_json,'$.__transport_attempts') AS INTEGER)-1 END) AS transport_replays_reported,"
        "sum(CASE WHEN json_extract(usage_json,'$.__transport_attempts')>=1 THEN 1 ELSE 0 END) AS transport_attempt_metadata_calls,"
        + provider_sql + " "
        "FROM calls " + ("WHERE attempt_id=? " if attempt_id is not None else "") +
        "GROUP BY attempt_id,CASE WHEN COALESCE(role,'main') IN ('main','refiner') "
        "THEN COALESCE(role,'main') ELSE 'other' END",
        (attempt_id,) if attempt_id is not None else ()):
        values = dict(row)
        attempt, role = values.pop("attempt_id"), values.pop("role")
        by_attempt[attempt][role] = values
    return by_attempt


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
        grading_input = None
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
            grading_input = _json_hash({"answer":answer,"test_cases":record["test_cases"],
                                        "fn_name":record["metadata"].get("fn_name")})
            previous = result.get("evaluation") or {}
            cached = previous.get("code_tests")
            if (previous.get("code_grading_input_sha256") == grading_input and isinstance(cached,dict)
                    and "public_pass_at_1" in cached):
                details = cached
            else:
                from .code_eval import grade_code
                details = grade_code(answer, record["test_cases"], fn_name=record["metadata"].get("fn_name"))
            raw = {"public_pass_at_1": details["public_pass_at_1"]}
        elif outcome == "answered":
            scored = score_answer(answer, record["gold_answers"], task_type=task, choices=record["choices"])
            raw = {m: scored["em" if m == "choice_accuracy" else m] for m in metrics}
        scores[method] = {"status": status, "outcome": outcome, "raw": raw,
                          "backoff": raw, "backoff_source": "self" if any(v is not None for v in raw.values()) else None,
                          "error_type": error_type, "code_tests": details}
        if grading_input is not None:
            scores[method]["code_grading_input_sha256"] = grading_input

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
    from .archive_paths import is_archived, iter_manifests
    if plan and not series:
        raise ValueError("A frozen sample needs one --run-id for its coverage report.")
    rows, warnings = [], []
    assigned = {(e["dataset"], e["split"], q["id"]): q["record_sha256"]
                for e in (plan or {}).get("benchmarks", []) for q in e["questions"]}
    for path in iter_manifests(root, include_archived=bool(series) or is_archived(root)):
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
                             manifest=str(path.relative_to(root)), archived=is_archived(path), **s))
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


def _campaign_journals(directory, frozen, profile):
    """Authorize prospective supplemental journals without changing the main plan."""
    path = directory / "campaign.json"
    sources = [{"directory":directory, "series":frozen["series"], "digest":frozen["sha256"], "wave":0}]
    if not path.is_file():
        return sources, None
    raw = path.read_bytes()
    campaign = json.loads(raw)
    created = _timestamp(campaign.get("created_at"))
    if (campaign.get("schema_version") != 1 or campaign.get("main_series") != frozen["series"] or
            campaign.get("parent_plan_sha256") != frozen["sha256"] or campaign.get("profile_sha256") != profile or created is None):
        raise ValueError("Campaign belongs to another main plan/profile")
    entries = campaign.get("supplement_series", [])
    if not isinstance(entries, list) or len(entries) > 2:
        raise ValueError("Campaign permits at most two registered supplemental waves")
    seen = {frozen["series"]}
    for wave, entry in enumerate(entries, start=1):
        series, registered = entry["series"], _timestamp(entry.get("registered_at"))
        if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", series) or series in seen or registered is None or registered < created
                or isinstance(entry.get("wave"), bool) or entry.get("wave") != wave):
            raise ValueError("Invalid or nonprospective supplemental registration")
        seen.add(series)
        child_dir = directory.parent / series
        child = json.loads((child_dir / "plan.json").read_text(encoding="utf-8"))
        digest = _json_hash({key:child[key] for key in ("profile_sha256","selection","target_per_split","max_attempts_per_method")})
        if (child.get("series") != series or child.get("sha256") != digest or entry.get("plan_sha256") != digest or
                child["profile_sha256"] != profile or child["selection"] != frozen["selection"] or
                child["target_per_split"] != frozen["target_per_split"] or child["max_attempts_per_method"] != 1):
            raise ValueError("Supplemental plan differs from the frozen main frame/profile/carry-in")
        from .database import profile_fingerprint
        if profile_fingerprint(child["run_settings"]) != profile:
            raise ValueError("Supplemental inference settings differ from the main profile")
        classifications, proofs = {}, {}
        if entry.get("slots_file"):
            slots = json.loads(Path(entry["slots_file"]).read_text(encoding="utf-8"))
            if _json_hash(slots) != entry.get("slots_sha256"):
                raise ValueError("Registered supplemental slots changed")
            for slot in slots:
                key = slot["dataset"],slot["split"],slot["qid"],slot["method"]
                classification = slot.get("classification")
                if key in classifications or classification not in {None,"retryable_technical","stochastic_nonfinal","stochastic_missing_boxed","repaired_yahoo_parser","query_cache_now_available","iterative_query_cache_now_available","interrupted_after_model_call"}:
                    raise ValueError("Invalid supplemental slot classification")
                classifications[key] = classification
                proof_key = {"repaired_yahoo_parser":"parser_repair_proof", "query_cache_now_available":"query_cache_proof",
                             "iterative_query_cache_now_available":"iterative_retrieval_proof",
                             "interrupted_after_model_call":"interrupted_call_proof",
                             "stochastic_missing_boxed":"missing_boxed_proof",
                             "stochastic_nonfinal":"stochastic_proof"}.get(classification)
                proof = slot.get(proof_key) if proof_key else None
                if classification == "interrupted_after_model_call" and not isinstance(proof, dict):
                    raise ValueError("Missing registered interrupted-call proof")
                if isinstance(proof, dict):
                    safe = {"kind":classification,"proof_sha256":_json_hash(proof),
                            "slots_file":entry["slots_file"],"slots_sha256":entry["slots_sha256"]}
                    query_sha = proof.get("query_sha256") or proof.get("query_sha")
                    if isinstance(query_sha,str) and re.fullmatch(r"[0-9a-f]{64}",query_sha):
                        safe["query_sha256"] = query_sha
                    proofs[key] = safe
        sources.append({"directory":child_dir,"series":series,"digest":digest,"wave":entry.get("wave"),
                        "registered_at":registered,"slot_classifications":classifications,
                        "slot_proofs":proofs,
                        "slot_mask_present":bool(entry.get("slots_file"))})
    return sources, {"file":str(path),"sha256":hashlib.sha256(raw).hexdigest(),
                     "status":campaign.get("status"),"supplement_series":campaign.get("supplement_series", [])}


def _interrupted_usage(proof):
    """Keep returned provider tokens separate from unknown whole-attempt totals."""
    roles = {}
    for role, observed in proof["role_usage"].items():
        count = observed["calls"]
        transport = [call["transport_attempts"] for call in proof["calls"]
                     if call["role"] == role and call["transport_attempts"] is not None]
        part = dict(calls=count, completed_calls=count, estimated_calls=0,
                    transport_attempt_metadata_calls=len(transport),
                    transport_replays_reported=sum(n - 1 for n in transport) if transport else None)
        for label in ("input", "output", "total"):
            part[label + "_tokens"] = None
            part["provider_" + label + "_tokens"] = observed[label + "_tokens"]
            part["provider_" + label + "_known_calls"] = count
        roles[role] = part
    return dict(answer=None, usage_status="partial_observed_provider_usage", provider_usage_complete=False,
                role_usage=roles, refiner_calls=roles.get("refiner", {}).get("calls", 0),
                completed_refiner_calls=roles.get("refiner", {}).get("completed_calls", 0),
                interrupted_call_proof=proof, interrupted_call_proof_sha256=_json_hash(proof))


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
    from .database import profile_fingerprint, settings_profile
    from .sample import load_sample_plan, resolve_provenance_path, compatible_source_plan_shas
    from .archive_paths import question_relative_path, resolve_artifact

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
        for record in (load_questions(key[0], split=key[1], ids=group["ids"], root=bench_root) if group["ids"] else []):
            frame[(*key, record["id"])] = record
    source_plan = selected.get("sample_plan")
    sample = None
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
    methods = tuple(selected.get("methods") or ((sample or {}).get("scope") or {}).get("methods") or LEGACY_METHODS)
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(SUPPORTED_METHODS):
        raise ValueError("Invalid batch evaluation methods")
    if sample and set(methods) != set(sample["scope"]["methods"]):
        raise ValueError("Batch methods disagree with their frozen sample")
    allowed_samples = {}
    for group in selected["groups"]:
        for qid in group["ids"]:
            key = group["dataset"], group["split"], qid
            fingerprint = record_fingerprint(frame[key])
            if group.get("record_sha256", {}).get(qid, fingerprint) != fingerprint:
                raise ValueError("Batch question record changed since selection")
            allowed = compatible_source_plan_shas(sample, *key, record_sha256=fingerprint) if sample else [None]
            declared = group.get("accepted_sample_plan_shas", {}).get(qid)
            if declared is not None and set(declared) != set(allowed):
                raise ValueError("Batch sample lineage disagrees with its frozen sample")
            allowed_samples[key] = allowed
    journal, jobs = [], {}
    journal_sources, campaign = _campaign_journals(directory, frozen, profile)
    journal_paths = [(path, source) for source in journal_sources
                     for path in sorted((source["directory"] / "workers").glob("*.json"))]
    for path, journal_source in journal_paths:
        worker = json.loads(path.read_text(encoding="utf-8"))
        if (worker["dataset"], worker["split"]) not in groups_seen:
            raise ValueError("Worker journal is outside the frozen batch scope")
        if worker.get("plan_sha256", journal_source["digest"]) != journal_source["digest"]:
            raise ValueError("Worker journal belongs to another batch plan")
        for number, job in enumerate(worker["attempts"]):
            key = worker["dataset"], worker["split"], job["qid"]
            if key not in frame or len(set(job["methods"])) != len(job["methods"]) or any(
                    method not in methods for method in job["methods"]):
                raise ValueError("Worker attempt is outside the frozen batch scope")
            if (key, job["run_id"]) in jobs:
                raise ValueError("Duplicate batch journal attempt")
            if journal_source.get("registered_at") is not None:
                started = _timestamp(job.get("started_at"))
                if started is None or started < journal_source["registered_at"]:
                    raise ValueError("Supplemental job predates its campaign registration")
            if journal_source.get("slot_mask_present") and any(
                    (*key,method) not in journal_source["slot_classifications"] for method in job["methods"]):
                raise ValueError("Supplemental job is outside its registered slot mask")
            relative_journal = str(path.relative_to(journal_source["directory"]))
            item = {**job, "dataset": key[0], "split": key[1],
                    "journal":relative_journal if journal_source["wave"] == 0 else journal_source["series"] + "/" + relative_journal,
                    "journal_order": number, "journal_series":journal_source["series"], "supplement_wave":journal_source["wave"]}
            item["supplement_classifications"] = {method:journal_source.get("slot_classifications",{}).get((*key,method))
                                                   for method in job["methods"]}
            item["supplement_proofs"] = {method:journal_source.get("slot_proofs",{}).get((*key,method))
                                          for method in job["methods"]}
            jobs[key, job["run_id"]] = item
            journal.append(item)
            saved = Path(job["manifest"])
            try:
                manifest_path = resolve_artifact(saved, root)
            except FileNotFoundError:
                try:
                    manifest_path = resolve_provenance_path(saved)
                except FileNotFoundError:
                    manifest_path = root / question_relative_path(*key) / job["run_id"] / "manifest.json"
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
    from .batch import _attempted_methods, _snapshot
    db_path = Path(database).resolve() if database is not None else None
    slot_count = len(frame) * len(methods)
    connection = _snapshot(db_path or directory / ".no-saved-database.sqlite", root, force_disk=slot_count > 500)
    snapshot_info = dict(connection.storage_info)
    try:
        imported = connection.import_report
        warnings.extend(imported["warnings"])
        carry_rows = []
        if selected.get("carry_in"):
            from .batch import _read_carry, _carry_rows
            envelope = selected["carry_in"]
            verified = _read_carry(Path(envelope["file"]), profile, selected)
            if {k: v for k, v in verified.items() if k != "file"} != {k: v for k, v in envelope.items() if k != "file"}:
                raise ValueError("Frozen carry-in differs from its fingerprinted source")
            carry_rows = _carry_rows(connection, selected, profile, settings_profile(cfg))
        carry_by_uid = {row["attempt_uid"]: row for row in carry_rows}
        columns = ("id,attempt_uid,run_uid,run_id,dataset,split,qid,method,valid_final,source_path,status,origin,"
                   "config_verified,profile_sha256,inherited_profile_sha256,sample_plan_sha256,started_at,archived,"
                   "answer,input_tokens,output_tokens,total_tokens,calls,usage_status,scores")
        stored_by_uid = {row["attempt_uid"]: dict(row) for row in connection.execute(
            f"SELECT {columns} FROM benchmark_results_all WHERE "
            "(profile_sha256=? OR (config_verified=0 AND inherited_profile_sha256=?))", (profile, profile))}
        for uid in carry_by_uid:
            if uid not in stored_by_uid:
                row = connection.execute(f"SELECT {columns} FROM benchmark_results_all WHERE attempt_uid=?", (uid,)).fetchone()
                if row is None:
                    raise ValueError("Named carry-in attempt is missing")
                stored_by_uid[uid] = dict(row)
        stored = list(stored_by_uid.values())
        run_info = {}
        # A question snapshot/config is loaded once per run, rather than once
        # per method; correlated ext_calls/tool-event JSON is not requested.
        for uid in {row["run_uid"] for row in stored}:
            row = connection.execute("SELECT record_json,config_json FROM runs WHERE id=?", (uid,)).fetchone()
            run_info[uid] = (json.loads(row[0]), json.loads(row[1]))
        role_usage = _role_usage(connection)
        from .evidence_cohorts import pair_call_checks
        evidence_call_checks = pair_call_checks(connection,stored,role_usage) if set(("search_o1","search_o1_raw")) <= set(methods) else {}
        from .retrieval_observations import collect_web_observations, unknown_web_observations
        web_observations = collect_web_observations(connection)
        source_ordinals = {}
        for row in carry_rows:
            earlier = list(connection.execute(
                "SELECT attempt_uid FROM benchmark_results_all WHERE config_verified=1 "
                "AND profile_sha256=? AND sample_plan_sha256 IS ? AND dataset=? AND split=? AND qid=? AND method=? "
                "ORDER BY started_at,id", (row["source_profile_sha256"], row.get("sample_plan_sha256"),
                    row["dataset"], row["split"], row["qid"], row["method"])))
            ids = [entry[0] for entry in earlier]
            source_ordinals[row["attempt_uid"]] = (ids.index(row["attempt_uid"]) + 1, ids[0]) if row["attempt_uid"] in ids else (None, None)
    finally:
        connection.close()
    attempts, located = [], set()
    for row in stored:
        key = row["dataset"], row["split"], row["qid"]
        if key not in frame or row["method"] not in methods:
            continue
        carry = carry_by_uid.get(row["attempt_uid"])
        if not carry and row["sample_plan_sha256"] not in allowed_samples[key]:
            continue
        job = jobs.get((key, row["run_id"]))
        started = _timestamp(row.get("started_at"))
        if not carry and not job and (started is None or started > cutoff):
            continue
        record, source_config = run_info[row["run_uid"]]
        if record_fingerprint(record) != record_fingerprint(frame[key]):
            raise ValueError("Indexed attempt uses a different version of the selected question")
        source_profile = carry["source_profile_sha256"] if carry else profile
        if profile_fingerprint(source_config) != source_profile:
            raise ValueError("Indexed attempt settings disagree with their stored profile")
        if job and row["method"] not in job["methods"]:
            raise ValueError("Indexed method is absent from its batch journal")
        scores = json.loads(row["scores"])
        if job and row["origin"] == "manifest":
            located.add((key, row["run_id"], row["method"]))
        verified = bool(row.get("config_verified", row["origin"] == "manifest"))
        usage = role_usage.get(row["attempt_uid"], {})
        if usage:
            usage = dict(usage)
            for role in ("main", "refiner", "other"):
                usage.setdefault(role, {"calls":0, "input_tokens":0, "output_tokens":0, "total_tokens":0,
                    "input_known_calls":0, "output_known_calls":0, "completed_calls":0, "estimated_calls":0,
                    "provider_input_tokens":0,"provider_output_tokens":0,"provider_total_tokens":0,
                    "provider_input_known_calls":0,"provider_output_known_calls":0,"provider_total_known_calls":0,
                    "transport_replays_reported":0,"transport_attempt_metadata_calls":0})
        refiner = usage.get("refiner", {})
        attempts.append(dict(series=series, dataset=key[0], split=key[1], qid=key[2],
            method=row["method"], backend=cfg.get("retrieval_backend", "pool"), model=cfg["model"],
            settings=profile, attempt_id=row["id"], run_uid=row["run_uid"], run_id=row["run_id"],
            attempt_uid=row.get("attempt_uid"),
            source_kind="explicit_carry_in" if carry else "batch_job" if job else "historical", manifest=row["source_path"],
            archived=bool(row["archived"]),
            started_at=row.get("started_at"), journal=job["journal"] if job else None,
            journal_order=job["journal_order"] if job else None, origin=row["origin"],
            journal_series=job["journal_series"] if job else None, supplement_wave=job["supplement_wave"] if job else None,
            supplement_classification=job["supplement_classifications"].get(row["method"]) if job else None,
            supplement_proof=job["supplement_proofs"].get(row["method"]) if job else None,
            config_verified=verified, answer=row["answer"], valid_final=bool(row["valid_final"]),
            source_profile_sha256=source_profile, source_sample_plan_sha256=row["sample_plan_sha256"],
            source_settings=source_config, sample_provenance="selected_plan" if row["sample_plan_sha256"] == sample_sha else "plan_lineage",
            setting_differences=(carry or {}).get("setting_differences", {}),
            snippet_fallback_count=(carry or {}).get("snippet_fallback_count"),
            source_attempt_ordinal=source_ordinals.get(row["attempt_uid"], (None, None))[0],
            source_first_attempt_uid=source_ordinals.get(row["attempt_uid"], (None, None))[1],
            input_tokens=row["input_tokens"], output_tokens=row["output_tokens"], total_tokens=row["total_tokens"],
            usage_status=row["usage_status"], calls=row["calls"], role_usage=usage,
            provider_usage_complete=bool(usage) and all(part["calls"] == part["provider_input_known_calls"] ==
                part["provider_output_known_calls"] == part["provider_total_known_calls"] for part in usage.values()),
            refiner_calls=refiner.get("calls", 0), completed_refiner_calls=refiner.get("completed_calls", 0),
            estimated_usage_calls=sum(part["estimated_calls"] for part in usage.values()), **scores))
        attempts[-1]["web_observations"] = web_observations.get(row["attempt_uid"], unknown_web_observations())
    interrupted_selections = []
    from .complete_series import _interrupted_call_proof
    indexed_attempts = {(row["dataset"], row["split"], row["qid"], row["run_id"], row["method"]) for row in attempts}
    for job in journal:
        key = job["dataset"], job["split"], job["qid"]
        reached = _attempted_methods(job, root)
        if len(reached) < len(job["methods"]):
            interrupted_selections.append(dict(dataset=key[0], split=key[1], qid=key[2],
                run_id=job["run_id"], journal=job["journal"], journal_order=job["journal_order"],
                requested=job["methods"], attempted_or_in_flight=reached, unstarted=job["methods"][len(reached):]))
        for method in reached:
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
                journal_series=job["journal_series"], supplement_wave=job["supplement_wave"],
                supplement_classification=job["supplement_classifications"].get(method),
                supplement_proof=job["supplement_proofs"].get(method),
                config_verified=True, answer="", valid_final=False,
                source_profile_sha256=profile, input_tokens=None, output_tokens=None, total_tokens=None,
                usage_status="unavailable", role_usage={}, refiner_calls=0, completed_refiner_calls=0,
                estimated_usage_calls=0, **scores))
            if job["status"] == "interrupted" and (*key, job["run_id"], method) not in indexed_attempts:
                proof = _interrupted_call_proof(job, frozen)
                if proof and proof["method"] == method and proof["usage_scope"] == "recorded_returned_calls_only":
                    attempts[-1].update(_interrupted_usage(proof))
    def first_key(row):
        # Ordering uses recorded time/identity, never correctness or validity.
        return (_timestamp(row.get("started_at")) or cutoff,
                row.get("journal_order") or 0, row["manifest"], str(row.get("attempt_uid") or row["attempt_id"]))
    first = {}
    for row in sorted(attempts, key=first_key):
        if row["source_kind"] != "explicit_carry_in" and row["config_verified"] and row["outcome"] not in NO_GENERATION:
            first.setdefault((row["dataset"], row["split"], row["qid"], row["method"]), row)
    def empty_row(key, method):
        scores = evaluate_methods(frame[key], {method: {"status":"not_run", "answer":""}})[method]
        return dict(series=series, dataset=key[0], split=key[1], qid=key[2], method=method,
            backend=cfg.get("retrieval_backend", "pool"), model=cfg["model"], settings=profile,
            attempt_id=None, attempt_uid=None, source_kind="not_run", answer="", valid_final=False,
            config_verified=False, manifest=None, source_profile_sha256=None,
            input_tokens=None, output_tokens=None, total_tokens=None, usage_status="unavailable",
            role_usage={}, refiner_calls=0, completed_refiner_calls=0, estimated_usage_calls=0, **scores)
    first_rows, coverage = [], []
    for group in selected["groups"]:
        for method in methods:
            unattempted, historical = [], 0
            for qid in group["ids"]:
                key = group["dataset"], group["split"], qid
                row = first.get((*key, method))
                if row is None:
                    unattempted.append(qid)
                    row = empty_row(key, method)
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
    from .evaluation_report import build_result_views
    result_views = build_result_views(frame=frame, groups=selected["groups"], methods=methods, attempts=attempts,
        first_rows=first_rows, profile=profile, cfg=cfg, empty_row=empty_row, order_key=first_key,
        aggregate=aggregate, interval=_paired_interval)
    if set(("search_o1","search_o1_raw")) <= set(methods):
        from .evidence_cohorts import evidence_cohorts
        result_views["refiner_evidence_cohorts"] = evidence_cohorts({
            "new_first_attempts":result_views["new_first_attempts"],
            "selected_first_valid":result_views["result_grid"]},frame,evidence_call_checks,root)
    return {"mode":"batch_first_attempts", "batch_series":series, "series":series, "methods":list(methods),
        "evaluated_at":datetime.now(timezone.utc).isoformat(),
        "batch_plan_sha256":digest, "profile_sha256":profile,
        "plan_id":source_plan["plan_id"] if source_plan else "catalog_"+selected["catalog_sha256"][:16],
        "primary_backend":cfg.get("retrieval_backend", "pool"), "selection":selected,
        "first_attempt_rule":"First recorded attempt per question/method under this target profile and compatible sample lineage, regardless of correctness or valid_final. Earlier compatible history is labelled separately; unverified log retries and retrospectively selected carry-ins are excluded from primary scores. New-series first attempts are also reported separately.",
        "attempts":attempts, "first_attempts":first_rows, "groups":summaries, "paired":paired,
        "coverage":coverage, "quota_selection_not_used_for_accuracy":quota_selection,
        "interrupted_selections":interrupted_selections,
        "source_counts":dict(Counter(row["source_kind"] for row in attempts)),
        "batch_status":status.get("status", "unknown"), "warnings":warnings,
        "campaign":campaign, "database_snapshot":snapshot_info,
        "supplement_classification_counts":dict(Counter(row.get("supplement_classification") or "unclassified"
            for row in attempts if row.get("supplement_wave") and row.get("attempt_uid"))),
        "web_observation_rule":"Only slim saved retrieval-event fields are projected. Counts are observed events, not reconstructed requests. "
            "Cache-read event policies do not identify the producing content policy; only explicit captured_search_policy values establish that tag. "
            "legacy-single-attempt and missing source tags remain unknown. Captured provider attempt histories are not counted as current requests.",
        "carry_in_summary":{"declared_slots":len((selected.get("carry_in") or {}).get("slots", [])),
                            "in_scope_validated":len(carry_rows)}, **result_views,
        "sources":{"plan":str(plan_path), "plan_file_sha256":hashlib.sha256(plan_path.read_bytes()).hexdigest(),
                   "status":str(status_path) if status_path.is_file() else None,
                   "database":str(db_path) if db_path and db_path.is_file() else None,
                   "database_import":("Temporary disk" if snapshot_info["storage"] == "disk" else "In-memory") +
                       " snapshot only; source database and artifacts unchanged."}}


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
        from .evaluation_report import matched_markdown
        lines[2:2] = matched_markdown(report) + ["", "## First attempts by method", ""]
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
    from .evaluation_report import extended_markdown
    lines += extended_markdown(report)
    return "\n".join(lines) + "\n"


def add_parser(sub):
    p = sub.add_parser("evaluate", help="Grade saved attempts and report raw and Direct-backoff scores.")
    p.add_argument("--runs-root", type=Path, default=Path("tests/_runs"))
    scope = p.add_mutually_exclusive_group()
    scope.add_argument("--run-id", help="Restrict evaluation to one exact run ID.")
    scope.add_argument("--batch-series", help="Evaluate a batch journal with first-attempt scoring, retaining retries and missing slots.")
    p.add_argument("--batch-root", type=Path, default=Path("tests/_batches"))
    p.add_argument("--database", type=Path, default=Path("tests/_db/benchmark_results.db"))
    p.add_argument("--export-db-grid", action="store_true", help="Explicitly import saved runs and persist the official selected batch grid in SQLite.")
    p.add_argument("--sample-plan", type=Path, help="Frozen coverage for --run-id, or an explicit sample identity check for --batch-series (normally loaded from the batch plan).")
    p.add_argument("--benchmarks-root", type=Path, help="Benchmark catalog used to verify the sample plan.")
    p.add_argument("--output", required=True, type=Path, help="JSON report, with Markdown alongside.")
    p.set_defaults(func=run_evaluation)


def run_evaluation(args):
    if args.output.suffix != ".json":
        raise SystemExit("--output must name a .json report.")
    if getattr(args,"export_db_grid",False) and not getattr(args,"batch_series",None):
        raise SystemExit("--export-db-grid requires --batch-series.")
    if getattr(args, "batch_series", None):
        # Match the monitor/supervisor lock from before the snapshot through
        # final JSON commit, so an older concurrent report cannot win a race.
        from .complete_series import _lock
        with _lock(Path(str(args.output) + ".publish.lock"), blocking=True):
            return _evaluate_and_write(args)
    return _evaluate_and_write(args)


def _evaluate_and_write(args):
    if getattr(args, "batch_series", None):
        report = evaluate_batch(args.runs_root, args.batch_series, batch_root=args.batch_root,
                                database=args.database, benchmarks_root=args.benchmarks_root,
                                sample_plan=args.sample_plan)
        if getattr(args,"export_db_grid",False):
            from .series_grid import persist_result_grid
            report["database_grid_export"] = persist_result_grid(report,database=args.database,runs_root=args.runs_root)
    else:
        from .archive_paths import iter_manifests
        if args.run_id and (args.batch_root / args.run_id / "plan.json").is_file() and not any(
                path.parent.name == args.run_id for path in iter_manifests(args.runs_root, include_archived=True)):
            raise SystemExit("This name identifies a batch. Use --batch-series instead of --run-id.")
        from .sample import load_sample_plan
        plan = load_sample_plan(args.sample_plan, root=args.benchmarks_root) if args.sample_plan else None
        report = evaluate_archive(args.runs_root, args.run_id, plan)
    if "result_grid" in report:
        from .evaluation_report import grid_csv
        grid_path = args.output.with_suffix(".results.csv")
        report["files"] = {"result_grid_csv": grid_path.name}
        atomic_write_text(grid_path, grid_csv(report))
    atomic_write_text(args.output.with_suffix(".md"), render_report(report))
    write_json(args.output, report)
    if "result_grid" in report:
        coverage = report["result_grid_coverage"]
        print(f"{coverage['slots']} planned slots; {coverage['valid_answers']} valid answers "
              f"({coverage['explicit_carry_in']} historical carry-ins): {args.output}")
    else:
        print(f"{len(report['attempts'])} method attempts: {args.output}")
    return 0

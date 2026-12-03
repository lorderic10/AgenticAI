"""Read-only evidence cohorts for the exact attempts selected by the evaluator.

Question/profile matching alone does not establish a refiner intervention.
Only existing artifacts are compared; no replay, model call or source write
occurs here. Public report data contain hashes/counts, never queries/documents.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean

from .ablation import compare_evidence
from .archive_paths import resolve_artifact
from .records import sha256_text


_METHODS = ("search_o1","search_o1_raw")
_METRIC = {"short_answer":"em","multiple_choice":"choice_accuracy",
           "math":"math_equiv","code_generation":"public_pass_at_1"}


def pair_call_checks(connection, stored, role_usage):
    """Project only first-prompt hashes and actual call-role counts from the snapshot."""
    connection.create_function("report_prompt_sha256",1,lambda text:sha256_text(text) if text else None)
    checks = {}
    for row in stored:
        if row["method"] not in _METHODS or row["origin"] != "manifest" or not row["config_verified"]:
            continue
        uid = row["attempt_uid"]
        first = connection.execute(
            "SELECT id,report_prompt_sha256(prompt) AS actual_sha256,"
            "json_extract(raw_json,'$.prompt_sha256') AS recorded_sha256 "
            "FROM calls WHERE attempt_id=? AND COALESCE(role,'main')='main' ORDER BY sequence_no LIMIT 1",(uid,)).fetchone()
        usage = role_usage.get(uid,{})
        main,refiner = usage.get("main",{}),usage.get("refiner",{})
        errors = bool(connection.execute("SELECT 1 FROM calls WHERE attempt_id=? AND error_type IS NOT NULL LIMIT 1",(uid,)).fetchone())
        order = connection.execute("SELECT MAX(CASE WHEN COALESCE(role,'main')='main' THEN sequence_no END),"
            "MAX(CASE WHEN role='refiner' AND error_type IS NULL AND length(output)>0 THEN sequence_no END) "
            "FROM calls WHERE attempt_id=?",(uid,)).fetchone()
        checks[uid] = {"initial_prompt_sha256":first["actual_sha256"] if first else None,
            "initial_main_call_id":first["id"] if first else None,
            "verified_initial_prompt":bool(first and first["actual_sha256"] and first["actual_sha256"] == first["recorded_sha256"]),
            "completed_main_calls":main.get("completed_calls",0),"refiner_calls":refiner.get("calls",0),
            "completed_refiner_calls":refiner.get("completed_calls",0),"call_errors":errors,
            "refiner_before_final_main":bool(order[0] is not None and order[1] is not None and order[1] < order[0])}
    return checks


def _signature(directory):
    paths = [directory.parent/"manifest.json",directory/"ablation.json",directory/"evidence.jsonl"]
    if not paths[-1].is_file():paths += sorted(directory.glob("q*.json"))
    return tuple((str(path),path.stat().st_size,path.stat().st_mtime_ns) for path in paths if path.is_file())


@lru_cache(maxsize=1024)
def _comparison(left, right, left_signature, right_signature):
    left,right = Path(left),Path(right)
    # Current explicit metadata is required for a definite no-retrieval claim.
    metadata = [json.loads((directory/"ablation.json").read_text()) for directory in (left,right)]
    comparison = compare_evidence(left,right)
    if _signature(left) != left_signature or _signature(right) != right_signature:
        raise ValueError("Evidence artifacts changed during comparison")
    safe = {key:comparison.get(key) for key in ("left_steps","right_steps","evidence_identical",
        "control_settings_known","control_settings_identical","question_identity_identical",
        "initial_prompt_identical","both_finished","refiner_intervention_verified","eligible_controlled_pair")}
    safe["comparison_sha256"] = hashlib.sha256(json.dumps(comparison,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    return safe,metadata


def _classify(left, right, checks, runs_root):
    for row in (left,right):
        call = checks.get(row.get("attempt_uid"),{})
        if (row.get("origin") != "manifest" or not row.get("config_verified") or
                row.get("outcome") in {"not_run","dry_run","not_applicable","execution_error"} or
                not call.get("verified_initial_prompt") or not call.get("completed_main_calls") or call.get("call_errors")):
            return "insufficient_data","no_verified_complete_model_trace",{}
    directories = [resolve_artifact(row["manifest"],runs_root).parent/row["method"] for row in (left,right)]
    comparison,metadata = _comparison(*(str(path) for path in directories),*(_signature(path) for path in directories))
    for row,meta in zip((left,right),metadata):
        identity = meta.get("question_identity") or {}
        if (meta.get("status") != row["status"] or
                meta.get("initial_prompt_sha256") != checks[row["attempt_uid"]]["initial_prompt_sha256"] or
                any(identity.get(name) != row[name] for name in ("dataset","split","qid"))):
            return "insufficient_data","metadata_not_bound_to_selected_attempt",comparison
    if not comparison["question_identity_identical"]:
        return "insufficient_data","question_identity_not_verified",comparison
    if comparison["left_steps"] == comparison["right_steps"] == 0:
        if (all(meta.get("search_requests") == meta.get("search_steps") == 0 for meta in metadata)
                and all(checks[row["attempt_uid"]]["refiner_calls"] == 0 for row in (left,right))):
            return "both_without_retrieval","no_requested_or_captured_search",comparison
        return "insufficient_data","search_attempt_without_complete_evidence",comparison
    if comparison["evidence_identical"] is False:
        return "different_paths_or_evidence","ordered_query_or_document_payload_differs",comparison
    if (comparison["eligible_controlled_pair"] and
            left.get("source_profile_sha256") == right.get("source_profile_sha256") and
            bool(left.get("source_profile_sha256")) and
            checks[left["attempt_uid"]]["refiner_before_final_main"] and
            checks[left["attempt_uid"]]["completed_refiner_calls"] >= comparison["left_steps"] and
            checks[right["attempt_uid"]]["refiner_calls"] == 0):
        return "controlled","same_controls_prompt_ordered_evidence_and_actual_refiner",comparison
    return "insufficient_data","controls_completion_or_actual_intervention_not_verified",comparison


def evidence_cohorts(views, frame, checks, runs_root):
    """Summarize fixed first-attempt/selected-answer pairs, without score-based selection."""
    groups,pairs = [],[]
    for view,rows in views.items():
        cells = {(row["dataset"],row["split"],row["qid"],row["method"]):row for row in rows if row["method"] in _METHODS}
        by_split = defaultdict(list)
        for key,record in sorted(frame.items()):
            selected = [cells.get((*key,method),{}) for method in _METHODS]
            try:
                cohort,reason,comparison = _classify(*selected,checks,runs_root)
            except (OSError,ValueError,TypeError,KeyError,IndexError):
                cohort,reason,comparison = "insufficient_data","evidence_unavailable_or_invalid",{}
            pair = {"view":view,"dataset":key[0],"split":key[1],"qid":key[2],"cohort":cohort,"reason":reason,
                "search_o1_attempt_uid":selected[0].get("attempt_uid"),"raw_attempt_uid":selected[1].get("attempt_uid"),
                **comparison}
            pairs.append(pair)
            by_split[key[:2]].append((record,selected,cohort))
        for (dataset,split),entries in sorted(by_split.items()):
            counts = Counter(cohort for _,_,cohort in entries)
            controlled = [(record,left,right) for record,(left,right),cohort in entries if cohort == "controlled"]
            metric = _METRIC[entries[0][0]["task_type"]]
            def differences(name, *, score=False):
                values = []
                for _,left,right in controlled:
                    if not score and not all(row.get("usage_status") == "recorded" and row.get("provider_usage_complete") is True
                            and row.get("estimated_usage_calls") == 0 for row in (left,right)):
                        continue
                    a,b = (row.get("raw",{}).get(name) if score else row.get(name) for row in (left,right))
                    if all(isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) for value in (a,b)):
                        values.append(a-b)
                return {"n":len(values),"mean_search_minus_raw":mean(values) if values else None}
            groups.append({"view":view,"dataset":dataset,"split":split,"questions":len(entries),
                **{name:counts[name] for name in ("controlled","both_without_retrieval","different_paths_or_evidence","insufficient_data")},
                "metric":metric,"score_difference":differences(metric,score=True),
                "input_difference":differences("input_tokens"),"output_difference":differences("output_tokens")})
    return {"groups":groups,"pairs":pairs,
        "rule":"Same question or profile alone does not establish identical evidence. Controlled pairs require identical ordered queries/top-k/full document payloads, controls and initial prompts, completed outputs and logged refiner use only in Search-o1. Selection follows the evaluator's fixed views and never correctness. Both-without-retrieval requires zero requested/captured searches and no refiner calls.",
        "limitations":"Differences are descriptive Search-o1 minus Raw, with separate known-value denominators; independent generations and refiner token expenditure preclude a causal claim. Selected-first-valid answers include availability/retry/carry-in selection. Missing or changing artifacts remain insufficient; queries/documents/prompts are omitted."}


def cohort_markdown(report):
    evidence = report.get("refiner_evidence_cohorts")
    if not evidence:return []
    lines = ["","## Refiner pairs by observed evidence","",evidence["rule"],"",evidence["limitations"],"",
        "First attempt = the evaluator's first recorded new-series attempt across authorized campaign journals; selected valid = conditional/descriptive chosen answer. Counts cover every planned question in each view.","",
        "| View | Benchmark / split | Controlled | Both no retrieval | Different paths/evidence | Insufficient | Score Δ (n) | Input Δ (n) | Output Δ (n) |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|"]
    def delta(value, *, percent=False):
        if not value["n"]:return "— (0)"
        average = value["mean_search_minus_raw"]
        return (f"{100*average:+.1f} pp" if percent else f"{average:+.1f}") + f" ({value['n']})"
    for row in evidence["groups"]:
        label = "First attempt" if row["view"] == "new_first_attempts" else "Selected valid"
        lines.append(f"| {label} | {row['dataset']} / {row['split']} | {row['controlled']} | {row['both_without_retrieval']} | "
            f"{row['different_paths_or_evidence']} | {row['insufficient_data']} | {row['metric']} {delta(row['score_difference'],percent=True)} | "
            f"{delta(row['input_difference'])} | {delta(row['output_difference'])} |")
    return lines

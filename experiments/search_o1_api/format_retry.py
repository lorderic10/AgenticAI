"""Read-only evidence for one fresh retry of terminal, unboxed prose.

This module never executes or schedules a retry and never changes old scores.
The caller supplies the campaign's existing one-off allocation check and must
register any allocation before inference. Eligibility uses format evidence,
not numeric scores, answer correctness or reference answers.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone

from .archive_paths import resolve_artifact
from .database import profile_fingerprint
from .prompting import extract_answer


def _sha(value):
    return hashlib.sha256(value if isinstance(value,bytes) else value.encode("utf-8")).hexdigest()


def _time(value):
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed
    except (ValueError,TypeError):
        return None


def missing_boxed_retry_proof(connection, cell, rows, journal, frozen, *, already_allocated):
    """Return hash-only evidence, or None; performs no writes or model/grader calls.

    ``cell`` is (dataset, split, qid, method). ``rows``/``journal`` are the same
    indexed rows and labelled jobs used by campaign observation. The index must
    be current. ``already_allocated`` must explicitly be False; unknown or
    previously reserved one-offs fail closed. Only two main-series jobs count.
    Labelled snippet fallbacks remain visible and are allowed; actual failed
    searches, model errors, partial manifests, cutoffs and tool-marker endings
    are excluded. Failed/recovered jobs can qualify only through their complete
    terminal manifest and the target method's own error-free trace. No equality
    of later evidence or reasoning paths is claimed.
    """
    try:
        return _proof(connection,tuple(cell),rows,journal,frozen,already_allocated)
    except (OSError,ValueError,TypeError,KeyError,IndexError,sqlite3.DatabaseError):
        return None


def _proof(connection, cell, rows, journal, frozen, allocated):
    if allocated is not False or len(cell) != 4 or cell[3] not in {"search_o1","search_o1_raw"}:
        return None
    selection = frozen["selection"]
    methods = selection.get("methods") or ["direct","std_rag","agentic_rag","search_o1"]
    if cell[3] not in methods or not any((g["dataset"],g["split"]) == cell[:2] and cell[2] in g["ids"] for g in selection["groups"]):
        return None
    profile = frozen["profile_sha256"]
    if frozen["run_settings"].get("dry_run") or profile_fingerprint(frozen["run_settings"]) != profile:
        return None
    jobs = [job for job in journal if job.get("journal_series") == frozen["series"]
            and (job["dataset"],job["split"],job["qid"]) == cell[:3] and cell[3] in job["methods"]]
    if (len(jobs) != 2 or len({job["run_id"] for job in jobs}) != 2 or
            any(job.get("status") not in {"finished","failed","recovered"} or _time(job.get("finished_at")) is None
                or not job["run_id"].startswith(frozen["series"] + "-") for job in jobs)):
        return None
    run_ids = {job["run_id"] for job in jobs}
    candidates = [row for row in rows if (row["dataset"],row["split"],row["qid"],row["method"]) == cell and row.get("run_id") in run_ids]
    if len(candidates) != 2 or len({row.get("attempt_uid") for row in candidates}) != 2:
        return None
    evidence = []
    for candidate in sorted(candidates,key=lambda row:(row.get("started_at") or "",row["attempt_uid"])):
        saved = connection.execute(
            "SELECT a.id AS attempt_uid,a.method,a.origin,a.config_verified,a.status,a.answer,a.outcome,"
            "r.run_id,r.profile_sha256,r.benchmark AS dataset,r.split,r.qid,r.task_type,r.source_path,r.config_json "
            "FROM method_attempts a JOIN runs r ON r.id=a.run_uid WHERE a.id=?",(candidate["attempt_uid"],)).fetchone()
        if saved is None:return None
        row = dict(saved)
        if ((row["dataset"],row["split"],row["qid"],row["method"]) != cell or row["run_id"] not in run_ids
                or row["origin"] != "manifest" or not row["config_verified"] or row["profile_sha256"] != profile
                or row["status"] != "missing_boxed" or row["outcome"] != "missing_answer" or row["answer"].strip()
                or row["task_type"] not in {"short_answer","multiple_choice","math"}):
            return None
        job = next(job for job in jobs if job["run_id"] == row["run_id"])
        config = json.loads(row["config_json"])
        if config.get("dry_run") or profile_fingerprint(config) != profile:return None
        path = resolve_artifact(row["source_path"],frozen["storage"]["runs_root"])
        if resolve_artifact(job["manifest"],frozen["storage"]["runs_root"]).resolve() != path.resolve():return None
        manifest_bytes = path.read_bytes()
        manifest = json.loads(manifest_bytes)
        reported = manifest["methods"][cell[3]]
        benchmark = manifest.get("benchmark") or {}
        if (manifest.get("partial") or not manifest.get("finished_at") or manifest.get("run_id") != row["run_id"]
                or profile_fingerprint(manifest["config"]) != profile or reported.get("status") != "missing_boxed"
                or (benchmark.get("dataset"),benchmark.get("split"),benchmark.get("id")) != cell[:3]
                or (manifest.get("sample_plan") or {}).get("sha256") != (selection.get("sample_plan") or {}).get("sha256")
                or not set(job["methods"]) <= set(manifest["methods"])
                or any(not isinstance(manifest["methods"][method],dict) or not manifest["methods"][method].get("status")
                       or manifest["methods"][method]["status"] in {"planned","running"} for method in job["methods"])
                or reported.get("answer") or reported.get("error")):
            return None
        calls = [dict(call) for call in connection.execute(
            "SELECT id,ts,turn,role,prompt,output,finish_reason,error_type,model,"
            "json_extract(raw_json,'$.response.error') AS error,"
            "json_extract(raw_json,'$.response.dropped_params') AS dropped,"
            "json_extract(raw_json,'$.stop') AS stop,"
            "json_extract(raw_json,'$.prompt_sha256') AS prompt_sha256 "
            "FROM calls WHERE attempt_id=? ORDER BY sequence_no",(row["attempt_uid"],))]
        main = [call for call in calls if call["role"] == "main"]
        if (len(main) < 2 or any(call["error_type"] or call["error"] or call["finish_reason"] != "stop" for call in calls)
                or any(not call["prompt"] or not call["output"] for call in main)):
            return None
        first,last = main[0],main[-1]
        if (not first["model"] or first["model"] != last["model"] or first["dropped"] is None
                or first["dropped"] != last["dropped"] or first["stop"] != last["stop"]
                or first["prompt_sha256"] != _sha(first["prompt"])):
            return None
        output = last["output"]
        if (not output.strip() or "<|" in output or "```" in output or "\\boxed" in output
                or any(marker in output for marker in ("<search_query>","<search_result>","<tool_call>","<tool_response>"))
                or extract_answer(output,row["task_type"])):
            return None
        trace_path = path.parent / cell[3] / "main_reasoner.json"
        trace_bytes = trace_path.read_bytes()
        trace = json.loads(trace_bytes)
        turn = trace["turns"][-1]
        if (trace.get("dry_run") is not False or trace.get("error") or trace.get("status") != "missing_boxed"
                or trace.get("initial_prompt") != first["prompt"] or turn.get("raw_output") != output
                or turn.get("output") != output or turn.get("finish_reason") != "stop" or turn.get("turn") != last["turn"]
                or not isinstance(trace.get("accumulated_output"),str)
                or extract_answer(trace["accumulated_output"],row["task_type"])):
            return None
        beginning,ending = _time(first["ts"]),_time(last["ts"])
        searches = fallbacks = 0
        for event in connection.execute("SELECT payload_json FROM tool_events WHERE attempt_id=?",(row["attempt_uid"],)):
            value = json.loads(event[0])
            status = value.get("status")
            if status in {"error","partial_error"} or (status != "snippet_fallback" and (value.get("error") or value.get("failures"))):
                return None
            fallbacks += status == "snippet_fallback"
            timestamp = _time(value.get("at"))
            if (value.get("operation") == "search" and status == "ok" and value.get("results")
                    and beginning is not None and ending is not None and timestamp is not None and beginning <= timestamp <= ending):
                searches += 1
        if not searches:return None
        evidence.append({"attempt_uid":row["attempt_uid"],"run_id":row["run_id"],"first":first,"last":last,
                         "journal_status":job["status"],"manifest_sha256":_sha(manifest_bytes),
                         "trace_sha256":_sha(trace_bytes),"searches":searches,"fallbacks":fallbacks})
    left,right = evidence
    if (left["first"]["prompt"] != right["first"]["prompt"] or left["last"]["output"] == right["last"]["output"]
            or any(left["first"][name] != right["first"][name] for name in ("model","dropped","stop"))):
        return None
    return {"kind":"stochastic_missing_boxed","dataset":cell[0],"split":cell[1],"qid":cell[2],"method":cell[3],
        "profile_sha256":profile,"initial_prompt_sha256":_sha(left["first"]["prompt"]),
        "attempt_uids":[item["attempt_uid"] for item in evidence],"run_ids":[item["run_id"] for item in evidence],
        "first_main_call_ids":[item["first"]["id"] for item in evidence],"last_main_call_ids":[item["last"]["id"] for item in evidence],
        "last_output_sha256":[_sha(item["last"]["output"]) for item in evidence],
        "manifest_sha256":[item["manifest_sha256"] for item in evidence],
        "journal_statuses":[item["journal_status"] for item in evidence],
        "trace_sha256":[item["trace_sha256"] for item in evidence],
        "successful_search_events":[item["searches"] for item in evidence],
        "snippet_fallback_events":[item["fallbacks"] for item in evidence],
        "rule":"two_terminal_main_series_missing_boxed_prose_outputs_differ_under_identical_initial_prompt",
        "allocation":"one_full_fresh_generation_under_the_same_profile; never a score correction or continuation"}

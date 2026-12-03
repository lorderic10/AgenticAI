"""Bounded technical, evidenced stochastic and verified parser-repair retries.

No inference setting is accepted here: all paid work inherits the main plan.
Run with ``--plan-only`` to inspect eligibility without model or web calls.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime

from . import batch
from .config import RunConfig
from .format_retry import missing_boxed_retry_proof
from .records import utc_now


MAX_WAVES = 2
MAX_WORKERS = 4
RETRY_COOLDOWN_SECONDS = 60
WAITING_MAIN = {"planned", "running", "stopping", "drained", "interrupted"}
TEMPORARY_SEARCH = {"timeout", "rate_limit", "http_rate_limit", "http_transient",
                    "transport_failure", "temporary_dns_failure"}
PERMANENT_SEARCH = {"http_access_or_request_rejected", "unexpected_backend"}
LEGACY_YAHOO_POLICY = "bounded-transient-sdk-late-v2"
FIXED_YAHOO_POLICY = "bounded-transient-yahoo-dom-v3"
FIXED_YAHOO_EXTRACTOR = "yahoo-algo-v1"


@contextmanager
def _lock(path: Path, *, blocking=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            raise batch.BatchBusyError("Another coordinator owns this series or campaign.") from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _atomic_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)


def _main_plan(directory: Path) -> dict:
    from .database import profile_fingerprint
    frozen = json.loads((directory / "plan.json").read_text(encoding="utf-8"))
    payload = {key: frozen[key] for key in ("profile_sha256", "selection", "target_per_split", "max_attempts_per_method")}
    if frozen.get("sha256") != batch._hash(payload) or frozen.get("series") != directory.name:
        raise ValueError("Main batch plan identity/hash mismatch.")
    if profile_fingerprint(frozen["run_settings"]) != frozen["profile_sha256"]:
        raise ValueError("Main settings do not match their frozen profile.")
    return frozen


def publish_report(series: str, *, batch_root=batch.DEFAULT_BATCH_ROOT, output: Path | None = None,
                   export_grid: bool = False) -> dict:
    """Publish the official evaluation atomically, sharing a lock with monitors.

    The lock covers evaluation itself, preventing an older concurrent snapshot
    from overwriting the final report. Only terminal callers explicitly request
    a persistent import/grid export; monitor and intermediate calls stay read-only.
    """
    from .evaluation import evaluate_batch, render_report
    from .evaluation_report import grid_csv
    directory = Path(batch_root).resolve() / series
    frozen = _main_plan(directory)
    output = Path(output or batch.REPO_ROOT / "tests" / "_evaluation" / f"{series}.json").resolve()
    if output.suffix != ".json":
        raise ValueError("Report output must be a .json file.")
    with _lock(Path(str(output) + ".publish.lock"), blocking=True):
        report = evaluate_batch(frozen["storage"]["runs_root"], series, batch_root=directory.parent,
                                database=frozen["storage"]["database"],
                                benchmarks_root=frozen["run_settings"]["benchmarks_root"])
        if export_grid:
            from .series_grid import persist_result_grid
            report["database_grid_export"] = persist_result_grid(report,
                database=frozen["storage"]["database"],runs_root=frozen["storage"]["runs_root"])
        if "result_grid" in report:
            csv_path = output.with_suffix(".results.csv")
            report["files"] = {"result_grid_csv": csv_path.name}
            _atomic_text(csv_path, grid_csv(report))
        _atomic_text(output.with_suffix(".md"), render_report(report))
        batch._atomic_json(output, report)  # JSON is the final publication marker.
    return report


def _wave_name(main: str, wave: int) -> str:
    stem = main if len(main) <= 64 else main[:48] + "-" + batch._hash(main)[:12]
    return f"{stem}-completion-{wave:02d}"


def _save(directory: Path, state: dict, status: str, *, preview=False, **extra):
    state.update(status=status, updated_at=utc_now(), **extra)
    basename = "campaign-preview" if preview else "campaign"
    batch._atomic_json(directory / f"{basename}.json", state)
    coverage = (f"Last campaign audit: **{state['valid_slots']} / {state['total_slots']}** valid question–method results."
                if "total_slots" in state and "valid_slots" in state else
                "The first campaign audit is pending. See [the live monitor](monitor.md) for current coverage.")
    lines = ["# Completion campaign", "", f"Main series: `{state['main_series']}`", "",
             f"Status: `{status}`", "", coverage, "",
             "Retries cover transient infrastructure failures and bounded, evidenced stochastic/parser/cache recovery. Wrong valid answers, permanent context limits and unresolved parser/grader problems are retained.", "",
             "| Wave | Series | Status | Valid results before / after |", "| --- | --- | --- | --- |"]
    for wave in state["supplement_series"]:
        lines.append(f"| {wave['wave']} | `{wave['series']}` | {wave.get('status', 'registered')} | {wave.get('valid_before', '?')} / {wave.get('valid_after', '?')} |")
    counts = {}
    for slot in state.get("missing_slots", []):
        counts[slot["classification"]] = counts.get(slot["classification"], 0) + 1
    if "missing_slots" in state:
        lines += ["", "Missing slots at last audit: " + (", ".join(f"{key}={value}" for key, value in sorted(counts.items())) or "none")]
    lines += ["",
              "See `campaign.json` for exact slot identities and supplementary journals. Primary first attempts remain separate from retry successes.", ""]
    _atomic_text(directory / f"{basename}.md", "\n".join(lines))


def _load_state(directory: Path, frozen: dict, output: Path) -> dict:
    path = directory / "campaign.json"
    if path.is_file():
        state = json.loads(path.read_text(encoding="utf-8"))
        legacy_storage = "storage" not in state and state.get("supplement_series") == []
        if (state.get("schema_version") != 1 or state.get("main_series") != frozen["series"]
                or state.get("parent_plan_sha256") != frozen["sha256"]
                or state.get("profile_sha256") != frozen["profile_sha256"]
                or (not legacy_storage and state.get("storage") != frozen["storage"])
                or state.get("max_waves") != MAX_WAVES or state.get("output") != str(output)):
            raise ValueError("Campaign does not match the frozen main plan/profile or report path.")
        waves = state["supplement_series"]
        if len(waves) > MAX_WAVES:
            raise ValueError("Campaign exceeds its two-wave limit.")
        for number, wave in enumerate(waves, 1):
            if wave.get("wave") != number or wave.get("series") != _wave_name(frozen["series"], number):
                raise ValueError("Campaign wave identity/order changed.")
            slots = json.loads(Path(wave["slots_file"]).read_text(encoding="utf-8"))
            if batch._hash(slots) != wave["slots_sha256"]:
                raise ValueError("Registered campaign slots changed.")
            _verify_wave(directory, frozen, wave)
        if legacy_storage:
            state["storage"] = dict(frozen["storage"])
            state.setdefault("schema_migrations", []).append({"at": utc_now(),
                "migration": "bind_empty_legacy_campaign_storage_to_verified_parent", "parent_plan_sha256": frozen["sha256"]})
            batch._atomic_json(path, state)
        return state
    return {"schema_version": 1, "main_series": frozen["series"], "parent_plan_sha256": frozen["sha256"],
            "profile_sha256": frozen["profile_sha256"], "created_at": utc_now(), "max_waves": MAX_WAVES,
            "storage": frozen["storage"],
            "output": str(output), "supplement_series": []}


def _journals(directory: Path, state: dict) -> list[dict]:
    jobs = []
    for name in [directory.name, *(wave["series"] for wave in state["supplement_series"])]:
        for path in sorted((directory.parent / name / "workers").glob("*.json")):
            worker = json.loads(path.read_text(encoding="utf-8"))
            jobs.extend({**job, "dataset": worker["dataset"], "split": worker["split"], "journal_series": name,
                         "journal_plan_sha256": worker.get("plan_sha256")}
                        for job in worker["attempts"])
    return sorted(jobs, key=lambda job: (job.get("started_at", ""), job["run_id"]))


def _live_jobs(directory: Path, state: dict) -> bool:
    return any(job["status"] == "running" and batch._still_running(job) for job in _journals(directory, state))


def _interrupted_call_proof(job, frozen):
    """Verify returned usage of an unfinished tool turn in an original partial run.

    The aggregate covers archived responses only. A request still in flight at
    shutdown can have unknown usage. No response or token count is reconstructed.
    """
    from .ablation import load_evidence
    from .database import profile_fingerprint
    from .prompting import extract_answer, prepare_agentic_tool_request
    from .records import sha256_text

    if job.get("status") != "interrupted" or job.get("journal_series") != frozen["series"]:
        return None
    try:
        dataset, split, qid, run_id = (job[k] for k in ("dataset", "split", "qid", "run_id"))
        requested = job["methods"]
        root = Path(frozen["storage"]["runs_root"]).resolve()
        folder = root / batch.question_relative_path(dataset, split, qid) / run_id
        path = folder / "manifest.json"
        cmd = job["command"]
        prefix = ["-m", "experiments.search_o1_api", "run", "--dataset", dataset, "--split", split,
                  "--ids", qid, "--methods", ",".join(requested), "--run-id", run_id, "--out-root", str(root)]
        if (not run_id.startswith(frozen["series"] + "-") or Path(run_id).name != run_id or Path(job["manifest"]).resolve() != path
                or cmd[1:1 + len(prefix)] != prefix or cmd.count("--defer-index") != 1
                or any(cmd.count(flag) != 1 for flag in prefix if flag.startswith("--"))
                or not requested or len(set(requested)) != len(requested) or set(requested) - set(batch.ALL_METHODS)):
            return None
        raw_manifest = path.read_bytes()
        manifest = json.loads(raw_manifest)
        cfg, bench, completed = manifest["config"], manifest["benchmark"], manifest["methods"]
        count = len(completed)
        if (manifest.get("partial") is not True or not 0 < count < len(requested)
                or list(completed) != requested[:count] or cfg["methods"] != requested
                or any(result.get("status") in {None, "", "planned", "running"} or not
                       (folder / method / "calls.jsonl").is_file() for method, result in completed.items())
                or cfg.get("dry_run") is not False or profile_fingerprint(cfg) != frozen["profile_sha256"]
                or (manifest["run_id"], bench["dataset"], bench["split"], bench["id"]) != (run_id, dataset, split, qid)
                or (manifest.get("sample_plan") or {}).get("sha256") != (frozen["selection"].get("sample_plan") or {}).get("sha256")):
            return None
        group = next(g for g in frozen["selection"]["groups"] if (g["dataset"], g["split"]) == (dataset, split))
        record = json.loads((folder / "record.json").read_bytes())
        fingerprint = batch.record_fingerprint(record)
        method = requested[count]
        arm = folder / method
        if (qid not in group["ids"] or (record["dataset"], record["split"], record["id"]) != (dataset, split, qid)
                or bench["record_sha256"] != fingerprint or group.get("record_sha256", {}).get(qid, fingerprint) != fingerprint
                or method not in {"agentic_rag", "search_o1", "search_o1_raw"}
                or any((folder / m).exists() for m in set(batch.ALL_METHODS) - set(requested[:count + 1]))
                or any((arm / name).exists() for name in ("main_reasoner.json", "main_reasoner.md", "error.md"))):
            return None
        checkpoint = datetime.fromisoformat(manifest["finished_at"])
        if not datetime.fromisoformat(job["started_at"]) <= datetime.fromisoformat(manifest["started_at"]) <= checkpoint:
            return None
        raw_calls = (arm / "calls.jsonl").read_bytes()
        calls, role_usage, main, response_ids, previous_ts = [], {}, [], set(), checkpoint
        for line in raw_calls.splitlines():
            call = json.loads(line)
            response, role, turn = call["response"], call["role"], call["turn"]
            stamp = datetime.fromisoformat(call["ts"])
            if (stamp < previous_ts or (job.get("finished_at") and stamp > datetime.fromisoformat(job["finished_at"]))
                    or (call["qid"], call["method"]) != (qid, method) or role not in {"main", "refiner"}
                    or type(turn) is not int or turn < 1 or (role == "refiner" and (method != "search_o1" or not main))
                    or not isinstance(response.get("id"), str) or not response["id"].strip() or response["id"] in response_ids
                    or response.get("error") or response.get("error_type")
                    or response.get("finish_reason") != "stop" or response["usage"].get("estimated")
                    or response["model"] != cfg["model"] or response.get("dropped_params") != []
                    or not call["prompt"] or not response["text"] or call["prompt_sha256"] != sha256_text(call["prompt"])
                    or call["text_sha256"] != sha256_text(response["text"])):
                return None
            previous_ts = stamp
            response_ids.add(response["id"])
            if role == "main":
                main.append(call)
                if turn != len(main) or extract_answer(response["text"], record["task_type"], record.get("choices")):
                    return None
            tokens = {name: response["usage"][key] for name, key in (
                ("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens"), ("total_tokens", "total_tokens"))}
            if any(type(n) is not int or n <= 0 for n in tokens.values()) or tokens["total_tokens"] != tokens["input_tokens"] + tokens["output_tokens"]:
                return None
            usage = role_usage.setdefault(role, dict(calls=0, input_tokens=0, output_tokens=0, total_tokens=0))
            usage["calls"] += 1
            for key, n in tokens.items():
                usage[key] += n
            transport = response.get("attempts")
            calls.append(dict(role=role, turn=turn, call_sha256=hashlib.sha256(line).hexdigest(),
                prompt_sha256=call["prompt_sha256"], output_sha256=call["text_sha256"],
                transport_attempts=transport if type(transport) is int and transport >= 1 else None, **tokens))
        if not main or not record["question"] or record["question"] not in main[0]["prompt"]:
            return None
        last = main[-1]
        if method == "agentic_rag":
            _, request, _, error = prepare_agentic_tool_request(last["response"]["text"], "stop")
            event_path = arm / "tool_events.jsonl"
            events = [json.loads(line) for line in event_path.read_bytes().splitlines()]
            if (not request or not request.complete or error or not events or events[-1]["status"] != "ok"
                    or (events[-1]["turn"], events[-1]["tool"], events[-1]["request"]) != (last["turn"], request.tool, request.content)):
                return None
        else:
            event_path = arm / "evidence.jsonl"
            steps = load_evidence(arm)
            logged = json.loads(event_path.read_bytes().splitlines()[-1])
            query = _model_query(last)
            if (not steps or (logged["dataset"], logged["split"], logged["qid"], logged["method"]) != (dataset, split, qid, method)
                    or not logged["question_sha256"] or logged["documents_sha256"] != steps[-1]["documents_sha256"]
                    or logged["evidence_sha256"] != steps[-1]["evidence_sha256"] or steps[-1]["turn"] != last["turn"]
                    or not query or steps[-1]["query"] != query or not steps[-1]["documents"]):
                return None
        return dict(dataset=dataset, split=split, qid=qid, method=method, run_id=run_id,
                    profile_sha256=frozen["profile_sha256"], record_sha256=fingerprint,
                    manifest_sha256=hashlib.sha256(raw_manifest).hexdigest(), calls_sha256=hashlib.sha256(raw_calls).hexdigest(),
                    tool_artifact_sha256=batch._file_hash(event_path), usage_scope="recorded_returned_calls_only",
                    calls=calls, role_usage=role_usage)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, StopIteration):
        return None


def _budget_tool_state(connection, attempt_uid):
    """Keep recovered snippet fallbacks distinct from failed or malformed tools."""
    counts, failures, protocol_errors = {}, 0, 0
    for row in connection.execute("SELECT payload_json FROM tool_events WHERE attempt_id=?", (attempt_uid,)):
        event = json.loads(row[0])
        status = event.get("status") or "unknown"
        counts[status] = counts.get(status, 0) + 1
        if status in {"malformed_request", "empty_request"}:
            protocol_errors += 1
        elif status != "snippet_fallback" and (status in {"error", "partial_error"}
                                               or event.get("error") or event.get("failures")):
            failures += 1
    return {"status_counts": counts, "failed_events": failures, "protocol_error_events": protocol_errors}


def _classify(connection, row: dict | None, job: dict | None, frozen: dict, method: str) -> tuple[str, str, bool]:
    """Return classification, fixed diagnostic reason, and shared permanent failure."""
    from .archive_paths import resolve_artifact
    # A coordinator can disappear after calls.jsonl was written but before a
    # terminal method manifest. Inspect the latest journal job first, so an
    # older transient DB row never hides a newer billing/access rejection.
    if job:
        try:
            job_path = resolve_artifact(Path(job["manifest"]), frozen["storage"]["runs_root"])
        except FileNotFoundError:
            job_path = Path(job["manifest"])
        permanent = batch._model_access_failure(job_path.parent, [method])
        if permanent:
            return "permanent_access", permanent["reason"], True
        if row and row.get("run_id") != job["run_id"]:
            row = None
    if row is None:
        if job and job["status"] == "timeout":
            return "retryable_technical", "child_wall_clock_timeout", False
        return "no_confirmed_result", "unattempted_or_missing_method_artifact", False
    outcome = row.get("outcome")
    if outcome == "budget_exhausted" or (outcome == "missing_answer" and row.get("status") in {"length", "max_turns"}):
        tools = _budget_tool_state(connection, row["attempt_uid"])
        if tools["failed_events"]:
            return "budget_with_tool_errors", "budget_end_alongside_recorded_tool_failure", False
        if tools["protocol_error_events"]:
            return "budget_with_tool_protocol_errors", "budget_end_alongside_malformed_or_empty_request", False
        return "budget_or_context", "unchanged_budget_cannot_fix_this_slot", False
    if outcome in {"missing_answer", "invalid_choice"}:
        return "answer_or_parser", outcome, False
    if outcome != "execution_error":
        return "manual_review", outcome or "unknown_outcome", False
    try:
        path = resolve_artifact(Path(row["source_path"]), frozen["storage"]["runs_root"])
    except FileNotFoundError:
        return "no_confirmed_result", "indexed_artifact_unavailable", False
    permanent = batch._model_access_failure(path.parent, [row["method"]])
    if permanent:
        return "permanent_access", permanent["reason"], True
    for call in connection.execute("SELECT error_type,json_extract(raw_json,'$.response.error') AS error "
                                   "FROM calls WHERE attempt_id=? AND error_type IS NOT NULL ORDER BY sequence_no DESC", (row["attempt_uid"],)):
        kind, message = call["error_type"], str(call["error"] or "").lower()
        if re.search(r"context[_ -](?:length|window|limit)|maximum context|too many tokens|token limit exceeded", message):
            return "budget_or_context", "provider_context_limit", False
        if kind in {"APIConnectionError", "APITimeoutError", "TimeoutError", "ConnectionError"}:
            return "retryable_technical", "model_transport_or_timeout", False
        if re.search(r"\b(?:error code|status(?: code)?)\s*[:=]?\s*(408|409|429|500|502|503|504)\b", message):
            return "retryable_technical", "model_transient_http", False
    reasons = []
    for event in connection.execute("SELECT payload_json FROM tool_events WHERE attempt_id=?", (row["attempt_uid"],)):
        tool = json.loads(event[0])
        if tool.get("operation") == "search_provider_attempt" and tool.get("status") == "error":
            reasons.append((tool.get("diagnostics") or {}).get("reason"))
    if reasons and reasons[-1] in PERMANENT_SEARCH:
        return "permanent_search", reasons[-1], True
    if reasons and reasons[-1] in TEMPORARY_SEARCH:
        return "retryable_technical", reasons[-1], False
    if reasons and reasons[-1] == "sdk_empty_or_unparsed_response":
        return "retrieval_parser_or_provider", reasons[-1], False
    if job and job["status"] == "timeout":
        return "retryable_technical", "child_wall_clock_timeout", False
    return "manual_review", "no_documented_transient_failure", False


def _stochastic_proof(connection, cell, rows, journal, state, frozen):
    """One fresh attempt after two complete, demonstrably different budget ends.

    Std-RAG must have the identical injected prompt. Iterative methods must
    have the identical initial prompt and a verified complete main trace;
    later evidence may differ, without a claim of isolated model stochasticity.
    Failed/malformed tools, model exceptions and partial artifacts fail closed.
    """
    from .archive_paths import resolve_artifact
    from .database import profile_fingerprint

    digest = lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest()
    for wave in state["supplement_series"]:
        for selected in json.loads(Path(wave["slots_file"]).read_text(encoding="utf-8")):
            if (tuple(selected.get(key) for key in ("dataset", "split", "qid", "method")) == cell
                    and selected.get("classification") == "stochastic_nonfinal"):
                return None  # The single extra allocation is never reset.
    jobs = [job for job in journal if job["journal_series"] == frozen["series"]
            and (job["dataset"], job["split"], job["qid"]) == cell[:3] and cell[3] in job["methods"]]
    if (len(jobs) != 2 or len({job["run_id"] for job in jobs}) != 2
            or any(job.get("status") not in {"finished", "failed", "recovered"} or not job.get("finished_at") for job in jobs)):
        return None
    main_runs = {job["run_id"] for job in jobs}
    attempts = [row for row in rows if (row["dataset"], row["split"], row["qid"], row["method"]) == cell
                and row.get("run_id") in main_runs]
    if (len(attempts) != 2 or len({row["attempt_uid"] for row in attempts}) != 2
            or any(row["valid_final"] or row.get("profile_sha256") != frozen["profile_sha256"] for row in attempts)):
        return None
    cfg = RunConfig(**{k: v for k, v in frozen["run_settings"].items() if k in RunConfig.__dataclass_fields__})
    cfg.dataset, cfg.split = cell[:2]
    maximum_turns = cfg.for_method(cell[3]).max_turns
    iterative = cell[3] in {"agentic_rag", "search_o1", "search_o1_raw"}
    evidence = []
    try:
        for row in attempts:
            if row.get("status") not in {"length", "max_turns"} or row.get("outcome") not in {"missing_answer", "budget_exhausted"}:
                return None
            saved = connection.execute("SELECT origin,config_verified,answer FROM method_attempts WHERE id=?", (row["attempt_uid"],)).fetchone()
            if not saved or saved["origin"] != "manifest" or not saved["config_verified"] or saved["answer"]:
                return None
            job = next(job for job in jobs if job["run_id"] == row["run_id"])
            path = resolve_artifact(Path(row["source_path"]), frozen["storage"]["runs_root"])
            if resolve_artifact(Path(job["manifest"]), frozen["storage"]["runs_root"]).resolve() != path.resolve():
                return None
            manifest_bytes = path.read_bytes()
            manifest = json.loads(manifest_bytes)
            result = manifest["methods"][cell[3]]
            benchmark = manifest["benchmark"]
            if (manifest.get("partial") or not manifest.get("finished_at") or manifest.get("run_id") != row["run_id"]
                    or manifest["config"].get("dry_run") or profile_fingerprint(manifest["config"]) != frozen["profile_sha256"]
                    or (benchmark.get("dataset"), benchmark.get("split"), benchmark.get("id")) != cell[:3]
                    or (manifest.get("sample_plan") or {}).get("sha256") != (frozen["selection"].get("sample_plan") or {}).get("sha256")
                    or not set(job["methods"]) <= set(manifest["methods"])
                    or any(manifest["methods"][method].get("status") in {None, "planned", "running"} for method in job["methods"])
                    or result.get("status") != row["status"] or result.get("answer") or result.get("error")):
                return None
            calls = [dict(call) for call in connection.execute(
                "SELECT id,role,turn,prompt,output,finish_reason,error_type,model,"
                "json_extract(raw_json,'$.response.error') AS error,"
                "json_extract(raw_json,'$.response.dropped_params') AS dropped_params,"
                "json_extract(raw_json,'$.stop') AS stop FROM calls WHERE attempt_id=? ORDER BY sequence_no", (row["attempt_uid"],))]
            main = [call for call in calls if call["role"] == "main"]
            if (not main or any(call["error_type"] or call["error"] or not call["prompt"] or not call["output"]
                                or not call["model"] or call["dropped_params"] is None for call in calls)
                    or [call["turn"] for call in main] != list(range(1, len(main) + 1))
                    or any(call["finish_reason"] != "stop" for call in calls[:-1])
                    or any(call["role"] not in {"main", "refiner"} for call in calls)
                    or len({call["model"] for call in calls}) != 1):
                return None
            if row["status"] == "length":
                if (calls[-1]["id"] != main[-1]["id"] or main[-1]["finish_reason"] != "length"
                        or any(marker in main[-1]["output"] for marker in ("\\boxed", "```", "</think>", "<|"))):
                    return None
            elif (not iterative or len(main) != maximum_turns or any(call["finish_reason"] != "stop" for call in calls)):
                return None
            if not iterative and (len(calls) != 1 or len(main) != 1):
                return None
            tools = _budget_tool_state(connection, row["attempt_uid"])
            if tools["failed_events"] or tools["protocol_error_events"] or (cell[3] == "direct" and tools["status_counts"]):
                return None
            controls = {role: sorted({(call["model"], call["dropped_params"], call["stop"]) for call in calls if call["role"] == role})
                        for role in {call["role"] for call in calls}}
            if any(len(values) != 1 for values in controls.values()):
                return None
            trace_sha, injected = None, []
            if iterative:
                trace_bytes = (path.parent / cell[3] / "main_reasoner.json").read_bytes()
                trace = json.loads(trace_bytes)
                if (trace.get("dry_run") is not False or trace.get("error") or trace.get("status") != row["status"]
                        or trace.get("initial_prompt") != main[0]["prompt"] or len(trace["turns"]) != len(main)
                        or len(main) > maximum_turns):
                    return None
                accumulated = ""
                for turn, call in zip(trace["turns"], main):
                    if (turn.get("turn") != call["turn"] or turn.get("raw_output") != call["output"]
                            or turn.get("finish_reason") != call["finish_reason"]
                            or call["prompt"] != main[0]["prompt"] + accumulated
                            or not isinstance(turn.get("output"), str) or not isinstance(turn.get("injected", ""), str)):
                        return None
                    accumulated += turn["output"] + turn.get("injected", "")
                    injected.append(digest(turn.get("injected", "")))
                    if row["status"] == "max_turns" and not (turn.get("request") or {}).get("complete"):
                        return None
                if trace.get("accumulated_output") != accumulated:
                    return None
                trace_sha = hashlib.sha256(trace_bytes).hexdigest()
            call_signature = [{name: call[name] for name in ("role", "turn", "prompt", "output", "finish_reason", "model", "dropped_params", "stop")} for call in calls]
            evidence.append({"row": row, "first": main[0], "last": main[-1], "controls": controls,
                "call_ids": [call["id"] for call in calls], "main_calls": len(main), "tools": tools,
                "output_sha256": digest(main[0]["output"]) if len(main) == 1 else batch._hash([call["output"] for call in main]),
                "trajectory_sha256": batch._hash({"calls": call_signature, "injections": injected}),
                "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(), "trace_sha256": trace_sha})
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        return None
    left, right = evidence
    if (left["first"]["prompt"] != right["first"]["prompt"] or left["controls"] != right["controls"]
            or left["trajectory_sha256"] == right["trajectory_sha256"]):
        return None
    return {"profile_sha256": frozen["profile_sha256"], "prompt_sha256": digest(left["first"]["prompt"]),
            "attempt_uids": [item["row"]["attempt_uid"] for item in evidence],
            "run_ids": [item["row"]["run_id"] for item in evidence],
            "call_ids": [item["last"]["id"] for item in evidence], "all_call_ids": [item["call_ids"] for item in evidence],
            "output_sha256": [item["output_sha256"] for item in evidence],
            "trajectory_sha256": [item["trajectory_sha256"] for item in evidence],
            "manifest_sha256": [item["manifest_sha256"] for item in evidence],
            "trace_sha256": [item["trace_sha256"] for item in evidence],
            "budget_statuses": [item["row"]["status"] for item in evidence],
            "main_call_counts": [item["main_calls"] for item in evidence],
            "configured_max_main_turns": maximum_turns if iterative else 1,
            "tool_diagnostics": [item["tools"] for item in evidence],
            "evidence_binding": "same_initial_prompt_later_tool_evidence_may_differ" if iterative else "identical_full_injected_prompt",
            "difference_basis": "model_outputs" if left["output_sha256"] != right["output_sha256"] else "verified_call_and_injection_trajectory",
            "rule": "two_complete_budget_ends_with_different_verified_trajectories_under_identical_initial_prompt_and_settings"}


def _one_off_allocation(state, cell):
    for wave in state["supplement_series"]:
        for slot in json.loads(Path(wave["slots_file"]).read_text(encoding="utf-8")):
            if (tuple(slot.get(key) for key in ("dataset", "split", "qid", "method")) == cell
                    and slot.get("classification") in {"stochastic_nonfinal", "stochastic_missing_boxed", "repaired_yahoo_parser", "query_cache_now_available", "iterative_query_cache_now_available", "interrupted_after_model_call"}):
                return slot["classification"]
    return None


def _active_yahoo_parser():
    """The active adapter must run its real extractor against a local fixture."""
    from . import web_retrieval
    check = getattr(web_retrieval, "yahoo_parser_capability", None)
    if not callable(check):
        return None
    capability = check()
    if (not isinstance(capability, dict) or capability.get("verified") is not True
            or capability.get("search_policy") != FIXED_YAHOO_POLICY
            or capability.get("extractor_version") != FIXED_YAHOO_EXTRACTOR
            or any(not re.fullmatch(r"[0-9a-f]{64}", str(capability.get(name, "")))
                   for name in ("fixture_sha256", "implementation_sha256"))):
        return None
    return capability


def _parser_repair_proof(connection, row, frozen, *, allow_positive_cache=False, require_cache=True):
    """Allocate one retry for a version-bound failure, never cache it as empty."""
    cfg_data = frozen["run_settings"]
    if not row or cfg_data.get("retrieval_backend") != "web" or cfg_data.get("web_provider") != "yahoo":
        return None
    capability = _active_yahoo_parser()
    if not capability and not allow_positive_cache:
        return None
    events = [(event["id"], json.loads(event["payload_json"])) for event in connection.execute(
        "SELECT id,payload_json FROM tool_events WHERE attempt_id=? ORDER BY source_path,source_line", (row["attempt_uid"],))]
    searches = [(key, event) for key, event in events if event.get("operation") == "search_provider_attempt"]
    if not searches:
        return None
    event_id, failed = searches[-1]
    diagnostic = failed.get("diagnostics") or {}
    failed_policy = failed.get("search_policy")
    allowed_policies = {LEGACY_YAHOO_POLICY, FIXED_YAHOO_POLICY} if allow_positive_cache else {LEGACY_YAHOO_POLICY}
    statuses, counts = diagnostic.get("http_statuses"), diagnostic.get("engine_result_counts")
    if (failed.get("status") != "error" or failed.get("provider") != "yahoo"
            or failed_policy not in allowed_policies
            or diagnostic.get("reason") != "sdk_empty_or_unparsed_response"
            or not isinstance(statuses, list) or not statuses or any(type(status) is not int or status != 200 for status in statuses)
            or not isinstance(counts, list) or not counts or any(type(count) is not int or count != 0 for count in counts)
            or diagnostic.get("sdk_http_observer_available") is not True
            or not isinstance(diagnostic.get("http_requests_observed"), int) or diagnostic["http_requests_observed"] < 1
            or not isinstance(failed.get("requested_k"), int) or isinstance(failed["requested_k"], bool) or failed["requested_k"] < 1):
        return None
    from . import web_retrieval
    wrappers = [(key, event) for key, event in events if event.get("operation") in {"search", "search_snippets"}
                and event.get("status") == "error" and event.get("provider") == "yahoo"
                and event.get("search_policy") == failed_policy
                and (event.get("error") or {}).get("reason") == "sdk_empty_or_unparsed_response"
                and isinstance(event.get("query"), str) and event["query"].strip()
                and web_retrieval._hash(event["query"]) == failed.get("query_sha256")]
    if len(wrappers) != 1:
        return None
    wrapper_id, wrapper = wrappers[0]
    query = wrapper["query"]
    key = {"version": 1, "provider": "yahoo", "query": query, "k": failed["requested_k"]}
    cfg = RunConfig(**{name: value for name, value in cfg_data.items() if name in RunConfig.__dataclass_fields__})
    expected_k = max(web_retrieval.PAPER_MIN_RESULTS, cfg.top_k_docs) if cfg.paper_defaults else cfg.top_k_docs
    if key["k"] != expected_k:
        return None
    retriever = web_retrieval.WebRetriever(cfg, log_path=Path(frozen["storage"]["runs_root"]) / "_unused_cache_inspection.jsonl")
    try:
        cached = retriever._read_cache("queries", key)
    except web_retrieval.CacheError:
        return None
    cache_proof = None
    if cached is None and require_cache:
        return None  # Local fixtures alone do not prove this live query was repaired.
    if cached is not None:
        data = cached.get("data") or {}
        if not isinstance(data, dict):
            return None
        info, hits = data.get("provider_info") or {}, data.get("hits")
        raw = data.get("raw_results")
        if (not isinstance(info, dict) or not isinstance(hits, list) or not hits or info.get("backend") != "yahoo"
                or info.get("library") != "ddgs" or info.get("version") != "9.16.1"
                or not isinstance(raw, list) or not 0 < len(hits) <= len(raw) <= key["k"]):
            return None  # An empty/unknown cache is not repaired evidence.
        successes = [attempt for attempt in info.get("attempts", []) if isinstance(attempt, dict)
                     and attempt.get("status") == "ok" and attempt.get("result_count") == len(raw)
                     and attempt.get("http_statuses") and all(status == 200 for status in attempt["http_statuses"])
                     and attempt.get("sdk_http_observer_available") is True
                     and isinstance(attempt.get("http_requests_observed"), int) and attempt["http_requests_observed"] > 0]
        if not successes:
            return None
        try:
            if any(not isinstance(hit, dict) or not isinstance(hit.get("title"), str) or not isinstance(hit.get("snippet"), str)
                   or web_retrieval.canonical_url(hit["url"]) != hit["url"] for hit in hits):
                return None
        except (KeyError, TypeError, web_retrieval.UnsafeURLError):
            return None
        extractions = [item for attempt in info.get("attempts", []) for item in attempt.get("yahoo_dom_extraction", [])
                       if isinstance(item, dict) and item.get("applied") is True]
        if not allow_positive_cache and any(item.get("extractor_version") != capability["extractor_version"]
               or item.get("fixture_sha256") != capability["fixture_sha256"] for item in extractions):
            return None
        if not allow_positive_cache and (info.get("search_policy") != FIXED_YAHOO_POLICY or not any(item.get("result_count", 0) > 0 for item in extractions)):
            return None
        cache_proof = {"path": str(retriever._cache_path("queries", key)), "key": key,
                       "sha256": cached["sha256"], "created_at": cached["created_at"], "hit_count": len(hits),
                       "captured_search_policy": info.get("search_policy"),
                       "raw_record_count": len(raw), "successful_engine_observations": successes,
                       "new_policy_success": info.get("search_policy") == FIXED_YAHOO_POLICY,
                       "new_parser_success": info.get("search_policy") == FIXED_YAHOO_POLICY
                                             and any(item.get("result_count", 0) > 0 for item in extractions),
                       "captured_provider_attempts": info.get("attempts", [])}
    return {"dataset": row["dataset"], "split": row["split"], "qid": row["qid"], "method": row["method"],
            "attempt_uid": row["attempt_uid"], "provider": "yahoo", "query": query,
            "query_sha256": failed["query_sha256"], "requested_k": failed["requested_k"],
            "failed_search_policy": failed_policy, "legacy_search_policy": failed_policy if failed_policy == LEGACY_YAHOO_POLICY else None,
            "provider_event_id": event_id, "query_event_id": wrapper_id,
            "provider_event_at": failed.get("at"), "query_event_at": wrapper.get("at"),
            "active_parser": capability, "verified_cache": cache_proof,
            "rule": "one_retry_of_observed_legacy_yahoo_http200_engine_zero_after_verified_parser_repair"}


def _failed_v3_method_after_cache(connection, cell, rows, cached_at):
    published = datetime.fromisoformat(cached_at)
    for row in rows:
        if (row["dataset"], row["split"], row["qid"], row["method"]) != cell or row["valid_final"]:
            continue
        for event in connection.execute("SELECT payload_json FROM tool_events WHERE attempt_id=?", (row["attempt_uid"],)):
            record = json.loads(event[0])
            if record.get("search_policy") != FIXED_YAHOO_POLICY:
                continue
            stamp = record.get("at") or row.get("started_at")
            if stamp and datetime.fromisoformat(stamp) >= published:
                return True
    return False


def _available_query_cache_proof(connection, cell, rows, frozen):
    if cell[3] != "std_rag":
        return None, False
    for row in reversed(rows):
        if (row["dataset"], row["split"], row["qid"], row["method"]) != cell or row.get("outcome") != "execution_error":
            continue
        proof = _parser_repair_proof(connection, row, frozen, allow_positive_cache=True)
        if proof:
            if _failed_v3_method_after_cache(connection, cell, rows, proof["verified_cache"]["created_at"]):
                return None, True
            proof["rule"] = "one_retry_using_now_available_verified_same_query_yahoo_cache_without_parser_causality_claim"
            return proof, False
    return None, False


def _capped_method_failure(cell, row, journal, frozen):
    if not row or row.get("status") != "error" or row.get("outcome") != "execution_error":
        return False
    jobs = [job for job in journal if job["journal_series"] == frozen["series"]
            and (job["dataset"], job["split"], job["qid"]) == cell[:3] and cell[3] in job["methods"]]
    counts = batch._attempt_counts({"attempts": jobs}, Path(frozen["storage"]["runs_root"]))
    return bool(jobs and counts[cell[2], cell[3]] >= frozen["max_attempts_per_method"]
                and jobs[-1]["status"] in {"finished", "failed", "recovered"} and row.get("run_id") == jobs[-1]["run_id"])


def _model_query(record):
    from .prompting import END_SEARCH_QUERY, parse_search_request
    response = record.get("response") or {}
    if record.get("role") != "main" or response.get("error") or response.get("finish_reason") != "stop":
        return None
    text = response.get("text")
    if not isinstance(text, str):
        return None
    request = parse_search_request(text)
    if request and not request.complete and END_SEARCH_QUERY in (record.get("stop") or []):
        request = parse_search_request(text + END_SEARCH_QUERY)
    return request.query if request and request.complete and request.query else None


def _iterative_failure_proof(connection, cell, row, journal, frozen, *, require_cache=True):
    if (cell[3] not in {"search_o1", "search_o1_raw"} or frozen["run_settings"].get("ablation_replay_from")
            or not _capped_method_failure(cell, row, journal, frozen)):
        return None
    score = connection.execute("SELECT json_extract(scores,'$.error_type') FROM benchmark_results WHERE attempt_uid=?",
                               (row["attempt_uid"],)).fetchone()
    if not score or score[0] != "SearchError":
        return None
    proof = _parser_repair_proof(connection, row, frozen, allow_positive_cache=True, require_cache=require_cache)
    if not proof:
        return None
    call = connection.execute("SELECT id,raw_json,turn FROM calls WHERE attempt_id=? AND role='main' ORDER BY sequence_no DESC LIMIT 1",
                              (row["attempt_uid"],)).fetchone()
    if not call:
        return None
    record = json.loads(call["raw_json"])
    query = _model_query(record)
    if query != proof["query"] or record.get("qid") != cell[2] or record.get("method") != cell[3]:
        return None
    try:
        if (datetime.fromisoformat(proof["provider_event_at"]) < datetime.fromisoformat(record["ts"])
                or datetime.fromisoformat(proof["query_event_at"]) < datetime.fromisoformat(proof["provider_event_at"])):
            return None
    except (ValueError, KeyError, TypeError):
        return None
    from .archive_paths import resolve_artifact
    try:
        manifest = resolve_artifact(Path(row["source_path"]), frozen["storage"]["runs_root"])
        trace_path = manifest.parent / cell[3] / "main_reasoner.json"
        raw_trace = trace_path.read_bytes()
        trace = json.loads(raw_trace)
        turn = trace["turns"][-1]
        if (trace.get("method") != cell[3] or trace.get("status") != "error" or trace.get("backend") != "web"
                or turn.get("turn") != call["turn"] or turn.get("raw_output") != (record.get("response") or {}).get("text")
                or turn.get("finish_reason") != "stop" or (turn.get("request") or {}) != {"query": query, "complete": True}):
            return None
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None
    proof.update(source_call_id=call["id"], source_call_record_sha256=batch._hash(record),
                 source_call_ts=record["ts"],
                 source_call_file=str(manifest.parent / cell[3] / "calls.jsonl"), source_turn=call["turn"],
                 source_trace_file=str(trace_path), source_trace_sha256=hashlib.sha256(raw_trace).hexdigest(),
                 query_source="last_model_search_request", recovery_mode="full_fresh_generation_from_original_question",
                 forced_query=False, skipped_model_calls=False, trajectory_may_diverge=True,
                 rule="one_fresh_method_attempt_after_recovery_of_one_observed_failed_model_query_without_causal_claim")
    return proof


def _iterative_recheck_candidate(connection, cell, row, journal, frozen):
    if frozen["run_settings"].get("web_cache_only"):
        return None
    proof = _iterative_failure_proof(connection, cell, row, journal, frozen, require_cache=False)
    if not proof or proof["verified_cache"] is not None:
        return None
    from .web_retrieval import _hash
    return {"dataset": cell[0], "split": cell[1], "qid": cell[2], "method": cell[3], "provider": "yahoo",
            "query_sha256": proof["query_sha256"], "requested_k": proof["requested_k"],
            "key_sha256": _hash({"version": 1, "provider": "yahoo", "query": proof["query"], "k": proof["requested_k"]}),
            "source_attempt_uid": row["attempt_uid"],
            **{name: proof[name] for name in ("query_source", "source_call_id", "source_call_record_sha256", "source_call_file",
                                             "source_turn", "source_trace_file", "source_trace_sha256")}}


def _std_recheck_candidate(connection, cell, row, journal, frozen):
    if cell[3] != "std_rag" or frozen["run_settings"].get("web_cache_only") or not _capped_method_failure(cell, row, journal, frozen):
        return None
    proof = _parser_repair_proof(connection, row, frozen, allow_positive_cache=True, require_cache=False)
    if not proof or proof["verified_cache"] is not None:
        return None
    saved = connection.execute("SELECT record_json FROM runs WHERE id=?", (row["run_uid"],)).fetchone()
    record = json.loads(saved[0])
    query = record["question"][:500] if cell[0] == "livecodebench" and frozen["run_settings"].get("paper_defaults") else record["question"]
    if proof["query"] != query:
        return None
    from .web_retrieval import _hash
    return {"dataset": cell[0], "split": cell[1], "qid": cell[2], "method": "std_rag", "provider": "yahoo",
            "query_sha256": proof["query_sha256"], "requested_k": proof["requested_k"],
            "key_sha256": _hash({"version": 1, "provider": "yahoo", "query": query, "k": proof["requested_k"]}),
            "source_attempt_uid": row["attempt_uid"]}


def _run_rechecks(directory, state, frozen, observation):
    """One write-ahead, retrieval-only attempt per original provider/query/k."""
    from benchmarks import get_question
    from . import web_retrieval
    cfg = RunConfig(**{name: value for name, value in frozen["run_settings"].items() if name in RunConfig.__dataclass_fields__})
    changed = False
    for slot in observation["missing_slots"]:
        candidate = slot.get("retrieval_recheck_candidate")
        if not candidate:
            continue
        folder = directory / "retrieval-rechecks" / candidate["key_sha256"]
        path = folder / "attempt.json"
        if path.is_file():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if (saved.get("parent_plan_sha256") != frozen["sha256"] or saved.get("profile_sha256") != frozen["profile_sha256"]
                    or saved.get("query_sha256") != candidate["query_sha256"] or saved.get("requested_k") != candidate["requested_k"]):
                raise ValueError("Retrieval-only recheck journal identity changed.")
            if saved.get("status") == "started":
                saved.update(status="unconfirmed_after_interruption", recovered_at=utc_now())
                batch._atomic_json(path, saved)
            continue  # Including uncertain crashes: never repeat the request.
        record = get_question(candidate["dataset"], candidate["qid"], split=candidate["split"], root=cfg.benchmarks_root)
        expected = next(group for group in frozen["selection"]["groups"]
                        if (group["dataset"], group["split"]) == (candidate["dataset"], candidate["split"]))
        if batch.record_fingerprint(record) != expected.get("record_sha256", {}).get(record["id"]):
            raise ValueError("Retrieval recheck question no longer matches the frozen frame.")
        query = record["question"][:500] if candidate["dataset"] == "livecodebench" and cfg.paper_defaults else record["question"]
        if candidate.get("query_source") == "last_model_search_request":
            raw_trace = Path(candidate["source_trace_file"]).read_bytes()
            if hashlib.sha256(raw_trace).hexdigest() != candidate["source_trace_sha256"]:
                raise ValueError("Iterative recheck trace changed after its observed failure.")
            trace = json.loads(raw_trace)
            source_calls = [json.loads(line) for line in Path(candidate["source_call_file"]).read_text(encoding="utf-8").splitlines() if line.strip()]
            matching = [call for call in source_calls if batch._hash(call) == candidate["source_call_record_sha256"]]
            query = _model_query(matching[0]) if len(matching) == 1 else None
            if not query or (trace["turns"][-1].get("request") or {}).get("query") != query:
                raise ValueError("Iterative recheck no longer matches its exact model call and trace.")
        if web_retrieval._hash(query) != candidate["query_sha256"]:
            raise ValueError("Retrieval recheck would change the original query.")
        saved = {**candidate, "schema_version": 1, "parent_plan_sha256": frozen["sha256"],
                 "profile_sha256": frozen["profile_sha256"], "status": "started", "registered_at": utc_now(),
                 "retrieval_log": str(folder / "retrieval_calls.jsonl"), "llm_calls": 0, "max_rechecks": 1}
        batch._atomic_json(path, saved)  # Durable reservation before any network.
        _save(directory, state, "running_retrieval_recheck", **observation,
              current_recheck={name: candidate[name] for name in ("dataset", "split", "qid", "provider", "query_sha256", "requested_k")})
        retriever = web_retrieval.WebRetriever(cfg, log_path=folder / "retrieval_calls.jsonl")
        try:
            docs = retriever.search(query, cfg.top_k_docs)
            positive = bool(docs) and any(str(doc.context or "").strip() for doc in docs)
            saved.update(status="returned_documents" if positive else "open_no_documents", document_count=len(docs))
        except Exception as exc:
            saved.update(status="open_retrieval_error", error_type=type(exc).__name__)
        saved["finished_at"] = utc_now()
        batch._atomic_json(path, saved)
        changed = True
    return changed


def _recheck_reference(directory, key_sha256):
    path = directory / "retrieval-rechecks" / key_sha256 / "attempt.json"
    if not path.is_file():
        return None
    raw = path.read_bytes()
    record = json.loads(raw)
    return {"journal": str(path), "sha256": hashlib.sha256(raw).hexdigest(),
            **{name: record.get(name) for name in ("status", "registered_at", "finished_at", "error_type", "document_count")}}


def _observe(directory: Path, state: dict, frozen: dict) -> dict:
    from .database import connect_database, import_runs
    connection = connect_database(frozen["storage"]["database"])
    try:
        imported = import_runs(connection, frozen["storage"]["runs_root"])
        if imported["skipped"]:
            raise ValueError("Database import skipped artifacts; automatic retries require an unambiguous index.")
        selected = frozen["selection"]
        rows = batch._rows(connection, frozen["profile_sha256"], (selected.get("sample_plan") or {}).get("sha256"),
                           selected, frozen["settings_profile"])
        journal = _journals(directory, state)
        named_jobs = {(job["dataset"], job["split"], job["qid"], job["run_id"]) for job in journal}
        rows = [row for row in rows if row.get("source_kind") == "explicit_carry_in"
                or (row.get("started_at") and datetime.fromisoformat(row["started_at"]) <= datetime.fromisoformat(frozen["created_at"]))
                or (row["dataset"], row["split"], row["qid"], row.get("run_id")) in named_jobs]
        valid = batch._index_rows(rows)
        latest = {(*[row[key] for key in ("dataset", "split", "qid")], row["method"]): row for row in rows}
        slot_jobs = {}
        for job in journal:
            for method in batch._attempted_methods(job, frozen["storage"]["runs_root"]):
                slot_jobs.setdefault((job["dataset"], job["split"], job["qid"], method), []).append(job)
        missing, count, total = [], 0, 0
        for group in selected["groups"]:
            for qid in group["ids"]:
                key = group["dataset"], group["split"], qid
                for method in batch._required(selected):
                    total += 1
                    if method in valid.get(key, {}):
                        count += 1
                        continue
                    cell = (*key, method)
                    history = slot_jobs.get(cell, [])
                    row, job = latest.get(cell), history[-1] if history else None
                    classification, reason, permanent = _classify(connection, row, job, frozen, method)
                    allocation = _one_off_allocation(state, cell)
                    if allocation and not permanent:
                        classification, reason = "manual_after_one_off_retry", allocation + "_reserved_or_consumed"
                    interrupted_proof = None
                    if (classification == "no_confirmed_result" and job and job["status"] == "interrupted"
                            and job["journal_series"] == frozen["series"] and job.get("journal_plan_sha256") == frozen["sha256"]
                            and not batch._still_running(job)):
                        original = [j for j in history if j["journal_series"] == frozen["series"]]
                        limit = frozen["max_attempts_per_method"]
                        previous_runs = {r["run_id"] for r in rows if (r["dataset"], r["split"], r["qid"], r["method"]) == cell
                                         and not r["valid_final"] and r["outcome"] in {"execution_error", "missing_answer",
                                                                                      "budget_exhausted", "invalid_choice", "evidence_mismatch"}}
                        if (len({j["run_id"] for j in original}) == len(original) == limit
                                and all(j["run_id"] in previous_runs and j["status"] in {"finished", "failed", "recovered"} for j in original[:-1])
                                and batch._attempt_counts({"attempts": original}, frozen["storage"]["runs_root"])[qid, method] == limit):
                            candidate = _interrupted_call_proof(job, frozen)
                            if candidate and candidate["method"] == method:
                                interrupted_proof = candidate
                                classification, reason = "interrupted_after_model_call", "verified_returned_call_and_tool_step_before_interruption"
                    cache_proof, already_attempted = _available_query_cache_proof(connection, cell, rows, frozen) if not permanent and not allocation else (None, False)
                    iterative_proof = _iterative_failure_proof(connection, cell, row, history, frozen) if classification == "retrieval_parser_or_provider" and not allocation else None
                    if iterative_proof:
                        already_attempted = _failed_v3_method_after_cache(connection, cell, rows, iterative_proof["verified_cache"]["created_at"])
                    available_proof = cache_proof or iterative_proof
                    parser_proof = None
                    recheck_blocked = False
                    recheck_ref = None
                    if available_proof:
                        recheck_ref = _recheck_reference(directory, Path(available_proof["verified_cache"]["path"]).stem)
                        if recheck_ref:
                            recheck_blocked = recheck_ref["status"] != "returned_documents"
                            available_proof["retrieval_recheck"] = recheck_ref
                    if already_attempted:
                        classification, reason = "manual_after_cache_available_attempt", "failed_v3_method_after_verified_cache_publication"
                    elif recheck_blocked:
                        classification, reason = "manual_after_retrieval_recheck", "recheck_failed_or_unconfirmed_despite_query_cache"
                        cache_proof = None
                        iterative_proof = None
                    elif cache_proof:
                        source = next(item for item in rows if item["attempt_uid"] == cache_proof["attempt_uid"])
                        parser_proof = _parser_repair_proof(connection, source, frozen)
                        classification, reason = "query_cache_now_available", "verified_positive_same_query_yahoo_cache_now_available"
                    elif iterative_proof:
                        classification, reason = "iterative_query_cache_now_available", "verified_cache_for_latest_observed_model_query_full_fresh_generation_may_diverge"
                    if classification == "retrieval_parser_or_provider" and method == "std_rag":
                        parser_proof = _parser_repair_proof(connection, row, frozen)
                    if parser_proof:
                        classification, reason = "repaired_yahoo_parser", "legacy_yahoo_http200_unparsed_after_verified_parser_repair"
                    proof = _stochastic_proof(connection, cell, rows, history, state, frozen) if classification == "budget_or_context" else None
                    if proof:
                        classification, reason = "stochastic_nonfinal", "two_distinct_verified_budget_trajectories_same_initial_prompt"
                    format_proof = missing_boxed_retry_proof(connection, cell, rows, history, frozen,
                        already_allocated=allocation is not None) if classification == "answer_or_parser" else None
                    if format_proof:
                        classification, reason = "stochastic_missing_boxed", "two_distinct_regular_unboxed_outputs_same_initial_prompt"
                    delay = 0
                    if row and classification == "retryable_technical":
                        delay = connection.execute("SELECT MAX(CAST(json_extract(payload_json,'$.diagnostics.retry_after_s') AS REAL)) "
                                                   "FROM tool_events WHERE attempt_id=?", (row["attempt_uid"],)).fetchone()[0] or 0
                    unindexed_latest = job and (not row or row.get("run_id") != job["run_id"])
                    recheck = _std_recheck_candidate(connection, cell, row, history, frozen) if classification == "retrieval_parser_or_provider" and not allocation else None
                    if not recheck and classification == "retrieval_parser_or_provider" and not allocation:
                        recheck = _iterative_recheck_candidate(connection, cell, row, history, frozen)
                    if recheck:
                        recheck_ref = _recheck_reference(directory, recheck["key_sha256"])
                    missing.append(dict(zip(("dataset", "split", "qid", "method"), cell),
                                        classification=classification, reason=reason, permanent=permanent,
                                        interrupted_call_proof=interrupted_proof,
                                        # The unfinished method has no indexed row. The batch gate
                                        # sees its earlier nonfinal outcome, if one exists.
                                        previous_indexed_outcome=row.get("outcome") if interrupted_proof and row else None,
                                        retry_after_seconds=delay,
                                        stochastic_proof=proof,
                                        budget_tool_diagnostics=(_budget_tool_state(connection, row["attempt_uid"])
                                            if row and row.get("status") in {"length", "max_turns"} else None),
                                        missing_boxed_proof=format_proof,
                                        parser_repair_proof=parser_proof,
                                        query_cache_proof=cache_proof,
                                        iterative_retrieval_proof=iterative_proof,
                                        retrieval_recheck_candidate=recheck,
                                        retrieval_recheck=recheck_ref,
                                        attempt_uid=row["attempt_uid"] if row and not unindexed_latest else None,
                                        run_id=job["run_id"] if unindexed_latest else row.get("run_id") if row else None,
                                        source_manifest=job["manifest"] if unindexed_latest else row["source_path"] if row else None))
        return {"valid_slots": count, "total_slots": total, "missing_slots": missing,
                "permanent_failures": [slot for slot in missing if slot["permanent"]]}
    finally:
        connection.close()


def _batch_args(args, frozen: dict, wave: dict, *, plan_only=False):
    from .database import profile_fingerprint
    cfg = RunConfig(**{key: value for key, value in frozen["run_settings"].items() if key in RunConfig.__dataclass_fields__})
    if profile_fingerprint(cfg.public_dict()) != frozen["profile_sha256"]:
        raise ValueError("Installed protocol/config defaults differ from the approved main profile.")
    selected = frozen["selection"]
    parser = argparse.ArgumentParser()
    batch.add_parser(parser.add_subparsers(dest="command", required=True))
    command = ["batch", "--max", str(frozen["target_per_split"]), "--series", wave["series"],
               "--runs-root", frozen["storage"]["runs_root"], "--db", frozen["storage"]["database"],
               "--batch-root", str(args.batch_root), "--benchmarks-root", cfg.benchmarks_root,
               "--methods", ",".join(batch._required(selected)), "--max-attempts", "1", "--workers", str(args.workers),
               "--only-slots", wave["slots_file"], "--retry-outcomes", "execution_error",
               "--dataset", *dict.fromkeys(group["dataset"] for group in selected["groups"]),
               *batch._run_arguments(cfg)]
    if not cfg.paper_defaults:
        command.append("--no-paper-defaults")
    if selected.get("sample_plan"):
        command += ["--sample-plan", selected["sample_plan"]["file"]]
    else:
        command += ["--order", selected["order"], "--selection-seed", str(selected["selection_seed"])]
        if len(selected["groups"]) == 1:
            command += ["--split", selected["groups"][0]["split"]]
        elif len({group["dataset"] for group in selected["groups"]}) < len(selected["groups"]):
            command.append("--all-splits")
    if selected.get("carry_in"):
        command += ["--carry-in", selected["carry_in"]["file"]]
    if plan_only:
        command.append("--plan-only")
    return parser.parse_args(command)


def _verify_wave(directory: Path, frozen: dict, wave: dict):
    plan = _main_plan(directory.parent / wave["series"])
    if (plan["selection"] != frozen["selection"] or plan["profile_sha256"] != frozen["profile_sha256"]
            or plan["storage"] != frozen["storage"] or plan["target_per_split"] != frozen["target_per_split"]
            or plan["max_attempts_per_method"] != 1 or plan["sha256"] != wave["plan_sha256"]):
        raise ValueError("Supplemental series differs from its approved parent frame/profile.")


def _verify_interrupted_sources(directory, state, frozen, wave, observation):
    missing = {(s["dataset"], s["split"], s["qid"], s["method"]) for s in observation["missing_slots"]}
    selected = [s for s in json.loads(Path(wave["slots_file"]).read_text())
                if s.get("classification") == "interrupted_after_model_call"
                and (s["dataset"], s["split"], s["qid"], s["method"]) in missing]
    if not selected:
        return
    jobs = {j["run_id"]: j for j in _journals(directory, state) if j["journal_series"] == frozen["series"]}
    for slot in selected:
        proof = slot["interrupted_call_proof"]
        job = jobs.get(proof["run_id"])
        if (not job or job.get("journal_plan_sha256") != frozen["sha256"] or batch._still_running(job)
                or _interrupted_call_proof(job, frozen) != proof):
            raise ValueError("Interrupted source changed since its single retry was registered.")


def _finish(directory, state, frozen, output, status, observation):
    _save(directory, state, status, **observation)
    publish_report(directory.name, batch_root=directory.parent, output=output, export_grid=True)
    return 0 if not observation["missing_slots"] else 2


def run_completion(args) -> int:
    if not 1 <= args.workers <= MAX_WORKERS or not 1 <= args.poll_seconds <= 60:
        raise ValueError(f"--workers must be 1..{MAX_WORKERS}; --poll-seconds 1..60.")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.series):
        raise ValueError("Invalid main series name.")
    args.batch_root = Path(args.batch_root).expanduser().resolve()
    directory = args.batch_root / args.series
    frozen = _main_plan(directory)
    output = Path(args.output or batch.REPO_ROOT / "tests" / "_evaluation" / f"{args.series}.json").expanduser().resolve()
    with _lock(directory / "campaign.lock"):
        state = _load_state(directory, frozen, output)
        try:
            while True:
                wait = None
                try:
                    with _lock(directory / "series.lock"):
                        current = _main_plan(directory)
                        if current["sha256"] != frozen["sha256"] or current["storage"] != frozen["storage"]:
                            raise ValueError("Main plan or storage changed while the campaign was waiting.")
                        main_status = json.loads((directory / "status.json").read_text()) if (directory / "status.json").is_file() else {}
                        if main_status.get("status") in WAITING_MAIN or not main_status:
                            wait = "waiting_main"
                        elif _live_jobs(directory, state):
                            wait = "waiting_children"
                        elif main_status.get("status") == "stopped_model_access":
                            return _finish(directory, state, frozen, output, "blocked_model_access", _observe(directory, state, frozen))
                        elif main_status.get("status") not in {"incomplete", "complete", "targeted_complete"}:
                            return _finish(directory, state, frozen, output, "blocked_main_status", _observe(directory, state, frozen))
                        else:
                            observation = _observe(directory, state, frozen)
                            if args.plan_only:
                                _save(directory, state, "preview", preview=True, **observation)
                                return 0
                            if observation["permanent_failures"]:
                                return _finish(directory, state, frozen, output, "blocked_permanent_failure", observation)
                            if not observation["missing_slots"]:
                                return _finish(directory, state, frozen, output, "complete", observation)
                            if main_status.get("status") in {"complete", "targeted_complete"}:
                                return _finish(directory, state, frozen, output, "main_quota_complete", observation)
                            if _run_rechecks(directory, state, frozen, observation):
                                _save(directory, state, "retrieval_rechecks_finished", current_recheck=None)
                                continue
                            unfinished = next((wave for wave in state["supplement_series"] if wave.get("status") != "finished"), None)
                            if unfinished:
                                wave = unfinished
                                _verify_wave(directory, frozen, wave)
                            else:
                                eligible = [slot for slot in observation["missing_slots"] if slot["classification"] in {"retryable_technical", "stochastic_nonfinal", "stochastic_missing_boxed", "repaired_yahoo_parser", "query_cache_now_available", "iterative_query_cache_now_available", "interrupted_after_model_call"}]
                                if state["supplement_series"] and state["supplement_series"][-1].get("valid_after", 0) <= state["supplement_series"][-1]["valid_before"]:
                                    # Newly demonstrated, unused recovery evidence
                                    # is distinct from blindly repeating a failed
                                    # transient retry. The two-wave cap still holds.
                                    eligible = [slot for slot in eligible if slot["classification"] != "retryable_technical"]
                                    if not eligible:
                                        return _finish(directory, state, frozen, output, "stopped_no_progress", observation)
                                if not eligible or len(state["supplement_series"]) == MAX_WAVES:
                                    return _finish(directory, state, frozen, output,
                                                   "exhausted" if eligible else "manual_review_required", observation)
                                number = len(state["supplement_series"]) + 1
                                wave = {"series": _wave_name(args.series, number), "wave": number, "valid_before": observation["valid_slots"]}
                                slot_path = directory / "campaign-waves" / f"wave-{number:02d}-slots.json"
                                slots = [{**{key: slot[key] for key in ("dataset", "split", "qid", "method", "classification")},
                                          "retry_outcomes": (["missing_answer", "budget_exhausted"] if slot["classification"] == "stochastic_nonfinal"
                                                             else ["missing_answer"] if slot["classification"] == "stochastic_missing_boxed"
                                                             else [slot.get("previous_indexed_outcome") or "execution_error"]),
                                          "stochastic_proof": slot["stochastic_proof"], "parser_repair_proof": slot["parser_repair_proof"],
                                          "missing_boxed_proof": slot["missing_boxed_proof"],
                                          "query_cache_proof": slot["query_cache_proof"], "iterative_retrieval_proof": slot["iterative_retrieval_proof"],
                                          "interrupted_call_proof": slot["interrupted_call_proof"]} for slot in eligible]
                                batch._atomic_json(slot_path, slots)
                                wave.update(slots_file=str(slot_path), slots_sha256=batch._hash(slots))
                                wave["slot_counts"] = {name: sum(slot["classification"] == name for slot in eligible)
                                                       for name in ("retryable_technical", "stochastic_nonfinal", "stochastic_missing_boxed", "repaired_yahoo_parser", "query_cache_now_available", "iterative_query_cache_now_available", "interrupted_after_model_call")}
                                prior = directory.parent / wave["series"]
                                if any((json.loads(path.read_text()).get("attempts") or []) for path in (prior / "workers").glob("*.json")):
                                    raise ValueError("Unregistered supplemental paid history exists; refusing retrospective registration.")
                                batch.run_batch(_batch_args(args, frozen, wave, plan_only=True))
                                supplemental = _main_plan(prior)
                                wave.update(registered_at=utc_now(), plan_sha256=supplemental["sha256"], status="registered",
                                            not_before_unix=time.time() + max(RETRY_COOLDOWN_SECONDS,
                                                max((slot["retry_after_seconds"] for slot in eligible), default=0)))
                                _verify_wave(directory, frozen, wave)
                                state["supplement_series"].append(wave)
                                _save(directory, state, "wave_registered", **observation)
                            if (directory / "drain").exists() or (directory.parent / wave["series"] / "drain").exists():
                                wait = "waiting_drain_removal"
                            elif time.time() < wave.get("not_before_unix", 0):
                                wait = "waiting_retry_cooldown"
                            else:
                                _verify_interrupted_sources(directory, state, frozen, wave, observation)
                                _save(directory, state, "running_wave", **observation)
                                code = batch.run_batch(_batch_args(args, frozen, wave))
                                after = _observe(directory, state, frozen)
                                result_path = directory.parent / wave["series"] / "status.json"
                                result_status = json.loads(result_path.read_text())["status"]
                                if code == 130 or result_status in {"drained", "interrupted"}:
                                    wave.update(status="registered", last_returncode=code)
                                    _save(directory, state, "interrupted" if code == 130 else "waiting_drain_removal", **after)
                                    if code == 130:
                                        return 130
                                    continue
                                wave.update(status="finished", finished_at=utc_now(), returncode=code, valid_after=after["valid_slots"])
                                _save(directory, state, "wave_finished", **after)
                                publish_report(args.series, batch_root=args.batch_root, output=output)
                                continue
                except batch.BatchBusyError:
                    wait = "waiting_lock_or_children"
                if wait:
                    _save(directory, state, wait, preview=args.plan_only)
                    if args.plan_only:
                        return 0
                    time.sleep(args.poll_seconds)
        except KeyboardInterrupt:
            _save(directory, state, "interrupted")
            return 130
        except (OSError, ValueError, KeyError, TypeError) as exc:
            _save(directory, state, "blocked_local_error", error_type=type(exc).__name__)
            raise


def add_parser(sub):
    parser = sub.add_parser("complete-series", help="Wait for one frozen main batch, then run at most two bounded technical retry waves.")
    _arguments(parser)
    parser.set_defaults(func=run_completion)
    return parser


def _arguments(parser):
    parser.add_argument("--series", required=True)
    parser.add_argument("--batch-root", type=Path, default=batch.DEFAULT_BATCH_ROOT)
    parser.add_argument("--output", type=Path, help="Official JSON/Markdown/CSV report; defaults to tests/_evaluation/<series>.json.")
    parser.add_argument("--workers", type=int, default=2, help="Parallel split workers, at most four; inference settings come exclusively from the main plan.")
    parser.add_argument("--poll-seconds", type=int, default=10)
    parser.add_argument("--plan-only", action="store_true", help="Inspect missing slots without inference, provider checks or web calls; do not wait indefinitely.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    _arguments(parser)
    return run_completion(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())

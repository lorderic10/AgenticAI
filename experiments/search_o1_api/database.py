"""Idempotent SQLite index for immutable run manifests and their call logs.

Source files are never rewritten. Paths stored by the index are relative to the
import root; identities use question/run/time metadata, not absolute paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

from .config import RunConfig
from .archive_paths import is_archived, iter_manifests, resolve_artifact
from .prompting import extract_answer, score_answer, split_thinking


DEFAULT_RUNS_ROOT = Path("tests/_runs")
DEFAULT_DATABASE = Path("tests/_db/benchmark_results.db")
_IMPORT_REVISION = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
_PROFILE_IGNORED = {
    "dataset", "split", "qid", "id", "run_id", "methods", "out_root",
    "benchmarks_root", "data_path", "force", "verbose", "api_key_env",
    "web_api_key_env", "web_cache_dir", "sample_plan", "sample_plan_path",
    "sample_plan_id", "sample_plan_sha256", "profile_sha256",
}


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _hash(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def settings_profile(config: dict[str, Any] | RunConfig) -> dict[str, Any]:
    """Model/retrieval settings independent of selected methods and run paths."""
    supplied = config.public_dict() if isinstance(config, RunConfig) else dict(config)
    settings = {**asdict(RunConfig()), **supplied}
    replay = settings.pop("ablation_replay_from", None)
    cache = settings.get("web_cache_dir")
    settings = {k: v for k, v in settings.items() if k not in _PROFILE_IGNORED
                and not ("key" in k.lower() and not k.endswith("_env"))}
    settings["replay_enabled"] = bool(replay)
    if replay:
        settings["replay_source"] = _evidence_path(replay)
    if settings.get("retrieval_backend", "pool") == "web":
        settings["web_cache_identity"] = supplied.get("web_cache_snapshot_id") or _evidence_path(cache)
    else:
        for key in ("web_provider", "web_cache_only", "web_timeout_s", "paper_web_profile", "web_cache_snapshot_id"):
            settings.pop(key, None)
    return settings


def _evidence_path(value: Any) -> str | None:
    if not value:
        return None
    path = Path(str(value)).expanduser().resolve()
    project = Path(__file__).resolve().parents[2]
    return path.relative_to(project).as_posix() if path.is_relative_to(project) else str(path)


def profile_fingerprint(config: dict[str, Any] | RunConfig) -> str:
    return _hash({"profile_version": 1, "settings": settings_profile(config)})


_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, run_id TEXT NOT NULL, benchmark TEXT NOT NULL,
    split TEXT NOT NULL, qid TEXT NOT NULL, category TEXT NOT NULL,
    task_type TEXT NOT NULL, question TEXT NOT NULL, model TEXT,
    profile_sha256 TEXT NOT NULL, sample_plan_sha256 TEXT,
    started_at TEXT, finished_at TEXT, source_path TEXT NOT NULL,
    config_json TEXT NOT NULL, record_json TEXT NOT NULL, manifest_json TEXT NOT NULL,
    archived INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS method_attempts (
    id TEXT PRIMARY KEY, run_uid TEXT NOT NULL REFERENCES runs(id),
    method TEXT NOT NULL, attempt_no INTEGER NOT NULL, origin TEXT NOT NULL,
    config_verified INTEGER NOT NULL DEFAULT 1,
    started_at TEXT, status TEXT NOT NULL, valid_final INTEGER NOT NULL,
    evaluated INTEGER NOT NULL, answer TEXT NOT NULL, think TEXT NOT NULL,
    input_tokens INTEGER, output_tokens INTEGER, total_tokens INTEGER,
    calls INTEGER NOT NULL, usage_status TEXT NOT NULL, error TEXT,
    outcome TEXT, scores_json TEXT NOT NULL, reported_scores_json TEXT NOT NULL,
    result_json TEXT NOT NULL, method_budgets_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS calls (
    id TEXT PRIMARY KEY, attempt_id TEXT NOT NULL REFERENCES method_attempts(id) ON DELETE CASCADE,
    sequence_no INTEGER NOT NULL, ts TEXT, role TEXT, turn INTEGER,
    input_tokens INTEGER, output_tokens INTEGER, total_tokens INTEGER,
    prompt TEXT NOT NULL, output TEXT NOT NULL, think TEXT NOT NULL, answer_part TEXT NOT NULL,
    finish_reason TEXT, error_type TEXT, model TEXT, usage_json TEXT NOT NULL,
    raw_json TEXT NOT NULL, source_path TEXT NOT NULL, source_line INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS calls_attempt ON calls(attempt_id,sequence_no);
CREATE INDEX IF NOT EXISTS attempts_run_method ON method_attempts(run_uid,method);
CREATE INDEX IF NOT EXISTS runs_profile_question ON runs(profile_sha256,benchmark,split,qid);
CREATE TABLE IF NOT EXISTS tool_events (
    id TEXT PRIMARY KEY, attempt_id TEXT NOT NULL REFERENCES method_attempts(id) ON DELETE CASCADE,
    source_path TEXT NOT NULL, source_line INTEGER NOT NULL, payload_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS provenance_index_entries (
    id TEXT PRIMARY KEY, source_path TEXT NOT NULL, source_line INTEGER NOT NULL,
    artifact_status TEXT NOT NULL, run_uid TEXT REFERENCES runs(id), entry_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS import_sources (
    run_uid TEXT PRIMARY KEY REFERENCES runs(id), signature TEXT NOT NULL,
    source_root TEXT NOT NULL, source_path TEXT NOT NULL
);
DROP VIEW IF EXISTS benchmark_results;
DROP VIEW IF EXISTS benchmark_results_all;
CREATE VIEW benchmark_results_all AS
SELECT a.rowid AS id,a.id AS attempt_uid,a.run_uid,r.run_id,r.benchmark,r.benchmark AS dataset,r.split,r.qid,
       r.category,r.task_type,a.method,r.model,r.question,NULLIF(a.think,'') AS think,a.answer,a.status,
       a.valid_final,a.evaluated,a.input_tokens,a.output_tokens,a.total_tokens,a.calls,
       a.usage_status,a.origin,a.attempt_no,a.started_at,r.finished_at,a.error,a.outcome,
       a.config_verified,CASE WHEN a.config_verified=1 THEN r.profile_sha256 ELSE NULL END AS profile_sha256,
       r.profile_sha256 AS inherited_profile_sha256,r.sample_plan_sha256,r.config_json AS config,
       r.config_json AS run_config,a.method_budgets_json AS method_budgets,
       a.scores_json AS scores,a.reported_scores_json AS reported_scores,
       r.source_path,r.archived,r.record_json AS record,a.output_tokens AS outputtokens,
       COALESCE((SELECT json_group_array(json_object(
           'call_id',c.id,'role',c.role,'turn',c.turn,
           'source_path',c.source_path,'source_line',c.source_line))
           FROM calls c WHERE c.attempt_id=a.id AND c.role='refiner'),'[]') AS ext_calls,
       COALESCE((SELECT json_group_array(json_object(
           'event_id',e.id,'source_path',e.source_path,'source_line',e.source_line))
           FROM tool_events e WHERE e.attempt_id=a.id),'[]') AS tool_events
FROM method_attempts a JOIN runs r ON r.id=a.run_uid;
CREATE VIEW benchmark_results AS SELECT * FROM benchmark_results_all WHERE archived=0;
PRAGMA user_version=3;
"""


def connect_database(path: str | Path = DEFAULT_DATABASE) -> sqlite3.Connection:
    """Create/open the index; ``':memory:'`` really is an in-memory database."""
    name = str(path)
    if name != ":memory:":
        Path(name).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        name = str(Path(name).expanduser().resolve())
    connection = sqlite3.connect(name, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    _ensure_schema(connection)
    return connection


def _ensure_schema(connection: sqlite3.Connection) -> None:
    previous_version = connection.execute("PRAGMA user_version").fetchone()[0]
    if previous_version not in (0, 1, 2, 3):
        raise ValueError("Unsupported benchmark database schema version.")
    if previous_version == 3:
        return
    nested = connection.in_transaction
    connection.execute("SAVEPOINT benchmark_schema" if nested else "BEGIN IMMEDIATE")
    try:
        # Recheck after taking the write lock in case another importer upgraded.
        if connection.execute("PRAGMA user_version").fetchone()[0] != 3:
            columns = {row[1] for row in connection.execute("PRAGMA table_info(method_attempts)")}
            if columns and "config_verified" not in columns:
                connection.execute("ALTER TABLE method_attempts ADD COLUMN config_verified INTEGER NOT NULL DEFAULT 1")
            run_columns = {row[1] for row in connection.execute("PRAGMA table_info(runs)")}
            if run_columns and "archived" not in run_columns:
                connection.execute("ALTER TABLE runs ADD COLUMN archived INTEGER NOT NULL DEFAULT 0")
            for statement in _SCHEMA.split(";"):
                if statement.strip():
                    connection.execute(statement)
            connection.execute("DELETE FROM import_sources")
        connection.execute("RELEASE benchmark_schema" if nested else "COMMIT")
    except Exception:
        connection.execute("ROLLBACK TO benchmark_schema" if nested else "ROLLBACK")
        if nested:
            connection.execute("RELEASE benchmark_schema")
        raise


def ensure_schema(connection: sqlite3.Connection) -> None:
    """Upgrade a connection after SQLite backup/deserialize replaced its schema."""
    _ensure_schema(connection)


def _signature(path: Path, root: Path, manifest: dict[str, Any]) -> str:
    relevant = [path]
    record = path.with_name("record.json")
    if record.is_file():
        relevant.append(record)
    if manifest.get("partial"):
        for method in manifest.get("methods", {}):
            relevant.extend((path.parent / method).glob("*.jsonl"))
    else:
        relevant.extend(path.parent.glob("*/*.jsonl"))
    files = []
    for source in sorted(set(relevant)):
        stat = source.stat()
        files.append((_relative(source, root), stat.st_size, stat.st_mtime_ns))
    return _json({"files": files, "root": str(root), "import_revision": _IMPORT_REVISION,
                  "default_profile": settings_profile(RunConfig())})


def _historical_evaluations(question, methods):
    results = {method: dict(result) for method, result in methods.items()}
    inferred = set()
    for method, result in results.items():
        if not result.get("evaluation"):
            result["evaluation"] = _scores(question, result)
            inferred.add(method)
    direct = (results.get("direct") or {}).get("evaluation")
    for method in inferred - {"direct"}:
        score = results[method]["evaluation"]
        if score["outcome"] not in {"missing_answer", "invalid_choice", "budget_exhausted"}:
            continue
        if direct and direct["outcome"] == "answered":
            score.update(backoff=direct["raw"], backoff_source="direct")
        elif direct and direct["outcome"] in {"missing_answer", "invalid_choice", "budget_exhausted"}:
            score["backoff_source"] = "direct_without_valid_answer"
        else:
            score.update(backoff=dict.fromkeys(score["raw"]), backoff_source="direct_unavailable")
    return results


def _upsert(connection: sqlite3.Connection, table: str, values: dict[str, Any]) -> None:
    columns = list(values)
    updates = ",".join(f"{name}=excluded.{name}" for name in columns if name != "id")
    connection.execute(
        f"INSERT INTO {table} ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)}) "
        f"ON CONFLICT(id) DO UPDATE SET {updates}",
        [values[name] for name in columns],
    )


def _time(value: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _relative(path: Path, root: Path) -> str:
    path, root = path.resolve(), root.resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Run source is outside its declared root: {path}")
    return path.relative_to(root).as_posix()


def _records(path: Path) -> list[tuple[int, dict[str, Any]]]:
    if not path.is_file():
        return []
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected JSON object in {path}:{line_no}")
            rows.append((line_no, value))
    return rows


def _question(manifest: dict[str, Any], path: Path) -> dict[str, Any]:
    record_path = path.with_name("record.json")
    if record_path.is_file():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        from .data import record_fingerprint
        expected = manifest.get("benchmark", {}).get("record_sha256")
        if expected and record_fingerprint(record) != expected:
            raise ValueError(f"Saved question fingerprint mismatch: {record_path}")
        return record
    benchmark, config, question = (manifest.get(key) or {} for key in ("benchmark", "config", "question"))
    dataset = benchmark.get("dataset") or config.get("dataset") or "hotpotqa"
    qid = benchmark.get("id") or question.get("qid") or manifest.get("data", {}).get("question_id")
    if not qid or not question.get("question"):
        raise ValueError(f"Cannot identify historical question in {path}")
    task = benchmark.get("task_type") or "short_answer"
    return {"id": str(qid), "dataset": dataset, "split": benchmark.get("split") or config.get("split") or str(qid).split("_", 1)[0],
            "category": benchmark.get("category") or "open_domain_qa", "task_type": task,
            "question": question["question"], "gold_answers": question.get("gold_answers", []),
            "choices": question.get("choices", {}), "test_cases": [], "metadata": {}}


def _groups(rows: list[tuple[int, dict[str, Any]]]) -> list[list[tuple[int, dict[str, Any]]]]:
    groups, group, last_turn = [], [], None
    for item in rows:
        record = item[1]
        turn = record.get("turn")
        if record.get("role", "main") == "main" and isinstance(turn, int):
            if group and last_turn is not None and turn <= last_turn:
                groups.append(group)
                group = []
            last_turn = turn
        group.append(item)
    if group:
        groups.append(group)
    return groups


def _base_group(groups, manifest):
    start, finish = _time(manifest.get("started_at")), _time(manifest.get("finished_at"))
    if start is None or finish is None:
        return len(groups) - 1 if groups else None
    matching = []
    for index, group in enumerate(groups):
        times = [_time(row.get("ts")) for _, row in group]
        times = [value for value in times if value is not None]
        if not times or all(start - timedelta(seconds=2) <= value <= finish + timedelta(seconds=2) for value in times):
            matching.append(index)
    return matching[-1] if matching else None


def _usage(record):
    response = record.get("response") or {}
    usage = response.get("usage") or {}
    if usage:
        def count(value):
            if isinstance(value, bool) or value is None:
                return None
            try:
                number = int(value)
            except (TypeError, ValueError, OverflowError):
                return None
            return number if number >= 0 and number == value else None
        p = count(usage.get("prompt_tokens", usage.get("input_tokens")))
        c = count(usage.get("completion_tokens", usage.get("output_tokens")))
        total = count(usage.get("total_tokens"))
        return p, c, total if total is not None else p + c if p is not None and c is not None else None
    tokens = record.get("tokens") or {}
    if response.get("error") or response.get("error_type") or not response.get("text"):
        return None, None, None
    if tokens:
        return tokens.get("prompt"), tokens.get("completion"), tokens.get("total")
    return None, None, None


def _thinking(record):
    output = str((record.get("response") or {}).get("text") or "")
    think, answer = split_thinking(output)
    prompt = str(record.get("prompt") or "")
    if not think and output and prompt.rfind("<think>") > prompt.rfind("</think>"):
        return output, ""
    return think, answer


def _derived(group, question):
    main = [r for _, r in group if r.get("role", "main") == "main"]
    text = "".join(str((row.get("response") or {}).get("text") or "") for row in main)
    answer = extract_answer(text, question["task_type"], question.get("choices"))
    error = next(((r.get("response") or {}).get("error") for r in reversed(main) if (r.get("response") or {}).get("error")), None)
    status = "error" if error else "finished" if answer else "missing_code" if question["task_type"] == "code_generation" else "missing_boxed"
    return {"status": status, "answer": answer, "error": error}


def _scores(question, result):
    """Rescore text tasks; importing a database never executes generated code."""
    status, answer = result.get("status", "unknown"), result.get("answer") or ""
    task = question["task_type"]
    metrics = {"short_answer": ("em", "f1"), "math": ("math_equiv",),
               "multiple_choice": ("choice_accuracy",), "code_generation": ("public_pass_at_1",)}[task]
    raw = dict.fromkeys(metrics)
    error_type = None
    if status in {"dry_run", "not_applicable", "not_run"}:
        outcome = status
    elif status == "error":
        last = (result.get("error") or "").strip().rpartition("\n")[2]
        error_type = last.partition(":")[0].rsplit(".", 1)[-1] or "unknown"
        outcome = ("budget_exhausted" if error_type in {"BudgetExceeded", "ContextExceeded"}
                   else "evidence_mismatch" if error_type == "EvidenceMismatchError" else "execution_error")
    elif not answer.strip():
        outcome = "missing_answer"
    elif task == "multiple_choice" and answer not in question.get("choices", {}):
        outcome = "invalid_choice"
    else:
        outcome = "answered"
    if outcome in {"missing_answer", "invalid_choice", "budget_exhausted"}:
        raw = dict.fromkeys(metrics, 0.0)
    elif outcome == "answered" and task != "code_generation":
        scored = score_answer(answer, question.get("gold_answers", []), task_type=task, choices=question.get("choices"))
        raw = {metric: scored["em" if metric == "choice_accuracy" else metric] for metric in metrics}
    return {"status": status, "outcome": outcome, "raw": raw, "backoff": raw,
            "backoff_source": "self" if any(value is not None for value in raw.values()) else None,
            "error_type": error_type, "code_tests": None,
            "grading_status": "not_executed_during_import" if task == "code_generation" else "scored"}


def _store_attempt(connection, root, run_uid, method, number, origin, result, group,
                   log_path, question, manifest, warnings):
    key = "manifest" if origin == "manifest" else _hash(group[0][1])
    attempt_id = _hash({"run": run_uid, "method": method, "attempt": key})
    main = [r for _, r in group if r.get("role", "main") == "main"]
    thinking = "\n\n".join(_thinking(row)[0] for row in main if _thinking(row)[0])
    successful = [row for _, row in group if not (row.get("response") or {}).get("error")
                  and ((row.get("response") or {}).get("usage") or (row.get("response") or {}).get("text"))]
    numbers = [_usage(row) for _, row in group]
    if any(value is not None for group in numbers for value in group):
        totals = tuple(sum(known) if (known := [value[i] for value in numbers if value[i] is not None]) else None for i in range(3))
        usage_status = "recorded" if all(value is not None for group in numbers for value in group) else "partial"
    elif origin == "manifest" and result.get("status") != "error" and result.get("calls", 0):
        totals = tuple(result.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens"))
        usage_status = "manifest_only"
    else:
        totals, usage_status = (None, None, None), "unavailable"
    scores = result.get("evaluation") or _scores(question, result)
    answer, status = result.get("answer") or "", result.get("status") or "unknown"
    valid = scores.get("outcome") == "answered" and bool(answer.strip()) and any(
        row.get("role", "main") == "main" and (row.get("response") or {}).get("text") for row in successful
    )
    reported = {k: result[k] for k in ("em", "f1", "substring_acc", "math_equiv", "public_pass_at_1", "evaluated") if k in result}
    _upsert(connection, "method_attempts", {
        "id": attempt_id, "run_uid": run_uid, "method": method, "attempt_no": number,
        "origin": origin, "config_verified": int(origin == "manifest"),
        "started_at": group[0][1].get("ts") if group else manifest.get("started_at"),
        "status": status, "valid_final": int(valid),
        "evaluated": int(any(value is not None for value in scores.get("raw", {}).values())),
        "answer": answer, "think": thinking, "input_tokens": totals[0],
        "output_tokens": totals[1], "total_tokens": totals[2], "calls": len(successful),
        "usage_status": usage_status, "error": result.get("error"),
        "outcome": scores.get("outcome"), "scores_json": _json(scores),
        "reported_scores_json": _json(reported), "result_json": _json(result),
        "method_budgets_json": _json((manifest.get("method_budgets") or {}).get(method, {})),
    })
    connection.execute("DELETE FROM calls WHERE attempt_id=?", (attempt_id,))
    for sequence, (line, record) in enumerate(group):
        response = record.get("response") or {}
        output = str(response.get("text") or "")
        think, answer_part = _thinking(record)
        values = _usage(record)
        usage = dict(response.get("usage") or {})
        transport = response.get("attempts")
        if isinstance(transport, int) and not isinstance(transport, bool) and transport > 0:
            # Sparse index metadata avoids re-reading multi-megabyte prompt
            # BLOBs merely to count transport replays in live token reports.
            usage["__transport_attempts"] = transport
        _upsert(connection, "calls", {
            "id": _hash({"attempt": attempt_id, "sequence": sequence, "record": record}),
            "attempt_id": attempt_id, "sequence_no": sequence, "ts": record.get("ts"),
            "role": record.get("role", "main"), "turn": record.get("turn"),
            "input_tokens": values[0], "output_tokens": values[1], "total_tokens": values[2],
            "prompt": str(record.get("prompt") or ""), "output": output, "think": think,
            "answer_part": answer_part, "finish_reason": response.get("finish_reason"),
            "error_type": response.get("error_type"), "model": response.get("model"),
            "usage_json": _json(usage), "raw_json": _json(record),
            "source_path": _relative(log_path, root), "source_line": line,
        })
    if origin == "manifest":
        connection.execute("DELETE FROM tool_events WHERE attempt_id=?", (attempt_id,))
        for name in ("tool_events.jsonl", "retrieval_calls.jsonl"):
            event_path = log_path.with_name(name)
            for line, event in _records(event_path):
                _upsert(connection, "tool_events", {
                    "id": _hash({"attempt": attempt_id, "file": name, "line": line, "event": event}),
                    "attempt_id": attempt_id, "source_path": _relative(event_path, root),
                    "source_line": line, "payload_json": _json(event),
                })
    return attempt_id


def import_manifest(connection: sqlite3.Connection, manifest_path: str | Path,
                    runs_root: str | Path = DEFAULT_RUNS_ROOT) -> dict[str, Any]:
    """Import one finished manifest and log-only retries in one transaction."""
    root = Path(runs_root).resolve()
    path = resolve_artifact(Path(manifest_path).resolve(), root)
    source = _relative(path, root)
    if connection.execute("PRAGMA user_version").fetchone()[0] != 3:
        _ensure_schema(connection)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("methods"), dict):
        raise ValueError(f"Invalid run manifest: {path}")
    signature = _signature(path, root, manifest)
    previous = connection.execute("SELECT run_uid FROM import_sources WHERE source_root=? AND source_path=? AND signature=?",
                                  (str(root), source, signature)).fetchone()
    if previous:
        ids = [row[0] for row in connection.execute("SELECT id FROM method_attempts WHERE run_uid=?", (previous[0],))]
        return {"run_uid": previous[0], "attempt_ids": ids, "attempts": len(ids), "warnings": [], "unchanged": True}
    question = _question(manifest, path)
    config = manifest.get("config") or {}
    run_id = str(manifest.get("run_id") or path.parent.name)
    uid = _hash({"dataset": question["dataset"], "split": question["split"], "qid": question["id"],
                 "run_id": run_id, "started_at": manifest.get("started_at")})
    warnings, attempt_ids = [], []
    with connection:
        _upsert(connection, "runs", {
            "id": uid, "run_id": run_id, "benchmark": question["dataset"], "split": question["split"],
            "qid": question["id"], "category": question.get("category") or "open_domain_qa",
            "task_type": question["task_type"], "question": question["question"], "model": config.get("model"),
            "profile_sha256": profile_fingerprint(config),
            "sample_plan_sha256": (manifest.get("sample_plan") or {}).get("sha256"),
            "started_at": manifest.get("started_at"), "finished_at": manifest.get("finished_at"),
            "source_path": source, "archived": int(is_archived(path)),
            "config_json": _json(config), "record_json": _json(question), "manifest_json": _json(manifest),
        })
        methods = _historical_evaluations(question, manifest["methods"])
        if not manifest.get("partial"):
            for log in path.parent.glob("*/calls.jsonl"):
                methods.setdefault(log.parent.name, {})
        for method, reported in methods.items():
            log = path.parent / method / "calls.jsonl"
            groups = _groups(_records(log))
            base = _base_group(groups, manifest)
            if reported:
                attempt_ids.append(_store_attempt(connection, root, uid, method, 0, "manifest", reported,
                    groups[base] if base is not None else [], log, question, manifest, warnings))
            for index, group in enumerate(groups):
                if reported and index == base:
                    continue
                derived = _derived(group, question)
                attempt_ids.append(_store_attempt(connection, root, uid, method, index + 1, "log_retry", derived,
                    group, log, question, manifest, warnings))
                warnings.append(f"{source}: {method} has a separate log-only attempt; parent config is inherited.")
        connection.execute(
            "INSERT INTO import_sources(run_uid,signature,source_root,source_path) VALUES (?,?,?,?) "
            "ON CONFLICT(run_uid) DO UPDATE SET signature=excluded.signature,source_root=excluded.source_root,source_path=excluded.source_path",
            (uid, signature, str(root), source),
        )
    return {"run_uid": uid, "attempt_ids": attempt_ids, "attempts": len(attempt_ids), "warnings": warnings, "unchanged": False}


def _import_indexes(connection, root):
    candidates = [root / "runs.jsonl"]
    provenance = root.parent / "_plans" / "provenance"
    if provenance.is_dir():
        candidates.extend(provenance.rglob("runs.jsonl"))
    for path in candidates:
        if not path.is_file():
            continue
        source = Path(os.path.relpath(path.resolve(), root.resolve())).as_posix()
        for line, entry in _records(path):
            run_id, qid, dataset = entry.get("run_id"), entry.get("qid"), entry.get("dataset")
            matched = connection.execute(
                "SELECT id,archived FROM runs WHERE run_id=? AND qid=? AND (? IS NULL OR benchmark=?)",
                (run_id, qid, dataset, dataset),
            ).fetchone()
            _upsert(connection, "provenance_index_entries", {
                "id": _hash({"source_name": path.name, "entry": entry}), "source_path": source,
                "source_line": line, "artifact_status": ("archived_manifest" if matched[1] else "verified_manifest") if matched else "missing_artifacts",
                "run_uid": matched[0] if matched else None, "entry_json": _json(entry),
            })
    connection.commit()


def import_runs(connection: sqlite3.Connection, runs_root: str | Path = DEFAULT_RUNS_ROOT,
                *, manifest_paths: Iterable[str | Path] | None = None) -> dict[str, Any]:
    """Catalog active and retired manifests, retaining stable IDs after moves.

    ``benchmark_results`` exposes active results only; the historical
    ``benchmark_results_all`` view includes retired attempts and their links.
    """
    root = Path(runs_root).resolve()
    if not root.is_dir():
        raise ValueError(f"Run root does not exist: {root}")
    paths = (sorted(Path(p).resolve() for p in manifest_paths) if manifest_paths is not None
             else list(iter_manifests(root, include_archived=True)))
    stats: dict[str, Any] = {"manifests": 0, "attempts": 0, "unchanged": 0, "skipped": 0, "warnings": []}
    for path in paths:
        try:
            info = import_manifest(connection, path, root)
            stats["manifests"] += 1
            stats["attempts"] += info["attempts"]
            stats["unchanged"] += bool(info.get("unchanged"))
            stats["warnings"].extend(info["warnings"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            stats["skipped"] += 1
            stats["warnings"].append(f"{path.name}: {type(exc).__name__}: {exc}")
    if manifest_paths is None:
        _import_indexes(connection, root)
    stats["database_runs"] = connection.execute("SELECT count(*) FROM runs").fetchone()[0]
    stats["database_attempts"] = connection.execute("SELECT count(*) FROM method_attempts").fetchone()[0]
    stats["database_calls"] = connection.execute("SELECT count(*) FROM calls").fetchone()[0]
    stats["active_runs"] = connection.execute("SELECT count(*) FROM runs WHERE archived=0").fetchone()[0]
    stats["archived_runs"] = connection.execute("SELECT count(*) FROM runs WHERE archived=1").fetchone()[0]
    return stats


def add_parser(sub) -> argparse.ArgumentParser:
    parser = sub.add_parser("import-db", help="Index saved manifests and call logs in SQLite; no model calls.")
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--db", type=Path, default=DEFAULT_DATABASE)
    parser.set_defaults(func=run_import)
    return parser


def run_import(args) -> int:
    connection = connect_database(args.db)
    try:
        stats = import_runs(connection, args.runs_root)
    finally:
        connection.close()
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return int(bool(stats["skipped"]))

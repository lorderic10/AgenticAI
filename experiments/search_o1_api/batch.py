"""Resume comparable benchmark trials until each split reaches its answer quota.

The candidate order and settings are frozen before inference. Splits share FIFO
admission for each question attempt, with sequential questions per split. Children defer the
shared index/database; only the coordinator updates these after workers stop.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import math
import os
import queue
import random
import re
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from benchmarks import list_benchmarks, load_questions

from .config import RunConfig
from .archive_paths import question_relative_path
from .data import record_fingerprint
from .records import utc_now


METHODS = ("direct", "std_rag", "agentic_rag", "search_o1")
ALL_METHODS = (*METHODS, "search_o1_raw")
DEFAULT_RUNS_ROOT = Path("tests/_runs")
DEFAULT_BATCH_ROOT = Path("tests/_batches")
DEFAULT_DB = Path("tests/_db/benchmark_results.db")
MAX_WORKERS = 8
SNAPSHOT_MEMORY_LIMIT_BYTES = 64 * 1024 * 1024
REPO_ROOT = Path(__file__).resolve().parents[2]


class BatchBusyError(RuntimeError):
    pass


class BatchCancelledError(RuntimeError):
    pass


class FairJobSlots:
    """FIFO admission per question attempt; SQLite stays in each split thread."""

    def __init__(self, limit: int, *, start_after=0):
        self.limit = limit
        self.condition = threading.Condition()
        self.waiting = deque()
        self.active = 0
        self.admissions = start_after

    def acquire(self, stop, drained) -> int | None:
        ticket = object()
        with self.condition:
            self.waiting.append(ticket)
            try:
                while True:
                    if stop.is_set() or drained():
                        self.waiting.remove(ticket)
                        self.condition.notify_all()
                        return None
                    if self.waiting[0] is ticket and self.active < self.limit:
                        self.waiting.popleft()
                        self.active += 1
                        self.admissions += 1
                        self.condition.notify_all()
                        return self.admissions
                    self.condition.wait(timeout=0.2)
            except BaseException:
                if ticket in self.waiting:
                    self.waiting.remove(ticket)
                    self.condition.notify_all()
                raise

    def release(self):
        with self.condition:
            if self.active <= 0:
                raise RuntimeError("No question-attempt admission is held.")
            self.active -= 1
            self.condition.notify_all()

    def snapshot(self):
        with self.condition:
            return {"policy": "fifo_question_attempts", "process_limit": self.limit,
                    "active_attempts": self.active, "waiting_attempts": len(self.waiting)}


def _methods(value=None) -> tuple[str, ...]:
    values = tuple(part.strip() for part in value.split(",") if part.strip()) if isinstance(value, str) else tuple(value or ALL_METHODS)
    if not values or len(set(values)) != len(values) or set(values) - set(ALL_METHODS):
        raise ValueError(f"Select unique methods from {','.join(ALL_METHODS)}.")
    return values


def _required(selection: dict | None) -> tuple[str, ...]:
    # Version-one batch plans did not declare this field and always used four.
    return _methods(selection["methods"]) if selection and "methods" in selection else METHODS


def _target(group: dict, maximum: int) -> int:
    if group.get("documented_shortfall", 0) > 0 or group.get("documented_target_cap") is not None:
        return min(maximum, group["available_count"])
    return maximum


def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode()).hexdigest()


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@contextmanager
def series_lock(directory: Path):
    """OS-owned lock releases on crashes; a stale file does not block resume."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "series.lock").open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise BatchBusyError("This batch series is already running.") from None
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps({"pid": os.getpid(), "started_at": utc_now()}))
        handle.flush()
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _settings(args: argparse.Namespace) -> RunConfig:
    fields = RunConfig.__dataclass_fields__
    cfg = RunConfig(**{name: getattr(args, name) for name in fields if hasattr(args, name)})
    cfg.dataset = "all"
    cfg.methods = _methods(getattr(args, "_resolved_methods", None) or getattr(args, "methods", None))
    cfg.out_root = str(Path(args.runs_root).expanduser().resolve())
    cfg.benchmarks_root = str(Path(args.benchmarks_root).expanduser().resolve())
    cfg.web_cache_dir = str(Path(cfg.web_cache_dir).expanduser().resolve())
    if cfg.tokenizer_path and Path(cfg.tokenizer_path).expanduser().exists():
        cfg.tokenizer_path = str(Path(cfg.tokenizer_path).expanduser().resolve())
    cfg.dry_run = cfg.force = False
    if args.paper_defaults:
        cfg.apply_paper_defaults()
    for name in ("max_tokens_per_call", "max_refiner_tokens", "max_context_tokens", "max_total_output_tokens",
                 "max_turns", "top_k_docs", "max_doc_chars", "timeout_s", "web_timeout_s"):
        if not math.isfinite(getattr(cfg, name)) or getattr(cfg, name) <= 0:
            raise ValueError(f"{name} must be positive.")
    if cfg.max_search_limit < 0 or cfg.max_fetch_limit < 0 or cfg.max_retries < 0:
        raise ValueError("Search/fetch/retry limits must be nonnegative.")
    return cfg


def selection(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(args.benchmarks_root).expanduser().resolve()
    catalog = {entry["id"]: entry for entry in list_benchmarks(root)}
    datasets = args.dataset or ["all"]
    if "all" in datasets and datasets != ["all"]:
        raise ValueError("Use --dataset all by itself.")
    unknown = set(datasets) - set(catalog) - {"all"}
    if unknown:
        raise ValueError(f"Unknown benchmark(s): {', '.join(sorted(unknown))}.")
    if args.split and (datasets == ["all"] or len(datasets) != 1 or args.all_splits):
        raise ValueError("--split requires one benchmark and cannot be combined with --all-splits.")
    groups = []
    source = None
    requested_methods = _methods(args.methods) if getattr(args, "methods", None) else None
    required = requested_methods or ALL_METHODS
    if args.sample_plan:
        from .sample import load_sample_plan
        if args.split or args.all_splits:
            raise ValueError("The sample plan defines splits; remove --split/--all-splits.")
        plan = load_sample_plan(args.sample_plan, root=root)
        required = _methods(plan["scope"]["methods"])
        if requested_methods is not None and requested_methods != required:
            raise ValueError("--methods must match the frozen sample plan; derive a new plan to extend its methods.")
        source = {"file": str(Path(args.sample_plan).expanduser().resolve()),
                  "plan_id": plan["plan_id"], "sha256": plan["sha256"]}
        for group in plan["benchmarks"]:
            if datasets != ["all"] and group["dataset"] not in datasets:
                continue
            selected_group = {"dataset": group["dataset"], "split": group["split"],
                           "ids": group["ids"], "file_sha256": group["file_sha256"],
                           "available_count": group["selected_count"]}
            if not getattr(args, "_legacy_batch", False) and group.get("shortfall", 0):
                selected_group["documented_shortfall"] = group["shortfall"]
            if not getattr(args, "_legacy_batch", False) and group.get("requested_quota", 0) < plan.get("default_quota", 0):
                selected_group["documented_target_cap"] = group["selected_count"]
                selected_group["target_cap_reason"] = "sample_quota_override"
            groups.append(selected_group)
        missing = set(datasets) - {group["dataset"] for group in groups} - {"all"}
        if missing:
            raise ValueError("Requested benchmark is not present in the sample plan.")
    else:
        for dataset, entry in catalog.items():
            if datasets != ["all"] and dataset not in datasets:
                continue
            splits = list(entry["splits"]) if args.all_splits else [args.split or entry["default_split"]]
            for split in splits:
                if split not in entry["splits"]:
                    raise ValueError(f"Unknown split {split!r} for {dataset}.")
                records = load_questions(dataset, split=split, root=root)
                ids = [record["id"] for record in records]
                if args.order == "seeded":
                    random.Random(f"{args.selection_seed}:{dataset}:{split}").shuffle(ids)
                groups.append({"dataset": dataset, "split": split, "ids": ids,
                               "file_sha256": entry["splits"][split]["sha256"], "available_count": len(ids)})
    if not groups:
        raise ValueError("No benchmark splits selected.")
    if args.retrieval_backend == "pool":
        for group in groups:
            records = load_questions(group["dataset"], split=group["split"], root=root)
            with_documents = {record["id"] for record in records if record.get("documents")}
            group["excluded_without_documents"] = [qid for qid in group["ids"] if qid not in with_documents]
            group["ids"] = [qid for qid in group["ids"] if qid in with_documents]
    selected = {"kind": "sample_plan" if source else "catalog", "sample_plan": source,
            "catalog_sha256": _file_hash(root / "catalog.json"),
            "order": "frozen_plan" if source else args.order,
            "selection_seed": None if source else args.selection_seed, "groups": groups}
    if not getattr(args, "_legacy_batch", False):
        selected.update(methods=list(required), completion="valid_final")
        for group in groups:
            records = load_questions(group["dataset"], split=group["split"], ids=group["ids"], root=root)
            group["record_sha256"] = {record["id"]: record_fingerprint(record) for record in records}
            if source:
                from . import sample
                compatible = getattr(sample, "compatible_source_plan_shas", None)
                if plan.get("lineage") and compatible is None:
                    raise ValueError("This sample lineage requires the updated sample-plan reader.")
                group["accepted_sample_plan_shas"] = {
                    record["id"]: (compatible(plan, group["dataset"], group["split"], record["id"],
                                            record_sha256=group["record_sha256"][record["id"]])
                                   if compatible else [source["sha256"]]) for record in records}
    args._resolved_methods = required
    return selected


class _Snapshot:
    def __init__(self, connection, temporary, source_bytes, import_report):
        self.connection = connection
        self.temporary = temporary
        self.storage_info = {"storage": "disk" if temporary else "memory", "source_database_bytes": source_bytes}
        self.import_report = import_report

    def __getattr__(self, name):
        return getattr(self.connection, name)

    def close(self):
        try:
            self.connection.close()
        finally:
            if self.temporary:
                self.temporary.cleanup()


def _snapshot(db_path: Path, runs_root: Path, *, force_disk=False):
    from .database import ensure_schema, connect_database, import_runs
    source_bytes = db_path.stat().st_size if db_path.is_file() else 0
    wal = db_path.with_name(db_path.name + "-wal")
    source_bytes += wal.stat().st_size if wal.is_file() else 0
    temporary = (tempfile.TemporaryDirectory(prefix=".quota-snapshot-", dir=db_path.parent if db_path.parent.is_dir() else None)
                 if force_disk or source_bytes > SNAPSHOT_MEMORY_LIMIT_BYTES else None)
    conn = connect_database(Path(temporary.name) / "snapshot.sqlite" if temporary else ":memory:")
    try:
        conn.execute("PRAGMA cache_size=-8192")
        conn.execute("PRAGMA temp_store=FILE")
        if db_path.is_file():
            original = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
            try:
                original.backup(conn)
            finally:
                original.close()
            ensure_schema(conn)
        import_report = import_runs(conn, runs_root) if runs_root.is_dir() else {"warnings": [], "skipped": 0}
        conn.commit()
        conn.execute("PRAGMA journal_mode=" + ("DELETE" if temporary else "MEMORY"))
        return _Snapshot(conn, temporary, source_bytes, import_report)
    except BaseException:
        conn.close()
        if temporary:
            temporary.cleanup()
        raise


def _quota_rows(rows: list[dict]) -> list[dict]:
    """Never serialize full prompts, raw outputs, records or call logs to workers."""
    fields = ("id", "attempt_uid", "run_uid", "dataset", "split", "qid", "method", "valid_final",
              "source_path", "profile_sha256", "sample_plan_sha256", "archived", "outcome", "status",
              "started_at", "record_sha256", "source_kind", "source_profile_sha256", "setting_differences",
              "snippet_fallback_count")
    return [{key: row.get(key) for key in fields} for row in rows]


def _read_carry(path: Path, profile: str, selected: dict) -> dict:
    carry = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(carry, dict) or carry.get("sha256") != _hash({key: value for key, value in carry.items() if key != "sha256"}):
        raise ValueError("Carry-in file hash mismatch.")
    sample_sha = (selected["sample_plan"] or {}).get("sha256")
    if carry.get("sample_plan_sha256") != sample_sha or carry.get("target_profile_sha256") != profile:
        raise ValueError("Carry-in target profile/sample plan does not match this batch.")
    frame = {(group["dataset"], group["split"], qid): group.get("record_sha256", {}).get(qid)
             for group in selected["groups"] for qid in group["ids"]}
    if not isinstance(carry.get("slots"), list):
        raise ValueError("Carry-in slots must be an array.")
    seen = set()
    for slot in carry["slots"]:
        if not isinstance(slot, dict) or any(not isinstance(slot.get(name), str) or not slot[name]
                                             for name in ("dataset", "split", "qid", "method", "attempt_uid",
                                                          "source_profile_sha256", "record_sha256")):
            raise ValueError("Every carry-in slot needs string identities, a source profile and a record fingerprint.")
        key = slot["dataset"], slot["split"], slot["qid"]
        cell = (*key, slot["method"])
        if (cell in seen
                or not slot.get("attempt_uid") or not slot.get("source_profile_sha256")):
            raise ValueError("Carry-in contains an unplanned, duplicate or unverified slot.")
        if key in frame and slot["method"] in _required(selected) and (
                not frame[key] or frame[key] != slot.get("record_sha256")):
            raise ValueError("Carry-in question fingerprint does not match the selected frame.")
        seen.add(cell)
    return {**carry, "file": str(path.resolve())}


def _carry_rows(conn, selected: dict, profile: str, target_settings: dict | None) -> list[dict]:
    from .database import settings_profile
    carry = selected.get("carry_in")
    if not carry:
        return []
    if target_settings is None:
        raise ValueError("Carry-in validation requires the frozen target settings.")
    if carry["target_profile_sha256"] != profile:
        raise ValueError("Frozen carry-in target profile changed.")
    if carry["sha256"] != _hash({key: value for key, value in carry.items() if key not in {"file", "sha256"}}):
        raise ValueError("Frozen carry-in hash mismatch.")
    frame = {(group["dataset"], group["split"], qid): group.get("record_sha256", {}).get(qid)
             for group in selected["groups"] for qid in group["ids"]}
    rows = []
    for slot in carry["slots"]:
        key = slot["dataset"], slot["split"], slot["qid"]
        if key not in frame or slot["method"] not in _required(selected):
            continue
        if frame[key] != slot["record_sha256"]:
            raise ValueError("Frozen carry-in fingerprint differs from the selected question.")
        saved = conn.execute(
            "SELECT id,attempt_uid,run_uid,dataset,split,qid,method,valid_final,config_verified,profile_sha256,"
            "record,config,archived,source_path,sample_plan_sha256,outcome,status,started_at "
            "FROM benchmark_results_all WHERE attempt_uid=?", (slot["attempt_uid"],)).fetchone()
        if saved is None:
            raise ValueError("A named carry-in attempt is missing from the database.")
        row = dict(saved)
        key = row["dataset"], row["split"], row["qid"], row["method"]
        expected = slot["dataset"], slot["split"], slot["qid"], slot["method"]
        if (key != expected or not row["valid_final"] or not row["config_verified"]
                or row["profile_sha256"] != slot["source_profile_sha256"]
                or record_fingerprint(json.loads(row["record"])) != slot["record_sha256"]):
            raise ValueError("A named carry-in attempt fails its identity, profile, record or valid-final check.")
        # A manual, named exception to the protocol boundary is never an
        # implicit equivalence. Still verify the actual generation settings.
        source_settings = settings_profile(json.loads(row["config"]))
        generation = ("model", "base_url", "tokenizer_path", "prompt_family", "thinking", "temperature",
                      "top_p", "top_k", "repetition_penalty", "seed", "max_tokens_per_call",
                      "max_context_tokens", "max_total_output_tokens")
        retrieval = ("retrieval_backend", "web_provider", "web_cache_identity", "web_cache_only",
                     "top_k_docs", "max_doc_chars", "max_search_limit", "max_fetch_limit", "max_turns",
                     "max_refiner_tokens", "paper_defaults") if row["method"] != "direct" else ()
        if any(source_settings.get(name) != target_settings.get(name) for name in (*generation, *retrieval)):
            raise ValueError("A named carry-in attempt has incompatible generation or retrieval settings.")
        if conn.execute("SELECT 1 FROM calls WHERE attempt_id=? AND error_type IS NOT NULL LIMIT 1",
                        (row["attempt_uid"],)).fetchone():
            raise ValueError("Carry-in method contains a recorded model-call error.")
        fallback_count = 0
        for event in conn.execute("SELECT payload_json FROM tool_events WHERE attempt_id=?", (row["attempt_uid"],)):
            tool = json.loads(event[0])
            if row["method"] == "direct":
                raise ValueError("Direct carry-in cannot contain retrieval/tool activity.")
            fallback_count += tool.get("status") == "snippet_fallback"
            if tool.get("status") in {"error", "partial_error"} or (
                tool.get("status") != "snippet_fallback" and (tool.get("error") or tool.get("failures"))):
                raise ValueError("Carry-in method contains a recorded retrieval/tool error.")
        if row["method"] == "direct" and conn.execute(
            "SELECT 1 FROM calls WHERE attempt_id=? AND role!='main' LIMIT 1", (row["attempt_uid"],)).fetchone():
            raise ValueError("Direct carry-in cannot contain refiner activity.")
        row.update(source_kind="explicit_carry_in", source_profile_sha256=slot["source_profile_sha256"],
                   snippet_fallback_count=fallback_count,
                   setting_differences={name: {"source": source_settings.get(name), "target": target_settings.get(name)}
                                        for name in set(source_settings) | set(target_settings)
                                        if source_settings.get(name) != target_settings.get(name)})
        rows.append(row)
    return rows


def _rows(conn, profile: str, sample_sha: str | None, selected: dict | None = None,
          target_settings: dict | None = None) -> list[dict[str, Any]]:
    scopes, hashes = {}, {}
    if selected:
        for group in selected["groups"]:
            for qid in group["ids"]:
                key = group["dataset"], group["split"], qid
                scopes[key] = group.get("accepted_sample_plan_shas", {}).get(qid, [sample_sha])
                hashes[key] = group.get("record_sha256", {}).get(qid)
    allowed_shas = list(dict.fromkeys(sha for values in scopes.values() for sha in values)) if scopes else [sample_sha]
    placeholders = ",".join("?" for _ in allowed_shas)
    rows = [dict(row) for row in conn.execute(
        "SELECT b.id,b.attempt_uid,b.run_uid,b.run_id,b.dataset,b.split,b.qid,b.method,b.valid_final,b.source_path,"
        "b.profile_sha256,b.sample_plan_sha256,b.archived,b.outcome,b.status,b.started_at,"
        "json_extract(r.manifest_json,'$.benchmark.record_sha256') AS record_sha256 "
        "FROM benchmark_results b JOIN runs r ON r.id=b.run_uid WHERE b.profile_sha256=? AND "
        f"(b.sample_plan_sha256 IN ({placeholders}) OR (b.sample_plan_sha256 IS NULL AND ?)) "
        "ORDER BY b.started_at,b.source_path,b.id", (profile, *allowed_shas, None in allowed_shas))]
    if scopes:
        rows = [row for row in rows if (key := (row["dataset"], row["split"], row["qid"])) in scopes
                and row["sample_plan_sha256"] in scopes[key]
                and (not hashes[key] or row["record_sha256"] == hashes[key])]
    for row in rows:
        row.update(source_kind="compatible_existing" if row["sample_plan_sha256"] == sample_sha else "plan_lineage",
                   source_profile_sha256=row["profile_sha256"])
    if selected:
        known = {row["attempt_uid"] for row in rows}
        rows.extend(row for row in _carry_rows(conn, selected, profile, target_settings) if row["attempt_uid"] not in known)
    return rows


def _index_rows(rows: list[dict]) -> dict[tuple[str, str, str], dict[str, dict]]:
    found = defaultdict(dict)
    for row in rows:
        if row["method"] in ALL_METHODS and row["valid_final"]:
            found[row["dataset"], row["split"], row["qid"]].setdefault(row["method"], row)
    return dict(found)


def _valid_methods(rows, dataset: str, split: str, qid: str) -> dict[str, dict]:
    indexed = rows if isinstance(rows, dict) else _index_rows(rows)
    return indexed.get((dataset, split, qid), {})


def _group_status(group: dict, rows: list[dict], maximum: int, methods=METHODS) -> dict:
    complete, partial = [], []
    indexed = _index_rows(rows)
    for qid in group["ids"]:
        valid = {method: row for method, row in _valid_methods(indexed, group["dataset"], group["split"], qid).items() if method in methods}
        selected = {method: {"id": row["id"], "attempt_uid": row["attempt_uid"],
                             "run_uid": row["run_uid"], "source_path": row["source_path"],
                             "source_kind": row.get("source_kind", "compatible_existing"),
                             "source_profile_sha256": row.get("source_profile_sha256"),
                             "archived": bool(row.get("archived")),
                             "snippet_fallback_count": row.get("snippet_fallback_count", 0),
                             "setting_differences": row.get("setting_differences", {})}
                    for method, row in valid.items()}
        if len(valid) == len(methods):
            complete.append({"qid": qid, "methods": selected})
        elif valid:
            partial.append({"qid": qid, "methods": selected,
                            "missing_methods": [method for method in methods if method not in valid]})
    target = _target(group, maximum)
    return {"dataset": group["dataset"], "split": group["split"],
            "target": target, "requested_target": maximum, "available": len(group["ids"]),
            "methods": list(methods), "completion": "valid_final",
            "complete_count": len(complete), "quota_count": min(target, len(complete)),
            "remaining": max(0, target - len(complete)),
            "complete": complete, "partial": partial}


def _execution(args, selected: dict) -> dict:
    allowed = {"execution_error", "missing_answer", "budget_exhausted", "invalid_choice", "evidence_mismatch"}
    methods = _methods(args.only_methods) if getattr(args, "only_methods", None) else _required(selected)
    if set(methods) - set(_required(selected)):
        raise ValueError("--only-methods contains a method outside the frozen plan.")
    frame = {(group["dataset"], group["split"], qid) for group in selected["groups"] for qid in group["ids"]}
    requested = getattr(args, "only_ids", None)
    slot_path = getattr(args, "only_slots", None)
    if slot_path and (requested or args.only_methods):
        raise ValueError("--only-slots cannot be combined with --only-ids/--only-methods.")
    slots = []
    slot_outcomes = {}
    if slot_path:
        raw_slots = json.loads(Path(slot_path).read_text(encoding="utf-8"))
        if not isinstance(raw_slots, list):
            raise ValueError("--only-slots must name a JSON array of exact question/method identities.")
        for item in raw_slots:
            if not isinstance(item, dict):
                raise ValueError("Invalid --only-slots entry.")
            cell = tuple(item.get(name) for name in ("dataset", "split", "qid", "method"))
            if cell[:3] not in frame or cell[3] not in _required(selected) or list(cell) in slots:
                raise ValueError("Duplicate or out-of-frame --only-slots entry.")
            slots.append(list(cell))
            if "retry_outcomes" in item:
                categories = item["retry_outcomes"]
                if not isinstance(categories, list) or not categories or any(not isinstance(value, str) or value not in allowed for value in categories):
                    raise ValueError("Invalid per-slot retry outcomes.")
                slot_outcomes[_hash(cell)] = list(dict.fromkeys(categories))
    ids = set()
    for token in (part.strip() for raw in requested or [] for part in raw.split(",") if part.strip()):
        pieces = token.split(":", 2)
        matches = {key for key in frame if key == tuple(pieces)} if len(pieces) == 3 else {key for key in frame if key[2] == token}
        if len(matches) != 1:
            raise ValueError("--only-ids must identify one frozen question; use dataset:split:qid for ambiguous IDs.")
        ids.update(matches)
    outcomes = tuple(part.strip() for part in args.retry_outcomes.split(",") if part.strip() and part.strip() != "none")
    if set(outcomes) - allowed:
        raise ValueError("Unknown --retry-outcomes category.")
    return {"methods": list(methods), "ids": [list(key) for key in sorted(ids)],
            "slots": slots, "slot_filter": bool(slot_path),
            "slot_retry_outcomes": slot_outcomes,
            "retry_outcomes": list(dict.fromkeys(outcomes)), "filtered": bool(requested or args.only_methods or slot_path)}


def _eligible(args, group: dict, qid: str, missing: list[str], rows: list[dict]) -> list[str]:
    scope = args._execution_scope
    key = group["dataset"], group["split"], qid
    if scope["ids"] and list(key) not in scope["ids"]:
        return []
    latest = {row["method"]: row for row in rows if (row["dataset"], row["split"], row["qid"]) == key}
    return [method for method in missing if method in scope["methods"]
            and (not scope.get("slot_filter") or [*key, method] in scope["slots"]) and (
        method not in latest or latest[method]["outcome"] in scope.get("slot_retry_outcomes", {}).get(_hash((*key, method)), scope["retry_outcomes"])
        or latest[method]["outcome"] in {"not_run", "dry_run", "not_applicable"})]


def _scope_remaining(args, group: dict, rows: list[dict], methods) -> int:
    if args.max == 0:
        return 0
    indexed = _index_rows(rows)
    scope = args._execution_scope
    count = 0
    for qid in group["ids"]:
        if scope["ids"] and [group["dataset"], group["split"], qid] not in scope["ids"]:
            continue
        valid = _valid_methods(indexed, group["dataset"], group["split"], qid)
        count += sum(method not in valid for method in methods if method in scope["methods"]
                     and (not scope.get("slot_filter") or [group["dataset"], group["split"], qid, method] in scope["slots"]))
    return count


def _has_pending(group: dict, rows: list[dict], directory: Path, args, methods=METHODS) -> bool:
    path = directory / "workers" / f"{group['dataset']}__{group['split']}.json"
    state = json.loads(path.read_text()) if path.is_file() else {"attempts": []}
    for attempt in state["attempts"]:
        if attempt["status"] == "running":
            if not _still_running(attempt):
                # Local planning copy; the worker reconciles and persists the journal.
                attempt["status"] = "interrupted"
            elif not args.plan_only:
                raise BatchBusyError("A child from an interrupted coordinator is still running; wait for it to finish before resuming.")
    if args.max == 0:
        return False
    if not args._execution_scope["filtered"] and _group_status(group, rows, args.max, methods)["remaining"] == 0:
        return False
    counts = _attempt_counts(state, args.runs_root)
    indexed = _index_rows(rows)
    return any(any(counts[qid, method] < args.max_attempts for method in _eligible(args, group, qid,
        [method for method in methods if method not in _valid_methods(indexed, group["dataset"], group["split"], qid)], rows))
        for qid in group["ids"])


def _attempted_methods(job: dict, runs_root: Path, *, worker=None) -> list[str]:
    """Keep the possible in-flight arm; release only a provably unstarted suffix."""
    from .archive_paths import resolve_artifact
    requested = job["methods"]
    if job.get("status") != "interrupted" or len(requested) < 2:
        return requested
    try:
        command = job["command"]
        saved_path = Path(job["manifest"])
        folder = resolve_artifact(saved_path.parent, runs_root)
        record = json.loads((folder / "record.json").read_text(encoding="utf-8"))
        dataset, split, qid = record["dataset"], record["split"], record["id"]
        # Only the batch child's explicit ordered, deferred invocation guarantees a
        # per-method checkpoint before the next arm can run.
        original = Path(command[command.index("--out-root") + 1])
        expected = ["-m", "experiments.search_o1_api", "run", "--dataset", dataset, "--split", split,
                    "--ids", qid, "--methods", ",".join(requested), "--run-id", job["run_id"]]
        if (command[1:1 + len(expected)] != expected or not (folder / "question.md").is_file()
                or any(command.count(flag) != 1 for flag in ("--dataset", "--split", "--ids", "--methods",
                                                              "--run-id", "--out-root", "--defer-index"))
                or set(requested) - set(ALL_METHODS) or len(requested) != len(set(requested))
                or qid != job["qid"] or dataset != job.get("dataset", dataset) or split != job.get("split", split)
                or worker and (worker.get("dataset", dataset) != dataset or worker.get("split", split) != split)
                or original.resolve() != Path(runs_root).resolve()
                or saved_path.resolve() != (original / question_relative_path(dataset, split, qid)
                                            / job["run_id"] / "manifest.json").resolve()):
            return requested
        manifest_path = folder / "manifest.json"
        if manifest_path.exists():
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            completed = saved["methods"]
            n = len(completed)
            benchmark = saved["benchmark"]
            if (saved.get("partial") is not True or not saved.get("finished_at") or not n or list(completed) != requested[:n]
                    or saved["config"]["methods"] != requested or saved["run_id"] != job["run_id"]
                    or (benchmark["dataset"], benchmark["split"], benchmark["id"]) != (dataset, split, qid)
                    or benchmark["record_sha256"] != record_fingerprint(record)
                    or any(result.get("status") in {None, "", "running", "planned"}
                           or not (folder / method / "calls.jsonl").is_file() for method, result in completed.items())):
                return requested
        else:
            # With no checkpoint, require direct evidence of entry into arm one.
            if not (folder / requested[0]).is_dir() or (folder / "summary.md").exists():
                return requested
            n = 0
        prefix = requested[:n + 1]
        if any((folder / method).exists() for method in set(ALL_METHODS) - set(prefix)):
            return requested
        return prefix
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
        return requested


def _attempt_counts(state: dict, runs_root: Path):
    from .archive_paths import is_archived, resolve_artifact
    counts = defaultdict(int)
    for attempt in state["attempts"]:
        try:
            artifact = resolve_artifact(Path(attempt["manifest"]), runs_root)
        except FileNotFoundError:
            try:
                artifact = resolve_artifact(Path(attempt["manifest"]).parent, runs_root)
            except FileNotFoundError:
                artifact = Path(attempt["manifest"])
        if not is_archived(artifact):
            for method in _attempted_methods(attempt, runs_root, worker=state):
                counts[attempt["qid"], method] += 1
    return counts


def _recover_completed_attempt(attempt: dict, runs_root: Path) -> bool:
    """Recover a child that exited normally after its coordinator disappeared.

    A partial manifest is not proof that every planned method finished. Method
    errors in a terminal manifest remain errors; recovery says nothing about
    answer validity or the unobserved subprocess return code.
    """
    from .archive_paths import resolve_artifact
    try:
        path = resolve_artifact(Path(attempt["manifest"]), runs_root)
        saved = json.loads(path.read_text(encoding="utf-8"))
        completed = saved.get("methods") or {}
        benchmark = saved.get("benchmark") or {}
        if (saved.get("partial") or not saved.get("finished_at")
                or saved.get("run_id") != attempt["run_id"]
                or benchmark.get("id") != attempt["qid"]
                or not set(attempt["methods"]) <= set(completed)
                or any(not isinstance(completed[method], dict) or not completed[method].get("status")
                       or completed[method]["status"] in {"running", "planned"} for method in attempt["methods"])):
            return False
    except (OSError, ValueError, TypeError, KeyError):
        return False
    attempt.update(status="recovered", recovered_at=utc_now(),
                   recovery_source="terminal_manifest", finished_at=saved["finished_at"],
                   returncode=None, method_statuses={method: completed[method]["status"] for method in attempt["methods"]})
    return True


def _preflight(cfg: RunConfig) -> None:
    """Local checks only: no paid probe, tokenizer download or web request."""
    from .client import DeepInfraClient
    from .web_retrieval import WebRetriever
    client = DeepInfraClient(cfg)
    client._client.close()
    if cfg.retrieval_backend == "web":
        WebRetriever.validate_config(cfg)


def _run_arguments(cfg: RunConfig) -> list[str]:
    """Forward effective settings, not only explicitly supplied CLI options."""
    values = {
        "model": cfg.model, "base-url": cfg.base_url, "api-key-env": cfg.api_key_env,
        "tokenizer-path": cfg.tokenizer_path, "prompt-family": cfg.prompt_family,
        "temperature": cfg.temperature, "top-p": cfg.top_p, "top-k": cfg.top_k,
        "repetition-penalty": cfg.repetition_penalty, "seed": cfg.seed,
        "max-tokens-per-call": cfg.max_tokens_per_call, "max-refiner-tokens": cfg.max_refiner_tokens,
        "max-context-tokens": cfg.max_context_tokens, "max-total-output-tokens": cfg.max_total_output_tokens,
        "max-search-limit": cfg.max_search_limit, "max-fetch-limit": cfg.max_fetch_limit,
        "max-turns": cfg.max_turns, "top-k-docs": cfg.top_k_docs, "max-doc-chars": cfg.max_doc_chars,
        "retrieval-backend": cfg.retrieval_backend, "web-provider": cfg.web_provider,
        "web-api-key-env": cfg.web_api_key_env, "web-cache-dir": cfg.web_cache_dir,
        "web-timeout": cfg.web_timeout_s, "timeout": cfg.timeout_s, "max-retries": cfg.max_retries,
    }
    flags = [part for key, value in values.items() if value is not None for part in ("--" + key, str(value))]
    flags += ["--thinking" if cfg.thinking else "--no-thinking"]
    if cfg.paper_defaults:
        flags.append("--paper-defaults")
    if cfg.web_cache_only:
        flags.append("--web-cache-only")
    if cfg.seed is None:
        flags.append("--no-seed")
    return flags


def _process_start(pid: int) -> str | None:
    try:
        # The executable name in parentheses may itself contain spaces.
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[19]
    except (OSError, IndexError):
        return None


def _still_running(attempt: dict) -> bool:
    pid = attempt.get("pid")
    if pid and attempt.get("process_start"):
        return _process_start(pid) == attempt["process_start"]
    # Cover a parent crash immediately after Popen but before its PID journal.
    token = attempt["run_id"].encode()
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            command = path.read_bytes().split(b"\0")
            if token in command and b"experiments.search_o1_api" in command:
                return True
        except OSError:
            continue
    return False


def launch_attempt(command: list[str], attempt: dict, state_path: Path,
                   state: dict, log_path: Path, timeout: float,
                   stop: threading.Event, on_poll=None) -> int:
    """Own a subprocess and its process group; log output without a shared pipe."""
    if stop.is_set():
        raise BatchCancelledError("Batch interrupted before child startup.")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as log:
        process = subprocess.Popen(command, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            attempt.update(pid=process.pid, process_start=_process_start(process.pid))
            _atomic_json(state_path, state)
            deadline = time.monotonic() + timeout
            while True:
                if stop.is_set():
                    raise BatchCancelledError("Batch interrupted; the owned child process is being stopped.")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout)
                if on_poll is not None:
                    on_poll()
                try:
                    return process.wait(timeout=min(1.0, remaining))
                except subprocess.TimeoutExpired:
                    continue
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=5)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            raise


def _model_access_failure(directory: Path, methods) -> dict | None:
    """Classify only recorded model-call failures, never fetched-page errors.

    Do not copy exception messages, prompts, URLs or response bodies into the
    cohort status. A page HTTP 403, bad answer, transient API failure or context
    limit is not evidence that access to the shared model has been lost.
    """
    for method in methods:
        path = directory / method / "calls.jsonl"
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    call = json.loads(line)
                except (ValueError, TypeError):
                    continue  # An append may still be in progress.
                response = call.get("response") or {}
                if call.get("role") not in {"main", "refiner"} or not response.get("error"):
                    continue
                kind = str(response.get("error_type") or "")
                message = str(response["error"]).lower()
                status = response.get("status_code")
                if isinstance(status, str) and status.isdigit():
                    status = int(status)
                match = re.search(r"\b(?:error code|status(?: code)?)\s*[:=]?\s*(401|402|403|404)\b", message)
                status = int(match.group(1)) if match else status
                reason = None
                if kind == "AuthenticationError" or status == 401:
                    reason = "model_authentication_rejected"
                elif kind == "PermissionDeniedError" or status == 403:
                    reason = "model_permission_rejected"
                elif kind == "NotFoundError" or status == 404:
                    reason = "model_or_endpoint_not_found"
                elif status == 402 or re.search(
                        r"\binsufficient[_ -](?:balance|credit|credits|funds|quota)\b|"
                        r"\b(?:balance|credit|credits) (?:is )?(?:insufficient|exhausted)\b|"
                        r"\bpayment[_ -]required\b", message):
                    reason = "model_billing_or_quota_exhausted"
                if reason:
                    return {"reason": reason, "method": method, "role": call["role"],
                            "call_log": str(path), "detected_at": utc_now()}
    return None


def _worker(group: dict, *, args, cfg: RunConfig, frozen: dict, serialized_db: bytes,
            directory: Path, stop: threading.Event, progress=None, job_slots=None) -> dict:
    from .database import connect_database, import_runs
    conn = connect_database(":memory:")
    baseline = json.loads(serialized_db)
    working_rows = {row["attempt_uid"]: row for row in baseline
                    if (row["dataset"], row["split"]) == (group["dataset"], group["split"])}
    del baseline
    scratch_selection = {**frozen["selection"], "carry_in": None}
    def refresh_rows():
        fresh = _quota_rows(_rows(conn, frozen["profile_sha256"], sample_sha, scratch_selection, frozen["settings_profile"]))
        working_rows.update({row["attempt_uid"]: row for row in fresh})
        return sorted(working_rows.values(), key=lambda row: (row.get("started_at") or "", row["source_path"], row["attempt_uid"]))
    name = group["dataset"] + "__" + group["split"]
    state_path = directory / "workers" / f"{name}.json"
    state = json.loads(state_path.read_text()) if state_path.is_file() else {"dataset": group["dataset"], "split": group["split"], "attempts": []}
    # A repaired credential/balance may be retried on explicit resume. Keep the
    # old attempt's failure but do not inherit a previous coordinator's stop.
    state.pop("fatal_model_access", None)
    if state.get("plan_sha256", frozen["sha256"]) != frozen["sha256"]:
        raise ValueError("Worker journal belongs to a different batch plan.")
    state["plan_sha256"] = frozen["sha256"]
    methods = _required(frozen["selection"])
    if any(set(attempt["methods"]) - set(methods) for attempt in state["attempts"]):
        raise ValueError("Worker journal contains methods outside the frozen plan.")
    def publish(status="running", qid=None, running_methods=None):
        item = _group_status(group, rows, args.max, methods)
        item.update(status=status, current_qid=qid, current_methods=running_methods or [],
                    scope_remaining=_scope_remaining(args, group, rows, methods), updated_at=utc_now())
        if state.get("fatal_model_access"):
            item["fatal_model_access"] = state["fatal_model_access"]
        state["progress"] = item
        _atomic_json(state_path, state)
        if progress is not None:
            progress.put(((group["dataset"], group["split"]), item))
    permit_held = False
    try:
        for attempt in state["attempts"]:
            if attempt["status"] == "running":
                if _still_running(attempt):
                    raise BatchBusyError(f"A previous worker process is still running for {name}.")
                if not _recover_completed_attempt(attempt, args.runs_root):
                    attempt["status"] = "interrupted"
                    attempt["error"] = "The coordinator or child stopped before completion; raw artifacts are retained."
            # The coordinator already indexed these manifests into the quota
            # snapshot. Do not copy their historical raw calls into each worker.
        sample_sha = (frozen["selection"]["sample_plan"] or {}).get("sha256")
        rows = list(working_rows.values())
        indexed = _index_rows(rows)
        attempts_per_method = _attempt_counts(state, args.runs_root)
        publish(status="queued")
        blocked = []
        # Repair already exposed, partially complete questions first. Within
        # each class, preserve the frozen candidate order.
        candidates = sorted(group["ids"], key=lambda qid: not bool(
            _valid_methods(indexed, group["dataset"], group["split"], qid)))
        startup_failure = False
        for qid in candidates:
            if stop.is_set() or startup_failure or args.max == 0 or (directory / "drain").exists():
                break
            if not args._execution_scope["filtered"] and _group_status(group, rows, args.max, methods)["remaining"] == 0:
                break
            valid = _valid_methods(indexed, group["dataset"], group["split"], qid)
            while any(method not in valid for method in methods) and not stop.is_set():
                if (directory / "drain").exists():
                    break
                missing = [method for method in methods if method not in valid]
                eligible = _eligible(args, group, qid, missing, rows)
                allowed = [method for method in eligible if attempts_per_method[qid, method] < args.max_attempts]
                if not allowed:
                    blocked.append({"qid": qid, "missing_methods": missing,
                                    "reason": "attempt_limit" if eligible else "execution_filter"})
                    break
                if job_slots is not None:
                    publish(status="waiting", qid=qid)
                    admission = job_slots.acquire(stop, lambda: (directory / "drain").exists())
                    if admission is None:
                        break
                    permit_held = True
                if stop.is_set() or (directory / "drain").exists():
                    if permit_held:
                        job_slots.release()
                        permit_held = False
                    break
                number = len(state["attempts"]) + 1
                run_id = f"{frozen['series']}-a{number:04d}-{time.time_ns():x}"
                manifest = Path(args.runs_root) / question_relative_path(group["dataset"], group["split"], qid) / run_id / "manifest.json"
                command = [sys.executable, "-m", "experiments.search_o1_api", "run",
                           "--dataset", group["dataset"], "--split", group["split"], "--ids", qid,
                           "--methods", ",".join(allowed), "--run-id", run_id,
                           "--out-root", str(args.runs_root), "--benchmarks-root", str(args.benchmarks_root),
                           "--defer-index", *_run_arguments(cfg)]
                if args.sample_plan:
                    command += ["--sample-plan", str(args.sample_plan), "--batch-plan-member"]
                log_path = directory / "logs" / f"{name}-{number:04d}.log"
                attempt = {"qid": qid, "run_id": run_id, "methods": allowed, "status": "running",
                           "started_at": utc_now(), "manifest": str(manifest),
                           "log": str(log_path), "command": command,
                           "execution_scope": args._execution_scope}
                if job_slots is not None:
                    attempt["scheduler_admission"] = admission
                state["attempts"].append(attempt)
                for method in allowed:
                    attempts_per_method[qid, method] += 1
                publish(qid=qid, running_methods=allowed)
                last_manifest_stamp = None
                def poll():
                    nonlocal rows, indexed, last_manifest_stamp
                    failure = _model_access_failure(manifest.parent, allowed)
                    if failure:
                        state["fatal_model_access"] = failure
                        attempt["model_access_failure"] = failure
                        stop.set()
                        publish(status="model_access_error", qid=qid, running_methods=allowed)
                    if not manifest.is_file():
                        return
                    stamp = manifest.stat().st_mtime_ns
                    if stamp == last_manifest_stamp:
                        return
                    try:
                        imported = import_runs(conn, args.runs_root, manifest_paths=[manifest])
                        if imported["skipped"]:
                            state["partial_import_warning"] = imported["warnings"]
                            return
                        last_manifest_stamp = stamp
                        rows = refresh_rows()
                        indexed = _index_rows(rows)
                        publish(qid=qid, running_methods=allowed)
                    except (OSError, ValueError, KeyError) as exc:
                        state["partial_import_warning"] = f"{type(exc).__name__}: {exc}"
                try:
                    code = launch_attempt(command, attempt, state_path, state, log_path, args.job_timeout, stop, poll)
                    attempt.update(returncode=code, status="finished" if code == 0 else "failed")
                except BatchCancelledError as exc:
                    attempt.update(returncode=None, status="interrupted", error=str(exc))
                except subprocess.TimeoutExpired:
                    attempt.update(returncode=None, status="timeout", error="Worker job exceeded --job-timeout.")
                except Exception as exc:
                    attempt.update(returncode=None, status="failed", error=f"{type(exc).__name__}: {exc}")
                attempt["finished_at"] = utc_now()
                if manifest.is_file():
                    imported = import_runs(conn, args.runs_root, manifest_paths=[manifest])
                    if imported["skipped"]:
                        attempt.update(status="import_error", error=imported["warnings"])
                        startup_failure = True
                elif attempt["status"] != "interrupted":
                    attempt["error"] = "Child produced no completed manifest; split stopped to prevent repeated startup failures."
                    startup_failure = True
                failure = _model_access_failure(manifest.parent, allowed)
                if failure:
                    state["fatal_model_access"] = failure
                    attempt["model_access_failure"] = failure
                    attempt["error"] = "Permanent shared model-access failure; batch stopped without probing more questions."
                    startup_failure = True
                    stop.set()
                rows = refresh_rows()
                indexed = _index_rows(rows)
                valid = _valid_methods(indexed, group["dataset"], group["split"], qid)
                # Raw call data is bounded to this one child attempt. Keep only
                # validated quota rows when moving to the next question/job.
                conn.close()
                conn = connect_database(":memory:")
                publish(status="ready", qid=qid)
                if permit_held:
                    job_slots.release()
                    permit_held = False
                if startup_failure:
                    break
        result = _group_status(group, rows, args.max, methods)
        scoped_remaining = _scope_remaining(args, group, rows, methods)
        result.update(blocked=blocked, attempted_jobs=len(state["attempts"]),
                      scope_remaining=scoped_remaining,
                      status="targeted_complete" if args._execution_scope["filtered"] and not scoped_remaining
                      else "complete" if result["remaining"] == 0 else "startup_error" if startup_failure
                      else "drained" if (directory / "drain").exists()
                      else "interrupted" if stop.is_set() else "exhausted")
        if state.get("fatal_model_access"):
            result.update(status="model_access_error", fatal_model_access=state["fatal_model_access"])
        state.update(progress=result, finished_at=utc_now())
        _atomic_json(state_path, state)
        return result
    finally:
        if permit_held:
            job_slots.release()
        conn.close()


def _slot_progress(report: dict) -> dict:
    methods = report.get("methods", list(METHODS))
    valid = dict.fromkeys(methods, 0)
    total = 0
    for group in report["groups"]:
        total += group["available"]
        for question in (*group["complete"], *group["partial"]):
            for method in question["methods"]:
                if method in valid:
                    valid[method] += 1
    return {"valid": sum(valid.values()), "total": total * len(methods),
            "by_method": {method: {"valid": count, "total": total} for method, count in valid.items()}}


def _summary(path: Path, report: dict) -> None:
    slots = _slot_progress(report)
    lines = ["# Batch status", "", f"Series: `{report['series']}`", "",
             f"Settings profile: `{report['profile_sha256']}`", "",
             "A valid final answer counts regardless of correctness. Each counted question has every frozen method. Explicit carry-in sources are labelled separately from exact-profile results.", "",
             f"Valid question–method results: **{slots['valid']} / {slots['total']}**", "",
             " · ".join(f"`{method}` {item['valid']}/{item['total']}" for method, item in slots["by_method"].items()), "",
             "| Benchmark/split | Complete | Target | Remaining | Status |", "| --- | ---: | ---: | ---: | --- |"]
    for group in report["groups"]:
        lines.append(f"| {group['dataset']}/{group['split']} | {group['quota_count']} | {group['target']} | {group['remaining']} | {group.get('status', 'planned')} |")
    skipped = report.get("database_import", {}).get("skipped", 0)
    if skipped:
        lines += ["", f"**Database import incomplete:** {skipped} manifest(s) were skipped. Inspect `database_import.warnings` in `status.json`."]
    if report.get("index_error"):
        lines += ["", "**Archive index update failed.** Raw results were retained; inspect `index_error` in `status.json`."]
    if report.get("model_access_failures"):
        lines += ["", "**Model access rejected:** the coordinator stopped all workers. Inspect `model_access_failures` in `status.json`; completed results and original failures were retained."]
    if report.get("drain_requested"):
        lines += ["", "**Drain requested:** running children finish normally; no new question jobs start. Remove the series `drain` file before resuming."]
    lines += ["", "Raw attempts remain separate. Failed or interrupted attempts are retained; worker journals identify retry sources.", "",
              f"See `{path.with_suffix('.json').name}`, `plan.json`, `workers/*.json` and `logs/` for details.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def run_batch(args: argparse.Namespace) -> int:
    from .database import connect_database, import_runs, profile_fingerprint, settings_profile
    if args.max < 0 or args.max_attempts < 1 or not 1 <= args.workers <= MAX_WORKERS or not math.isfinite(args.job_timeout) or args.job_timeout <= 0:
        raise ValueError(f"--max must be nonnegative; --max-attempts/--job-timeout positive; --workers 1..{MAX_WORKERS}.")
    for name in ("runs_root", "batch_root", "db", "benchmarks_root"):
        setattr(args, name, Path(getattr(args, name)).expanduser().resolve())
    if args.sample_plan:
        args.sample_plan = Path(args.sample_plan).expanduser().resolve()
    args._legacy_batch = False
    if args.series:
        candidate = args.batch_root / args.series / "plan.json"
        if candidate.is_file():
            previous_hint = json.loads(candidate.read_text())
            args._legacy_batch = "methods" not in previous_hint["selection"]
            if args._legacy_batch and getattr(args, "methods", None) and _methods(args.methods) != METHODS:
                raise ValueError("Create a new series to extend the four-method historical plan.")
            if not getattr(args, "methods", None):
                args.methods = ",".join(_required(previous_hint["selection"]))
            if not args.sample_plan:
                args.sample_plan = (previous_hint["selection"].get("sample_plan") or {}).get("file")
                if args.sample_plan:
                    args.sample_plan = Path(args.sample_plan).expanduser().resolve()
            if args.dataset is None:
                args.dataset = list(dict.fromkeys(group["dataset"] for group in previous_hint["selection"]["groups"]))
            if not getattr(args, "carry_in", None):
                args.carry_in = (previous_hint["selection"].get("carry_in") or {}).get("file")
    selected = selection(args)
    cfg = _settings(args)
    profile = profile_fingerprint(cfg.public_dict())
    if getattr(args, "carry_in", None):
        if args._legacy_batch:
            raise ValueError("Create a new series for explicit carry-in; historical plans are immutable.")
        selected["carry_in"] = _read_carry(Path(args.carry_in).expanduser().resolve(), profile, selected)
    args._execution_scope = _execution(args, selected)
    methods = _required(selected)
    frozen = {"schema_version": 1 if args._legacy_batch else 2, "profile_sha256": profile,
              "settings_profile": settings_profile(cfg.public_dict()), "run_settings": cfg.public_dict(),
              "selection": selected, "target_per_split": args.max, "max_attempts_per_method": args.max_attempts}
    frozen["storage"] = {"runs_root": str(args.runs_root), "database": str(args.db)}
    plan_hash = _hash({key: frozen[key] for key in ("profile_sha256", "selection", "target_per_split", "max_attempts_per_method")})
    series = args.series or "batch-" + plan_hash[:16]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", series):
        raise ValueError("--series must be a safe name of at most 80 letters, digits, dots, underscores or hyphens.")
    frozen.update(series=series, sha256=plan_hash)
    directory = args.batch_root / series
    with series_lock(directory):
        plan_path = directory / "plan.json"
        if plan_path.is_file():
            previous = json.loads(plan_path.read_text())
            previous_hash = _hash({key: previous[key] for key in ("profile_sha256", "selection", "target_per_split", "max_attempts_per_method")})
            if previous.get("sha256") != previous_hash or previous_hash != plan_hash or previous.get("storage") != frozen["storage"]:
                raise ValueError("Existing series has a different selection, quota, attempt limit or settings profile; use a new --series.")
            frozen["created_at"] = previous["created_at"]
        else:
            frozen["created_at"] = utc_now()
            _atomic_json(plan_path, frozen)
        slot_count = sum(len(group["ids"]) for group in selected["groups"]) * len(methods)
        snapshot = _snapshot(args.db, args.runs_root, force_disk=slot_count > 500)
        try:
            sample_sha = (selected["sample_plan"] or {}).get("sha256")
            rows = _rows(snapshot, profile, sample_sha, selected, frozen["settings_profile"])
            initial = [_group_status(group, rows, args.max, methods) for group in selected["groups"]]
            for group, item in zip(selected["groups"], initial):
                item.update(scope_remaining=_scope_remaining(args, group, rows, methods), status="queued")
            report = {"series": series, "profile_sha256": profile, "plan_only": args.plan_only,
                      "plan_sha256": plan_hash, "created_at": frozen["created_at"],
                      "updated_at": utc_now(), "groups": initial, "worker_errors": [],
                      "methods": list(methods), "completion": "valid_final", "execution_scope": args._execution_scope,
                      "carry_in_slots": len((selected.get("carry_in") or {}).get("slots", [])),
                      "warnings": (["Explicitly audited legacy slots contribute to quotas; these are a separate cohort and do not establish new-protocol first-attempt success."] if selected.get("carry_in") else [])}
            quota_by_group = {(group["dataset"], group["split"]): [] for group in selected["groups"]}
            for row in _quota_rows(rows):
                key = row["dataset"], row["split"]
                if key in quota_by_group:
                    quota_by_group[key].append(row)
            serialized_by_group = {key: json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                                   for key, values in quota_by_group.items()}
            report["snapshot"] = {**snapshot.storage_info, "quota_rows": len(rows),
                                  "worker_snapshot_bytes": sum(map(len, serialized_by_group.values())),
                                  "largest_split_snapshot_bytes": max(map(len, serialized_by_group.values()), default=0),
                                  "worker_raw_data_scope": "one current attempt; completed history retained as quota metadata only"}
            report["question_method_results"] = _slot_progress(report)
            if args.plan_only:
                report["status"] = "planned"
                status_path = directory / "status.json"
                existing = json.loads(status_path.read_text()) if status_path.is_file() else {}
                preview_name = "preview" if existing and existing.get("plan_only") is not True else "status"
                _atomic_json(directory / f"{preview_name}.json", report)
                _summary(directory / f"{preview_name}.md", report)
                print(json.dumps({"series": series, "profile": profile, "groups": len(initial),
                                  "remaining": sum(group["remaining"] for group in initial),
                                  "maximum_question_attempts": sum(len(group["ids"]) for group in selected["groups"]) * args.max_attempts,
                                  "plan": str(plan_path), "status_file": str(directory / f"{preview_name}.json"), "plan_only": True}))
                return 0
            pending = [_has_pending(group, rows, directory, args, methods) for group in selected["groups"]]
            if any(pending) and not (directory / "drain").exists():
                _preflight(cfg)
        finally:
            snapshot.close()
        results = {}
        completed = set()
        progress = queue.SimpleQueue()
        stop = threading.Event()
        prior_admissions = [job.get("scheduler_admission", 0)
                            for path in (directory / "workers").glob("*.json")
                            for job in json.loads(path.read_text(encoding="utf-8"))["attempts"]]
        last_admission = max((value for value in prior_admissions if type(value) is int), default=0)
        job_slots = FairJobSlots(args.workers, start_after=last_admission)
        interrupted = False
        report["status"] = "running"
        last_published = 0.0
        def publish(force=False):
            nonlocal last_published
            changed = False
            while True:
                try:
                    key, item = progress.get_nowait()
                except queue.Empty:
                    break
                if key not in completed:
                    results[key] = item
                    changed = True
            if not (force or changed or time.monotonic() - last_published >= 5):
                return
            report["groups"] = [results.get((group["dataset"], group["split"]), initial[index])
                                for index, group in enumerate(selected["groups"])]
            report["updated_at"] = utc_now()
            report["quota_remaining"] = sum(item["remaining"] for item in report["groups"])
            report["remaining"] = (sum(item.get("scope_remaining", 0) for item in report["groups"])
                                   if args._execution_scope["filtered"] else report["quota_remaining"])
            report["question_method_results"] = _slot_progress(report)
            report["model_access_failures"] = [item["fatal_model_access"] for item in report["groups"] if item.get("fatal_model_access")]
            report["drain_requested"] = (directory / "drain").exists()
            report["scheduler"] = {**job_slots.snapshot(), "split_threads": len(selected["groups"])}
            _atomic_json(directory / "status.json", report)
            _summary(directory / "status.md", report)
            last_published = time.monotonic()
        def collect(future, group):
            key = group["dataset"], group["split"]
            try:
                results[key] = future.result()
            except Exception as exc:
                report["worker_errors"].append({"dataset": key[0], "split": key[1], "error": f"{type(exc).__name__}: {exc}"})
                status = next(item for item in initial if (item["dataset"], item["split"]) == key)
                results[key] = {**status, "status": "worker_error"}
            completed.add(key)
            publish(force=True)
        def interrupt():
            nonlocal interrupted
            interrupted = True
            stop.set()
            report["status"] = "stopping"
        publish(force=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(selected["groups"])) as pool:
            futures = {}
            try:
                for group in selected["groups"]:
                    future = pool.submit(_worker, group, args=args, cfg=cfg, frozen=frozen,
                                         serialized_db=serialized_by_group[group["dataset"], group["split"]],
                                         directory=directory, stop=stop, progress=progress, job_slots=job_slots)
                    futures[future] = group
            except KeyboardInterrupt:
                interrupt()
            pending_futures = set(futures)
            while pending_futures:
                try:
                    for future in concurrent.futures.as_completed(pending_futures, timeout=0.5):
                        try:
                            collect(future, futures[future])
                        finally:
                            pending_futures.discard(future)
                except concurrent.futures.TimeoutError:
                    pass
                except KeyboardInterrupt:
                    interrupt()
                try:
                    publish()
                except KeyboardInterrupt:
                    interrupt()
        from .run_index import rebuild_index
        try:
            rebuild_index(args.runs_root)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            report["index_error"] = f"{type(exc).__name__}: {exc}"
        connection = connect_database(args.db)
        try:
            report["database_import"] = import_runs(connection, args.runs_root)
            report["database_import_complete"] = report["database_import"]["skipped"] == 0
            final_rows = _rows(connection, profile, sample_sha, selected, frozen["settings_profile"])
            for group, status in zip(selected["groups"], report["groups"]):
                status.update(_group_status(group, final_rows, args.max, methods))
                status["scope_remaining"] = _scope_remaining(args, group, final_rows, methods)
        finally:
            connection.close()
        quota_remaining = sum(group["remaining"] for group in report["groups"])
        remaining = (sum(group["scope_remaining"] for group in report["groups"])
                     if args._execution_scope["filtered"] else quota_remaining)
        report["model_access_failures"] = [item["fatal_model_access"] for item in report["groups"] if item.get("fatal_model_access")]
        final_status = ("interrupted" if interrupted else "stopped_model_access" if report["model_access_failures"]
                        else "drained" if remaining and (directory / "drain").exists() else "complete_with_import_warnings"
                        if not remaining and not report["database_import_complete"] else "complete_with_index_warning"
                        if not remaining and report.get("index_error") else "targeted_complete"
                        if args._execution_scope["filtered"] and not remaining and not report["worker_errors"] else "complete"
                        if not remaining and not report["worker_errors"] else "incomplete")
        report.update(updated_at=utc_now(), status=final_status,
                      remaining=remaining, quota_remaining=quota_remaining, database=str(args.db),
                      drain_requested=(directory / "drain").exists())
        report["question_method_results"] = _slot_progress(report)
        _atomic_json(directory / "status.json", report)
        _summary(directory / "status.md", report)
        print(json.dumps({"series": series, "status": report["status"], "remaining": remaining,
                          "status_file": str(directory / "status.json"), "database": str(args.db)}))
        return 130 if interrupted else 0 if report["status"] in {"complete", "targeted_complete"} else 2


def add_parser(sub) -> argparse.ArgumentParser:
    parser = sub.add_parser("batch", help="Resume frozen method trials to a valid-answer quota per benchmark/split.")
    parser.add_argument("--max", type=int, required=True, help="Target number of distinct complete questions per selected benchmark/split; correctness does not affect the count.")
    parser.add_argument("--dataset", nargs="+", default=None, help="Catalog IDs, or all; defaults to the existing series or all catalog default splits.")
    parser.add_argument("--split", default=None)
    parser.add_argument("--all-splits", action="store_true")
    parser.add_argument("--sample-plan", type=Path)
    parser.add_argument("--methods", default=None, help="Comma-separated methods. Default: the sample's frozen methods, otherwise all five including search_o1_raw.")
    parser.add_argument("--carry-in", type=Path, help="SHA-256-verified list of individually audited historical results.")
    parser.add_argument("--only-methods", default=None, help="Execute only these frozen methods; valid existing answers are always preserved.")
    parser.add_argument("--only-ids", nargs="+", default=None, help="Target exact IDs, preferably dataset:split:qid; this does not change the frozen question frame.")
    parser.add_argument("--only-slots", type=Path, help="JSON array of exact dataset/split/qid/method slots; preserves the full frozen frame.")
    parser.add_argument("--retry-outcomes", default="execution_error,missing_answer,budget_exhausted,invalid_choice,evidence_mismatch",
                        help="Comma-separated retry categories; 'none' performs missing-slot backfill only. Never retries a valid wrong answer.")
    parser.add_argument("--order", choices=["seeded", "source"], default="seeded")
    parser.add_argument("--selection-seed", type=int, default=0)
    parser.add_argument("--series", default=None, help="Stable journal name; the same plan/settings resume automatically.")
    parser.add_argument("--workers", type=int, default=2, help=f"Maximum active question-attempt processes (1..{MAX_WORKERS}); FIFO admission across splits, sequential questions per split.")
    parser.add_argument("--max-attempts", type=int, default=2, help="Maximum new attempts per question/method in this series, including interrupted attempts.")
    parser.add_argument("--job-timeout", type=float, default=3600, help="Wall-clock limit per question attempt, seconds.")
    parser.add_argument("--plan-only", action="store_true", help="Freeze selection and inspect a local DB snapshot; no models, tokenizers, web requests or paid calls.")
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--batch-root", type=Path, default=DEFAULT_BATCH_ROOT)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--benchmarks-root", type=Path, default=REPO_ROOT / "benchmarks")
    defaults = RunConfig()
    for name in ("model", "base_url", "api_key_env", "tokenizer_path", "prompt_family", "web_provider", "web_api_key_env", "web_cache_dir"):
        parser.add_argument("--" + name.replace("_", "-"), default=getattr(defaults, name))
    parser.add_argument("--retrieval-backend", choices=["web", "pool"], default="web")
    for name in ("max_tokens_per_call", "max_refiner_tokens", "max_context_tokens", "max_total_output_tokens", "max_search_limit", "max_fetch_limit", "max_turns", "top_k_docs", "max_doc_chars", "top_k", "seed", "max_retries"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(defaults, name))
    for name in ("temperature", "top_p", "repetition_penalty"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(defaults, name))
    parser.add_argument("--timeout", dest="timeout_s", type=float, default=defaults.timeout_s)
    parser.add_argument("--web-timeout", dest="web_timeout_s", type=float, default=defaults.web_timeout_s)
    parser.add_argument("--web-cache-only", action="store_true")
    parser.add_argument("--no-seed", dest="seed", action="store_const", const=None)
    parser.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--paper-defaults", action=argparse.BooleanOptionalAction, default=True)
    parser.set_defaults(func=run_batch)
    return parser

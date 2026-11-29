"""Resume comparable four-method trials until each split reaches its answer quota.

The candidate order and settings are frozen before inference. Benchmarks run in
parallel, questions within each split sequentially. Worker processes defer the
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
import random
import re
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from benchmarks import list_benchmarks, load_questions

from .config import RunConfig
from .data import safe_key
from .records import utc_now


METHODS = ("direct", "std_rag", "agentic_rag", "search_o1")
DEFAULT_RUNS_ROOT = Path("tests/_runs")
DEFAULT_BATCH_ROOT = Path("tests/_batches")
DEFAULT_DB = Path("tests/_db/benchmark_results.db")
MAX_WORKERS = 8
REPO_ROOT = Path(__file__).resolve().parents[2]


class BatchBusyError(RuntimeError):
    pass


class BatchCancelledError(RuntimeError):
    pass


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
    cfg.dataset, cfg.methods = "all", METHODS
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
    datasets = args.dataset
    if "all" in datasets and datasets != ["all"]:
        raise ValueError("Use --dataset all by itself.")
    unknown = set(datasets) - set(catalog) - {"all"}
    if unknown:
        raise ValueError(f"Unknown benchmark(s): {', '.join(sorted(unknown))}.")
    if args.split and (datasets == ["all"] or len(datasets) != 1 or args.all_splits):
        raise ValueError("--split requires one benchmark and cannot be combined with --all-splits.")
    groups = []
    source = None
    if args.sample_plan:
        from .sample import load_sample_plan
        if args.split or args.all_splits:
            raise ValueError("The sample plan defines splits; remove --split/--all-splits.")
        plan = load_sample_plan(args.sample_plan, root=root)
        if set(plan["scope"]["methods"]) != set(METHODS):
            raise ValueError("The sample plan must select the four original methods.")
        source = {"file": str(Path(args.sample_plan).expanduser().resolve()),
                  "plan_id": plan["plan_id"], "sha256": plan["sha256"]}
        for group in plan["benchmarks"]:
            if datasets != ["all"] and group["dataset"] not in datasets:
                continue
            groups.append({"dataset": group["dataset"], "split": group["split"],
                           "ids": group["ids"], "file_sha256": group["file_sha256"],
                           "available_count": group["selected_count"]})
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
    return {"kind": "sample_plan" if source else "catalog", "sample_plan": source,
            "catalog_sha256": _file_hash(root / "catalog.json"),
            "order": "frozen_plan" if source else args.order,
            "selection_seed": None if source else args.selection_seed, "groups": groups}


def _snapshot(db_path: Path, runs_root: Path):
    from .database import ensure_schema, connect_database, import_runs
    conn = connect_database(":memory:")
    if db_path.is_file():
        original = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            original.backup(conn)
        finally:
            original.close()
        ensure_schema(conn)
    if runs_root.is_dir():
        import_runs(conn, runs_root)
    conn.commit()
    conn.execute("PRAGMA journal_mode=MEMORY")
    return conn


def _rows(conn, profile: str, sample_sha: str | None) -> list[dict[str, Any]]:
    return [dict(row) for row in conn.execute(
        "SELECT id, attempt_uid, run_uid, dataset, split, qid, method, valid_final, source_path "
        "FROM benchmark_results WHERE profile_sha256 = ? "
        "AND sample_plan_sha256 IS ? ORDER BY source_path, id", (profile, sample_sha))]


def _index_rows(rows: list[dict]) -> dict[tuple[str, str, str], dict[str, dict]]:
    found = defaultdict(dict)
    for row in rows:
        if row["method"] in METHODS and row["valid_final"]:
            found[row["dataset"], row["split"], row["qid"]].setdefault(row["method"], row)
    return dict(found)


def _valid_methods(rows, dataset: str, split: str, qid: str) -> dict[str, dict]:
    indexed = rows if isinstance(rows, dict) else _index_rows(rows)
    return indexed.get((dataset, split, qid), {})


def _group_status(group: dict, rows: list[dict], maximum: int) -> dict:
    complete, partial = [], []
    indexed = _index_rows(rows)
    for qid in group["ids"]:
        valid = _valid_methods(indexed, group["dataset"], group["split"], qid)
        selected = {method: {"id": row["id"], "attempt_uid": row["attempt_uid"],
                             "run_uid": row["run_uid"], "source_path": row["source_path"]}
                    for method, row in valid.items()}
        if len(valid) == len(METHODS):
            complete.append({"qid": qid, "methods": selected})
        elif valid:
            partial.append({"qid": qid, "methods": selected,
                            "missing_methods": [method for method in METHODS if method not in valid]})
    return {"dataset": group["dataset"], "split": group["split"],
            "target": maximum, "available": len(group["ids"]),
            "complete_count": len(complete), "quota_count": min(maximum, len(complete)),
            "remaining": max(0, maximum - len(complete)),
            "complete": complete, "partial": partial}


def _has_pending(group: dict, rows: list[dict], directory: Path, args) -> bool:
    if _group_status(group, rows, args.max)["remaining"] == 0:
        return False
    path = directory / "workers" / f"{group['dataset']}__{group['split']}.json"
    state = json.loads(path.read_text()) if path.is_file() else {"attempts": []}
    counts = defaultdict(int)
    for attempt in state["attempts"]:
        if attempt["status"] == "running" and _still_running(attempt) and not args.plan_only:
            raise BatchBusyError("A child from an interrupted coordinator is still running; wait for it to finish before resuming.")
        for method in attempt["methods"]:
            counts[attempt["qid"], method] += 1
    indexed = _index_rows(rows)
    return any(any(method not in _valid_methods(indexed, group["dataset"], group["split"], qid)
                   and counts[qid, method] < args.max_attempts for method in METHODS) for qid in group["ids"])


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
                   stop: threading.Event) -> int:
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


def _worker(group: dict, *, args, cfg: RunConfig, frozen: dict, serialized_db: bytes,
            directory: Path, stop: threading.Event) -> dict:
    from .database import connect_database, ensure_schema, import_runs
    conn = connect_database(":memory:")
    conn.deserialize(serialized_db)
    ensure_schema(conn)
    name = group["dataset"] + "__" + group["split"]
    state_path = directory / "workers" / f"{name}.json"
    state = json.loads(state_path.read_text()) if state_path.is_file() else {"dataset": group["dataset"], "split": group["split"], "attempts": []}
    if state.get("plan_sha256", frozen["sha256"]) != frozen["sha256"]:
        raise ValueError("Worker journal belongs to a different batch plan.")
    state["plan_sha256"] = frozen["sha256"]
    try:
        for attempt in state["attempts"]:
            if attempt["status"] == "running":
                if _still_running(attempt):
                    raise BatchBusyError(f"A previous worker process is still running for {name}.")
                attempt["status"] = "interrupted"
                attempt["error"] = "The coordinator or child stopped before completion; raw artifacts are retained."
            manifest = Path(attempt["manifest"])
            if manifest.is_file():
                import_runs(conn, args.runs_root, manifest_paths=[manifest])
        sample_sha = (frozen["selection"]["sample_plan"] or {}).get("sha256")
        rows = _rows(conn, frozen["profile_sha256"], sample_sha)
        indexed = _index_rows(rows)
        attempts_per_method = defaultdict(int)
        for attempt in state["attempts"]:
            for method in attempt["methods"]:
                attempts_per_method[attempt["qid"], method] += 1
        blocked = []
        # Repair already exposed, partially complete questions first. Within
        # each class, preserve the frozen candidate order.
        candidates = sorted(group["ids"], key=lambda qid: not bool(
            _valid_methods(indexed, group["dataset"], group["split"], qid)))
        startup_failure = False
        for qid in candidates:
            if stop.is_set() or startup_failure:
                break
            if _group_status(group, rows, args.max)["remaining"] == 0:
                break
            valid = _valid_methods(indexed, group["dataset"], group["split"], qid)
            while len(valid) < len(METHODS) and not stop.is_set():
                missing = [method for method in METHODS if method not in valid]
                allowed = [method for method in missing if attempts_per_method[qid, method] < args.max_attempts]
                if not allowed:
                    blocked.append({"qid": qid, "missing_methods": missing, "reason": "attempt_limit"})
                    break
                number = len(state["attempts"]) + 1
                run_id = f"{frozen['series']}-a{number:04d}-{time.time_ns():x}"
                question_key = "__".join(safe_key(value) for value in (group["dataset"], group["split"], qid))
                manifest = Path(args.runs_root) / question_key / run_id / "manifest.json"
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
                           "log": str(log_path), "command": command}
                state["attempts"].append(attempt)
                for method in allowed:
                    attempts_per_method[qid, method] += 1
                _atomic_json(state_path, state)
                try:
                    code = launch_attempt(command, attempt, state_path, state, log_path, args.job_timeout, stop)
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
                    saved = json.loads(manifest.read_text(encoding="utf-8"))
                    errors = "\n".join(str(result.get("error", "")) for result in saved.get("methods", {}).values())
                    if any(name in errors for name in ("AuthenticationError", "PermissionDeniedError", "NotFoundError")):
                        attempt["error"] = "Model authentication, permission or endpoint/model configuration was rejected; batch stopped without probing more questions."
                        startup_failure = True
                        stop.set()
                elif attempt["status"] != "interrupted":
                    attempt["error"] = "Child produced no completed manifest; split stopped to prevent repeated startup failures."
                    startup_failure = True
                rows = _rows(conn, frozen["profile_sha256"], sample_sha)
                indexed = _index_rows(rows)
                valid = _valid_methods(indexed, group["dataset"], group["split"], qid)
                state["progress"] = _group_status(group, rows, args.max)
                _atomic_json(state_path, state)
                if startup_failure:
                    break
        result = _group_status(group, rows, args.max)
        result.update(blocked=blocked, attempted_jobs=len(state["attempts"]),
                      status="complete" if result["remaining"] == 0 else "startup_error" if startup_failure
                      else "interrupted" if stop.is_set() else "exhausted")
        state.update(progress=result, finished_at=utc_now())
        _atomic_json(state_path, state)
        return result
    finally:
        conn.close()


def _summary(path: Path, report: dict) -> None:
    lines = ["# Batch status", "", f"Series: `{report['series']}`", "",
             f"Settings profile: `{report['profile_sha256']}`", "",
             "A valid final answer counts regardless of correctness. Each counted question has all four methods under the same profile and sample-plan scope.", "",
             "| Benchmark/split | Complete | Target | Remaining | Status |", "| --- | ---: | ---: | ---: | --- |"]
    for group in report["groups"]:
        lines.append(f"| {group['dataset']}/{group['split']} | {group['quota_count']} | {group['target']} | {group['remaining']} | {group.get('status', 'planned')} |")
    skipped = report.get("database_import", {}).get("skipped", 0)
    if skipped:
        lines += ["", f"**Database import incomplete:** {skipped} manifest(s) were skipped. Inspect `database_import.warnings` in `status.json`."]
    if report.get("index_error"):
        lines += ["", "**Archive index update failed.** Raw results were retained; inspect `index_error` in `status.json`."]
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
    cfg = _settings(args)
    selected = selection(args)
    profile = profile_fingerprint(cfg.public_dict())
    frozen = {"schema_version": 1, "profile_sha256": profile,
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
        snapshot = _snapshot(args.db, args.runs_root)
        try:
            sample_sha = (selected["sample_plan"] or {}).get("sha256")
            rows = _rows(snapshot, profile, sample_sha)
            initial = [_group_status(group, rows, args.max) for group in selected["groups"]]
            report = {"series": series, "profile_sha256": profile, "plan_only": args.plan_only,
                      "plan_sha256": plan_hash, "created_at": frozen["created_at"],
                      "updated_at": utc_now(), "groups": initial, "worker_errors": []}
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
            pending = [_has_pending(group, rows, directory, args) for group in selected["groups"]]
            if any(pending):
                _preflight(cfg)
            serialized = snapshot.serialize()
        finally:
            snapshot.close()
        results = {}
        stop = threading.Event()
        interrupted = False
        def collect(future, group):
            key = group["dataset"], group["split"]
            try:
                results[key] = future.result()
            except Exception as exc:
                report["worker_errors"].append({"dataset": key[0], "split": key[1], "error": f"{type(exc).__name__}: {exc}"})
                status = next(item for item in initial if (item["dataset"], item["split"]) == key)
                results[key] = {**status, "status": "worker_error"}
            report["groups"] = [results.get((g["dataset"], g["split"]),
                next(item for item in initial if (item["dataset"], item["split"]) == (g["dataset"], g["split"]))) for g in selected["groups"]]
            _atomic_json(directory / "status.json", report)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_worker, group, args=args, cfg=cfg, frozen=frozen,
                                   serialized_db=serialized, directory=directory, stop=stop): group for group in selected["groups"]}
            try:
                for future in concurrent.futures.as_completed(futures):
                    collect(future, futures[future])
            except KeyboardInterrupt:
                interrupted = True
                stop.set()
                for future in concurrent.futures.as_completed(futures):
                    if (futures[future]["dataset"], futures[future]["split"]) not in results:
                        collect(future, futures[future])
        from .run_index import rebuild_index
        try:
            rebuild_index(args.runs_root)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            report["index_error"] = f"{type(exc).__name__}: {exc}"
        connection = connect_database(args.db)
        try:
            report["database_import"] = import_runs(connection, args.runs_root)
            report["database_import_complete"] = report["database_import"]["skipped"] == 0
            final_rows = _rows(connection, profile, sample_sha)
            for group, status in zip(selected["groups"], report["groups"]):
                status.update(_group_status(group, final_rows, args.max))
        finally:
            connection.close()
        remaining = sum(group["remaining"] for group in report["groups"])
        final_status = ("interrupted" if interrupted else "complete_with_import_warnings"
                        if not remaining and not report["database_import_complete"] else "complete_with_index_warning"
                        if not remaining and report.get("index_error") else "complete"
                        if not remaining and not report["worker_errors"] else "incomplete")
        report.update(updated_at=utc_now(), status=final_status,
                      remaining=remaining, database=str(args.db))
        _atomic_json(directory / "status.json", report)
        _summary(directory / "status.md", report)
        print(json.dumps({"series": series, "status": report["status"], "remaining": remaining,
                          "status_file": str(directory / "status.json"), "database": str(args.db)}))
        return 130 if interrupted else 0 if report["status"] == "complete" else 2


def add_parser(sub) -> argparse.ArgumentParser:
    parser = sub.add_parser("batch", help="Resume four-method trials to a valid-answer quota per benchmark/split.")
    parser.add_argument("--max", type=int, required=True, help="Target number of distinct complete questions per selected benchmark/split; correctness does not affect the count.")
    parser.add_argument("--dataset", nargs="+", default=["all"], help="Catalog IDs, or all (catalog default splits).")
    parser.add_argument("--split", default=None)
    parser.add_argument("--all-splits", action="store_true")
    parser.add_argument("--sample-plan", type=Path)
    parser.add_argument("--order", choices=["seeded", "source"], default="seeded")
    parser.add_argument("--selection-seed", type=int, default=0)
    parser.add_argument("--series", default=None, help="Stable journal name; the same plan/settings resume automatically.")
    parser.add_argument("--workers", type=int, default=2, help=f"Parallel benchmark/split workers (1..{MAX_WORKERS}); questions within a split run sequentially.")
    parser.add_argument("--max-attempts", type=int, default=2, help="Maximum new attempts per question/method in this series, including interrupted attempts.")
    parser.add_argument("--job-timeout", type=float, default=3600, help="Wall-clock limit per question attempt, seconds.")
    parser.add_argument("--plan-only", action="store_true", help="Freeze selection and inspect an in-memory DB snapshot; no models, tokenizers, web requests or paid calls.")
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

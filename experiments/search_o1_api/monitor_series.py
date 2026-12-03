"""Observe a frozen batch locally; never launch inference or retry jobs.

Run with ``python -m experiments.search_o1_api.monitor_series --series NAME
--follow``. Polling reads only changed status/journal/manifest JSON. The official
offline evaluator runs separately, at bounded intervals or on final completion.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .archive_paths import resolve_artifact
from .records import atomic_write_text, write_json


REPO_ROOT = Path(__file__).resolve().parents[2]
LEGACY_METHODS = ("direct", "std_rag", "agentic_rag", "search_o1")
COMPLETE = {"complete", "complete_with_import_warnings", "complete_with_index_warning", "targeted_complete"}
ACTIVE = {"running", "stopping", "queued"}


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def _utc(now=None):
    return datetime.fromtimestamp(time.time() if now is None else now, timezone.utc).isoformat()


def _timestamp(value):
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed
    except ValueError:
        return None


def _lock_held(path):
    """Inspect an existing OS lock; stale PID text alone is never liveness."""
    try:
        with path.open("rb") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(handle, fcntl.LOCK_UN)
    except FileNotFoundError:
        pass
    return False


@contextmanager
def _owned_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another observer/evaluator owns {path.name}.") from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


class _JSONCache:
    def __init__(self):
        self.saved = {}
        self.reads = 0
        self.warnings = []

    def read(self, path):
        try:
            stat = path.stat()
            stamp = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
            if path in self.saved and self.saved[path][0] == stamp:
                return self.saved[path][1]
            value = json.loads(path.read_text(encoding="utf-8"))
            self.reads += 1
            self.saved[path] = stamp, value
            return value
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            self.warnings.append({"file": str(path), "type": type(exc).__name__})
            return None


def _method_category(result):
    status = result.get("status", "unknown")
    outcome = (result.get("evaluation") or {}).get("outcome")
    # Prefer the official outcome once supplied. Legacy evaluators collapsed
    # length into missing_answer; retain the directly observed output limit.
    if outcome and outcome not in {"answered", "execution_error", "missing_answer"}:
        return outcome if re.fullmatch(r"[a-z_]{1,60}", outcome) else "unknown_outcome"
    if status == "length" and not str(result.get("answer") or "").strip():
        return "output_limit"
    if status == "error":
        # Never publish tracebacks, request headers, model text or credentials.
        line = str(result.get("error") or "").strip().rpartition("\n")[2]
        error = line.partition(":")[0].rsplit(".", 1)[-1]
        error = error if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,79}", error) else "unknown"
        reason = re.search(r"search failed \(([a-z_]{1,60})\)", line)
        return "search:" + reason[1] if reason else "error:" + error
    if status in {"running", "planned", "dry_run", "not_applicable", "not_run"}:
        return status
    return "answer_present" if str(result.get("answer") or "").strip() else "missing_answer"


class SeriesMonitor:
    def __init__(self, directory, *, restart_grace=600, stale_after=900, now=None, _follow_campaign=True):
        self.directory = Path(directory).resolve()
        self.cache = _JSONCache()
        self.plan = self.cache.read(self.directory / "plan.json")
        if not self.plan:
            raise ValueError("Series plan.json is missing or unreadable.")
        self.plan_file_sha = hashlib.sha256((self.directory / "plan.json").read_bytes()).hexdigest()
        self.series = self.directory.name
        expected = _sha({key: self.plan[key] for key in (
            "profile_sha256", "selection", "target_per_split", "max_attempts_per_method")})
        if self.plan.get("series") != self.series or self.plan.get("sha256") != expected:
            raise ValueError("Frozen series plan identity/hash mismatch.")
        self.methods = tuple(self.plan["selection"].get("methods") or LEGACY_METHODS)
        self.runs_root = Path(self.plan["storage"]["runs_root"]).resolve()
        self.restart_grace, self.stale_after = restart_grace, stale_after
        self.started = time.time() if now is None else now
        self.last_progress = self.last_activity = self.started
        self.last_signature = self.last_activity_signature = None
        self.idle_since = None
        self.last_status = None
        self.follow_campaign, self.children, self.valid_cell_keys = _follow_campaign, {}, set()
        self.registered_at = None

    def _campaign(self, now):
        state = self.cache.read(self.directory / "campaign.json") if self.follow_campaign else None
        if not state:
            return None, []
        created = _timestamp(state.get("created_at"))
        if (state.get("schema_version") != 1 or state.get("main_series") != self.series or created is None
                or state.get("parent_plan_sha256") != self.plan["sha256"]
                or state.get("profile_sha256") != self.plan["profile_sha256"]):
            raise ValueError("Campaign belongs to another frozen main plan/profile.")
        entries = state.get("supplement_series", [])
        if not isinstance(entries, list) or len(entries) > 2:
            raise ValueError("Invalid registered campaign waves.")
        seen, snapshots = {self.series}, []
        for number, entry in enumerate(entries, 1):
            name = entry["series"]
            registered = _timestamp(entry.get("registered_at"))
            if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", name) or name in seen
                    or isinstance(entry.get("wave"), bool) or entry.get("wave") != number
                    or registered is None or registered < created):
                raise ValueError("Invalid registered campaign wave identity.")
            seen.add(name)
            if name not in self.children:
                self.children[name] = SeriesMonitor(self.directory.parent / name, now=now, _follow_campaign=False)
            child = self.children[name]
            child.registered_at = registered
            if (child.plan["sha256"] != entry.get("plan_sha256") or child.plan["max_attempts_per_method"] != 1
                    or any(child.plan.get(key) != self.plan.get(key) for key in (
                        "profile_sha256", "selection", "storage", "run_settings", "target_per_split"))):
                raise ValueError("Campaign wave differs from frozen main selection/settings/storage.")
            snapshots.append((name, child, child.snapshot(now=now)))
        return state, snapshots

    def snapshot(self, *, now=None):
        now = time.time() if now is None else now
        self.cache.warnings = []
        self.valid_cell_keys = set()
        plan = self.cache.read(self.directory / "plan.json")
        if plan != self.plan:
            raise ValueError("Frozen plan changed while observing the series.")
        status = self.cache.read(self.directory / "status.json")
        stale_status = status is None
        status = status or self.last_status or {}
        if (status.get("series", self.series) != self.series
                or status.get("profile_sha256", self.plan["profile_sha256"]) != self.plan["profile_sha256"]
                or status.get("plan_sha256", self.plan["sha256"]) != self.plan["sha256"]):
            raise ValueError("Batch status belongs to another frozen plan/profile.")
        self.last_status = status
        groups = {(g["dataset"], g["split"]): g for g in status.get("groups", [])}
        valid = {method: 0 for method in self.methods}
        method_errors = {method: Counter() for method in self.methods}
        method_statuses = {method: Counter() for method in self.methods}
        method_outcomes = {method: Counter() for method in self.methods}
        job_statuses, job_issues, manifest_signatures = Counter(), Counter(), []
        running, group_rows, warnings, issue_attempts = [], [], [], []
        attempt_count = terminal_count = 0
        activity = []
        for selected in self.plan["selection"]["groups"]:
            key = selected["dataset"], selected["split"]
            allowed = set(selected["ids"])
            journal_path = self.directory / "workers" / ("__".join(key) + ".json")
            worker = self.cache.read(journal_path) or {}
            if worker and ((worker.get("dataset"), worker.get("split")) != key
                           or worker.get("plan_sha256", self.plan["sha256"]) != self.plan["sha256"]):
                raise ValueError("Worker journal belongs to another frozen plan/split.")
            group = groups.get(key, {})
            progress = worker.get("progress", {})
            if progress and (not group or str(progress.get("updated_at", worker.get("finished_at", ""))) > str(group.get("updated_at", ""))):
                group = progress
            seen = set()
            local = dict.fromkeys(self.methods, 0)
            for item in group.get("complete", []) + group.get("partial", []):
                if item["qid"] not in allowed or item["qid"] in seen:
                    raise ValueError("Duplicate/unplanned question in quota status.")
                seen.add(item["qid"])
                for method in item["methods"]:
                    if method not in valid:
                        raise ValueError("Unplanned method in quota status.")
                    local[method] += 1
                    valid[method] += 1
                    self.valid_cell_keys.add((*key, item["qid"], method))
            group_rows.append({"dataset": key[0], "split": key[1], "planned_questions": len(allowed),
                               "valid_by_method": local, "complete_questions": group.get("complete_count", 0),
                               "target": group.get("target", min(self.plan["target_per_split"], len(allowed))),
                               "status": group.get("status", "unreported")})
            for attempt in worker.get("attempts", []):
                if attempt["qid"] not in allowed or set(attempt["methods"]) - set(self.methods):
                    raise ValueError("Worker attempt outside frozen frame.")
                if self.registered_at is not None and ((_timestamp(attempt.get("started_at")) or datetime.min.replace(tzinfo=timezone.utc)) < self.registered_at):
                    raise ValueError("Supplemental attempt predates its registered campaign wave.")
                attempt_count += 1
                job_status = attempt.get("status", "unknown")
                job_statuses[job_status] += 1
                terminal_count += job_status not in ACTIVE
                activity.append((attempt["run_id"], job_status, attempt.get("finished_at")))
                if job_status in ACTIVE:
                    running.append({"dataset": key[0], "split": key[1], "qid": attempt["qid"],
                                    "run_id": attempt["run_id"], "methods": attempt["methods"], "pid": attempt.get("pid")})
                try:
                    manifest_path = resolve_artifact(attempt["manifest"], self.runs_root)
                except FileNotFoundError:
                    if job_status not in ACTIVE:
                        job_issues["no_manifest:" + job_status] += 1
                    continue
                manifest = self.cache.read(manifest_path)
                if not manifest:
                    continue
                if manifest.get("run_id") != attempt["run_id"]:
                    raise ValueError("Journal/manifest run identity mismatch.")
                benchmark = manifest.get("benchmark", {})
                if benchmark and (benchmark.get("dataset"), benchmark.get("split"), benchmark.get("id")) != (*key, attempt["qid"]):
                    raise ValueError("Journal/manifest question identity mismatch.")
                facts = []
                for method in attempt["methods"]:
                    result = manifest.get("methods", {}).get(method)
                    if not result:
                        continue
                    category = _method_category(result)
                    method_statuses[method][result.get("status", "unknown")] += 1
                    outcome = (result.get("evaluation") or {}).get("outcome")
                    if outcome and re.fullmatch(r"[a-z_]{1,60}", outcome):
                        method_outcomes[method][outcome] += 1
                    if category not in {"answer_present", *ACTIVE}:
                        method_errors[method][category] += 1
                        issue_attempts.append({"dataset": key[0], "split": key[1], "qid": attempt["qid"],
                            "run_id": attempt["run_id"], "method": method, "category": category,
                            "manifest": str(manifest_path), "status": result.get("status"), "evaluation_outcome": outcome})
                    facts.append((method, result.get("status"), _sha(result.get("answer")), _sha(result.get("error")), outcome))
                manifest_signatures.append((attempt["run_id"], facts))
        campaign, supplements = self._campaign(now)
        for name, child, supplement in supplements:
            self.valid_cell_keys.update(child.valid_cell_keys)
            for method in self.methods:
                method_statuses[method].update(supplement["by_method"][method]["manifest_statuses"])
                method_errors[method].update(supplement["by_method"][method]["manifest_issues"])
                method_outcomes[method].update(supplement["by_method"][method]["evaluation_outcomes"])
            job_statuses.update(supplement["job_statuses"])
            job_issues.update(supplement["job_issues"])
            attempt_count += supplement["attempt_jobs"]
            terminal_count += supplement["terminal_jobs"]
            running.extend({**job, "journal_series": name} for job in supplement["running_jobs"])
            issue_attempts.extend({**item, "journal_series": name} for item in supplement["issue_attempts"])
            manifest_signatures.append(("supplement", name, supplement["progress_signature"]))
            activity.append((name, supplement["last_activity_at"]))
            warnings.extend(f"{name}: {warning}" for warning in supplement["warnings"])
        valid = {method: sum(cell[3] == method for cell in self.valid_cell_keys) for method in self.methods}
        for group in group_rows:
            cells = {cell for cell in self.valid_cell_keys if cell[:2] == (group["dataset"], group["split"])}
            group["valid_by_method"] = {method: sum(cell[3] == method for cell in cells) for method in self.methods}
            counts = Counter(cell[2] for cell in cells)
            group["complete_questions"] = sum(count == len(self.methods) for count in counts.values())
        total_questions = sum(len(group["ids"]) for group in self.plan["selection"]["groups"])
        signature = _sha([valid, manifest_signatures, sorted(job_issues.items())])
        activity_signature = _sha([activity, signature])
        if signature != self.last_signature:
            self.last_progress = now
            self.last_signature = signature
        if activity_signature != self.last_activity_signature:
            self.last_activity = now
            self.last_activity_signature = activity_signature
        coordinator_active = _lock_held(self.directory / "series.lock")
        campaign_active = self.follow_campaign and _lock_held(self.directory / "campaign.lock")
        supplement_active = any(item[2]["coordinator_active"] for item in supplements)
        owner_active = coordinator_active or campaign_active or supplement_active
        drain = (self.directory / "drain").exists() or status.get("drain_requested", False)
        batch_status = status.get("status", "unknown")
        full = sum(valid.values()) == total_questions * len(self.methods)
        final_status = campaign.get("status") if campaign else batch_status
        final = bool(not owner_active and not stale_status and final_status in COMPLETE and full)
        if owner_active or final:
            self.idle_since = None
        elif self.idle_since is None:
            self.idle_since = now
        settled = bool(not final and self.idle_since is not None and now - self.idle_since >= self.restart_grace)
        phase = ("complete" if final else "draining" if owner_active and drain else "running" if owner_active
                 else "settled_incomplete" if settled else "waiting_for_restart")
        if owner_active and now - self.last_progress >= self.stale_after:
            warnings.append("No result/valid-cell change within stale-after; this is a signal, not proof of failure.")
        if stale_status:
            warnings.append("Batch status missing/unreadable; last readable quota status is retained and marked stale.")
        if not owner_active and running:
            warnings.append("Journal still names running jobs while the coordinator lock is free; children may be finishing or orphaned.")
        warnings += [f"{item['type']} reading {item['file']}" for item in self.cache.warnings]
        return {"schema_version": 1, "series": self.series, "observed_at": _utc(now), "batch_status": batch_status,
                "phase": phase, "final": final, "settled_incomplete": settled, "coordinator_active": coordinator_active,
                "campaign_active": bool(campaign_active), "campaign": {"status": campaign.get("status"),
                    "reported_valid_slots": campaign.get("valid_slots"), "reported_total_slots": campaign.get("total_slots"),
                    "updated_at": campaign.get("updated_at"),
                    "supplement_series": [entry["series"] for entry in campaign.get("supplement_series", [])]} if campaign else None,
                "supplement_coordinator_active": supplement_active,
                "drain_requested": bool(drain), "stale_status": stale_status,
                "plan_sha256": self.plan["sha256"], "profile_sha256": self.plan["profile_sha256"],
                "initial_plan_file_sha256": self.plan_file_sha,
                "valid_cells": sum(valid.values()), "planned_cells": total_questions * len(self.methods),
                "by_method": {method: {"valid": valid[method], "total": total_questions,
                    "manifest_statuses": dict(method_statuses[method]), "evaluation_outcomes": dict(method_outcomes[method]),
                    "manifest_issues": dict(method_errors[method])} for method in self.methods},
                "groups": group_rows, "attempt_jobs": attempt_count, "terminal_jobs": terminal_count,
                "job_statuses": dict(job_statuses), "job_issues": dict(job_issues), "running_jobs": running,
                "issue_attempts": issue_attempts,
                "last_progress_at": _utc(self.last_progress), "seconds_without_progress": max(0, now - self.last_progress),
                "observing_since": _utc(self.started), "observation_elapsed_s": max(0, now - self.started),
                "last_activity_at": _utc(self.last_activity), "restart_wait_s": 0 if self.idle_since is None else max(0, now - self.idle_since),
                "progress_signature": signature, "warnings": warnings,
                "json_files_read": self.cache.reads + sum(child.cache.reads for child in self.children.values()),
                "counting_rule": "Set union of valid final (dataset, split, question, method) cells from the main and verified registered supplemental quota statuses, regardless of correctness. Manifest issue counts include every series attempt/retry; they are not accuracy or distinct failed cells."}


def render_snapshot(snapshot):
    lines = ["# Series monitor", "", f"`{snapshot['series']}` · {snapshot['phase']} · {snapshot['observed_at']}", "",
             f"Valid cells **{snapshot['valid_cells']} / {snapshot['planned_cells']}** · "
             f"Jobs {snapshot['terminal_jobs']} terminal / {snapshot['attempt_jobs']} started · "
             f"No result change {snapshot['seconds_without_progress']:.0f} s", "",
             "| Method | Valid cells | Manifest issues across all attempts |", "|---|---:|---|"]
    for method, row in snapshot["by_method"].items():
        issues = "; ".join(f"{kind} {count}" for kind, count in sorted(row["manifest_issues"].items())) or "—"
        lines.append(f"| {method} | {row['valid']} / {row['total']} | {issues} |")
    if snapshot.get("campaign"):
        campaign = snapshot["campaign"]
        counts = (f" · supervisor reports {campaign['reported_valid_slots']} / {campaign['reported_total_slots']} valid slots"
                  if isinstance(campaign["reported_valid_slots"], int) and isinstance(campaign["reported_total_slots"], int) else "")
        lines += ["", f"Campaign `{campaign['status']}`{counts} · "
                  f"{len(campaign['supplement_series'])} registered supplemental series."]
    lines += ["", snapshot["counting_rule"], "", "No inference, web searches or retry jobs are started by this observer."]
    if snapshot.get("evaluation"):
        lines += ["", f"Offline evaluation: `{snapshot['evaluation'].get('status', 'not_started')}`; "
                  f"output `{snapshot['evaluation'].get('output', '')}`."]
    if snapshot["warnings"]:
        lines += [""] + ["- " + warning for warning in snapshot["warnings"]]
    return "\n".join(lines) + "\n"


def publish_snapshot(path, snapshot):
    atomic_write_text(path.with_suffix(".md"), render_snapshot(snapshot))
    write_json(path, snapshot)


def evaluate_once(directory, output):
    """Share the supervisor's lock from before snapshot through JSON commit."""
    from .complete_series import publish_report
    directory, output = Path(directory), Path(output)
    return publish_report(directory.name, batch_root=directory.parent, output=output)


class EvaluationProcess:
    def __init__(self, directory, output, *, timeout=1800):
        self.directory, self.output, self.timeout = directory, output, timeout
        self.process, self.log = None, None
        self.state = {"status": "not_started", "output": str(output)}
        self.last_signature, self.last_start = None, None

    def poll(self, now):
        if self.process is None:
            return
        code = self.process.poll()
        if code is None and now - self.last_start > self.timeout:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.process.wait(timeout=5)
            code = self.process.returncode
            self.state["timed_out"] = True
        if code is not None:
            self.log.close()
            self.process = self.log = None
            self.state.update(status="finished" if code == 0 else "error", returncode=code, finished_at=_utc(now))

    def start(self, snapshot, now):
        if self.process is not None or _lock_held(self.output.with_name(self.output.name + ".publish.lock")):
            return False
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.log = (self.directory / "monitor-evaluation.log").open("w")
        command = [sys.executable, "-m", "experiments.search_o1_api.monitor_series", "--series", self.directory.name,
                   "--batch-root", str(self.directory.parent), "--evaluation-output", str(self.output), "--evaluate-only"]
        try:
            self.process = subprocess.Popen(command, cwd=REPO_ROOT, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as exc:
            self.log.close()
            self.log = None
            self.last_signature, self.last_start = _evaluation_signature(snapshot), now
            self.state = {"status": "error", "output": str(self.output), "exception_type": type(exc).__name__}
            return False
        self.last_signature, self.last_start = _evaluation_signature(snapshot), now
        self.state = {"status": "running", "output": str(self.output), "started_at": _utc(now), "pid": self.process.pid,
                      "requested_progress_signature": snapshot["progress_signature"], "requested_evaluation_signature": self.last_signature}
        return True


def _evaluation_signature(snapshot):
    campaign = snapshot.get("campaign") or {}
    summary = {key: campaign.get(key) for key in ("status", "reported_valid_slots", "reported_total_slots", "supplement_series")}
    return _sha([snapshot["progress_signature"], snapshot["batch_status"], summary, snapshot["final"], snapshot["settled_incomplete"]])


def evaluation_due(snapshot, evaluator, now, interval):
    if evaluator.process is not None:
        return False
    changed = _evaluation_signature(snapshot) != evaluator.last_signature
    if not changed and evaluator.state["status"] != "error":
        return False
    return evaluator.last_start is None or ((snapshot["final"] or snapshot["settled_incomplete"]) and changed) or now - evaluator.last_start >= interval


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--series", required=True)
    p.add_argument("--batch-root", type=Path, default=REPO_ROOT / "tests/_batches")
    p.add_argument("--report", type=Path, help="Atomic monitor JSON and companion Markdown; defaults to SERIES/monitor.json.")
    p.add_argument("--follow", action="store_true")
    p.add_argument("--interval", type=float, default=30)
    p.add_argument("--restart-grace", type=float, default=600, help="Wait this long after coordinator exit for drain/restart before declaring settled incomplete.")
    p.add_argument("--stale-after", type=float, default=900)
    p.add_argument("--evaluation-output", type=Path, help="Official offline JSON, Markdown and results CSV; defaults to SERIES/monitor-evaluation.json.")
    p.add_argument("--evaluation-interval", type=float, default=900)
    p.add_argument("--evaluation-timeout", type=float, default=1800)
    p.add_argument("--no-evaluate", action="store_true")
    p.add_argument("--evaluate-only", action="store_true", help=argparse.SUPPRESS)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.series):
        raise SystemExit("Invalid series name.")
    if any(not math.isfinite(value) or value <= 0 for value in (
            args.interval, args.restart_grace, args.stale_after, args.evaluation_interval, args.evaluation_timeout)):
        raise SystemExit("Intervals/timeouts must be positive finite seconds.")
    directory = args.batch_root.resolve() / args.series
    report_path = (args.report or directory / "monitor.json").resolve()
    output = (args.evaluation_output or directory / "monitor-evaluation.json").resolve()
    if report_path.suffix != ".json" or output.suffix != ".json" or report_path == output:
        raise SystemExit("Monitor and evaluation output must be distinct .json files.")
    protected = {directory / name for name in ("plan.json", "status.json", "preview.json")}
    if any(path in protected or (directory / "workers") in path.parents for path in (report_path, output)):
        raise SystemExit("Reports cannot replace frozen plans, batch status or worker journals.")
    if args.evaluate_only:
        evaluate_once(directory, output)
        return 0
    monitor = SeriesMonitor(directory, restart_grace=args.restart_grace, stale_after=args.stale_after)
    evaluator = None if args.no_evaluate else EvaluationProcess(directory, output, timeout=args.evaluation_timeout)
    with _owned_lock(directory / "monitor.lock"):
        while True:
            now = time.time()
            snapshot = monitor.snapshot(now=now)
            if evaluator:
                evaluator.poll(now)
                if evaluation_due(snapshot, evaluator, now, args.evaluation_interval):
                    evaluator.start(snapshot, now)
                snapshot["evaluation"] = dict(evaluator.state)
            publish_snapshot(report_path, snapshot)
            print(f"{snapshot['observed_at']} {snapshot['phase']}: {snapshot['valid_cells']}/{snapshot['planned_cells']} valid cells", flush=True)
            terminal = snapshot["final"] or snapshot["settled_incomplete"]
            evaluation_done = (not evaluator or (evaluator.process is None and evaluator.state["status"] in {"finished", "error"}
                and (not terminal or evaluator.last_signature == _evaluation_signature(snapshot))))
            if (not args.follow or terminal) and evaluation_done:
                return 1 if evaluator and evaluator.state["status"] == "error" else 0 if not terminal or snapshot["final"] else 2
            time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())

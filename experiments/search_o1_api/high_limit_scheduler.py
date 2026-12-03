"""Schedule independent high-budget question/method trials against one shared API.

The worker writes its result before returning. inspect_result(task, attempt_dir)
classifies an existing result without making requests. Both callbacks may return
a status string, or a dict with status, rate_limited and retry_after (seconds).
A request with an unknown outcome after a crash is kept for inspection.
"""

from __future__ import annotations

import fcntl
import json
import math
import queue
import re
import threading
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path

from .batch import BatchBusyError, _atomic_json, _hash
from .records import atomic_write_text, utc_now


_worker = threading.local()
TERMINAL = {"complete", "failed", "uncertain", "exhausted"}
RETRYABLE = {"retry", "rate_limited", "auth"}


class ModelRequestGate:
    """Bound actual simultaneous provider requests separately from benchmark workers."""

    def __init__(self, limit):
        if limit < 1:
            raise ValueError("A positive provider request limit is required.")
        self.limit = self.target = limit
        self.active = self.peak = 0
        self.resume_at = self.ramp_at = 0.0
        self.condition = threading.Condition()

    def __enter__(self):
        with self.condition:
            while True:
                now = time.monotonic()
                if self.target < self.limit and now >= self.ramp_at:
                    self.target = min(self.limit, 2 * self.target)
                    self.ramp_at = now + 20
                if now >= self.resume_at and self.active < self.target:
                    self.active += 1
                    self.peak = max(self.peak, self.active)
                    return self
                self.condition.wait(timeout=max(0.1, self.resume_at - now) if now < self.resume_at else 1)

    def __exit__(self, *exc):
        with self.condition:
            self.active -= 1
            self.condition.notify()

    def on_rate_limit(self, delay):
        with self.condition:
            now = time.monotonic()
            if now >= self.resume_at:
                self.target = max(1, self.target // 2)
            self.resume_at = max(self.resume_at, now + max(20, delay))
            self.ramp_at = self.resume_at + 20
        notify_pressure(delay)

    def snapshot(self):
        with self.condition:
            return dict(active=self.active, peak=self.peak, target=self.target, limit=self.limit)


def notify_pressure(retry_after=0):
    """Report a provider throttle to the dispatcher immediately from a worker."""
    notices = getattr(_worker, "notices", None)
    if notices is not None:
        notices.put(_seconds(retry_after))


def _seconds(value):
    seconds = float(value or 0)
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Invalid retry delay.")
    return seconds


def _observation(result):
    info = result if isinstance(result, dict) else {"status": result or "pending"}
    status = info["status"]
    if status not in {"complete", "failed", "pending", *RETRYABLE}:
        raise ValueError(f"Unknown worker outcome {status!r}.")
    return status, bool(info.get("rate_limited", status == "rate_limited")), _seconds(info.get("retry_after"))


@contextmanager
def _own(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "scheduler.lock").open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise BatchBusyError("Another high-limit scheduler is running.") from None
        yield


def _fair_order(tasks):
    groups = defaultdict(deque)
    for task in tasks:
        groups[task["dataset"]].append(task["id"])
    active = deque(groups.values())
    while active:
        group = active.popleft()
        yield group.popleft()
        if group:
            active.append(group)


def _execute(run_one, inspect_result, task, folder, notices):
    _worker.notices = notices
    error = None
    try:
        try:
            result = run_one(task, folder)
        except Exception as exc:
            error = type(exc).__name__
            result = None
        return _observation(result or inspect_result(task, folder)), error
    finally:
        del _worker.notices


def run_schedule(directory, tasks, run_one, inspect_result, *, start_workers=16, max_workers=64,
                 max_attempts=3, poll_s=1, ramp_s=12, cooldown_s=20, request_gate=None):
    """Return 0 for complete, 2 for open/failed, 3 for shared access failure, 130 on drain.

    Resubmitting the identical task list verifies the frozen task digests and
    recovers terminal checkpoints. Use progress.json/md for read-only observation.
    An empty file named drain stops admission and lets submitted requests finish.
    """
    if not 1 <= start_workers <= max_workers or max_attempts < 1:
        raise ValueError("Require 1 <= start_workers <= max_workers and max_attempts >= 1.")
    if any(not math.isfinite(v) or v <= 0 for v in (poll_s, ramp_s, cooldown_s)):
        raise ValueError("Polling, ramp and backoff intervals must be positive.")
    directory = Path(directory).resolve()
    tasks = list(tasks)
    by_id = {t["id"]: t for t in tasks}
    if (len(by_id) != len(tasks) or any(not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,179}", key)
                                         for key in by_id)):
        raise ValueError("Each task needs a unique filesystem-safe id.")
    with _own(directory):
        plan = {"schema": 1, "task_digests": {t["id"]: _hash(t) for t in tasks}}
        plan_path = directory / "scheduler_plan.json"
        if plan_path.is_file():
            if json.loads(plan_path.read_text()) != plan:
                raise ValueError("Task identities or settings differ from the frozen schedule.")
        else:
            _atomic_json(plan_path, plan)

        states, numbers, consumed, after = {}, Counter(), Counter(), {}
        for key in by_id:
            states[key] = "pending"
            parent = directory / "jobs" / key
            records = parent.glob("attempt-*/scheduler_attempt.json")
            for record in sorted(records, key=lambda p: int(p.parent.name.removeprefix("attempt-"))):
                meta = json.loads(record.read_text())
                n = meta["attempt"]
                if meta["id"] != key or record.parent.name != f"attempt-{n:02d}" or n <= numbers[key]:
                    raise ValueError(f"Invalid dispatch history for {key}.")
                numbers[key] = n
                status = meta["status"]
                if status in {"running", "uncertain"}:
                    observed, _, delay = _observation(inspect_result(by_id[key], record.parent))
                    status = "uncertain" if observed == "pending" else observed
                    meta.update(status=status, recovered_at=utc_now(), retry_at=time.time() + delay)
                    _atomic_json(record, meta)
                if status != "auth":
                    consumed[key] += 1
                states[key] = status
                after[key] = float(meta.get("retry_at", 0))
            if states[key] in {"retry", "rate_limited"} and consumed[key] >= max_attempts:
                states[key] = "exhausted"

        pending = deque(key for key in _fair_order(tasks) if states[key] not in TERMINAL)
        active = {}
        probe_access = any(states[key] == "auth" for key in pending)
        target = 1 if probe_access else min(start_workers, len(tasks) or 1)
        next_ramp = time.monotonic() + ramp_s
        pause_until = 0.0
        notices = queue.SimpleQueue()
        pressure_events = 0
        stop = None

        def backoff(delay):
            nonlocal pressure_events, target, pause_until, next_ramp
            now = time.monotonic()
            pressure_events += 1
            if now >= pause_until:
                target = max(1, target // 2)
            pause_until = max(pause_until, now + max(delay, cooldown_s))
            next_ramp = pause_until + ramp_s

        def publish(phase):
            counts = dict(Counter(states.values()))
            rows = defaultdict(Counter)
            for key, status in states.items():
                rows[by_id[key]["dataset"]][status] += 1
            report = dict(status=phase, updated_at=utc_now(), total=len(tasks), counts=counts,
                          active=[item[0] for item in active.values()], target_workers=target,
                          max_workers=max_workers, attempts=sum(numbers.values()),
                          pressure_events=pressure_events, cooldown_remaining_s=max(0, math.ceil(pause_until-time.monotonic())),
                          datasets=rows)
            if request_gate is not None:
                report["model_requests"] = request_gate.snapshot()
            _atomic_json(directory / "progress.json", report)
            text = ["# High-budget trials", "", f"{phase} · {report['updated_at']}", "",
                    f"Completed **{counts.get('complete', 0)} / {len(tasks)}** · "
                    f"{len(active)} active · target {target} / {max_workers} · "
                    f"{pressure_events} provider backoff events this session", "",
                    "| Benchmark | Complete | Active | Waiting | Failed / uncertain / exhausted |",
                    "|---|---:|---:|---:|---:|"]
            if request_gate is not None:
                requests = report["model_requests"]
                text[5:5] = [f"Model requests in flight: {requests['active']} · peak {requests['peak']} · "
                             f"current ceiling {requests['target']} / {requests['limit']}", ""]
            for name, row in rows.items():
                lost = sum(row[reason] for reason in TERMINAL - {"complete"})
                text.append(f"| {name} | {row['complete']} | {row['running']} | "
                            f"{sum(row.values()) - row['complete'] - row['running'] - lost} | {lost} |")
            atomic_write_text(directory / "progress.md", "\n".join(text) + "\n")

        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="high-limit") as pool:
            while True:
                was_full = len(active) >= target
                while not notices.empty():
                    backoff(notices.get())
                for future in tuple(active):
                    if not future.done():
                        continue
                    key, record, meta = active.pop(future)
                    (outcome, throttled, retry_after), error = future.result()
                    if throttled:
                        backoff(retry_after)
                    if outcome == "auth":
                        stop = "stopped_access"
                    elif outcome == "pending":
                        outcome = "uncertain"
                        if error:
                            stop = stop or "blocked_worker_error"
                    elif outcome == "complete" and probe_access:
                        probe_access = False
                        target = min(start_workers, max_workers)
                    if outcome != "auth":
                        consumed[key] += 1
                    if outcome in {"retry", "rate_limited"}:
                        after[key] = time.time() + max(retry_after, cooldown_s * 2 ** (consumed[key]-1))
                    meta.update(status=outcome, finished_at=utc_now(), retry_at=after.get(key, 0), error_type=error)
                    _atomic_json(record, meta)
                    states[key] = outcome
                    if outcome in {"retry", "rate_limited"}:
                        if consumed[key] >= max_attempts:
                            states[key] = "exhausted"
                        else:
                            pending.append(key)
                if (directory / "drain").exists():
                    stop = stop or "drained"
                now = time.monotonic()
                if not probe_access and pending and now >= next_ramp and was_full:
                    target = min(max_workers, 2 * target)
                    next_ramp = now + ramp_s
                if not stop and now >= pause_until:
                    for _ in range(len(pending)):
                        if len(active) >= target:
                            break
                        key = pending.popleft()
                        if after.get(key, 0) > time.time():
                            pending.append(key)
                            continue
                        numbers[key] += 1
                        n = numbers[key]
                        folder = directory / "jobs" / key / f"attempt-{n:02d}"
                        record = folder / "scheduler_attempt.json"
                        meta = dict(id=key, attempt=n, status="running", started_at=utc_now())
                        _atomic_json(record, meta)
                        states[key] = "running"
                        future = pool.submit(_execute, run_one, inspect_result, by_id[key], folder, notices)
                        active[future] = (key, record, meta)
                if not active and (stop or not pending):
                    phase = stop or ("complete" if all(s == "complete" for s in states.values()) else "incomplete")
                    publish(phase)
                    return {"complete": 0, "drained": 130, "stopped_access": 3}.get(phase, 2)
                publish(stop or "running")
                try:
                    if active:
                        wait(active, timeout=poll_s, return_when=FIRST_COMPLETED)
                    else:
                        time.sleep(poll_s)
                except KeyboardInterrupt:
                    stop = stop or "drained"

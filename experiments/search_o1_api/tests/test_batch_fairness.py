"""FIFO admission across splits, using only scripted offline child attempts."""

import copy
import json
import os
import threading
import time
from collections import defaultdict
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from experiments.search_o1_api import batch
from experiments.search_o1_api.records import write_json
from experiments.search_o1_api.tests import test_batch as fixtures


class TestFairBatch(TestCase):
    def setUp(self):
        self.f = fixtures.TestBatch()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.datasets = ["nq", "triviaqa", "hotpotqa", "2wiki", "musique", "bamboogle"]
        originals = self.f.records["hotpotqa"]
        catalog = {"schema_version": 1, "datasets": {}}
        self.f.records = {}
        for dataset in self.datasets:
            records = copy.deepcopy(originals)
            for number, record in enumerate(records):
                record.update(dataset=dataset, split="test", id=f"test_{number}")
            self.f.records[dataset] = records
            path = self.f.bench / dataset / "test.json"
            write_json(path, records)
            catalog["datasets"][dataset] = {"name": dataset, "category": "open_domain_qa", "task_type": "short_answer",
                "default_split": "test", "splits": {"test": {"file": f"{dataset}/test.json", "count": len(records),
                    "sha256": batch._file_hash(path)}}, "source": {}}
        write_json(self.f.bench / "catalog.json", catalog)

    def exercise(self, *, drain=False, workers=2, fail_first=False):
        args = self.f.args("--max", "2", "--workers", str(workers))
        mutex = threading.Lock()
        released = threading.Event()
        starts = []
        active = 0
        maximum = 0
        waiting_snapshots = []
        directory = self.f.batches / "offline-series"
        def child(command, attempt, state_path, state, log_path, timeout, stop, on_poll=None):
            nonlocal active, maximum
            value = lambda name: command[command.index("--" + name) + 1]
            dataset = value("dataset")
            with mutex:
                active += 1
                maximum = max(maximum, active)
                starts.append((dataset, value("ids")))
                initial = len(starts) <= args.workers
                first = len(starts) == 1
            try:
                if initial:
                    deadline = time.monotonic() + 5
                    while not released.is_set():
                        states = [json.loads(path.read_text()) for path in (directory / "workers").glob("*.json")]
                        waiting = [item for item in states if item.get("progress", {}).get("status") == "waiting" and not item["attempts"]]
                        if len(waiting) == len(self.datasets) - args.workers:
                            with mutex:
                                if not released.is_set():
                                    waiting_snapshots.extend(waiting)
                                    if drain:
                                        (directory / "drain").touch()
                                    released.set()
                            break
                        if time.monotonic() >= deadline:
                            self.fail("Not all split threads reached their admission queue")
                        time.sleep(0.005)
                self.assertFalse(stop.is_set(), "A soft drain must not cancel an active child")
                time.sleep(0.005)
                result = self.f.launch(command, attempt, state_path, state, log_path, timeout, stop, on_poll)
                if fail_first and first:
                    manifest = Path(attempt["manifest"])
                    saved = json.loads(manifest.read_text())
                    saved["methods"]["std_rag"].update(status="error", answer="", error="APITimeoutError: offline timeout")
                    write_json(manifest, saved)
                    calls = manifest.parent / "std_rag" / "calls.jsonl"
                    call = json.loads(calls.read_text())
                    call["response"] = {"error_type": "APITimeoutError", "error": "offline timeout"}
                    calls.write_text(json.dumps(call) + "\n")
                    return 1
                return result
            finally:
                with mutex:
                    active -= 1
        code, _ = self.f.run_batch(args, child)
        return code, starts, maximum, waiting_snapshots

    def admissions(self):
        rows = []
        for path in (self.f.batches / "offline-series" / "workers").glob("*.json"):
            state = json.loads(path.read_text())
            rows.extend((job["scheduler_admission"], state["dataset"], job["qid"]) for job in state["attempts"])
        return sorted(rows)

    def test_waiting_splits_get_first_question_before_a_busy_split_gets_its_second(self):
        code, starts, maximum, waiting = self.exercise()
        self.assertEqual(code, 0)
        self.assertEqual(maximum, 2)
        self.assertEqual(len(starts), len(self.datasets) * 2)
        self.assertEqual(len({name for _, name, _ in self.admissions()[:len(self.datasets)]}), len(self.datasets))
        per_split = defaultdict(list)
        for dataset, qid in starts:
            per_split[dataset].append(qid)
        self.assertTrue(all(ids == ["test_0", "test_1"] for ids in per_split.values()))
        self.assertEqual(len(waiting), 4)
        self.assertTrue(all(not item["attempts"] and item["progress"]["current_methods"] == [] for item in waiting))
        scheduler = self.f.status()["scheduler"]
        self.assertEqual(scheduler, {"policy": "fifo_question_attempts", "process_limit": 2,
                                    "active_attempts": 0, "waiting_attempts": 0, "split_threads": 6})

    def test_drain_finishes_active_work_without_starting_or_counting_waiters(self):
        code, starts, maximum, waiting = self.exercise(drain=True)
        self.assertEqual(code, 2)
        self.assertEqual(maximum, 2)
        self.assertEqual(len(starts), 2)
        self.assertEqual(len(waiting), 4)
        states = [json.loads(path.read_text()) for path in (self.f.batches / "offline-series" / "workers").glob("*.json")]
        self.assertEqual(sum(len(item["attempts"]) for item in states), 2)
        self.assertTrue(all(job["status"] == "finished" for item in states for job in item["attempts"]))
        self.assertEqual(self.f.status()["status"], "drained")

    def test_four_process_limit_still_visits_all_six_splits_before_second_questions(self):
        code, starts, maximum, waiting = self.exercise(workers=4)
        self.assertEqual(code, 0)
        self.assertEqual(maximum, 4)
        self.assertEqual(len(waiting), 2)
        self.assertEqual(len({name for _, name, _ in self.admissions()[:6]}), 6)
        self.assertEqual(len(starts), len(set(starts)))

    def test_retry_rejoins_fifo_behind_other_splits(self):
        code, starts, maximum, _ = self.exercise(fail_first=True)
        self.assertEqual(code, 0)
        self.assertEqual(maximum, 2)
        self.assertEqual(len({name for _, name, _ in self.admissions()[:6]}), 6)
        self.assertEqual(len(starts), 13)

    def test_fifo_permit_stop_cancels_waiters_without_spending_an_admission(self):
        slots = batch.FairJobSlots(1)
        stop = threading.Event()
        self.assertTrue(slots.acquire(stop, lambda: False))
        acquired = []
        waiter = threading.Thread(target=lambda: acquired.append(slots.acquire(stop, lambda: False)))
        waiter.start()
        deadline = time.monotonic() + 3
        while slots.snapshot()["waiting_attempts"] != 1 and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertEqual(slots.snapshot()["waiting_attempts"], 1)
        stop.set()
        slots.release()
        waiter.join(timeout=3)
        self.assertFalse(waiter.is_alive())
        self.assertEqual(acquired, [None])
        self.assertEqual(slots.snapshot()["active_attempts"], 0)
        self.assertEqual(slots.snapshot()["waiting_attempts"], 0)

    def test_interrupt_during_thread_submission_stops_already_started_children(self):
        args = self.f.args("--workers", "2")
        started = threading.Event()
        mutex = threading.Lock()
        count = 0
        def child(command, attempt, state_path, state, log_path, timeout, stop, on_poll=None):
            nonlocal count
            with mutex:
                count += 1
                if count == 2:
                    started.set()
            self.assertTrue(stop.wait(3), "An interrupted submit must stop existing children")
            raise batch.BatchCancelledError("Offline interruption during admission setup")
        submit = batch.concurrent.futures.ThreadPoolExecutor.submit
        submissions = 0
        def interrupted_submit(pool, *args, **kwargs):
            nonlocal submissions
            submissions += 1
            if submissions == 3:
                self.assertTrue(started.wait(3))
                raise KeyboardInterrupt
            return submit(pool, *args, **kwargs)
        with patch.object(batch.concurrent.futures.ThreadPoolExecutor, "submit", new=interrupted_submit):
            code, _ = self.f.run_batch(args, child)
        self.assertEqual(code, 130)
        self.assertEqual(count, 2)
        self.assertEqual(self.f.status()["status"], "interrupted")
        self.assertEqual(self.f.status()["scheduler"]["active_attempts"], 0)

    def test_resuming_with_different_admission_limit_keeps_plan_and_paid_results(self):
        self.assertEqual(self.exercise()[0], 0)
        plan = self.f.batches / "offline-series" / "plan.json"
        original = plan.read_bytes()
        calls = len(self.f.commands)
        code, preflight = self.f.run_batch(self.f.args("--max", "2", "--workers", "4"))
        self.assertEqual(code, 0)
        preflight.assert_not_called()
        self.assertEqual(len(self.f.commands), calls)
        self.assertEqual(plan.read_bytes(), original)
        self.assertEqual(self.f.status()["scheduler"]["process_limit"], 4)

    def test_incomplete_resume_keeps_admission_history_unique_and_does_not_repeat_paid_questions(self):
        self.assertEqual(self.exercise(drain=True)[0], 2)
        previous = self.admissions()
        self.assertEqual([number for number, _, _ in previous], [1, 2])
        (self.f.batches / "offline-series" / "drain").unlink()
        self.assertEqual(self.f.run_batch(self.f.args("--max", "2", "--workers", "4"))[0], 0)
        current = self.admissions()
        self.assertEqual(current[:2], previous)
        self.assertEqual([number for number, _, _ in current], list(range(1, 13)))
        self.assertEqual(len({(dataset, qid) for _, dataset, qid in current}), 12)

    def test_completed_quota_cannot_hide_a_live_orphan_during_resume(self):
        args = self.f.args("--plan-only")
        self.f.run_batch(args)
        manifest = self.f.save_attempt(args, "nq", "test_0", batch.METHODS, "completed-orphan")
        write_json(self.f.batches / "offline-series" / "workers" / "nq__test.json", {
            "dataset": "nq", "split": "test", "attempts": [{"qid": "test_0", "run_id": "completed-orphan",
                "methods": list(batch.METHODS), "status": "running", "manifest": str(manifest),
                "pid": os.getpid(), "process_start": batch._process_start(os.getpid())}]})
        args.plan_only = False
        with patch.object(batch, "_preflight") as preflight, self.assertRaises(batch.BatchBusyError):
            batch.run_batch(args)
        preflight.assert_not_called()
        self.assertFalse(self.f.commands)

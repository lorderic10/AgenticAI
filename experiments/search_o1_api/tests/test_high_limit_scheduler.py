"""Offline concurrency, recovery and access-control checks for the high-budget series."""

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from experiments.search_o1_api import high_limit_scheduler as scheduler


class HighLimitSchedulerTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.tasks = [{"id": name, "dataset": name[0]} for name in ("a1", "a2", "b1", "b2")]
        self.options = dict(start_workers=1, max_workers=1, poll_s=.006, cooldown_s=.01, ramp_s=.02)

    def run_jobs(self, run_one, tasks=None, **options):
        def inspect(task, folder):
            result = folder / "result"
            return result.read_text() if result.exists() else "pending"

        return scheduler.run_schedule(self.root, self.tasks if tasks is None else tasks,
                                      run_one, inspect, **(self.options | options))

    def test_round_robin_and_resume_without_new_calls(self):
        order = []

        def run(task, folder):
            order.append(task["id"])
            (folder / "result").write_text("complete")

        self.assertEqual(self.run_jobs(run), 0)
        self.assertEqual(order, ["a1", "b1", "a2", "b2"])
        self.assertEqual(self.run_jobs(run), 0)
        self.assertEqual(len(order), 4)
        counts = json.loads((self.root / "progress.json").read_text())["counts"]
        self.assertEqual(counts, {"complete": 4})
        with self.assertRaisesRegex(ValueError, "frozen"):
            self.run_jobs(run, [dict(t, changed=True) for t in self.tasks])

    def test_recover_checkpoint_and_ambiguous_dispatch(self):
        self.assertEqual(self.run_jobs(lambda *_: "complete"), 0)
        for key in ("a1", "b1"):
            folder = self.root / "jobs" / key / "attempt-01"
            record = folder / "scheduler_attempt.json"
            meta = json.loads(record.read_text())
            meta["status"] = "running"
            record.write_text(json.dumps(meta))
        (self.root / "jobs/a1/attempt-01/result").write_text("complete")
        again = []
        self.assertEqual(self.run_jobs(lambda task, _: again.append(task)), 2)
        self.assertEqual(again, [])
        self.assertEqual(json.loads((self.root / "progress.json").read_text())["counts"],
                         {"complete": 3, "uncertain": 1})
        self.assertEqual(self.run_jobs(lambda task, _: again.append(task)), 2)
        self.assertEqual(again, [])

    def test_bounded_retries_and_embedded_throttle(self):
        def trial(task, folder):
            scheduler.notify_pressure(.01)
            return "rate_limited" if task["id"] == "a1" else "complete"

        self.assertEqual(self.run_jobs(trial, self.tasks[:2], max_attempts=2), 2)
        progress = json.loads((self.root / "progress.json").read_text())
        self.assertEqual(progress["counts"], {"exhausted": 1, "complete": 1})
        self.assertGreaterEqual(progress["pressure_events"], 2)
        self.assertEqual(progress["attempts"], 3)
        self.assertEqual(self.run_jobs(trial, self.tasks[:2], max_attempts=2), 2)
        self.assertEqual(json.loads((self.root / "progress.json").read_text())["attempts"], 3)

    def test_auth_stops_series_and_recovery_uses_one_probe(self):
        sent = []

        def reject(task, _):
            sent.append(task["id"])
            return "auth"

        self.assertEqual(self.run_jobs(reject), 3)
        self.assertEqual(sent, ["a1"])
        self.assertEqual(self.run_jobs(reject, start_workers=4, max_workers=4), 3)
        self.assertEqual(sent, ["a1", "a1"])
        self.assertEqual(self.run_jobs(lambda *_: "complete"), 0)

    def test_parallel_ramp_and_lock(self):
        lock = threading.Lock()
        ready = threading.Event()
        current = maximum = 0

        def trial(task, folder):
            nonlocal current, maximum
            with lock:
                current += 1
                maximum = max(maximum, current)
                if current == 4:
                    ready.set()
            self.assertTrue(ready.wait(2), "scheduler should ramp even before long responses return")
            with self.assertRaises(scheduler.BatchBusyError):
                self.run_jobs(lambda *_: "complete")
            with lock:
                current -= 1
            return "complete"

        self.assertEqual(self.run_jobs(trial, max_workers=4), 0)
        self.assertEqual(maximum, 4)

    def test_drain_new_work_without_discarding_inflight(self):
        def trial(task, folder):
            (self.root / "drain").touch()
            return "complete"

        self.assertEqual(self.run_jobs(trial), 130)
        self.assertEqual(json.loads((self.root / "progress.json").read_text())["counts"],
                         {"complete": 1, "pending": 3})
        (self.root / "drain").unlink()
        self.assertEqual(self.run_jobs(lambda *_: "complete"), 0)

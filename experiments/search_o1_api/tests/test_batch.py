"""Batch scheduling tests use temporary real SQLite indexes and scripted children."""

from __future__ import annotations

import argparse
import copy
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from contextlib import redirect_stdout
from unittest.mock import patch

from benchmarks import load_questions
from experiments.search_o1_api import batch
from experiments.search_o1_api.archive_paths import iter_manifests, question_relative_path
from experiments.search_o1_api.data import build_question, record_fingerprint
from experiments.search_o1_api.database import connect_database, import_runs, profile_fingerprint
from experiments.search_o1_api.records import write_json


class TestBatch(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bench = self.root / "benchmarks"
        self.runs = self.root / "runs"
        self.batches = self.root / "batches"
        self.db = self.root / "db" / "results.db"
        self.records = {}
        catalog = {"schema_version": 1, "datasets": {}}
        for dataset in ("hotpotqa", "nq"):
            records = load_questions(dataset, limit=3)
            split = records[0]["split"]
            self.records[dataset] = records
            path = self.bench / dataset / f"{split}.json"
            write_json(path, records)
            catalog["datasets"][dataset] = {
                "name": dataset, "category": "open_domain_qa", "task_type": "short_answer",
                "default_split": split, "splits": {split: {"file": f"{dataset}/{split}.json",
                "count": len(records), "sha256": batch._file_hash(path)}}, "source": {},
            }
        write_json(self.bench / "catalog.json", catalog)
        self.parser = argparse.ArgumentParser()
        batch.add_parser(self.parser.add_subparsers(dest="command", required=True))
        self.commands = []

    def args(self, *extra):
        return self.parser.parse_args([
            "batch", "--max", "1", "--series", "offline-series", "--order", "source", "--methods", ",".join(batch.METHODS),
            "--runs-root", str(self.runs), "--batch-root", str(self.batches),
            "--db", str(self.db), "--benchmarks-root", str(self.bench), *extra,
        ])

    def save_attempt(self, args, dataset, qid, methods, run_id="old", failures=()):
        cfg = batch._settings(args)
        record = next(row for row in self.records[dataset] if row["id"] == qid)
        cfg.dataset, cfg.split, cfg.run_id = dataset, record["split"], run_id
        cfg.methods = tuple(methods)
        question = build_question(record, cfg)
        directory = self.runs / question_relative_path(dataset, record["split"], qid) / run_id
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / "record.json", record)
        results = {}
        for method in methods:
            failed = method in failures
            results[method] = {
                "method": method, "status": "error" if failed else "finished",
                "answer": "" if failed else "A deliberately incorrect but valid answer",
                "evaluated": not failed, "em": 0.0, "f1": 0.0, "calls": 0 if failed else 1,
                "prompt_tokens": 0 if failed else 10, "completion_tokens": 0 if failed else 5,
                "total_tokens": 0 if failed else 15,
                "error": "offline injected failure" if failed else None,
            }
            path = directory / method / "calls.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            call = {"ts": "2026-11-27T12:00:00+00:00", "qid": qid, "method": method,
                    "role": "main", "turn": 1, "prompt": "A fixed offline test prompt.",
                    "response": ({"error": "offline injected failure"} if failed else {
                        "text": "\\boxed{A deliberately incorrect but valid answer}", "finish_reason": "stop",
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})}
            path.write_text(json.dumps(call) + "\n")
        manifest = {
            "run_id": run_id, "started_at": "2026-11-27T11:59:59+00:00",
            "finished_at": "2026-11-27T12:00:01+00:00", "config": cfg.public_dict(),
            "benchmark": {"dataset": dataset, "split": record["split"], "id": qid,
                          "category": record["category"], "task_type": record["task_type"],
                          "record_sha256": record_fingerprint(record)},
            "question": {"question": record["question"], "gold_answers": record["gold_answers"]},
            "methods": results,
        }
        if args.sample_plan:
            source = json.loads(Path(args.sample_plan).read_text())
            manifest["sample_plan"] = {"id": source["plan_id"], "sha256": source["sha256"], "file": str(args.sample_plan)}
        write_json(directory / "manifest.json", manifest)
        (directory / "summary.md").write_text("Offline fixture.\n")
        return directory / "manifest.json"

    def launch(self, command, attempt, state_path, state, log_path, timeout, stop, on_poll=None):
        self.commands.append(command)
        value = lambda name: command[command.index("--" + name) + 1]
        args = self.current_args
        self.save_attempt(args, value("dataset"), value("ids"), value("methods").split(","), value("run-id"))
        return 0

    def run_batch(self, args, launcher=None):
        self.current_args = args
        with patch.object(batch, "_preflight") as preflight, patch.object(batch, "launch_attempt", side_effect=launcher or self.launch):
            with redirect_stdout(io.StringIO()):
                code = batch.run_batch(args)
        return code, preflight

    def status(self):
        return json.loads((self.batches / "offline-series" / "status.json").read_text())

    def test_plan_only_uses_real_memory_db_without_models_or_persistent_db(self):
        args = self.args("--plan-only")
        code, preflight = self.run_batch(args)
        self.assertEqual(code, 0)
        preflight.assert_not_called()
        self.assertEqual(self.commands, [])
        self.assertFalse(self.db.exists())
        self.assertFalse(self.runs.exists())
        self.assertEqual(len(self.status()["groups"]), 2)
        plan = json.loads((self.batches / "offline-series" / "plan.json").read_text())
        self.assertTrue(plan["created_at"])
        self.assertEqual(plan["selection"]["groups"][0]["ids"], [r["id"] for r in self.records["hotpotqa"]])

    def test_wrong_answers_count_and_no_more_than_max_are_started_per_split(self):
        code, preflight = self.run_batch(self.args())
        self.assertEqual(code, 0)
        preflight.assert_called_once()
        self.assertEqual(len(self.commands), 2)
        self.assertTrue(all("--defer-index" in command for command in self.commands))
        self.assertEqual([group["quota_count"] for group in self.status()["groups"]], [1, 1])
        conn = connect_database(self.db)
        try:
            self.assertEqual(conn.execute("SELECT count(*) FROM benchmark_results WHERE valid_final=1").fetchone()[0], 8)
            self.assertTrue(all(json.loads(row[0])["raw"]["em"] == 0 for row in conn.execute("SELECT scores FROM benchmark_results")))
        finally:
            conn.close()

    def test_existing_partial_question_is_repaired_before_new_candidate(self):
        args = self.args("--dataset", "hotpotqa")
        second = self.records["hotpotqa"][1]["id"]
        self.save_attempt(args, "hotpotqa", second, ["direct"])
        code, _ = self.run_batch(args)
        self.assertEqual(code, 0)
        self.assertEqual(len(self.commands), 1)
        command = self.commands[0]
        self.assertEqual(command[command.index("--ids") + 1], second)
        self.assertEqual(command[command.index("--methods") + 1], "std_rag,agentic_rag,search_o1")

    def test_retry_only_failed_method_and_keep_successful_attempts_immutable(self):
        args = self.args("--dataset", "hotpotqa")
        def launcher(command, attempt, state_path, state, log_path, timeout, stop, on_poll=None):
            self.commands.append(command)
            value = lambda name: command[command.index("--" + name) + 1]
            methods = value("methods").split(",")
            failures = ["std_rag"] if len(self.commands) == 1 else []
            self.save_attempt(args, "hotpotqa", value("ids"), methods, value("run-id"), failures)
            return 1 if failures else 0
        code, _ = self.run_batch(args, launcher)
        self.assertEqual(code, 0)
        self.assertEqual(len(self.commands), 2)
        self.assertEqual(self.commands[1][self.commands[1].index("--methods") + 1], "std_rag")
        self.assertEqual(len(list(iter_manifests(self.runs))), 2)
        self.assertEqual(len(self.status()["groups"][0]["complete"][0]["methods"]), 4)

    def test_resume_from_persistent_db_needs_no_key_when_quota_is_satisfied(self):
        args = self.args()
        self.run_batch(args)
        commands = len(self.commands)
        first_created = json.loads((self.batches / "offline-series" / "plan.json").read_text())["created_at"]
        code, preflight = self.run_batch(self.args())
        self.assertEqual(code, 0)
        preflight.assert_not_called()
        self.assertEqual(len(self.commands), commands)
        self.assertEqual(json.loads((self.batches / "offline-series" / "plan.json").read_text())["created_at"], first_created)

    def test_other_profiles_are_not_counted(self):
        args = self.args("--dataset", "hotpotqa")
        other = copy.copy(args)
        other.seed = 123
        self.save_attempt(other, "hotpotqa", self.records["hotpotqa"][0]["id"], batch.METHODS)
        code, _ = self.run_batch(args)
        self.assertEqual(code, 0)
        self.assertEqual(len(self.commands), 1)
        conn = connect_database(self.db)
        try:
            self.assertEqual(conn.execute("SELECT count(DISTINCT profile_sha256) FROM benchmark_results").fetchone()[0], 2)
        finally:
            conn.close()

    def test_startup_failure_stops_split_instead_of_trying_entire_population(self):
        args = self.args("--dataset", "hotpotqa")
        def failure(*values):
            self.commands.append(values[0])
            return 2
        code, _ = self.run_batch(args, failure)
        self.assertEqual(code, 2)
        self.assertEqual(len(self.commands), 1)
        self.assertEqual(self.status()["groups"][0]["status"], "startup_error")
        self.assertEqual(self.status()["remaining"], 1)

    def test_pool_candidates_without_context_are_skipped_without_any_model(self):
        args = self.args("--dataset", "nq", "--retrieval-backend", "pool")
        code, preflight = self.run_batch(args)
        self.assertEqual(code, 2)
        preflight.assert_not_called()
        self.assertEqual(self.commands, [])
        self.assertEqual(self.status()["groups"][0]["available"], 0)

    def test_changed_settings_cannot_resume_same_series(self):
        self.run_batch(self.args("--plan-only"))
        with self.assertRaisesRegex(ValueError, "different selection"):
            self.run_batch(self.args("--plan-only", "--seed", "7"))
        self.assertEqual(self.commands, [])

    def test_series_lock_rejects_parallel_start_and_allows_stale_file(self):
        directory = self.batches / "locked"
        with batch.series_lock(directory):
            with self.assertRaises(batch.BatchBusyError):
                with batch.series_lock(directory):
                    self.fail("Concurrent series lock acquired")
        with batch.series_lock(directory):
            pass

    def test_zero_max_is_a_no_model_noop(self):
        code, preflight = self.run_batch(self.args("--max", "0"))
        self.assertEqual(code, 0)
        preflight.assert_not_called()
        self.assertEqual(self.commands, [])

    def test_real_child_process_is_terminated_on_cancel_without_network(self):
        stop = threading.Event()
        state = {"attempts": []}
        attempt = {"run_id": "offline-sleep"}
        state["attempts"].append(attempt)
        timer = threading.Timer(0.05, stop.set)
        timer.start()
        try:
            with self.assertRaises(batch.BatchCancelledError):
                batch.launch_attempt([sys.executable, "-c", "import time; time.sleep(30)"], attempt,
                                     self.root / "child.json", state, self.root / "child.log", 2, stop)
        finally:
            timer.cancel()
        self.assertFalse(batch._still_running(attempt))

    def test_frozen_sample_membership_is_forwarded_and_not_expanded_on_shortfall(self):
        from experiments.search_o1_api.sample import build_sample_plan, write_sample_plan
        source = self.root / "sample.json"
        sample = build_sample_plan(quota=2, exclude_seen=False, root=self.bench)
        write_sample_plan(sample, source)
        args = self.args("--sample-plan", str(source), "--max", "3")
        code, _ = self.run_batch(args)
        self.assertEqual(code, 2)
        self.assertEqual(len(self.commands), 4)
        expected = {(group["dataset"], qid) for group in sample["benchmarks"] for qid in group["ids"]}
        actual = {(command[command.index("--dataset") + 1], command[command.index("--ids") + 1]) for command in self.commands}
        self.assertEqual(actual, expected)
        self.assertTrue(all("--batch-plan-member" in command and "--sample-plan" in command for command in self.commands))
        conn = connect_database(self.db)
        try:
            self.assertEqual({row[0] for row in conn.execute("SELECT DISTINCT sample_plan_sha256 FROM benchmark_results")}, {sample["sha256"]})
        finally:
            conn.close()

    def test_parallel_benchmarks_are_bounded_and_keep_index_central(self):
        active, peak = 0, 0
        lock = threading.Lock()
        def launcher(*values):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                time.sleep(0.03)
                return self.launch(*values)
            finally:
                with lock:
                    active -= 1
        from experiments.search_o1_api.run_index import rebuild_index
        with patch("experiments.search_o1_api.run_index.rebuild_index", wraps=rebuild_index) as rebuild:
            code, _ = self.run_batch(self.args("--workers", "2"), launcher)
        self.assertEqual(code, 0)
        self.assertEqual(peak, 2)
        rebuild.assert_called_once_with(self.runs)
        self.assertEqual(len((self.runs / "runs.jsonl").read_text().splitlines()), 2)

    def test_interrupted_attempt_recovers_partial_successes_without_overwriting(self):
        args = self.args("--dataset", "hotpotqa", "--plan-only")
        self.run_batch(args)
        args.plan_only = False
        qid = self.records["hotpotqa"][0]["id"]
        manifest = self.save_attempt(args, "hotpotqa", qid, ["direct"], run_id="interrupted-child")
        state = {"dataset": "hotpotqa", "split": "dev", "attempts": [{
            "qid": qid, "run_id": "interrupted-child", "methods": list(batch.METHODS),
            "status": "running", "pid": 999999999, "process_start": "old", "manifest": str(manifest),
        }]}
        write_json(self.batches / "offline-series" / "workers" / "hotpotqa__dev.json", state)
        original = manifest.read_bytes()
        code, _ = self.run_batch(args)
        self.assertEqual(code, 0)
        self.assertEqual(len(self.commands), 1)
        self.assertEqual(self.commands[0][self.commands[0].index("--methods") + 1], "std_rag,agentic_rag,search_o1")
        self.assertEqual(manifest.read_bytes(), original)
        journal = json.loads((self.batches / "offline-series" / "workers" / "hotpotqa__dev.json").read_text())
        self.assertEqual(journal["attempts"][0]["status"], "interrupted")

    def test_retired_job_keeps_history_but_does_not_consume_active_retry_budget(self):
        args = self.args("--dataset", "hotpotqa", "--plan-only", "--max-attempts", "1")
        self.run_batch(args)
        args.plan_only = False
        qid = self.records["hotpotqa"][0]["id"]
        manifest = self.save_attempt(args, "hotpotqa", qid, batch.METHODS,
                                     run_id="retired-child", failures=batch.METHODS)
        state = {"dataset": "hotpotqa", "split": "dev", "attempts": [{
            "qid": qid, "run_id": "retired-child", "methods": list(batch.METHODS),
            "status": "failed", "manifest": str(manifest),
        }]}
        journal_path = self.batches / "offline-series/workers/hotpotqa__dev.json"
        write_json(journal_path, state)
        target = self.runs / "_trash" / manifest.parent.relative_to(self.runs)
        target.parent.mkdir(parents=True)
        shutil.move(manifest.parent, target)
        code, _ = self.run_batch(args)
        self.assertEqual(code, 0)
        self.assertEqual(len(self.commands), 1)
        self.assertEqual(self.commands[0][self.commands[0].index("--ids") + 1], qid)
        journal = json.loads(journal_path.read_text())
        self.assertEqual(journal["attempts"][0], state["attempts"][0])
        self.assertEqual(len(journal["attempts"]), 2)
        with connect_database(self.db) as connection:
            self.assertEqual(connection.execute("SELECT count(*) FROM benchmark_results").fetchone()[0], 4)
            self.assertEqual(connection.execute("SELECT count(*) FROM benchmark_results_all").fetchone()[0], 8)

    def test_keyboard_interrupt_cooperatively_stops_workers_and_imports_finished_logs(self):
        original = batch.concurrent.futures.as_completed
        interrupted = False
        def completions(futures, **kwargs):
            nonlocal interrupted
            if not interrupted:
                interrupted = True
                raise KeyboardInterrupt()
            return original(futures, **kwargs)
        def launcher(command, attempt, state_path, state, log_path, timeout, stop, on_poll=None):
            if not stop.wait(2):
                self.fail("Coordinator failed to signal its workers")
            raise batch.BatchCancelledError("offline cancellation")
        with patch.object(batch.concurrent.futures, "as_completed", side_effect=completions):
            code, _ = self.run_batch(self.args(), launcher)
        self.assertEqual(code, 130)
        self.assertEqual(self.status()["status"], "interrupted")
        self.assertTrue(self.db.is_file())

    def test_readonly_database_backup_is_migrated_only_in_memory(self):
        conn = connect_database(self.db)
        conn.execute("DROP VIEW benchmark_results")
        conn.execute("DROP VIEW benchmark_results_all")
        conn.execute("ALTER TABLE method_attempts DROP COLUMN config_verified")
        conn.execute("PRAGMA user_version=1")
        conn.commit()
        conn.close()
        memory = batch._snapshot(self.db, self.runs)
        try:
            self.assertEqual(memory.execute("PRAGMA user_version").fetchone()[0], 3)
            self.assertIn("config_verified", {row[1] for row in memory.execute("PRAGMA table_info(method_attempts)")})
        finally:
            memory.close()
        original = sqlite3.connect(self.db.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            self.assertEqual(original.execute("PRAGMA user_version").fetchone()[0], 1)
            self.assertNotIn("config_verified", {row[1] for row in original.execute("PRAGMA table_info(method_attempts)")})
        finally:
            original.close()

    def test_forwarded_settings_match_the_real_runner_profile(self):
        args = self.args("--dataset", "hotpotqa")
        self.run_batch(args)
        from experiments.search_o1_api.runner import _build_cfg, build_parser
        child = build_parser().parse_args(self.commands[0][3:])
        actual = _build_cfg(child)
        self.assertEqual(profile_fingerprint(actual), profile_fingerprint(batch._settings(args)))
        self.assertTrue(child.defer_index)

    def test_alive_child_from_a_crashed_coordinator_blocks_resume_before_preflight(self):
        args = self.args("--dataset", "hotpotqa", "--plan-only")
        self.run_batch(args)
        args.plan_only = False
        write_json(self.batches / "offline-series" / "workers" / "hotpotqa__dev.json", {
            "attempts": [{"qid": "dev_0", "run_id": "still-running", "methods": list(batch.METHODS),
                          "status": "running", "pid": os.getpid(), "process_start": batch._process_start(os.getpid()),
                          "manifest": str(self.root / "not-yet-published.json")}],
        })
        with patch.object(batch, "_preflight") as preflight, self.assertRaises(batch.BatchBusyError):
            batch.run_batch(args)
        preflight.assert_not_called()
        self.assertEqual(self.commands, [])

    def test_plan_preview_does_not_replace_completed_live_status(self):
        self.run_batch(self.args())
        status_path = self.batches / "offline-series" / "status.json"
        summary_path = status_path.with_suffix(".md")
        saved_status, saved_summary = status_path.read_bytes(), summary_path.read_bytes()
        code, preflight = self.run_batch(self.args("--plan-only"))
        self.assertEqual(code, 0)
        preflight.assert_not_called()
        self.assertEqual(status_path.read_bytes(), saved_status)
        self.assertEqual(summary_path.read_bytes(), saved_summary)
        self.assertTrue(status_path.with_name("preview.json").is_file())

    def test_fatal_authentication_failure_stops_before_other_candidates(self):
        args = self.args("--workers", "1")
        def rejected(command, attempt, state_path, state, log_path, timeout, stop, on_poll=None):
            self.commands.append(command)
            value = lambda name: command[command.index("--" + name) + 1]
            manifest = self.save_attempt(args, value("dataset"), value("ids"),
                                         value("methods").split(","), value("run-id"), batch.METHODS)
            saved = json.loads(manifest.read_text())
            for result in saved["methods"].values():
                result["error"] = "AuthenticationError: invalid local test credential"
            write_json(manifest, saved)
            path = manifest.parent / "direct" / "calls.jsonl"
            call = json.loads(path.read_text())
            call["response"] = {"error": "invalid local test credential", "error_type": "AuthenticationError"}
            path.write_text(json.dumps(call) + "\n")
            return 1
        code, _ = self.run_batch(args, rejected)
        self.assertEqual(code, 2)
        self.assertEqual(len(self.commands), 1)

    def test_skipped_central_import_is_reported_instead_of_silent_success(self):
        args = self.args("--dataset", "hotpotqa")
        def launcher(*values):
            code = self.launch(*values)
            write_json(self.runs / "broken" / "old" / "manifest.json", {})
            return code
        code, _ = self.run_batch(args, launcher)
        self.assertEqual(code, 2)
        self.assertEqual(self.status()["remaining"], 0)
        self.assertEqual(self.status()["status"], "complete_with_import_warnings")
        self.assertFalse(self.status()["database_import_complete"])
        self.assertEqual(self.status()["database_import"]["skipped"], 1)
        self.assertTrue(self.status()["index_error"])
        summary = (self.batches / "offline-series" / "status.md").read_text()
        self.assertIn("Database import incomplete", summary)


if __name__ == "__main__":
    unittest.main()

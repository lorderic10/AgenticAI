"""Offline observation, unchanged-file caching, drain/restart and publication."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from experiments.search_o1_api import monitor_series as monitor


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.directory = self.root / "batches/series-1"
        (self.directory / "workers").mkdir(parents=True)
        self.runs = self.root / "runs"
        self.methods = ["direct", "std_rag"]
        self.plan = {"series": "series-1", "profile_sha256": "profile", "target_per_split": 2,
            "max_attempts_per_method": 3, "storage": {"runs_root": str(self.runs), "database": str(self.root / "db")},
            "run_settings": {}, "selection": {"methods": self.methods,
                "groups": [{"dataset": "toy", "split": "dev", "ids": ["dev_0", "dev_1"]}]}}
        self.plan["sha256"] = monitor._sha({key: self.plan[key] for key in (
            "profile_sha256", "selection", "target_per_split", "max_attempts_per_method")})
        monitor.write_json(self.directory / "plan.json", self.plan)
        self.group = {"dataset": "toy", "split": "dev", "complete": [], "partial": [], "complete_count": 0,
                      "target": 2, "status": "running", "updated_at": "2026-12-01T10:00:00Z"}
        self.status = {"series": "series-1", "plan_sha256": self.plan["sha256"], "profile_sha256": "profile",
                       "status": "running", "groups": [self.group]}
        self.worker = {"dataset": "toy", "split": "dev", "plan_sha256": self.plan["sha256"], "attempts": []}
        self.save()

    def save(self):
        monitor.write_json(self.directory / "status.json", self.status)
        monitor.write_json(self.directory / "workers/toy__dev.json", self.worker)

    def valid(self, qid, *methods):
        self.group["partial"].append({"qid": qid, "methods": {method: {"attempt_uid": method + qid} for method in methods}})

    def attempt(self, run_id, results=None, *, status="finished", qid="dev_0"):
        path = self.runs / "toy" / qid / run_id / "manifest.json"
        methods = list(results) if results is not None else self.methods
        self.worker["attempts"].append({"qid": qid, "run_id": run_id, "methods": methods,
                                       "status": status, "manifest": str(path)})
        if results is not None:
            monitor.write_json(path, {"run_id": run_id, "benchmark": {"dataset": "toy", "split": "dev", "id": qid},
                                      "methods": results})
        self.save()
        return path

    def test_reads_only_changed_json_and_never_opens_database_or_logs(self):
        self.valid("dev_0", "direct")
        self.attempt("a1", {"direct": {"status": "finished", "answer": "A"}})
        observer = monitor.SeriesMonitor(self.directory, now=0)
        with patch.object(monitor, "_lock_held", return_value=True):
            first = observer.snapshot(now=1)
            second = observer.snapshot(now=31)
        self.assertEqual(first["valid_cells"], 1)
        self.assertEqual(first["planned_cells"], 4)
        self.assertEqual(first["json_files_read"], second["json_files_read"])
        self.assertEqual(second["seconds_without_progress"], 30)
        self.assertFalse((self.root / "db").exists())
        self.assertEqual({path.suffix for path in observer.cache.saved}, {".json"})

    def test_errors_are_manifest_attempts_and_quota_does_not_depend_on_correctness(self):
        self.attempt("a1", {"std_rag": {"status": "error", "answer": "",
            "error": "SECRET-HEADER\nSearchError: yahoo search failed (http_rate_limit) after 3 attempt(s); see retrieval log."}})
        self.attempt("a2", {"std_rag": {"status": "finished", "answer": "Wrong but valid answer"}})
        self.valid("dev_0", "std_rag")
        self.save()
        snapshot = monitor.SeriesMonitor(self.directory).snapshot()
        self.assertEqual(snapshot["by_method"]["std_rag"]["valid"], 1)
        self.assertEqual(snapshot["by_method"]["std_rag"]["manifest_issues"], {"search:http_rate_limit": 1})
        self.assertEqual(snapshot["terminal_jobs"], 2)
        self.assertEqual(snapshot["issue_attempts"][0]["run_id"], "a1")
        self.assertNotIn("SECRET", json.dumps(snapshot))
        self.assertNotIn("Wrong but valid answer", json.dumps(snapshot))

    def test_missing_manifest_is_a_job_issue_not_an_invented_method_result(self):
        self.attempt("a1", status="timeout")
        snapshot = monitor.SeriesMonitor(self.directory).snapshot()
        self.assertEqual(snapshot["job_issues"], {"no_manifest:timeout": 1})
        self.assertEqual(snapshot["by_method"]["direct"]["manifest_issues"], {})

    def test_newer_worker_progress_overrides_coordinator_snapshot(self):
        self.worker["progress"] = {**self.group, "updated_at": "2026-12-01T11:00:00Z", "partial": [
            {"qid": "dev_0", "methods": {"direct": {}}}]}
        self.save()
        snapshot = monitor.SeriesMonitor(self.directory).snapshot()
        self.assertEqual(snapshot["valid_cells"], 1)

    def test_drain_pause_restart_grace_and_true_final_completion(self):
        self.status["status"] = "drained"
        self.save()
        (self.directory / "drain").touch()
        observer = monitor.SeriesMonitor(self.directory, restart_grace=60, now=0)
        with patch.object(monitor, "_lock_held", return_value=True):
            self.assertEqual(observer.snapshot(now=1)["phase"], "draining")
        self.assertEqual(observer.snapshot(now=10)["phase"], "waiting_for_restart")
        self.assertFalse(observer.snapshot(now=30)["settled_incomplete"])
        with patch.object(monitor, "_lock_held", return_value=True):
            self.assertEqual(observer.snapshot(now=40)["phase"], "draining")
        self.assertFalse(observer.snapshot(now=50)["settled_incomplete"])
        self.assertTrue(observer.snapshot(now=111)["settled_incomplete"])
        for qid in ("dev_0", "dev_1"):
            self.valid(qid, *self.methods)
        self.status["status"] = "complete"
        self.save()
        self.assertTrue(observer.snapshot(now=112)["final"])

    def test_incomplete_targeted_complete_is_not_a_final_full_frame(self):
        self.valid("dev_0", "direct")
        self.status["status"] = "targeted_complete"
        self.save()
        self.assertFalse(monitor.SeriesMonitor(self.directory).snapshot()["final"])

    def test_unreadable_status_preserves_counts_but_never_claims_final(self):
        for qid in ("dev_0", "dev_1"):
            self.valid(qid, *self.methods)
        self.status["status"] = "complete"
        self.save()
        observer = monitor.SeriesMonitor(self.directory)
        self.assertTrue(observer.snapshot()["final"])
        (self.directory / "status.json").write_text("{")
        snapshot = observer.snapshot()
        self.assertEqual(snapshot["valid_cells"], 4)
        self.assertTrue(snapshot["stale_status"])
        self.assertFalse(snapshot["final"])
        self.assertTrue(snapshot["warnings"])

    def test_mutated_plan_and_unplanned_question_are_refused(self):
        observer = monitor.SeriesMonitor(self.directory)
        self.valid("dev_9", "direct")
        self.save()
        with self.assertRaisesRegex(ValueError, "unplanned"):
            observer.snapshot()
        self.plan["storage"]["runs_root"] += "-different"
        monitor.write_json(self.directory / "plan.json", self.plan)
        with self.assertRaisesRegex(ValueError, "plan changed"):
            observer.snapshot()

    def test_atomic_snapshot_markdown_and_json_and_stale_pid_is_not_liveness(self):
        (self.directory / "series.lock").write_text('{"pid":99999999}')
        snapshot = monitor.SeriesMonitor(self.directory).snapshot()
        self.assertFalse(snapshot["coordinator_active"])
        path = self.directory / "monitor.json"
        monitor.publish_snapshot(path, snapshot)
        self.assertEqual(json.loads(path.read_text())["progress_signature"], snapshot["progress_signature"])
        self.assertIn("Valid cells", path.with_suffix(".md").read_text())
        with monitor._owned_lock(self.directory / "series.lock"):
            self.assertTrue(monitor._lock_held(self.directory / "series.lock"))

    def test_evaluation_throttle_uses_result_change_not_status_heartbeat(self):
        snapshot = monitor.SeriesMonitor(self.directory).snapshot()
        evaluator = SimpleNamespace(process=None, last_signature=None, last_start=None, state={"status": "not_started"})
        self.assertTrue(monitor.evaluation_due(snapshot, evaluator, 10, 900))
        evaluator.last_signature = monitor._evaluation_signature(snapshot)
        evaluator.last_start = 10
        evaluator.state["status"] = "finished"
        self.assertFalse(monitor.evaluation_due(snapshot, evaluator, 2000, 900))
        snapshot["progress_signature"] = "new"
        self.assertFalse(monitor.evaluation_due(snapshot, evaluator, 100, 900))
        self.assertTrue(monitor.evaluation_due(snapshot, evaluator, 1000, 900))
        snapshot["final"] = True
        self.assertTrue(monitor.evaluation_due(snapshot, evaluator, 100, 900))

    def test_evaluation_process_is_offline_module_only_and_timeout_is_enforced(self):
        output = self.root / "evaluation/report.json"
        evaluator = monitor.EvaluationProcess(self.directory, output, timeout=30)
        snapshot = monitor.SeriesMonitor(self.directory).snapshot()
        process = Mock(pid=999999, returncode=-15)
        process.poll.return_value = None
        with patch.object(monitor.subprocess, "Popen", return_value=process) as launch:
            self.assertTrue(evaluator.start(snapshot, 100))
        command = launch.call_args.args[0]
        self.assertIn("--evaluate-only", command)
        self.assertIn(str(output), command)
        self.assertNotIn("run", command)
        self.assertNotIn("batch", command)
        with patch.object(monitor.os, "killpg") as kill:
            evaluator.poll(131)
        kill.assert_called_once_with(999999, monitor.signal.SIGTERM)
        self.assertTrue(evaluator.state["timed_out"])
        self.assertEqual(evaluator.state["status"], "error")

    def test_shared_official_publisher_api_is_used(self):
        with patch("experiments.search_o1_api.complete_series.publish_report", return_value={"ok": True}) as publish:
            self.assertEqual(monitor.evaluate_once(self.directory, self.root / "out.json"), {"ok": True})
        publish.assert_called_once_with("series-1", batch_root=self.directory.parent, output=self.root / "out.json")

    def test_output_budget_is_distinct_from_missing_format_and_official_outcome_is_retained(self):
        self.attempt("a1", {"direct": {"status": "length", "answer": ""}})
        self.attempt("a2", {"std_rag": {"status": "missing_boxed", "answer": "",
                                       "evaluation": {"outcome": "missing_answer"}}})
        self.attempt("a3", {"std_rag": {"status": "error", "answer": "",
                                       "evaluation": {"outcome": "budget_exhausted"}}})
        snapshot = monitor.SeriesMonitor(self.directory).snapshot()
        self.assertEqual(snapshot["by_method"]["direct"]["manifest_issues"], {"output_limit": 1})
        self.assertEqual(snapshot["by_method"]["std_rag"]["manifest_issues"], {"missing_answer": 1, "budget_exhausted": 1})
        self.assertEqual(snapshot["by_method"]["std_rag"]["evaluation_outcomes"], {"missing_answer": 1, "budget_exhausted": 1})

    def test_cli_snapshot_mode_and_invalid_intervals(self):
        with patch.object(monitor, "EvaluationProcess") as evaluate:
            self.assertEqual(monitor.main(["--series", "series-1", "--batch-root", str(self.directory.parent), "--no-evaluate"]), 0)
        evaluate.assert_not_called()
        self.assertTrue((self.directory / "monitor.json").is_file())
        for invalid in ("0", "-1", "nan", "inf"):
            with self.assertRaises(SystemExit):
                monitor.main(["--series", "series-1", "--interval", invalid])

    def test_final_monitor_waits_for_a_busy_publisher_before_exiting(self):
        for qid in ("dev_0", "dev_1"):
            self.valid(qid, *self.methods)
        self.status["status"] = "complete"
        self.save()
        evaluator = SimpleNamespace(process=None, last_signature=None, last_start=None,
                                    state={"status": "not_started"}, poll=Mock())
        calls = []
        def start(snapshot, now):
            calls.append(snapshot)
            if len(calls) == 1:
                return False  # Another publisher currently owns the shared lock.
            evaluator.last_signature = monitor._evaluation_signature(snapshot)
            evaluator.last_start = now
            evaluator.state = {"status": "finished"}
            return True
        evaluator.start = start
        with patch.object(monitor, "EvaluationProcess", return_value=evaluator), patch.object(monitor.time, "sleep") as sleep:
            self.assertEqual(monitor.main(["--series", "series-1", "--batch-root", str(self.directory.parent), "--follow"]), 0)
        self.assertEqual(len(calls), 2)
        sleep.assert_called_once()

    def test_evaluator_launch_failure_is_reported_without_losing_previous_output(self):
        output = self.root / "out.json"
        output.write_text('{"previous":true}')
        evaluator = monitor.EvaluationProcess(self.directory, output)
        with patch.object(monitor.subprocess, "Popen", side_effect=PermissionError("SECRET")):
            self.assertFalse(evaluator.start(monitor.SeriesMonitor(self.directory).snapshot(), 100))
        self.assertEqual(evaluator.state["exception_type"], "PermissionError")
        self.assertNotIn("SECRET", json.dumps(evaluator.state))
        self.assertEqual(json.loads(output.read_text()), {"previous": True})

    def campaign(self):
        child = self.directory.parent / "series-1-completion-01"
        (child / "workers").mkdir(parents=True)
        plan = json.loads(json.dumps(self.plan))
        plan.update(series=child.name, max_attempts_per_method=1)
        plan["sha256"] = monitor._sha({key: plan[key] for key in (
            "profile_sha256", "selection", "target_per_split", "max_attempts_per_method")})
        monitor.write_json(child / "plan.json", plan)
        status = json.loads(json.dumps(self.status))
        status.update(series=child.name, plan_sha256=plan["sha256"])
        monitor.write_json(child / "status.json", status)
        state = {"schema_version": 1, "main_series": self.directory.name, "created_at": "2026-12-01T10:00:00Z",
            "parent_plan_sha256": self.plan["sha256"], "profile_sha256": self.plan["profile_sha256"],
            "status": "running_wave", "valid_slots": 1, "total_slots": 4,
            "supplement_series": [{"series": child.name, "wave": 1, "registered_at": "2026-12-01T10:01:00Z",
                                   "plan_sha256": plan["sha256"]}]}
        monitor.write_json(self.directory / "campaign.json", state)
        return child, status, state

    def test_registered_supplements_use_cell_union_and_campaign_final_state(self):
        self.valid("dev_0", "direct")
        self.status["status"] = "incomplete"
        self.save()
        child, status, campaign = self.campaign()
        status["groups"][0]["partial"].append({"qid": "dev_1", "methods": {"std_rag": {}}})
        monitor.write_json(child / "status.json", status)
        observer = monitor.SeriesMonitor(self.directory, now=0)
        first = observer.snapshot(now=1)
        self.assertEqual(first["valid_cells"], 2)  # Repeated dev_0/direct is counted once.
        self.assertEqual(first["by_method"]["direct"]["valid"], 1)
        self.assertEqual(first["by_method"]["std_rag"]["valid"], 1)
        self.assertEqual(first["campaign"]["reported_valid_slots"], 1)
        reads = first["json_files_read"]
        self.assertEqual(observer.snapshot(now=2)["json_files_read"], reads)
        status["groups"][0]["partial"] = [{"qid": qid, "methods": {method: {} for method in self.methods}}
                                            for qid in ("dev_0", "dev_1")]
        monitor.write_json(child / "status.json", status)
        campaign.update(status="complete", valid_slots=4)
        monitor.write_json(self.directory / "campaign.json", campaign)
        final = observer.snapshot(now=3)
        self.assertEqual(final["valid_cells"], 4)
        self.assertEqual(final["batch_status"], "incomplete")
        self.assertTrue(final["final"])

    def test_campaign_lock_keeps_observer_alive_and_unregistered_sibling_is_ignored(self):
        observer = monitor.SeriesMonitor(self.directory, restart_grace=60, now=0)
        with monitor._owned_lock(self.directory / "campaign.lock"):
            snapshot = observer.snapshot(now=1000)
        self.assertTrue(snapshot["campaign_active"])
        self.assertFalse(snapshot["settled_incomplete"])
        self.assertFalse(snapshot["coordinator_active"])
        child, status, campaign = self.campaign()
        (self.directory / "campaign.json").unlink()
        self.assertIsNone(observer.snapshot(now=1001)["campaign"])
        self.assertEqual(observer.children, {})

    def test_changed_supplement_frame_and_pre_registration_jobs_are_refused(self):
        child, status, campaign = self.campaign()
        journal = {"dataset": "toy", "split": "dev", "plan_sha256": campaign["supplement_series"][0]["plan_sha256"],
            "attempts": [{"qid": "dev_0", "methods": ["direct"], "run_id": "too-early", "status": "running",
                          "started_at": "2026-12-01T10:00:00Z", "manifest": str(self.runs / "missing.json")}]}
        monitor.write_json(child / "workers/toy__dev.json", journal)
        with self.assertRaisesRegex(ValueError, "predates"):
            monitor.SeriesMonitor(self.directory).snapshot()
        journal["attempts"] = []
        monitor.write_json(child / "workers/toy__dev.json", journal)
        plan = json.loads((child / "plan.json").read_text())
        plan["run_settings"] = {"different": True}
        monitor.write_json(child / "plan.json", plan)
        with self.assertRaisesRegex(ValueError, "differs"):
            monitor.SeriesMonitor(self.directory).snapshot()

    def test_registered_child_coordinator_keeps_parent_alive_without_campaign_owner(self):
        child, status, campaign = self.campaign()
        observer = monitor.SeriesMonitor(self.directory, restart_grace=60, now=0)
        observer.snapshot(now=1)
        with monitor._owned_lock(child / "series.lock"):
            snapshot = observer.snapshot(now=1000)
        self.assertTrue(snapshot["supplement_coordinator_active"])
        self.assertFalse(snapshot["campaign_active"])
        self.assertFalse(snapshot["settled_incomplete"])
        self.assertEqual(snapshot["phase"], "running")


if __name__ == "__main__":
    unittest.main()

"""Five-method backfill, strict provenance, resource bounds and access stops."""

import copy
import json
import shutil
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.search_o1_api import batch, sample
from experiments.search_o1_api.data import record_fingerprint
from experiments.search_o1_api.database import connect_database, import_runs, profile_fingerprint, settings_profile
from experiments.search_o1_api.records import write_json
from experiments.search_o1_api.tests import test_batch as fixtures


class TestExtendedBatch(unittest.TestCase):
    def setUp(self):
        self.f = fixtures.TestBatch()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)

    def args(self, *extra):
        args = self.f.args(*extra)
        args.methods = None
        return args

    def plans(self, *, quota=1, quotas=None):
        f = self.f
        empty = f.root / "empty-history"
        empty.mkdir(exist_ok=True)
        parent = sample.build_sample_plan(quota=1, datasets=["hotpotqa", "nq"],
                                          exclude_roots=[empty], root=f.bench)
        original = f.root / "original.json"
        write_json(original, parent)
        review = f.root / "review.json"
        write_json(review, {"schema_version": 1, "status": "approved", "catalog_sha256": parent["catalog_sha256"],
                            "approved": [{"dataset": dataset, "split": record["split"], "id": record["id"],
                                          "record_sha256": record_fingerprint(record)}
                                         for dataset, records in f.records.items() for record in records], "rejected": []})
        extended = sample.build_extended_sample_plan(original, quota=quota, quotas=quotas, safety_review=review,
                                                     exclude_roots=[empty], root=f.bench)
        target = f.root / "extended.json"
        write_json(target, extended)
        return original, target

    def legacy(self, manifest):
        saved = json.loads(manifest.read_text())
        saved["config"].pop("protocol_revision", None)
        write_json(manifest, saved)

    def carry(self, args, manifests):
        selected = batch.selection(args)
        cfg = batch._settings(args)
        conn = connect_database(":memory:")
        try:
            import_runs(conn, self.f.runs)
            slots = []
            for manifest in manifests:
                path = str(manifest.relative_to(self.f.runs))
                for row in conn.execute("SELECT dataset,split,qid,method,attempt_uid,profile_sha256,record "
                                        "FROM benchmark_results_all WHERE source_path=?", (path,)):
                    slots.append({key: row[key] for key in ("dataset", "split", "qid", "method", "attempt_uid")} | {
                        "source_profile_sha256": row["profile_sha256"],
                        "record_sha256": record_fingerprint(json.loads(row["record"]))})
            self.assertTrue(slots)
        finally:
            conn.close()
        carry = {"sample_plan_sha256": (selected["sample_plan"] or {}).get("sha256"),
                 "target_profile_sha256": profile_fingerprint(cfg.public_dict()), "slots": slots}
        carry["sha256"] = batch._hash(carry)
        path = self.f.root / "carry.json"
        write_json(path, carry)
        args.carry_in = path
        return path

    def test_new_catalog_defaults_to_all_five_and_repairs_only_missing_raw(self):
        args = self.args("--dataset", "hotpotqa")
        old = self.f.save_attempt(args, "hotpotqa", "dev_0", batch.METHODS)
        saved = old.read_bytes()
        code, _ = self.f.run_batch(args)
        self.assertEqual(code, 0)
        self.assertEqual(len(self.f.commands), 1)
        command = self.f.commands[0]
        self.assertEqual(command[command.index("--methods") + 1], "search_o1_raw")
        self.assertEqual(old.read_bytes(), saved)
        status = self.f.status()
        self.assertEqual(status["methods"], list(batch.ALL_METHODS))
        self.assertEqual(status["question_method_results"]["valid"], 5)
        self.assertEqual(status["question_method_results"]["total"], 15)
        self.assertIn("Valid question–method results: **5 / 15**", (self.f.batches / "offline-series" / "status.md").read_text())

    def test_retained_plan_lineage_reuses_four_and_backfills_raw(self):
        original, extended = self.plans()
        old_args = self.f.args("--sample-plan", str(original), "--dataset", "hotpotqa")
        old = json.loads(original.read_text())
        qid = next(group for group in old["benchmarks"] if group["dataset"] == "hotpotqa")["ids"][0]
        self.f.save_attempt(old_args, "hotpotqa", qid, batch.METHODS)
        args = self.args("--sample-plan", str(extended), "--dataset", "hotpotqa")
        self.assertEqual(self.f.run_batch(args)[0], 0)
        command = self.f.commands[0]
        self.assertEqual(command[command.index("--methods") + 1], "search_o1_raw")
        sources = self.f.status()["groups"][0]["complete"][0]["methods"]
        self.assertEqual(sources["direct"]["source_kind"], "plan_lineage")

    def test_incompatible_protocol_or_provider_is_not_implicit_reuse(self):
        args = self.args("--dataset", "hotpotqa")
        old = self.f.save_attempt(args, "hotpotqa", "dev_0", batch.ALL_METHODS)
        self.legacy(old)
        saved = json.loads(old.read_text())
        saved["config"]["web_provider"] = "another-provider"
        write_json(old, saved)
        self.assertEqual(self.f.run_batch(args)[0], 0)
        command = self.f.commands[0]
        self.assertEqual(command[command.index("--methods") + 1], ",".join(batch.ALL_METHODS))

    def test_explicit_archived_legacy_pool_direct_carry_is_labelled(self):
        source = self.args("--dataset", "hotpotqa", "--retrieval-backend", "pool")
        old = self.f.save_attempt(source, "hotpotqa", "dev_0", ["direct"])
        self.legacy(old)
        archive = self.f.runs / "_trash" / old.parent.relative_to(self.f.runs)
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(old.parent, archive)
        old = archive / "manifest.json"
        args = self.args("--dataset", "hotpotqa")
        self.carry(args, [old])
        self.assertEqual(self.f.run_batch(args)[0], 0)
        command = self.f.commands[0]
        self.assertNotIn("direct", command[command.index("--methods") + 1].split(","))
        carried = self.f.status()["groups"][0]["complete"][0]["methods"]["direct"]
        self.assertEqual(carried["source_kind"], "explicit_carry_in")
        self.assertTrue(carried["archived"])
        self.assertIn("retrieval_backend", carried["setting_differences"])
        frozen = json.loads((self.f.batches / "offline-series" / "plan.json").read_text())
        self.assertEqual(frozen["selection"]["carry_in"]["slots"][0]["method"], "direct")

    def test_carry_identity_profile_and_record_are_checked_before_preflight(self):
        args = self.args("--dataset", "hotpotqa")
        manifest = self.f.save_attempt(args, "hotpotqa", "dev_0", ["direct"])
        path = self.carry(args, [manifest])
        valid = json.loads(path.read_text())
        for field in ("attempt_uid", "source_profile_sha256", "record_sha256"):
            with self.subTest(field=field):
                invalid = copy.deepcopy(valid)
                invalid["slots"][0][field] = "0" * 64
                invalid["sha256"] = batch._hash({key: value for key, value in invalid.items() if key != "sha256"})
                write_json(path, invalid)
                with patch.object(batch, "_preflight") as preflight, self.assertRaises(ValueError):
                    batch.run_batch(args)
                preflight.assert_not_called()
                shutil.rmtree(self.f.batches, ignore_errors=True)
        self.assertFalse(self.f.commands)

    def test_snippet_fallback_carry_is_allowed_but_tool_error_is_rejected(self):
        args = self.args("--dataset", "hotpotqa")
        manifest = self.f.save_attempt(args, "hotpotqa", "dev_0", ["std_rag"])
        self.legacy(manifest)
        tool = manifest.parent / "std_rag" / "retrieval_calls.jsonl"
        tool.write_text(json.dumps({"status": "snippet_fallback", "error": "Offline page unavailable"}) + "\n")
        self.carry(args, [manifest])
        self.assertEqual(self.f.run_batch(args)[0], 0)
        methods = self.f.status()["groups"][0]["complete"][0]["methods"]
        self.assertEqual(methods["std_rag"]["snippet_fallback_count"], 1)
        shutil.rmtree(self.f.batches)
        tool.write_text(json.dumps({"status": "partial_error", "error": "Offline failure"}) + "\n")
        with patch.object(batch, "_preflight") as preflight, self.assertRaises(ValueError):
            batch.run_batch(args)
        preflight.assert_not_called()

    def test_targeted_retry_above_original_cap_preserves_old_journal(self):
        args = self.args("--dataset", "hotpotqa", "--only-ids", "hotpotqa:dev:dev_0", "--only-methods", "search_o1_raw")
        self.f.save_attempt(args, "hotpotqa", "dev_0", batch.METHODS)
        def failing(command, attempt, state_path, state, log_path, timeout, stop, on_poll=None):
            self.f.commands.append(command)
            self.f.save_attempt(self.f.current_args, "hotpotqa", "dev_0", ["search_o1_raw"], attempt["run_id"], ["search_o1_raw"])
            return 1
        self.assertEqual(self.f.run_batch(args, failing)[0], 2)
        self.assertEqual(len(self.f.commands), 2)
        journal = self.f.batches / "offline-series" / "workers" / "hotpotqa__dev.json"
        original = journal.read_bytes()
        supplement = self.args("--dataset", "hotpotqa", "--series", "supplement", "--max-attempts", "1",
                               "--only-ids", "hotpotqa:dev:dev_0", "--only-methods", "search_o1_raw")
        self.assertEqual(self.f.run_batch(supplement)[0], 0)
        self.assertEqual(len(self.f.commands), 3)
        self.assertEqual(journal.read_bytes(), original)
        self.assertEqual(self.f.run_batch(supplement)[0], 0)
        self.assertEqual(len(self.f.commands), 3)
        status = json.loads((self.f.batches / "supplement" / "status.json").read_text())
        self.assertEqual(status["status"], "targeted_complete")
        self.assertEqual(len(json.loads((self.f.batches / "supplement" / "plan.json").read_text())["selection"]["groups"][0]["ids"]), 3)

    def test_retry_none_does_not_repeat_existing_failure(self):
        args = self.args("--dataset", "hotpotqa", "--only-ids", "dev_0", "--only-methods", "search_o1_raw", "--retry-outcomes", "none")
        self.f.save_attempt(args, "hotpotqa", "dev_0", batch.ALL_METHODS, failures=["search_o1_raw"])
        code, preflight = self.f.run_batch(args)
        self.assertEqual(code, 2)
        preflight.assert_not_called()
        self.assertFalse(self.f.commands)

    def test_documented_smaller_split_quota_caps_target_without_widening_frame(self):
        _, extended = self.plans(quota=2, quotas={"nq": 1})
        args = self.args("--max", "2", "--sample-plan", str(extended), "--plan-only")
        self.assertEqual(self.f.run_batch(args)[0], 0)
        targets = {group["dataset"]: group["target"] for group in self.f.status()["groups"]}
        self.assertEqual(targets, {"hotpotqa": 2, "nq": 1})

    def test_partial_child_progress_is_visible_before_job_finishes(self):
        args = self.args("--dataset", "hotpotqa")
        def child(command, attempt, state_path, state, log_path, timeout, stop, on_poll=None):
            self.f.commands.append(command)
            self.f.save_attempt(args, "hotpotqa", attempt["qid"], ["direct"], attempt["run_id"])
            on_poll()
            time.sleep(0.65)
            status = self.f.status()
            self.assertEqual(status["question_method_results"]["valid"], 1)
            self.assertEqual(status["groups"][0]["partial"][0]["qid"], "dev_0")
            self.f.save_attempt(args, "hotpotqa", attempt["qid"], attempt["methods"], attempt["run_id"])
            return 0
        self.assertEqual(self.f.run_batch(args, child)[0], 0)

    def test_large_db_snapshot_is_disk_backed_and_workers_only_receive_metadata(self):
        args = self.args("--dataset", "hotpotqa", "--plan-only")
        manifest = self.f.save_attempt(args, "hotpotqa", "dev_0", ["direct"])
        calls = manifest.parent / "direct" / "calls.jsonl"
        record = json.loads(calls.read_text())
        record["prompt"] = "A harmless repeated fixture. " * 100000
        calls.write_text(json.dumps(record) + "\n")
        conn = connect_database(self.f.db)
        import_runs(conn, self.f.runs)
        conn.close()
        with patch.object(batch, "SNAPSHOT_MEMORY_LIMIT_BYTES", 1):
            self.assertEqual(self.f.run_batch(args)[0], 0)
        snapshot = self.f.status()["snapshot"]
        self.assertEqual(snapshot["storage"], "disk")
        self.assertLess(snapshot["worker_snapshot_bytes"], 10000)
        self.assertGreater(snapshot["source_database_bytes"], snapshot["worker_snapshot_bytes"] * 100)
        self.assertEqual(list(self.f.db.parent.glob(".quota-snapshot-*")), [])

    def test_forced_disk_snapshot_works_before_database_parent_exists(self):
        snapshot = batch._snapshot(self.f.root / "not-yet-created" / "results.db", self.f.runs, force_disk=True)
        directory = Path(snapshot.temporary.name)
        try:
            self.assertEqual(snapshot.storage_info["storage"], "disk")
            self.assertEqual(snapshot.import_report["skipped"], 0)
            self.assertEqual(snapshot.execute("PRAGMA temp_store").fetchone()[0], 1)
            self.assertTrue(directory.is_dir())
        finally:
            snapshot.close()
        self.assertFalse(directory.exists())

    def test_permanent_model_access_classifier_excludes_page_and_transient_errors(self):
        directory = self.f.root / "classifier"
        path = directory / "direct" / "calls.jsonl"
        path.parent.mkdir(parents=True)
        cases = [("APIStatusError", "Error code: 402 - payment required", True),
                 ("AuthenticationError", "Invalid credential", True),
                 ("PermissionDeniedError", "Forbidden", True),
                 ("RateLimitError", "Error code: 429 - insufficient_quota", True),
                 ("RateLimitError", "Error code: 429 - temporarily rate limited", False),
                 ("BadRequestError", "Error code: 400 - context too long", False),
                 ("APIConnectionError", "connection failed", False)]
        for kind, error, expected in cases:
            with self.subTest(kind=kind, error=error):
                path.write_text(json.dumps({"role": "main", "response": {"error_type": kind, "error": error}}) + "\n")
                failure = batch._model_access_failure(directory, ["direct"])
                self.assertEqual(failure is not None, expected)
                if failure:
                    self.assertNotIn(error, json.dumps(failure))
        path.unlink()
        (directory / "direct" / "retrieval_calls.jsonl").write_text(json.dumps({"error": "HTTP 403"}) + "\n")
        self.assertIsNone(batch._model_access_failure(directory, ["direct"]))

    def test_model_access_failure_without_manifest_stops_other_candidates(self):
        args = self.args("--workers", "1")
        def child(command, attempt, state_path, state, log_path, timeout, stop, on_poll=None):
            self.f.commands.append(command)
            directory = Path(attempt["manifest"]).parent / attempt["methods"][0]
            directory.mkdir(parents=True)
            (directory / "calls.jsonl").write_text(json.dumps({"role": "main", "response": {
                "error_type": "APIStatusError", "error": "Error code: 402 - insufficient balance"}}) + "\n")
            on_poll()
            self.assertTrue(stop.is_set())
            raise batch.BatchCancelledError("Offline billing failure")
        self.assertEqual(self.f.run_batch(args, child)[0], 2)
        self.assertEqual(len(self.f.commands), 1)
        status = self.f.status()
        self.assertEqual(status["status"], "stopped_model_access")
        self.assertEqual(status["model_access_failures"][0]["reason"], "model_billing_or_quota_exhausted")

    def test_running_journal_is_recovered_from_terminal_manifest_without_repaying(self):
        args = self.args("--dataset", "hotpotqa", "--plan-only")
        self.f.run_batch(args)
        manifest = self.f.save_attempt(args, "hotpotqa", "dev_0", batch.ALL_METHODS, "completed-child")
        state_path = self.f.batches / "offline-series" / "workers" / "hotpotqa__dev.json"
        write_json(state_path, {"attempts": [{"qid": "dev_0", "run_id": "completed-child", "methods": list(batch.ALL_METHODS),
                                            "status": "running", "manifest": str(manifest)}]})
        args.plan_only = False
        code, preflight = self.f.run_batch(args)
        self.assertEqual(code, 0)
        preflight.assert_not_called()
        self.assertFalse(self.f.commands)
        attempt = json.loads(state_path.read_text())["attempts"][0]
        self.assertEqual(attempt["status"], "recovered")
        self.assertEqual(attempt["recovery_source"], "terminal_manifest")
        self.assertIsNone(attempt["returncode"])

    def test_recovery_keeps_method_errors_and_rejects_partial_or_missing_methods(self):
        args = self.args("--dataset", "hotpotqa")
        manifest = self.f.save_attempt(args, "hotpotqa", "dev_0", batch.ALL_METHODS, "completed-child", ["search_o1_raw"])
        original = manifest.read_bytes()
        attempt = {"qid": "dev_0", "run_id": "completed-child", "methods": list(batch.ALL_METHODS),
                   "status": "running", "manifest": str(manifest)}
        self.assertTrue(batch._recover_completed_attempt(attempt, self.f.runs))
        self.assertEqual(attempt["method_statuses"]["search_o1_raw"], "error")
        self.assertEqual(manifest.read_bytes(), original)
        saved = json.loads(original)
        for partial, missing in ((True, False), (False, True)):
            with self.subTest(partial=partial, missing=missing):
                value = copy.deepcopy(saved)
                value["partial"] = partial
                if missing:
                    value["methods"].pop("search_o1_raw")
                write_json(manifest, value)
                self.assertFalse(batch._recover_completed_attempt(attempt, self.f.runs))

    def test_soft_drain_finishes_current_job_then_resume_reuses_paid_methods(self):
        args = self.args("--dataset", "hotpotqa", "--max", "2")
        directory = self.f.batches / "offline-series"
        def child(command, attempt, state_path, state, log_path, timeout, stop, on_poll=None):
            (directory / "drain").touch()
            self.assertFalse(stop.is_set())
            self.assertEqual(self.f.launch(command, attempt, state_path, state, log_path, timeout, stop, on_poll), 0)
            self.assertFalse(stop.is_set())
            return 0
        self.assertEqual(self.f.run_batch(args, child)[0], 2)
        self.assertEqual(len(self.f.commands), 1)
        self.assertEqual(self.f.status()["status"], "drained")
        paid = (directory / "workers" / "hotpotqa__dev.json").read_bytes()
        code, preflight = self.f.run_batch(args)
        self.assertEqual(code, 2)
        preflight.assert_not_called()
        self.assertEqual(len(self.f.commands), 1)
        (directory / "drain").unlink()
        self.assertEqual(self.f.run_batch(args)[0], 0)
        self.assertEqual(len(self.f.commands), 2)
        first = json.loads(paid)["attempts"][0]
        self.assertEqual(json.loads((directory / "workers" / "hotpotqa__dev.json").read_text())["attempts"][0], first)

    def test_schema_one_batch_keeps_four_methods_and_original_hash_on_resume(self):
        args = self.f.args("--dataset", "hotpotqa", "--plan-only")
        self.f.run_batch(args)
        path = self.f.batches / "offline-series" / "plan.json"
        old = json.loads(path.read_text())
        old["schema_version"] = 1
        old["selection"].pop("methods")
        old["selection"].pop("completion")
        for group in old["selection"]["groups"]:
            group.pop("record_sha256")
        old["sha256"] = batch._hash({key: old[key] for key in ("profile_sha256", "selection", "target_per_split", "max_attempts_per_method")})
        write_json(path, old)
        frozen = path.read_bytes()
        resume = self.args("--dataset", "hotpotqa", "--plan-only")
        self.assertEqual(self.f.run_batch(resume)[0], 0)
        self.assertEqual(path.read_bytes(), frozen)
        self.assertEqual(self.f.status()["methods"], list(batch.METHODS))
        resume.methods = ",".join(batch.ALL_METHODS)
        with self.assertRaises(ValueError):
            self.f.run_batch(resume)

    def test_named_carry_still_rejects_provider_mismatch_and_direct_refiner_activity(self):
        args = self.args("--dataset", "hotpotqa")
        manifest = self.f.save_attempt(args, "hotpotqa", "dev_0", ["std_rag"])
        saved = json.loads(manifest.read_text())
        saved["config"]["web_provider"] = "different-provider"
        write_json(manifest, saved)
        self.carry(args, [manifest])
        with patch.object(batch, "_preflight") as preflight, self.assertRaises(ValueError):
            batch.run_batch(args)
        preflight.assert_not_called()
        shutil.rmtree(self.f.batches)
        manifest = self.f.save_attempt(args, "hotpotqa", "dev_0", ["direct"], "direct-with-refiner")
        calls = manifest.parent / "direct" / "calls.jsonl"
        record = json.loads(calls.read_text())
        record["role"] = "refiner"
        with calls.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        self.carry(args, [manifest])
        with patch.object(batch, "_preflight") as preflight, self.assertRaises(ValueError):
            batch.run_batch(args)
        preflight.assert_not_called()

    def test_exact_slot_mask_does_not_expand_to_question_method_cross_product(self):
        args = self.args("--dataset", "hotpotqa")
        first, second = [record["id"] for record in self.f.records["hotpotqa"][:2]]
        path = self.f.root / "slots.json"
        write_json(path, [{"dataset": "hotpotqa", "split": "dev", "qid": first, "method": "direct"},
                         {"dataset": "hotpotqa", "split": "dev", "qid": second, "method": "search_o1_raw"}])
        args.only_slots = path
        self.assertEqual(self.f.run_batch(args)[0], 0)
        self.assertEqual(len(self.f.commands), 2)
        cells = {(command[command.index("--ids") + 1], command[command.index("--methods") + 1]) for command in self.f.commands}
        self.assertEqual(cells, {(first, "direct"), (second, "search_o1_raw")})
        self.assertEqual(self.f.status()["status"], "targeted_complete")
        self.assertGreater(self.f.status()["quota_remaining"], 0)

    def test_slot_outcomes_do_not_extend_budget_retry_to_technical_only_slot(self):
        args = self.args("--dataset", "hotpotqa")
        manifest = self.f.save_attempt(args, "hotpotqa", "dev_0", ["direct", "std_rag"], failures=["direct", "std_rag"])
        saved = json.loads(manifest.read_text())
        for result in saved["methods"].values():
            result.update(status="length", answer="", error=None)
        write_json(manifest, saved)
        path = self.f.root / "slots.json"
        write_json(path, [{"dataset": "hotpotqa", "split": "dev", "qid": "dev_0", "method": "direct", "retry_outcomes": ["missing_answer"]},
                         {"dataset": "hotpotqa", "split": "dev", "qid": "dev_0", "method": "std_rag", "retry_outcomes": ["execution_error"]}])
        args.only_slots = path
        self.assertEqual(self.f.run_batch(args)[0], 2)
        self.assertEqual(len(self.f.commands), 1)
        command = self.f.commands[0]
        self.assertEqual(command[command.index("--methods") + 1], "direct")


if __name__ == "__main__":
    unittest.main()

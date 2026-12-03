"""Offline registration, child prompt, SQLite isolation and restart tests."""

import io
import json
from contextlib import closing, redirect_stdout
from unittest import TestCase
from unittest.mock import patch

from experiments.search_o1_api import batch, runner, std_rag_sensitivity as sensitivity
from experiments.search_o1_api.client import FakeClient, Generation
from experiments.search_o1_api.data import build_question
from experiments.search_o1_api.database import connect_database, import_runs
from experiments.search_o1_api.prompting import PromptBuilder
from experiments.search_o1_api.records import utc_now, write_json
from experiments.search_o1_api.sample import build_sample_plan, write_sample_plan
from experiments.search_o1_api.tests import test_batch as fixtures
from experiments.search_o1_api.tests.test_archive_runner import Tokenizer


class TestEmptySensitivity(TestCase):
    def setUp(self):
        self.f = fixtures.TestBatch()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        sample = build_sample_plan(root=self.f.bench, datasets=["hotpotqa"], quota=1, exclude_seen=False)
        path = self.f.root / "sample.json"
        write_sample_plan(sample, path)
        self.args = self.f.args("--sample-plan", str(path), "--max-attempts", "2", "--plan-only")
        self.args.web_cache_dir = str(self.f.root / "cache")
        self.f.run_batch(self.args)
        self.parent = self.f.batches / self.args.series
        self.frozen = json.loads((self.parent / "plan.json").read_text())
        self.directory = sensitivity._directory(self.frozen)
        group = self.frozen["selection"]["groups"][0]
        self.qid = group["ids"][0]
        self.jobs = []
        for number in (1, 2):
            run_id = f"original-{number}"
            src = self.f.save_attempt(self.args, "hotpotqa", self.qid, ["std_rag"], run_id, ["std_rag"])
            self.jobs.append({"status": "finished", "started_at": utc_now(), "finished_at": utc_now(), "run_id": run_id,
                              "methods": ["std_rag"], "qid": self.qid, "manifest": str(src)})
        self.worker = self.parent / "workers" / "hotpotqa__dev.json"
        write_json(self.worker, {"dataset": "hotpotqa", "split": "dev", "attempts": self.jobs})
        write_json(self.parent / "status.json", {"status": "incomplete"})
        write_json(self.parent / "campaign.json", {"schema_version": 1, "main_series": self.args.series, "created_at": utc_now(),
                   "parent_plan_sha256": self.frozen["sha256"], "profile_sha256": self.frozen["profile_sha256"],
                   "status": "manual_review_required", "supplement_series": []})
        self.proof = {"eligible": True, "dataset": "hotpotqa", "split": "dev", "qid": self.qid, "method": "std_rag",
                      "run_id": "original-2", "record_sha256": group["record_sha256"][self.qid],
                      "source_attempt_uid": "source-attempt", "eligibility_uid": "source-proof"}
        self.client = FakeClient([Generation(text=r"\boxed{Offline}", finish_reason="stop",
                                             usage={"prompt_tokens": 40, "completion_tokens": 3})])
        self.command = None

    def child(self, command, *args):
        self.command = command[3:]
        with patch.object(runner, "DeepInfraClient", return_value=self.client), patch.object(runner, "_load_tokenizer", return_value=Tokenizer()), \
             patch.object(runner, "_make_retriever", side_effect=AssertionError), patch.object(runner.WebRetriever, "validate_config", side_effect=AssertionError):
            return runner.main(self.command)

    def invoke(self, *, launcher=None, proof=None, plan_only=False):
        with patch.object(sensitivity, "_diagnose", return_value=self.proof if proof is None else proof), \
             patch.object(sensitivity, "_preflight") as preflight, \
             patch.object(batch, "launch_attempt", side_effect=launcher or self.child) as dispatch, redirect_stdout(io.StringIO()):
            code = runner.main(["std-rag-empty-sensitivity", "--series", self.args.series, "--batch-root", str(self.f.batches)]
                               + (["--plan-only"] if plan_only else []))
        return code, preflight.call_count, dispatch.call_count

    def test_registered_runner_prompt_provenance_and_database(self):
        self.assertEqual(self.invoke(plan_only=True), (0, 0, 0))
        self.assertFalse((self.directory / "plan.json").exists())
        self.assertEqual(self.invoke(), (0, 1, 1))
        plan = json.loads((self.directory / "plan.json").read_text())
        slot = plan["slots"][0]
        self.assertNotEqual(slot["profile_sha256"], self.frozen["profile_sha256"])
        path = self.f.runs / "hotpotqa" / self.qid / slot["run_id"]
        saved = json.loads((path / "manifest.json").read_text())
        self.assertEqual(saved["sensitivity"]["registration_sha256"], plan["sha256"])
        self.assertEqual(saved["retrieval"]["status"], "omitted_sensitivity")
        self.assertEqual(saved["method_budgets"]["std_rag"]["max_search_limit"], 0)
        retrieved = json.loads((path / "std_rag" / "retrieval.json").read_text())
        self.assertEqual(retrieved["documents"], [])
        self.assertFalse(retrieved["search_performed"])
        events = (path / "std_rag" / "retrieval_calls.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(event)["operation"] for event in events], ["sensitivity_condition"])
        cfg = sensitivity._config(self.frozen, slot)
        question = build_question(json.loads((path / "record.json").read_text()), cfg)
        builder = PromptBuilder(Tokenizer(), prompt_family=cfg.prompt_family, thinking=cfg.thinking)
        self.assertEqual([call["prompt"] for call in self.client.calls], [builder.render_user(builder.std_rag_user(question, ""))])
        report = json.loads((self.directory / "results.json").read_text())
        self.assertEqual(report["rows"][0]["result"]["input_tokens"], 40)
        self.assertEqual(report["rows"][0]["result"]["output_tokens"], 3)
        self.assertFalse(report["rows"][0]["counts_towards_primary_scores"])
        with closing(connect_database(self.f.db)) as db:
            import_runs(db, self.f.runs)
            counts = dict(db.execute("SELECT profile_sha256,count(*) FROM benchmark_results GROUP BY profile_sha256"))
            self.assertEqual(counts, {slot["profile_sha256"]: 1, self.frozen["profile_sha256"]: 2})
            self.assertFalse(batch._index_rows(sensitivity._rows(db, self.frozen)))
        self.assertEqual(self.invoke(), (0, 0, 0))
        self.assertEqual(json.loads((self.directory / "plan.json").read_text()), plan)
        with patch.object(runner, "DeepInfraClient", side_effect=AssertionError), self.assertRaisesRegex(ValueError, "reservation"):
            runner.main(self.command)
        with patch.object(runner, "DeepInfraClient", side_effect=AssertionError), self.assertRaisesRegex(ValueError, "both sensitivity flags"):
            runner.main(["run", "--std-rag-empty-documents"])

    def test_valid_even_wrong_answer_after_registration_skips(self):
        with patch.object(sensitivity, "_preflight", side_effect=RuntimeError("pause before dispatch")), \
             patch.object(sensitivity, "_diagnose", return_value=self.proof), self.assertRaisesRegex(RuntimeError, "pause"):
            runner.main(["std-rag-empty-sensitivity", "--series", self.args.series, "--batch-root", str(self.f.batches)])
        self.f.save_attempt(self.args, "hotpotqa", self.qid, ["std_rag"], "late-valid-answer")
        self.assertEqual(self.invoke(), (0, 0, 0))
        report = json.loads((self.directory / "results.json").read_text())
        self.assertEqual(report["rows"][0]["dispatch_status"], "skipped_valid_original_profile_answer")

    def test_unconfirmed_dispatch_is_never_relaunched(self):
        def interrupt(command, attempt, state_path, *_args):
            self.assertEqual(json.loads(state_path.read_text())["cells"][attempt["run_id"]]["status"], "dispatching")
            self.assertTrue((self.directory / "plan.json").exists())
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.invoke(launcher=interrupt)
        self.assertEqual(self.invoke(), (2, 0, 0))
        report = json.loads((self.directory / "results.json").read_text())
        self.assertEqual(report["rows"][0]["dispatch_status"], "manual_review_no_redispatch")
        self.assertIsNone(report["rows"][0]["result"])

    def test_interruption_after_child_finished_recovers_without_model_or_key(self):
        def finish_then_interrupt(command, *args):
            self.child(command, *args)
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.invoke(launcher=finish_then_interrupt)
        self.assertEqual(self.invoke(), (0, 0, 0))
        report = json.loads((self.directory / "results.json").read_text())
        self.assertEqual(report["rows"][0]["result"]["outcome"], "answered")
        self.assertEqual(len(self.client.calls), 1)

    def test_resume_rejects_modified_registration(self):
        self.assertEqual(self.invoke(), (0, 1, 1))
        path = self.directory / "plan.json"
        registration = json.loads(path.read_text())
        registration["slots"][0]["run_id"] = "replacement"
        write_json(path, registration)
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.invoke()
        self.assertEqual(len(self.client.calls), 1)

    def test_waits_until_campaign_ends_and_regular_attempts_are_exhausted(self):
        path = self.parent / "campaign.json"
        state = json.loads(path.read_text())
        write_json(path, {**state, "status": "running"})
        with self.assertRaisesRegex(ValueError, "terminate"):
            self.invoke()
        self.assertFalse((self.directory / "plan.json").exists())
        write_json(path, state)
        worker = json.loads(self.worker.read_text())
        write_json(self.worker, {**worker, "attempts": worker["attempts"][:1]})
        self.assertEqual(self.invoke(), (0, 0, 0))
        self.assertEqual(json.loads((self.directory / "plan.json").read_text())["slots"], [])

    def test_unverified_source_and_wrong_frozen_record_do_not_dispatch(self):
        with self.assertRaisesRegex(ValueError, "Diagnostic identity"):
            self.invoke(proof={**self.proof, "record_sha256": "replaced"})
        self.assertEqual(self.invoke(proof={"eligible": False}), (0, 0, 0))
        self.assertEqual(json.loads((self.directory / "results.json").read_text())["rows"], [])

    def test_incomplete_provider_usage_stays_unknown(self):
        self.client = FakeClient([Generation(text=r"\boxed{Offline}", finish_reason="stop",
                                             usage={"estimated": True, "prompt_tokens": 10, "completion_tokens": 2})])
        self.assertEqual(self.invoke(), (0, 1, 1))
        result = json.loads((self.directory / "results.json").read_text())["rows"][0]["result"]
        self.assertFalse(result["provider_usage_complete"])
        self.assertIsNone(result["input_tokens"])
        self.assertIsNone(result["output_tokens"])

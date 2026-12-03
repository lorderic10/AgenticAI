"""Offline campaign tests with real catalogs, SQLite indexes and saved journals."""

import argparse
import io
import json
from datetime import datetime, timedelta
from types import SimpleNamespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from experiments.search_o1_api import batch, complete_series as completion
from experiments.search_o1_api.records import sha256_text, utc_now, write_json
from experiments.search_o1_api.tests import test_batch as fixtures


class TestCompletionSeries(TestCase):
    def setUp(self):
        self.f = fixtures.TestBatch()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        catalog = json.loads((self.f.bench / "catalog.json").read_text())
        for dataset, records in self.f.records.items():
            self.f.records[dataset] = records[:1]
            split = records[0]["split"]
            path = self.f.bench / dataset / f"{split}.json"
            write_json(path, records[:1])
            catalog["datasets"][dataset]["splits"][split].update(count=1, sha256=batch._file_hash(path))
        write_json(self.f.bench / "catalog.json", catalog)
        self.directory = self.f.batches / "offline-series"
        self.output = self.f.root / "evaluation" / "offline-series.json"

    def args(self, **overrides):
        return argparse.Namespace(series="offline-series", batch_root=self.f.batches, output=self.output,
                                  workers=2, poll_seconds=1, plan_only=False, **overrides)

    def stamp(self, manifest):
        saved = json.loads(manifest.read_text())
        saved.update(started_at=utc_now(), finished_at=utc_now())
        write_json(manifest, saved)
        for path in manifest.parent.glob("*/calls.jsonl"):
            calls = [json.loads(line) for line in path.read_text().splitlines()]
            path.write_text("".join(json.dumps({**call, "ts": utc_now()}) + "\n" for call in calls))

    def fail_call(self, manifest, method, kind="APITimeoutError", message="Request timed out."):
        saved = json.loads(manifest.read_text())
        saved["methods"][method].update(status="error", answer="", error=f"{kind}: {message}")
        write_json(manifest, saved)
        path = manifest.parent / method / "calls.jsonl"
        call = json.loads(path.read_text())
        call["response"] = {"error": message, "error_type": kind}
        path.write_text(json.dumps(call) + "\n")

    def prepare(self, failures=(), *, paper_defaults=None):
        self.main_args = self.f.args("--plan-only")
        self.main_args.methods = None
        if paper_defaults is not None:
            self.main_args.paper_defaults = paper_defaults
        self.main_args.web_cache_dir = str(self.f.root / "web_cache")
        self.f.run_batch(self.main_args)
        self.main_args.plan_only = False
        self.frozen = json.loads((self.directory / "plan.json").read_text())
        for dataset, records in self.f.records.items():
            record = records[0]
            run = f"main-{dataset}"
            manifest = self.f.save_attempt(self.main_args, dataset, record["id"], batch.ALL_METHODS, run,
                                           [method for name, method in failures if name == dataset])
            self.stamp(manifest)
            for name, method in failures:
                if name == dataset:
                    self.fail_call(manifest, method)
            write_json(self.directory / "workers" / f"{dataset}__{record['split']}.json", {
                "dataset": dataset, "split": record["split"], "plan_sha256": self.frozen["sha256"],
                "attempts": [{"qid": record["id"], "run_id": run, "methods": list(batch.ALL_METHODS),
                              "status": "finished", "started_at": utc_now(), "finished_at": utc_now(), "manifest": str(manifest)}]})
        status = self.f.status()
        status["status"] = "incomplete" if failures else "complete"
        write_json(self.directory / "status.json", status)

    def launch(self, command, attempt, state_path, state, log_path, timeout, stop, on_poll=None):
        self.f.commands.append(command)
        value = lambda name: command[command.index("--" + name) + 1]
        manifest = self.f.save_attempt(self.main_args, value("dataset"), value("ids"),
                                      value("methods").split(","), value("run-id"))
        self.stamp(manifest)
        return 0

    def run_campaign(self, args=None, launcher=None):
        with patch.object(batch, "_preflight") as preflight, patch.object(batch, "launch_attempt", side_effect=launcher or self.launch), \
             patch.object(completion, "RETRY_COOLDOWN_SECONDS", 0), redirect_stdout(io.StringIO()):
            code = completion.run_completion(args or self.args())
        return code, preflight

    def state(self):
        return json.loads((self.directory / "campaign.json").read_text())

    def interrupted_tool_turn(self):
        from experiments.search_o1_api import ablation
        method, qid = "search_o1_raw", "dev_0"
        self.prepare([("hotpotqa", method)])
        requested = ["direct", method]
        run_id = "offline-series-interrupted"
        path = self.f.save_attempt(self.main_args, "hotpotqa", qid, requested, run_id)
        self.stamp(path)
        manifest = json.loads(path.read_text())
        manifest["partial"] = True
        del manifest["methods"][method]
        write_json(path, manifest)
        folder = path.parent / method
        rec = json.loads((path.parent / "record.json").read_text())
        prompt = "Question: " + rec["question"]
        text = "I need a source. <|begin_search_query|>Anonymous example"
        call = {"ts": manifest["finished_at"], "qid": qid, "method": method, "role": "main", "turn": 1,
                "prompt": prompt, "prompt_sha256": sha256_text(prompt), "text_sha256": sha256_text(text),
                "stop": ["<|end_search_query|>", "<|im_end|>"],
                "response": {"id": "offline-completion", "model": manifest["config"]["model"], "text": text,
                             "finish_reason": "stop", "attempts": 2, "dropped_params": [],
                             "usage": {"prompt_tokens": 15, "completion_tokens": 8, "total_tokens": 23}}}
        (folder / "calls.jsonl").write_text(json.dumps(call) + "\n")
        evidence = {"dataset":"hotpotqa", "split":"dev", "qid":qid, "method":method, "turn":1, "query_index":1,
                    "query":"Anonymous example", "documents":[{"title":"Example","context":"Anonymous material"}],
                    "question_sha256":ablation._question_hash(rec["question"],rec.get("choices",{})), "top_k":3}
        evidence["documents_sha256"] = ablation._hash(evidence["documents"])
        evidence["evidence_sha256"] = ablation._hash({k:evidence[k] for k in ("query", "top_k", "documents")})
        (folder / "evidence.jsonl").write_text(json.dumps(evidence) + "\n")
        command = ["python", "-m", "experiments.search_o1_api", "run", "--dataset", "hotpotqa", "--split", "dev",
                   "--ids", qid, "--methods", ",".join(requested), "--run-id", run_id,
                   "--out-root", str(self.f.runs), "--defer-index"]
        worker_path = self.directory / "workers/hotpotqa__dev.json"
        worker = json.loads(worker_path.read_text())
        job = dict(qid=qid, run_id=run_id, started_at=manifest["started_at"], status="interrupted",
                   methods=requested, command=command, manifest=str(path))
        worker["attempts"].append(job)
        write_json(worker_path, worker)
        return folder, {**job, "dataset":"hotpotqa", "split":"dev", "journal_series":self.directory.name}

    def test_interrupted_tool_turn_with_returned_usage_is_registered_and_run_once(self):
        folder, job = self.interrupted_tool_turn()
        original_artifacts = {p:p.read_bytes() for p in (folder / "calls.jsonl", folder / "evidence.jsonl", folder.parent / "manifest.json")}
        self.assertEqual(self.run_campaign()[0], 0)
        wave = self.state()["supplement_series"][0]
        slot, = json.loads(Path(wave["slots_file"]).read_text())
        self.assertEqual(slot["classification"], "interrupted_after_model_call")
        proof = slot["interrupted_call_proof"]
        self.assertEqual(proof["usage_scope"], "recorded_returned_calls_only")
        self.assertEqual(proof["role_usage"], {"main":{"calls":1,"input_tokens":15,"output_tokens":8,"total_tokens":23}})
        self.assertEqual(proof["calls"][0]["transport_attempts"], 2)
        self.assertEqual(proof, completion._interrupted_call_proof(job, self.frozen))
        self.assertEqual(self.run_campaign()[0], 0)
        self.assertEqual(len(self.f.commands), 1)
        for path, data in original_artifacts.items():
            self.assertEqual(path.read_bytes(), data)

    def test_interrupted_proof_rejects_missing_mismatched_final_and_estimated_calls(self):
        folder, job = self.interrupted_tool_turn()
        prove = lambda: completion._interrupted_call_proof(job, self.frozen)
        self.assertIsNotNone(prove())
        calls_path = folder / "calls.jsonl"
        call = json.loads(calls_path.read_text())
        calls_path.unlink()
        self.assertIsNone(prove())
        for changed in (dict(call, method="direct"), dict(call, prompt_sha256="wrong"),
                        dict(call, response={**call["response"], "usage":{**call["response"]["usage"],"estimated":True}}),
                        dict(call, response={**call["response"], "text":"\\boxed{Wrong but final}"},
                             text_sha256=sha256_text("\\boxed{Wrong but final}"))):
            calls_path.write_text(json.dumps(changed) + "\n")
            self.assertIsNone(prove())
        calls_path.write_text(json.dumps(call) + "\n")
        for changed in (dict(job,status="running"),dict(job,command=job["command"][:-1]),dict(job,run_id="wrong")):
            self.assertIsNone(completion._interrupted_call_proof(changed, self.frozen))
        evidence = folder / "evidence.jsonl"
        original = evidence.read_text()
        evidence.write_text(original.replace("Anonymous material", "other"))
        self.assertIsNone(prove())
        evidence.write_text(original)
        (folder / "main_reasoner.json").write_text("{}")
        self.assertIsNone(prove())

    def test_interrupted_proof_is_revalidated_before_supplemental_dispatch(self):
        folder, _ = self.interrupted_tool_turn()
        check = completion._verify_interrupted_sources
        def changed_before_dispatch(*args):
            (folder / "calls.jsonl").write_text("")
            return check(*args)
        with patch.object(completion, "_verify_interrupted_sources", side_effect=changed_before_dispatch), \
                self.assertRaisesRegex(ValueError, "source changed"):
            self.run_campaign()
        self.assertEqual(self.f.commands, [])

    def test_interrupted_slot_with_unspent_regular_attempt_is_not_supplemented(self):
        self.interrupted_tool_turn()
        path = self.directory / "workers/hotpotqa__dev.json"
        worker = json.loads(path.read_text())
        worker["attempts"] = worker["attempts"][-1:]
        write_json(path, worker)
        observation = completion._observe(self.directory, {"supplement_series":[]}, self.frozen)
        skipped = next(slot for slot in observation["missing_slots"] if slot["method"] == "search_o1_raw")
        self.assertIsNone(skipped["interrupted_call_proof"])
        self.assertEqual(skipped["classification"], "no_confirmed_result")

    def test_failed_interruption_retry_preserves_original_and_cannot_repeat(self):
        _, job = self.interrupted_tool_turn()
        before = completion._interrupted_call_proof(job, self.frozen)
        def fail(command, attempt, *rest):
            self.launch(command, attempt, *rest)
            self.fail_call(Path(attempt["manifest"]), "search_o1_raw")
            return 1
        self.assertEqual(self.run_campaign(launcher=fail)[0], 2)
        self.assertEqual(self.state()["missing_slots"][0]["classification"], "manual_after_one_off_retry")
        self.assertEqual(self.run_campaign(launcher=fail)[0], 2)
        self.assertEqual(len(self.f.commands), 1)
        self.assertEqual(completion._interrupted_call_proof(job, self.frozen), before)

    def two_length_outputs(self, outputs=("Anonymous unfinished reasoning one", "Different anonymous unfinished reasoning"), *, second_prompt=None, method="direct", paper_defaults=None):
        self.prepare([("hotpotqa", method)], paper_defaults=paper_defaults)
        path = self.directory / "workers" / "hotpotqa__dev.json"
        worker = json.loads(path.read_text())
        manifests = [Path(worker["attempts"][0]["manifest"]),
                     self.f.save_attempt(self.main_args, "hotpotqa", "dev_0", [method], "main-second-hotpot")]
        self.stamp(manifests[1])
        worker["attempts"].append({"qid": "dev_0", "run_id": "main-second-hotpot", "methods": [method],
                                   "status": "finished", "started_at": utc_now(), "finished_at": utc_now(), "manifest": str(manifests[1])})
        write_json(path, worker)
        for number, (manifest, output) in enumerate(zip(manifests, outputs)):
            saved = json.loads(manifest.read_text())
            saved["methods"][method].update(status="length", answer="", error=None)
            write_json(manifest, saved)
            calls = manifest.parent / method / "calls.jsonl"
            call = json.loads(calls.read_text())
            call["response"] = {"text": output, "finish_reason": "length", "model": self.frozen["run_settings"]["model"],
                                "dropped_params": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
            if number == 1 and second_prompt:
                call["prompt"] = second_prompt
            calls.write_text(json.dumps(call) + "\n")
        return manifests

    def two_turn_budget_traces(self, *, paper_defaults=False, turns=None, same_outputs=False, same_context=False):
        manifests = self.two_length_outputs(method="agentic_rag", paper_defaults=paper_defaults)
        cfg = batch._settings(self.main_args)
        cfg.dataset = "hotpotqa"
        turns = turns or cfg.for_method("agentic_rag").max_turns
        for number, manifest in enumerate(manifests):
            saved = json.loads(manifest.read_text())
            saved["methods"]["agentic_rag"].update(status="max_turns", answer="", error=None)
            write_json(manifest, saved)
            method_dir = manifest.parent / "agentic_rag"
            initial, accumulated, calls, trace = "A fixed offline initial prompt.", "", [], []
            for turn in range(1, turns + 1):
                query = f"Anonymous query {turn} variant {0 if same_outputs else number}"
                output = f"<|begin_search_query|>{query}<|end_search_query|>"
                injected = f"\n<|begin_search_result|>Anonymous context {turn} variant {0 if same_context else number}<|end_search_result|>\n"
                calls.append({"ts": utc_now(), "qid": "dev_0", "method": "agentic_rag", "role": "main", "turn": turn,
                    "prompt": initial + accumulated, "prompt_sha256": sha256_text(initial + accumulated),
                    "stop": ["<|end_search_query|>", "<|end_url|>", "<|im_end|>"],
                    "response": {"text": output, "finish_reason": "stop", "model": cfg.model, "dropped_params": [],
                                 "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}})
                trace.append({"turn": turn, "raw_output": output, "output": output, "finish_reason": "stop",
                              "request": {"tool": "search", "content": query, "complete": True}, "injected": injected})
                accumulated += output + injected
            (method_dir / "calls.jsonl").write_text("".join(json.dumps(call) + "\n" for call in calls))
            write_json(method_dir / "main_reasoner.json", {"dry_run": False, "error": None, "status": "max_turns",
                       "initial_prompt": initial, "turns": trace, "accumulated_output": accumulated})
            (method_dir / "tool_events.jsonl").write_text(json.dumps({"tool": "search", "status": "ok", "turn": 1}) + "\n")
        return manifests

    def yahoo_parser_error(self, *, policy=None, diagnostic=None, provider="yahoo", query="An anonymous exact benchmark query"):
        from experiments.search_o1_api import web_retrieval
        self.prepare([("hotpotqa", "std_rag")])
        worker = json.loads((self.directory / "workers" / "hotpotqa__dev.json").read_text())
        manifest = Path(worker["attempts"][0]["manifest"])
        (manifest.parent / "std_rag" / "calls.jsonl").write_text("")
        policy = policy or completion.LEGACY_YAHOO_POLICY
        diagnostic = diagnostic or {"reason": "sdk_empty_or_unparsed_response", "http_statuses": [200],
                                    "engine_result_counts": [0], "http_requests_observed": 1,
                                    "sdk_http_observer_available": True, "retryable": False}
        tool = manifest.parent / "std_rag" / "retrieval_calls.jsonl"
        records = [{"operation": "search_provider_attempt", "status": "error", "provider": provider,
                    "search_policy": policy, "requested_k": 10, "query_sha256": web_retrieval._hash(query),
                    "diagnostics": diagnostic},
                   {"operation": "search", "status": "error", "provider": provider, "search_policy": policy,
                    "query": query, "error": {"type": "SearchError", "reason": "sdk_empty_or_unparsed_response"}}]
        tool.write_text("".join(json.dumps(record) + "\n" for record in records))
        return manifest, query

    def parser_capability(self):
        return {"search_policy": completion.FIXED_YAHOO_POLICY, "extractor_version": completion.FIXED_YAHOO_EXTRACTOR,
                "verified": True, "fixture_sha256": "a" * 64, "implementation_sha256": "b" * 64}

    def parser_cache(self, query, *, empty=False, applied=True):
        from experiments.search_o1_api import web_retrieval
        cfg = batch._settings(self.main_args)
        retriever = web_retrieval.WebRetriever(cfg, log_path=self.f.root / "unused.jsonl")
        key = {"version": 1, "provider": "yahoo", "query": query, "k": 10}
        record = retriever._write_cache("queries", key, {
            "raw_results": [{"title": "Public fixture", "href": "https://example.org/article", "body": "Snippet"}],
            "hits": [] if empty else [{"title": "Public fixture", "url": "https://example.org/article", "snippet": "Snippet", "rank": 1}],
            "rejected": [], "provider_info": {"backend": "yahoo", "library": "ddgs", "version": "9.16.1",
                                                "search_policy": completion.FIXED_YAHOO_POLICY, "attempts": [
                                                    {"status": "ok", "result_count": 1, "http_statuses": [200],
                                                     "http_requests_observed": 1, "sdk_http_observer_available": True,
                                                     "yahoo_dom_extraction": ([{"extractor_version": completion.FIXED_YAHOO_EXTRACTOR,
                                                         "applied": True, "result_count": 1, "fixture_sha256": "a" * 64}] if applied else [])}]}})
        return retriever._cache_path("queries", key), record

    def capped_yahoo_parser_error(self):
        manifest, query = self.yahoo_parser_error(query=self.f.records["hotpotqa"][0]["question"])
        second = self.f.save_attempt(self.main_args, "hotpotqa", "dev_0", ["std_rag"], "main-second-parser", ["std_rag"])
        self.stamp(second)
        (second.parent / "std_rag" / "calls.jsonl").write_text("")
        (second.parent / "std_rag" / "retrieval_calls.jsonl").write_bytes((manifest.parent / "std_rag" / "retrieval_calls.jsonl").read_bytes())
        path = self.directory / "workers" / "hotpotqa__dev.json"
        worker = json.loads(path.read_text())
        worker["attempts"].append({"qid": "dev_0", "run_id": "main-second-parser", "methods": ["std_rag"],
                                   "status": "failed", "started_at": utc_now(), "finished_at": utc_now(), "manifest": str(second)})
        write_json(path, worker)
        return second, query

    def test_one_transient_slot_is_retried_and_official_report_keeps_first_failure(self):
        self.prepare([("hotpotqa", "direct")])
        frozen = (self.directory / "plan.json").read_bytes()
        code, _ = self.run_campaign()
        self.assertEqual(code, 0)
        self.assertEqual(len(self.f.commands), 1)
        command = self.f.commands[0]
        self.assertEqual(command[command.index("--methods") + 1], "direct")
        self.assertEqual((self.directory / "plan.json").read_bytes(), frozen)
        state = self.state()
        self.assertEqual(state["status"], "complete")
        self.assertEqual((state["valid_slots"], state["total_slots"]), (10, 10))
        self.assertEqual(len(state["supplement_series"]), 1)
        report = json.loads(self.output.read_text())
        attempts = [row for row in report["attempts"] if row["dataset"] == "hotpotqa" and row["method"] == "direct"]
        self.assertEqual({row["journal_series"] for row in attempts}, {"offline-series", "offline-series-completion-01"})
        self.assertTrue(any(row["outcome"] == "execution_error" for row in attempts))
        self.assertTrue(any(row["valid_final"] for row in attempts))
        self.assertEqual(report["files"]["result_grid_csv"], "offline-series.results.csv")
        self.assertTrue(self.output.with_suffix(".md").is_file())

    def test_second_wave_only_after_real_progress_and_restart_does_not_buy_again(self):
        self.prepare([("hotpotqa", "direct"), ("nq", "std_rag")])
        def child(command, attempt, *rest):
            self.launch(command, attempt, *rest)
            if "completion-01" in attempt["run_id"] and "nq" in command:
                self.fail_call(Path(attempt["manifest"]), "std_rag")
                return 1
            return 0
        self.assertEqual(self.run_campaign(launcher=child)[0], 0)
        state = self.state()
        self.assertEqual([(wave["valid_before"], wave["valid_after"]) for wave in state["supplement_series"]], [(8, 9), (9, 10)])
        self.assertEqual(len(self.f.commands), 3)
        self.assertEqual(self.run_campaign()[0], 0)
        self.assertEqual(len(self.f.commands), 3)

    def test_no_progress_stops_after_one_wave_even_after_restart(self):
        self.prepare([("hotpotqa", "direct")])
        def child(command, attempt, *rest):
            self.launch(command, attempt, *rest)
            self.fail_call(Path(attempt["manifest"]), "direct")
            return 1
        self.assertEqual(self.run_campaign(launcher=child)[0], 2)
        self.assertEqual(self.state()["status"], "stopped_no_progress")
        self.assertEqual(len(self.f.commands), 1)
        self.assertEqual(self.run_campaign(launcher=child)[0], 2)
        self.assertEqual(len(self.f.commands), 1)

    def test_budget_and_parser_problems_are_separate_and_wrong_valid_answers_are_not_repeated(self):
        self.prepare([("hotpotqa", "direct"), ("nq", "std_rag")])
        hotpot = Path(json.loads((self.directory / "workers" / "hotpotqa__dev.json").read_text())["attempts"][0]["manifest"])
        self.fail_call(hotpot, "direct", "BudgetExceeded", "Budget exhausted.")
        nq = Path(json.loads((self.directory / "workers" / "nq__test.json").read_text())["attempts"][0]["manifest"])
        saved = json.loads(nq.read_text())
        saved["methods"]["std_rag"].update(status="finished", answer="", error=None)
        write_json(nq, saved)
        code, preflight = self.run_campaign()
        self.assertEqual(code, 2)
        self.assertEqual(self.state()["status"], "manual_review_required")
        self.assertEqual({slot["classification"] for slot in self.state()["missing_slots"]}, {"budget_or_context", "answer_or_parser"})
        self.assertFalse(self.f.commands)
        preflight.assert_not_called()

    def test_newer_billing_failure_without_manifest_is_not_hidden_by_older_transient_row(self):
        self.prepare([("hotpotqa", "direct")])
        path = self.directory / "workers" / "hotpotqa__dev.json"
        worker = json.loads(path.read_text())
        missing = self.f.runs / "hotpotqa" / "dev__dev_0" / "newer-payment" / "manifest.json"
        calls = missing.parent / "direct" / "calls.jsonl"
        calls.parent.mkdir(parents=True)
        calls.write_text(json.dumps({"role": "main", "response": {"error_type": "APIStatusError", "error": "Error code: 402 - insufficient balance"}}) + "\n")
        worker["attempts"].append({"qid": "dev_0", "run_id": "newer-payment", "methods": ["direct"],
                                   "status": "failed", "started_at": utc_now(), "manifest": str(missing)})
        write_json(path, worker)
        code, preflight = self.run_campaign()
        self.assertEqual(code, 2)
        self.assertEqual(self.state()["status"], "blocked_permanent_failure")
        self.assertFalse(self.f.commands)
        preflight.assert_not_called()

    def test_running_drained_restart_phases_wait_without_paid_calls(self):
        self.prepare([("hotpotqa", "direct")])
        status = self.f.status()
        status["status"] = "running"
        write_json(self.directory / "status.json", status)
        phases = iter(["drained", "interrupted", "incomplete"])
        def advance(_):
            self.assertFalse(self.f.commands)
            status["status"] = next(phases)
            write_json(self.directory / "status.json", status)
        with patch.object(completion.time, "sleep", side_effect=advance):
            self.assertEqual(self.run_campaign()[0], 0)
        self.assertEqual(len(self.f.commands), 1)

    def test_campaign_and_main_locks_prevent_parallel_purchases(self):
        self.prepare([("hotpotqa", "direct")])
        args = self.args()
        args.plan_only = True
        with completion._lock(self.directory / "series.lock"):
            self.assertEqual(self.run_campaign(args)[0], 0)
        self.assertEqual(json.loads((self.directory / "campaign-preview.json").read_text())["status"], "waiting_lock_or_children")
        preview = (self.directory / "campaign-preview.md").read_text()
        self.assertIn("first campaign audit is pending", preview)
        self.assertNotIn("0 / 0", preview)
        self.assertNotIn("Missing slots", preview)
        with completion._lock(self.directory / "campaign.lock"), self.assertRaises(batch.BatchBusyError):
            self.run_campaign()
        self.assertFalse(self.f.commands)

    def test_restart_after_registration_before_launch_uses_same_wave(self):
        self.prepare([("hotpotqa", "direct")])
        real = batch.run_batch
        def before_launch(args):
            if not args.plan_only:
                raise KeyboardInterrupt
            return real(args)
        with patch.object(batch, "run_batch", side_effect=before_launch):
            self.assertEqual(self.run_campaign()[0], 130)
        original = self.state()["supplement_series"][0]
        self.assertFalse(self.f.commands)
        self.assertEqual(self.run_campaign()[0], 0)
        current = self.state()["supplement_series"][0]
        self.assertEqual(current["series"], original["series"])
        self.assertEqual(current["registered_at"], original["registered_at"])
        self.assertEqual(len(self.f.commands), 1)

    def test_restart_after_paid_wave_before_campaign_commit_reuses_existing_answers(self):
        self.prepare([("hotpotqa", "direct")])
        real = batch.run_batch
        def after_finish(args):
            result = real(args)
            if not args.plan_only:
                raise KeyboardInterrupt
            return result
        with patch.object(batch, "run_batch", side_effect=after_finish):
            self.assertEqual(self.run_campaign()[0], 130)
        self.assertEqual(len(self.f.commands), 1)
        self.assertEqual(self.run_campaign()[0], 0)
        self.assertEqual(len(self.f.commands), 1)

    def test_drain_during_wave_keeps_wave_open_and_resumes_without_duplicate_calls(self):
        self.prepare([("hotpotqa", "direct"), ("nq", "std_rag")])
        args = self.args()
        args.workers = 1
        touched = []
        def child(command, attempt, *rest):
            result = self.launch(command, attempt, *rest)
            if not touched:
                marker = self.f.batches / "offline-series-completion-01" / "drain"
                marker.touch()
                touched.append(marker)
            return result
        def undrain(_):
            self.assertEqual(self.state()["supplement_series"][0]["status"], "registered")
            touched[0].unlink()
        with patch.object(completion.time, "sleep", side_effect=undrain):
            self.assertEqual(self.run_campaign(args, child)[0], 0)
        self.assertEqual(len(self.f.commands), 2)
        self.assertEqual(len(self.state()["supplement_series"]), 1)

    def test_two_waves_is_a_hard_limit_even_if_both_improve(self):
        self.prepare([("hotpotqa", method) for method in ("direct", "std_rag", "agentic_rag")])
        def child(command, attempt, *rest):
            self.launch(command, attempt, *rest)
            failures = ["std_rag", "agentic_rag"] if "completion-01" in attempt["run_id"] else ["agentic_rag"]
            for method in failures:
                self.fail_call(Path(attempt["manifest"]), method)
            return 1
        self.assertEqual(self.run_campaign(launcher=child)[0], 2)
        self.assertEqual(self.state()["status"], "exhausted")
        self.assertEqual(len(self.state()["supplement_series"]), 2)
        self.assertEqual(len(self.f.commands), 2)

    def test_tampered_registered_slot_mask_blocks_resume_and_preview_preserves_final_state(self):
        self.prepare([("hotpotqa", "direct")])
        self.assertEqual(self.run_campaign()[0], 0)
        state = (self.directory / "campaign.json").read_bytes()
        args = self.args()
        args.plan_only = True
        self.assertEqual(self.run_campaign(args)[0], 0)
        self.assertEqual((self.directory / "campaign.json").read_bytes(), state)
        wave = self.state()["supplement_series"][0]
        write_json(Path(wave["slots_file"]), [])
        with self.assertRaises(ValueError):
            self.run_campaign()
        self.assertEqual(len(self.f.commands), 1)

    def test_length_without_final_answer_is_budget_not_parser_and_not_retried(self):
        self.prepare([("hotpotqa", "direct")])
        worker = json.loads((self.directory / "workers" / "hotpotqa__dev.json").read_text())
        manifest = Path(worker["attempts"][0]["manifest"])
        saved = json.loads(manifest.read_text())
        saved["methods"]["direct"].update(status="length", answer="", error=None)
        write_json(manifest, saved)
        self.assertEqual(self.run_campaign()[0], 2)
        self.assertEqual(self.state()["missing_slots"][0]["classification"], "budget_or_context")
        self.assertFalse(self.f.commands)

    def test_search_diagnostics_distinguish_transient_provider_and_page_failures(self):
        self.prepare([("hotpotqa", "std_rag")])
        worker = json.loads((self.directory / "workers" / "hotpotqa__dev.json").read_text())
        manifest = Path(worker["attempts"][0]["manifest"])
        (manifest.parent / "std_rag" / "calls.jsonl").write_text("")
        tool = manifest.parent / "std_rag" / "retrieval_calls.jsonl"
        for operation, reason, expected in (
                ("search_provider_attempt", "timeout", "retryable_technical"),
                ("search_provider_attempt", "http_access_or_request_rejected", "permanent_search"),
                ("search_provider_attempt", "sdk_empty_or_unparsed_response", "retrieval_parser_or_provider"),
                ("fetch", "http_access_or_request_rejected", "manual_review")):
            with self.subTest(operation=operation, reason=reason):
                tool.write_text(json.dumps({"operation": operation, "status": "error", "diagnostics": {"reason": reason}}) + "\n")
                observed = completion._observe(self.directory, {"supplement_series": []}, self.frozen)
                self.assertEqual(observed["missing_slots"][0]["classification"], expected)
                self.assertEqual(bool(observed["permanent_failures"]), expected == "permanent_search")

    def test_completed_main_quota_does_not_trigger_supplemental_calls(self):
        self.prepare([("hotpotqa", "direct")])
        status = self.f.status()
        status["status"] = "complete"
        write_json(self.directory / "status.json", status)
        self.assertEqual(self.run_campaign()[0], 2)
        self.assertEqual(self.state()["status"], "main_quota_complete")
        self.assertFalse(self.f.commands)

    def test_cooldown_is_persistent_and_waits_without_starting_requests(self):
        self.prepare([("hotpotqa", "direct")])
        sleeps = []
        def finish_wait(_):
            self.assertFalse(self.f.commands)
            state = self.state()
            self.assertEqual(len(state["supplement_series"]), 1)
            state["supplement_series"][0]["not_before_unix"] = 0
            write_json(self.directory / "campaign.json", state)
            # The live object remains authoritative until a supervisor restart;
            # advance the wall clock in this deterministic offline test.
            sleeps.append(True)
        def now():
            return 10000000000 if sleeps else 0
        with patch.object(completion.time, "time", side_effect=now), \
             patch.object(completion.time, "sleep", side_effect=finish_wait), \
             patch.object(completion, "RETRY_COOLDOWN_SECONDS", 60), \
             patch.object(batch, "_preflight"), patch.object(batch, "launch_attempt", side_effect=self.launch), redirect_stdout(io.StringIO()):
            self.assertEqual(completion.run_completion(self.args()), 0)
        self.assertTrue(sleeps)

    def test_two_distinct_complete_length_outputs_with_same_controls_get_one_evidenced_retry(self):
        manifests = self.two_length_outputs()
        originals = [path.read_bytes() for path in manifests]
        self.assertEqual(self.run_campaign()[0], 0)
        self.assertEqual(len(self.f.commands), 1)
        wave = self.state()["supplement_series"][0]
        slots = json.loads(Path(wave["slots_file"]).read_text())
        self.assertEqual(slots[0]["classification"], "stochastic_nonfinal")
        proof = slots[0]["stochastic_proof"]
        self.assertEqual(len(set(proof["output_sha256"])), 2)
        self.assertEqual(proof["profile_sha256"], self.frozen["profile_sha256"])
        self.assertEqual([path.read_bytes() for path in manifests], originals)
        self.assertEqual(self.run_campaign()[0], 0)
        self.assertEqual(len(self.f.commands), 1)

    def test_identical_length_repetitions_do_not_get_an_extra_attempt(self):
        self.two_length_outputs(("Same unfinished text", "Same unfinished text"))
        self.assertEqual(self.run_campaign()[0], 2)
        self.assertFalse(self.f.commands)
        self.assertEqual(self.state()["missing_slots"][0]["classification"], "budget_or_context")

    def test_different_start_prompt_is_not_proof_of_stochasticity(self):
        self.two_length_outputs(second_prompt="A different initial context")
        self.assertEqual(self.run_campaign()[0], 2)
        self.assertFalse(self.f.commands)

    def test_tool_activity_prevents_stochastic_nonfinal_allocation(self):
        manifests = self.two_length_outputs()
        path = manifests[1].parent / "direct" / "retrieval_calls.jsonl"
        path.write_text(json.dumps({"operation": "search", "status": "ok"}) + "\n")
        self.assertEqual(self.run_campaign()[0], 2)
        self.assertFalse(self.f.commands)

    def test_stochastic_slot_is_allocated_once_even_when_other_slots_make_progress(self):
        self.two_length_outputs()
        nq = Path(json.loads((self.directory / "workers" / "nq__test.json").read_text())["attempts"][0]["manifest"])
        self.fail_call(nq, "std_rag")
        def child(command, attempt, *rest):
            self.launch(command, attempt, *rest)
            if "direct" in attempt["methods"]:
                manifest = Path(attempt["manifest"])
                saved = json.loads(manifest.read_text())
                saved["methods"]["direct"].update(status="length", answer="", error=None)
                write_json(manifest, saved)
            return 0
        self.assertEqual(self.run_campaign(launcher=child)[0], 2)
        self.assertEqual(len(self.f.commands), 2)
        self.assertEqual(len(self.state()["supplement_series"]), 1)
        self.assertEqual(self.state()["status"], "manual_review_required")

    def test_possible_truncated_answer_or_tool_parser_issue_is_not_stochastic_retry_evidence(self):
        self.two_length_outputs(("Reasoning then \\boxed{unfinished", "Different reasoning then \\boxed{incomplete"))
        self.assertEqual(self.run_campaign()[0], 2)
        self.assertFalse(self.f.commands)

    def test_std_length_retry_binds_the_identical_full_injected_prompt(self):
        manifests = self.two_length_outputs(method="std_rag")
        for manifest in manifests:
            (manifest.parent / "std_rag" / "retrieval_calls.jsonl").write_text(
                json.dumps({"operation": "search", "status": "ok"}) + "\n")
        originals = [path.read_bytes() for path in manifests]
        self.assertEqual(self.run_campaign()[0], 0)
        slots = json.loads(Path(self.state()["supplement_series"][0]["slots_file"]).read_text())
        self.assertEqual(slots[0]["stochastic_proof"]["evidence_binding"], "identical_full_injected_prompt")
        self.assertEqual([path.read_bytes() for path in manifests], originals)

    def test_identical_std_outputs_do_not_qualify_despite_different_tool_metadata(self):
        manifests = self.two_length_outputs(("Same unfinished text", "Same unfinished text"), method="std_rag")
        for number, manifest in enumerate(manifests):
            (manifest.parent / "std_rag" / "retrieval_calls.jsonl").write_text(
                json.dumps({"operation": "search", "status": "ok", "at": str(number), "elapsed_s": number}) + "\n")
        self.assertEqual(self.run_campaign()[0], 2)
        self.assertFalse(self.f.commands)
        self.assertEqual(self.state()["missing_slots"][0]["classification"], "budget_or_context")

    def test_std_different_injected_evidence_is_not_same_prompt_budget_proof(self):
        self.two_length_outputs(method="std_rag", second_prompt="Different injected evidence")
        self.assertEqual(self.run_campaign()[0], 2)
        self.assertFalse(self.f.commands)

    def test_iterative_budget_uses_effective_paper_turn_limit_and_declares_fallbacks(self):
        manifests = self.two_turn_budget_traces(paper_defaults=True)
        for manifest in manifests:
            (manifest.parent / "agentic_rag" / "retrieval_calls.jsonl").write_text(
                json.dumps({"operation": "fetch", "status": "snippet_fallback", "error": "Anonymous fallback cause"}) + "\n")
        self.assertEqual(self.run_campaign()[0], 0)
        slot = json.loads(Path(self.state()["supplement_series"][0]["slots_file"]).read_text())[0]
        proof = slot["stochastic_proof"]
        self.assertEqual(proof["main_call_counts"], [10, 10])
        self.assertEqual(proof["configured_max_main_turns"], 10)
        self.assertEqual({state["status_counts"]["snippet_fallback"] for state in proof["tool_diagnostics"]}, {1})
        self.assertTrue(all(not state["failed_events"] for state in proof["tool_diagnostics"]))
        self.assertEqual(len(set(proof["trajectory_sha256"])), 2)

    def test_iterative_max_turns_below_actual_limit_is_not_a_complete_budget_end(self):
        self.two_turn_budget_traces(paper_defaults=True, turns=9)
        self.assertEqual(self.run_campaign()[0], 2)
        self.assertFalse(self.f.commands)

    def test_iterative_prompt_chain_must_match_the_actual_injected_trace(self):
        manifests = self.two_turn_budget_traces()
        path = manifests[1].parent / "agentic_rag" / "main_reasoner.json"
        trace = json.loads(path.read_text())
        trace["turns"][0]["injected"] = "An unverified changed injection"
        write_json(path, trace)
        self.assertEqual(self.run_campaign()[0], 2)
        self.assertFalse(self.f.commands)

    def test_budget_with_failed_tool_is_separate_from_stochastic_budget_evidence(self):
        manifests = self.two_turn_budget_traces()
        (manifests[1].parent / "agentic_rag" / "tool_events.jsonl").write_text(
            json.dumps({"tool": "search", "status": "partial_error", "error": "Anonymous failure"}) + "\n")
        self.assertEqual(self.run_campaign()[0], 2)
        self.assertFalse(self.f.commands)
        slot = self.state()["missing_slots"][0]
        self.assertEqual(slot["classification"], "budget_with_tool_errors")
        self.assertEqual(slot["budget_tool_diagnostics"]["failed_events"], 1)

    def test_budget_with_malformed_tool_is_separate_from_stochastic_budget_evidence(self):
        manifests = self.two_turn_budget_traces()
        (manifests[1].parent / "agentic_rag" / "tool_events.jsonl").write_text(
            json.dumps({"tool": "search", "status": "malformed_request"}) + "\n")
        self.assertEqual(self.run_campaign()[0], 2)
        self.assertFalse(self.f.commands)
        self.assertEqual(self.state()["missing_slots"][0]["classification"], "budget_with_tool_protocol_errors")

    def test_same_outputs_require_a_verified_content_trajectory_difference(self):
        self.two_turn_budget_traces(same_outputs=True)
        self.assertEqual(self.run_campaign()[0], 0)
        slot = json.loads(Path(self.state()["supplement_series"][0]["slots_file"]).read_text())[0]
        proof = slot["stochastic_proof"]
        self.assertEqual(len(set(proof["output_sha256"])), 1)
        self.assertEqual(proof["difference_basis"], "verified_call_and_injection_trajectory")

    def test_identical_iterative_contents_ignore_timestamps_and_other_metadata(self):
        self.two_turn_budget_traces(same_outputs=True, same_context=True)
        self.assertEqual(self.run_campaign()[0], 2)
        self.assertFalse(self.f.commands)

    def test_partial_iterative_manifest_is_not_a_complete_original_attempt(self):
        manifests = self.two_turn_budget_traces()
        saved = json.loads(manifests[1].read_text())
        saved["partial"] = True
        write_json(manifests[1], saved)
        self.assertEqual(self.run_campaign()[0], 2)
        self.assertFalse(self.f.commands)

    def two_unboxed_outputs(self, *, journal_statuses=("finished", "finished")):
        """Two terminal iterative methods; all retrieval/model work is recorded fixtures."""
        self.prepare([("hotpotqa", "search_o1_raw")])
        worker_path = self.directory / "workers" / "hotpotqa__dev.json"
        worker = json.loads(worker_path.read_text())
        first = Path(worker["attempts"][0]["manifest"])
        renamed = first.parent.with_name(self.frozen["series"] + "-first-unboxed")
        first.parent.rename(renamed)
        first = renamed / "manifest.json"
        worker["attempts"][0].update(run_id=renamed.name, manifest=str(first))
        second = self.f.save_attempt(self.main_args, "hotpotqa", "dev_0", ["search_o1_raw"],
                                     self.frozen["series"] + "-second-unboxed")
        worker["attempts"].append({"qid":"dev_0","run_id":second.parent.name,"methods":["search_o1_raw"],
                                   "manifest":str(second),"started_at":utc_now()})
        for index,(manifest,status) in enumerate(zip((first,second),journal_statuses)):
            now = (datetime.fromisoformat(utc_now()) - timedelta(seconds=2-index)).isoformat()
            worker["attempts"][index].update(status=status,finished_at=now)
            saved = json.loads(manifest.read_text())
            saved.update(run_id=manifest.parent.name,partial=False,finished_at=now)
            saved["methods"]["search_o1_raw"].update(status="missing_boxed",answer="",error=None)
            write_json(manifest,saved)
            method = manifest.parent / "search_o1_raw"
            template = json.loads((method / "calls.jsonl").read_text())
            calls = []
            outputs = ["<|begin_search_query|>A fixture lookup<|end_search_query|>",
                       f"</think>\nComplete unboxed final prose variant {index}."]
            for turn,output in enumerate(outputs,1):
                prompt = "The same original full main prompt." if turn == 1 else f"Observed fixture evidence {index}."
                calls.append({**template,"ts":now,"turn":turn,"prompt":prompt,"prompt_sha256":sha256_text(prompt),
                    "stop":["<|end_search_query|>","<|im_end|>"],
                    "response":{"text":output,"finish_reason":"stop","model":self.frozen["run_settings"]["model"],
                                "dropped_params":[],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}})
            (method / "calls.jsonl").write_text("".join(json.dumps(call)+"\n" for call in calls))
            write_json(method / "main_reasoner.json",{"status":"missing_boxed","dry_run":False,"error":None,
                "initial_prompt":calls[0]["prompt"],"accumulated_output":"".join(outputs),
                "turns":[{"turn":2,"raw_output":outputs[-1],"output":outputs[-1],"finish_reason":"stop"}]})
            (method / "retrieval_calls.jsonl").write_text(json.dumps({"operation":"search","status":"ok","at":now,
                "results":[{"id":"fixture","snippet":"A successful offline fixture."}]})+"\n")
        write_json(worker_path,worker)
        return [first,second]

    def test_terminal_missing_boxed_gets_one_fresh_retry_and_preserves_original_scores(self):
        manifests = self.two_unboxed_outputs(journal_statuses=("failed","recovered"))
        original_bytes = [path.read_bytes() for path in manifests]
        self.assertEqual(self.run_campaign()[0],0)
        self.assertEqual(len(self.f.commands),1)
        command = self.f.commands[0]
        self.assertEqual(command[command.index("--methods")+1],"search_o1_raw")
        wave = self.state()["supplement_series"][0]
        slots = json.loads(Path(wave["slots_file"]).read_text())
        self.assertEqual(slots[0]["classification"],"stochastic_missing_boxed")
        self.assertEqual(slots[0]["retry_outcomes"],["missing_answer"])
        proof = slots[0]["missing_boxed_proof"]
        self.assertEqual(proof["journal_statuses"],["failed","recovered"])
        self.assertEqual(len(set(proof["last_output_sha256"])),2)
        self.assertEqual([path.read_bytes() for path in manifests],original_bytes)
        report = json.loads(self.output.read_text())
        first = next(row for row in report["new_first_attempts"] if row["dataset"] == "hotpotqa" and row["method"] == "search_o1_raw")
        self.assertEqual((first["outcome"],first["raw"]["em"]),("missing_answer",0.0))
        cell = next(row for row in report["result_grid"] if row["dataset"] == "hotpotqa" and row["method"] == "search_o1_raw")
        self.assertEqual(cell["supplement_classification"],"stochastic_missing_boxed")
        self.assertEqual(cell["supplement_proof"]["proof_sha256"],batch._hash(proof))
        self.assertNotIn("Complete unboxed final prose",json.dumps(report))
        self.assertEqual(self.run_campaign()[0],0)
        self.assertEqual(len(self.f.commands),1)

    def test_missing_boxed_allocation_cannot_repeat_after_another_unboxed_output(self):
        self.two_unboxed_outputs()
        def child(command,attempt,*rest):
            self.launch(command,attempt,*rest)
            path = Path(attempt["manifest"])
            saved = json.loads(path.read_text())
            saved["methods"]["search_o1_raw"].update(status="missing_boxed",answer="",error=None)
            write_json(path,saved)
            return 0
        self.assertEqual(self.run_campaign(launcher=child)[0],2)
        self.assertEqual(len(self.f.commands),1)
        self.assertEqual(len(self.state()["supplement_series"]),1)
        self.assertEqual(self.state()["missing_slots"][0]["classification"],"manual_after_one_off_retry")
        self.assertEqual(self.run_campaign(launcher=child)[0],2)
        self.assertEqual(len(self.f.commands),1)

    def test_legacy_yahoo_http200_engine_zero_gets_one_retry_after_verified_active_parser(self):
        manifest, query = self.yahoo_parser_error()
        self.parser_cache(query)
        previous = manifest.read_bytes()
        with patch.object(completion, "_active_yahoo_parser", return_value=self.parser_capability()):
            self.assertEqual(self.run_campaign()[0], 0)
        self.assertEqual(len(self.f.commands), 1)
        wave = self.state()["supplement_series"][0]
        slots = json.loads(Path(wave["slots_file"]).read_text())
        self.assertEqual(slots[0]["classification"], "repaired_yahoo_parser")
        proof = slots[0]["parser_repair_proof"]
        self.assertEqual((proof["dataset"], proof["split"], proof["qid"], proof["provider"], proof["query"]),
                         ("hotpotqa", "dev", "dev_0", "yahoo", query))
        self.assertTrue(proof["verified_cache"]["new_parser_success"])
        self.assertEqual(manifest.read_bytes(), previous)

    def test_parser_version_and_http_engine_observation_are_required(self):
        _, query = self.yahoo_parser_error()
        self.parser_cache(query)
        state = {"supplement_series": []}
        with patch.object(completion, "_active_yahoo_parser", return_value=None):
            observed = completion._observe(self.directory, state, self.frozen)
            self.assertEqual(observed["missing_slots"][0]["classification"], "query_cache_now_available")
        path = self.f.runs / "hotpotqa" / "dev_0" / "main-hotpotqa" / "std_rag" / "retrieval_calls.jsonl"
        original = [json.loads(line) for line in path.read_text().splitlines()]
        for field, value in (("search_policy", completion.FIXED_YAHOO_POLICY), ("provider", "duckduckgo"),
                             ("http_statuses", [403]), ("engine_result_counts", []),
                             ("sdk_http_observer_available", False), ("query_sha256", "0" * 64)):
            with self.subTest(field=field):
                records = json.loads(json.dumps(original))
                target = records[0] if field in {"search_policy", "provider", "query_sha256"} else records[0]["diagnostics"]
                target[field] = value
                path.write_text("".join(json.dumps(record) + "\n" for record in records))
                with patch.object(completion, "_active_yahoo_parser", return_value=self.parser_capability()):
                    observed = completion._observe(self.directory, state, self.frozen)
                self.assertNotEqual(observed["missing_slots"][0]["classification"], "repaired_yahoo_parser")

    def test_new_successful_cache_is_exactly_bound_to_original_query_provider_split(self):
        _, query = self.yahoo_parser_error()
        path, cached = self.parser_cache(query)
        original = path.read_bytes()
        with patch.object(completion, "_active_yahoo_parser", return_value=self.parser_capability()):
            observation = completion._observe(self.directory, {"supplement_series": []}, self.frozen)
        proof = observation["missing_slots"][0]["parser_repair_proof"]
        cache = proof["verified_cache"]
        self.assertTrue(cache["new_parser_success"])
        self.assertEqual(cache["key"], {"version": 1, "provider": "yahoo", "query": query, "k": 10})
        self.assertEqual(cache["sha256"], cached["sha256"])
        self.assertEqual(cache["hit_count"], 1)
        self.assertEqual(path.read_bytes(), original)

    def test_unknown_empty_or_mismatched_cache_is_not_repaired_evidence(self):
        _, query = self.yahoo_parser_error()
        path, cached = self.parser_cache(query, empty=True)
        with patch.object(completion, "_active_yahoo_parser", return_value=self.parser_capability()):
            observed = completion._observe(self.directory, {"supplement_series": []}, self.frozen)
        self.assertEqual(observed["missing_slots"][0]["classification"], "retrieval_parser_or_provider")
        cached["key"]["query"] = "A different query"
        write_json(path, cached)
        with patch.object(completion, "_active_yahoo_parser", return_value=self.parser_capability()):
            observed = completion._observe(self.directory, {"supplement_series": []}, self.frozen)
        self.assertNotEqual(observed["missing_slots"][0]["classification"], "repaired_yahoo_parser")

    def test_failed_parser_repair_allocation_is_not_retried_under_new_parser(self):
        _, query = self.yahoo_parser_error()
        self.parser_cache(query)
        nq = Path(json.loads((self.directory / "workers" / "nq__test.json").read_text())["attempts"][0]["manifest"])
        self.fail_call(nq, "direct")
        def child(command, attempt, *rest):
            self.launch(command, attempt, *rest)
            if "std_rag" in attempt["methods"]:
                self.fail_call(Path(attempt["manifest"]), "std_rag")
                return 1
            return 0
        with patch.object(completion, "_active_yahoo_parser", return_value=self.parser_capability()):
            self.assertEqual(self.run_campaign(launcher=child)[0], 2)
        self.assertEqual(len(self.f.commands), 2)
        self.assertEqual(len(self.state()["supplement_series"]), 1)
        self.assertEqual(self.state()["missing_slots"][0]["classification"], "manual_after_one_off_retry")

    def test_capability_requires_active_versions_and_actual_fixture_verification(self):
        from experiments.search_o1_api import web_retrieval
        capability = self.parser_capability()
        with patch.object(web_retrieval, "yahoo_parser_capability", return_value=capability, create=True):
            self.assertEqual(completion._active_yahoo_parser(), capability)
        for field, value in (("verified", False), ("search_policy", completion.LEGACY_YAHOO_POLICY),
                             ("extractor_version", "an-unverified-extractor"), ("fixture_sha256", "")):
            with self.subTest(field=field):
                invalid = {**capability, field: value}
                with patch.object(web_retrieval, "yahoo_parser_capability", return_value=invalid, create=True):
                    self.assertIsNone(completion._active_yahoo_parser())

    def test_local_parser_selfcheck_without_query_specific_live_success_never_bills(self):
        self.yahoo_parser_error()
        with patch.object(completion, "_active_yahoo_parser", return_value=self.parser_capability()):
            self.assertEqual(self.run_campaign()[0], 2)
        self.assertFalse(self.f.commands)
        self.assertEqual(self.state()["missing_slots"][0]["classification"], "retrieval_parser_or_provider")

    def test_positive_legacy_query_cache_is_reused_without_claiming_parser_fix(self):
        _, query = self.capped_yahoo_parser_error()
        self.parser_cache(query, applied=False)
        from experiments.search_o1_api import web_retrieval
        with patch.object(web_retrieval.WebRetriever, "search", side_effect=AssertionError("Existing cache requires no retrieval-only recheck")), \
             patch.object(completion, "_active_yahoo_parser", return_value=None):
            self.assertEqual(self.run_campaign()[0], 0)
        self.assertEqual(len(self.f.commands), 1)
        wave = self.state()["supplement_series"][0]
        slot = json.loads(Path(wave["slots_file"]).read_text())[0]
        self.assertEqual(slot["classification"], "query_cache_now_available")
        self.assertIsNone(slot["parser_repair_proof"])
        self.assertFalse(slot["query_cache_proof"]["verified_cache"]["new_parser_success"])

    def test_query_cache_allows_prepublication_v3_error_but_not_postpublication_failure(self):
        manifest, query = self.capped_yahoo_parser_error()
        third = self.f.save_attempt(self.main_args, "hotpotqa", "dev_0", ["std_rag"], "main-third-parser", ["std_rag"])
        self.stamp(third)
        (third.parent / "std_rag" / "calls.jsonl").write_text("")
        _, cached = self.parser_cache(query, applied=False)
        path = self.directory / "workers" / "hotpotqa__dev.json"
        worker = json.loads(path.read_text())
        worker["attempts"].append({"qid": "dev_0", "run_id": "main-third-parser", "methods": ["std_rag"],
                                   "status": "failed", "started_at": utc_now(), "finished_at": utc_now(), "manifest": str(third)})
        write_json(path, worker)
        original = [json.loads(line) for line in (manifest.parent / "std_rag" / "retrieval_calls.jsonl").read_text().splitlines()]
        for seconds, expected in ((-1, "query_cache_now_available"), (1, "manual_after_cache_available_attempt")):
            with self.subTest(seconds=seconds):
                records = json.loads(json.dumps(original))
                for record in records:
                    record.update(search_policy=completion.FIXED_YAHOO_POLICY,
                                  at=(datetime.fromisoformat(cached["created_at"]) + timedelta(seconds=seconds)).isoformat())
                (third.parent / "std_rag" / "retrieval_calls.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))
                observation = completion._observe(self.directory, {"supplement_series": []}, self.frozen)
                self.assertEqual(observation["missing_slots"][0]["classification"], expected)

    def test_terminal_capped_std_recheck_has_write_ahead_journal_and_no_llm(self):
        self.capped_yahoo_parser_error()
        from experiments.search_o1_api import web_retrieval
        calls = []
        def recheck(retriever, query, k):
            calls.append((query, k))
            entries = list((self.directory / "retrieval-rechecks").glob("*/attempt.json"))
            self.assertEqual(len(entries), 1)
            registered = json.loads(entries[0].read_text())
            self.assertEqual(registered["status"], "started")
            self.assertEqual(registered["llm_calls"], 0)
            self.parser_cache(query, applied=False)
            return [SimpleNamespace(context="A usable anonymous retrieved passage.")]
        with patch.object(web_retrieval.WebRetriever, "search", autospec=True, side_effect=recheck):
            self.assertEqual(self.run_campaign()[0], 0)
            self.assertEqual(self.run_campaign()[0], 0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(self.f.commands), 1)
        entry = json.loads(next((self.directory / "retrieval-rechecks").glob("*/attempt.json")).read_text())
        self.assertEqual(entry["status"], "returned_documents")
        self.assertIn("finished_at", entry)

    def test_empty_or_failed_recheck_remains_open_and_is_not_repeated_on_resume(self):
        self.capped_yahoo_parser_error()
        from experiments.search_o1_api import web_retrieval
        with patch.object(web_retrieval.WebRetriever, "search", return_value=[]) as request:
            self.assertEqual(self.run_campaign()[0], 2)
            self.assertEqual(self.run_campaign()[0], 2)
        self.assertEqual(request.call_count, 1)
        self.assertFalse(self.f.commands)
        entry = json.loads(next((self.directory / "retrieval-rechecks").glob("*/attempt.json")).read_text())
        self.assertEqual(entry["status"], "open_no_documents")

    def test_recheck_crash_does_not_repeat_unknown_network_work(self):
        self.capped_yahoo_parser_error()
        from experiments.search_o1_api import web_retrieval
        with patch.object(web_retrieval.WebRetriever, "search", side_effect=KeyboardInterrupt) as request:
            self.assertEqual(self.run_campaign()[0], 130)
            self.assertEqual(self.run_campaign()[0], 2)
        self.assertEqual(request.call_count, 1)
        self.assertFalse(self.f.commands)
        entry = json.loads(next((self.directory / "retrieval-rechecks").glob("*/attempt.json")).read_text())
        self.assertEqual(entry["status"], "unconfirmed_after_interruption")

    def test_recheck_fetch_failure_cannot_promote_query_only_cache_to_paid_retry(self):
        self.capped_yahoo_parser_error()
        from experiments.search_o1_api import web_retrieval
        def failed_fetch(retriever, query, k):
            self.parser_cache(query, applied=False)
            raise web_retrieval.SearchError("Page fetch failed.")
        with patch.object(web_retrieval.WebRetriever, "search", autospec=True, side_effect=failed_fetch) as request:
            self.assertEqual(self.run_campaign()[0], 2)
            self.assertEqual(self.run_campaign()[0], 2)
        self.assertEqual(request.call_count, 1)
        self.assertFalse(self.f.commands)
        self.assertEqual(self.state()["missing_slots"][0]["classification"], "manual_after_retrieval_recheck")

    def test_only_v3_failure_before_positive_cache_can_use_available_input_without_fix_claim(self):
        manifest, query = self.yahoo_parser_error(policy=completion.FIXED_YAHOO_POLICY)
        path = manifest.parent / "std_rag" / "retrieval_calls.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        for record in records:
            record["at"] = "2000-01-01T00:00:00+00:00"
        path.write_text("".join(json.dumps(record) + "\n" for record in records))
        self.parser_cache(query, applied=False)
        observed = completion._observe(self.directory, {"supplement_series": []}, self.frozen)
        self.assertEqual(observed["missing_slots"][0]["classification"], "query_cache_now_available")
        self.assertIsNone(observed["missing_slots"][0]["parser_repair_proof"])
        self.assertEqual(observed["missing_slots"][0]["query_cache_proof"]["failed_search_policy"], completion.FIXED_YAHOO_POLICY)

    def test_capped_v3_without_cache_gets_one_retrieval_only_recheck_and_no_model(self):
        self.capped_yahoo_parser_error()
        for path in self.f.runs.glob("hotpotqa/*/*/std_rag/retrieval_calls.jsonl"):
            records = [json.loads(line) for line in path.read_text().splitlines()]
            for record in records:
                record["search_policy"] = completion.FIXED_YAHOO_POLICY
            path.write_text("".join(json.dumps(record) + "\n" for record in records))
        from experiments.search_o1_api import web_retrieval
        with patch.object(web_retrieval.WebRetriever, "search", return_value=[]) as request:
            self.assertEqual(self.run_campaign()[0], 2)
            self.assertEqual(self.run_campaign()[0], 2)
        self.assertEqual(request.call_count, 1)
        self.assertFalse(self.f.commands)

    def test_new_positive_cache_is_a_distinct_unused_recovery_after_other_wave_made_no_progress(self):
        _, query = self.yahoo_parser_error()
        nq = Path(json.loads((self.directory / "workers" / "nq__test.json").read_text())["attempts"][0]["manifest"])
        self.fail_call(nq, "direct")
        def failure(command, attempt, *rest):
            self.launch(command, attempt, *rest)
            self.fail_call(Path(attempt["manifest"]), "direct")
            return 1
        self.assertEqual(self.run_campaign(launcher=failure)[0], 2)
        self.assertEqual(self.state()["status"], "stopped_no_progress")
        self.assertEqual(len(self.f.commands), 1)
        self.parser_cache(query, applied=False)
        self.assertEqual(self.run_campaign()[0], 2)
        self.assertEqual(len(self.f.commands), 2)
        second = self.f.commands[1]
        self.assertEqual(second[second.index("--methods") + 1], "std_rag")
        self.assertEqual(len(self.state()["supplement_series"]), 2)

    def test_empty_legacy_campaign_storage_is_migrated_after_identity_verification(self):
        self.prepare()
        state = completion._load_state(self.directory, self.frozen, self.output)
        state.pop("storage")
        state["status"] = "waiting_main"
        original_time = state["created_at"]
        write_json(self.directory / "campaign.json", state)
        migrated = completion._load_state(self.directory, self.frozen, self.output)
        self.assertEqual(migrated["storage"], self.frozen["storage"])
        self.assertEqual(migrated["created_at"], original_time)
        self.assertEqual(migrated["status"], "waiting_main")
        self.assertEqual(migrated["supplement_series"], [])
        self.assertEqual(self.state()["storage"], self.frozen["storage"])
        migrated["storage"] = {**migrated["storage"], "database": "a-consciously-changed-database"}
        write_json(self.directory / "campaign.json", migrated)
        with self.assertRaises(ValueError):
            completion._load_state(self.directory, self.frozen, self.output)

    def test_legacy_storage_binding_rejects_wrong_parent_even_without_waves(self):
        self.prepare()
        state = completion._load_state(self.directory, self.frozen, self.output)
        state.pop("storage")
        state["profile_sha256"] = "0" * 64
        write_json(self.directory / "campaign.json", state)
        with self.assertRaises(ValueError):
            completion._load_state(self.directory, self.frozen, self.output)
        self.assertNotIn("storage", self.state())


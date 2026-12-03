"""Recovery of an observed iterative query never substitutes a model trajectory."""

import json
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from experiments.search_o1_api import complete_series as completion, web_retrieval
from experiments.search_o1_api.prompting import END_SEARCH_QUERY
from experiments.search_o1_api.records import utc_now, write_json
from experiments.search_o1_api.tests import test_complete_series as fixtures


class TestIterativeRecovery(TestCase):
    def setUp(self):
        self.b = fixtures.TestCompletionSeries()
        self.b.setUp()
        self.addCleanup(self.b.doCleanups)
        self.queries = ["first anonymous creator query", "latest anonymous creator query"]

    def write_failure(self, manifest, method, query):
        saved = json.loads(manifest.read_text())
        saved["methods"][method].update(status="error", answer="", error="SearchError: yahoo search failed (sdk_empty_or_unparsed_response)")
        write_json(manifest, saved)
        folder = manifest.parent / method
        raw = "<think>Anonymous unfinished reasoning\n<|begin_search_query|>" + query
        call = {"ts": utc_now(), "qid": saved["benchmark"]["id"], "method": method,
                "role": "main", "turn": 1, "prompt": "Original main prompt", "stop": [END_SEARCH_QUERY, "<|im_end|>"],
                "response": {"text": raw, "finish_reason": "stop", "model": self.b.frozen["run_settings"]["model"], "dropped_params": [],
                             "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}}
        (folder / "calls.jsonl").write_text(json.dumps(call) + "\n")
        write_json(folder / "main_reasoner.json", {"method": method, "backend": "web", "status": "error", "turns": [
            {"turn": 1, "raw_output": raw, "output": raw + END_SEARCH_QUERY, "finish_reason": "stop", "request": {"query": query, "complete": True}}]})
        events = [{"at": utc_now(), "operation": "search_provider_attempt", "provider": "yahoo", "search_policy": completion.FIXED_YAHOO_POLICY,
                   "status": "error", "requested_k": 10, "query_sha256": web_retrieval._hash(query),
                   "diagnostics": {"reason": "sdk_empty_or_unparsed_response", "http_statuses": [200], "engine_result_counts": [0],
                                   "sdk_http_observer_available": True, "http_requests_observed": 1}},
                  {"at": utc_now(), "operation": "search", "provider": "yahoo", "search_policy": completion.FIXED_YAHOO_POLICY,
                   "status": "error", "query": query, "error": {"reason": "sdk_empty_or_unparsed_response"}}]
        (folder / "retrieval_calls.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))

    def prepare(self, method="search_o1"):
        self.method = method
        self.b.prepare([("hotpotqa", method)])
        path = self.b.directory / "workers" / "hotpotqa__dev.json"
        worker = json.loads(path.read_text())
        first = Path(worker["attempts"][0]["manifest"])
        second = self.b.f.save_attempt(self.b.main_args, "hotpotqa", "dev_0", [method], "main-second-iterative", [method])
        self.b.stamp(second)
        worker["attempts"].append({"qid": "dev_0", "run_id": "main-second-iterative", "methods": [method],
                                   "status": "failed", "started_at": utc_now(), "finished_at": utc_now(), "manifest": str(second)})
        write_json(path, worker)
        self.write_failure(first, method, self.queries[0])
        self.write_failure(second, method, self.queries[1])
        self.manifests = [first, second]

    def observe(self):
        observation = completion._observe(self.b.directory, {"supplement_series": []}, self.b.frozen)
        return next(slot for slot in observation["missing_slots"] if slot["method"] == self.method)

    def test_latest_model_query_cache_qualifies_one_full_fresh_generation(self):
        self.prepare()
        self.b.parser_cache(self.queries[1], applied=False)
        originals = [path.read_bytes() for path in self.manifests]
        slot = self.observe()
        self.assertEqual(slot["classification"], "iterative_query_cache_now_available")
        proof = slot["iterative_retrieval_proof"]
        self.assertEqual(proof["query"], self.queries[1])
        self.assertFalse(proof["forced_query"])
        self.assertFalse(proof["skipped_model_calls"])
        self.assertTrue(proof["trajectory_may_diverge"])
        self.assertEqual(self.b.run_campaign()[0], 0)
        self.assertEqual(len(self.b.f.commands), 1)
        command = self.b.f.commands[0]
        self.assertEqual(command[command.index("--methods") + 1], "search_o1")
        self.assertNotIn("--ablation-replay-from", command)
        self.assertNotIn(self.queries[1], command)
        self.assertEqual([path.read_bytes() for path in self.manifests], originals)

    def test_earlier_different_query_cache_does_not_unlock_latest_failed_trajectory(self):
        self.prepare()
        self.b.parser_cache(self.queries[0], applied=False)
        slot = self.observe()
        self.assertEqual(slot["classification"], "retrieval_parser_or_provider")
        candidate = slot["retrieval_recheck_candidate"]
        self.assertEqual(candidate["query_sha256"], web_retrieval._hash(self.queries[1]))
        self.assertNotEqual(candidate["query_sha256"], web_retrieval._hash(self.queries[0]))

    def test_recheck_uses_archived_model_query_once_instead_of_original_question(self):
        self.prepare()
        calls = []
        def recheck(retriever, query, k):
            calls.append(query)
            self.assertEqual(query, self.queries[1])
            self.assertNotEqual(query, self.b.f.records["hotpotqa"][0]["question"])
            self.b.parser_cache(query, applied=False)
            return [SimpleNamespace(context="Usable anonymous public information")]
        with patch.object(web_retrieval.WebRetriever, "search", autospec=True, side_effect=recheck):
            self.assertEqual(self.b.run_campaign()[0], 0)
            self.assertEqual(self.b.run_campaign()[0], 0)
        self.assertEqual(calls, [self.queries[1]])
        self.assertEqual(len(self.b.f.commands), 1)

    def test_unsuccessful_iterative_recheck_stays_open_without_model_or_second_web_call(self):
        self.prepare()
        with patch.object(web_retrieval.WebRetriever, "search", return_value=[]) as recheck:
            self.assertEqual(self.b.run_campaign()[0], 2)
            self.assertEqual(self.b.run_campaign()[0], 2)
        self.assertEqual(recheck.call_count, 1)
        self.assertFalse(self.b.f.commands)

    def test_call_trace_mismatch_blocks_cache_and_recheck(self):
        self.prepare()
        self.b.parser_cache(self.queries[1], applied=False)
        path = self.manifests[1].parent / self.method / "calls.jsonl"
        call = json.loads(path.read_text())
        call["response"]["text"] = "<|begin_search_query|>a different actual request"
        path.write_text(json.dumps(call) + "\n")
        slot = self.observe()
        self.assertIsNone(slot["iterative_retrieval_proof"])
        self.assertIsNone(slot["retrieval_recheck_candidate"])

    def test_missing_trace_and_nonfinal_output_are_not_retrieval_recovery(self):
        self.prepare()
        self.b.parser_cache(self.queries[1], applied=False)
        (self.manifests[1].parent / self.method / "main_reasoner.json").unlink()
        self.assertIsNone(self.observe()["retrieval_recheck_candidate"])
        self.assertIsNone(self.observe()["iterative_retrieval_proof"])
        manifest = self.manifests[1]
        saved = json.loads(manifest.read_text())
        saved["methods"][self.method].update(status="length", answer="", error=None)
        write_json(manifest, saved)
        slot = self.observe()
        self.assertEqual(slot["classification"], "budget_with_tool_errors")
        self.assertGreater(slot["budget_tool_diagnostics"]["failed_events"], 0)
        self.assertIsNone(slot["stochastic_proof"])
        self.assertIsNone(slot["retrieval_recheck_candidate"])
        self.assertIsNone(slot["iterative_retrieval_proof"])

    def test_raw_controller_supports_same_provenance_without_refiner_shortcut(self):
        self.prepare("search_o1_raw")
        self.b.parser_cache(self.queries[1], applied=False)
        slot = self.observe()
        self.assertEqual(slot["classification"], "iterative_query_cache_now_available")
        self.assertEqual(slot["iterative_retrieval_proof"]["method"], "search_o1_raw")

    def test_post_cache_failed_method_is_not_repeated(self):
        self.prepare()
        _, cached = self.b.parser_cache(self.queries[1], applied=False)
        path = self.manifests[1].parent / self.method / "retrieval_calls.jsonl"
        events = [json.loads(line) for line in path.read_text().splitlines()]
        for event in events:
            event["at"] = (datetime.fromisoformat(cached["created_at"]) + timedelta(seconds=1)).isoformat()
        path.write_text("".join(json.dumps(event) + "\n" for event in events))
        self.assertEqual(self.observe()["classification"], "manual_after_cache_available_attempt")

    def test_fresh_regeneration_can_diverge_and_fail_without_allocating_another_retry(self):
        self.prepare()
        self.b.parser_cache(self.queries[1], applied=False)
        def different_query(command, attempt, *rest):
            self.b.launch(command, attempt, *rest)
            self.write_failure(Path(attempt["manifest"]), self.method, "third newly generated query")
            return 1
        self.assertEqual(self.b.run_campaign(launcher=different_query)[0], 2)
        self.assertEqual(self.b.run_campaign(launcher=different_query)[0], 2)
        self.assertEqual(len(self.b.f.commands), 1)
        self.assertEqual(self.b.state()["missing_slots"][0]["classification"], "manual_after_one_off_retry")

    def test_valid_wrong_answer_is_never_repeated(self):
        self.prepare()
        saved = json.loads(self.manifests[1].read_text())
        saved["methods"][self.method].update(status="finished", answer="A wrong but valid answer", error=None)
        write_json(self.manifests[1], saved)
        self.assertEqual(self.b.run_campaign()[0], 0)
        self.assertFalse(self.b.f.commands)

    def test_multiple_turns_bind_latest_main_call_not_earlier_query_or_refiner(self):
        self.prepare()
        self.b.parser_cache(self.queries[1], applied=False)
        folder = self.manifests[1].parent / self.method
        last = json.loads((folder / "calls.jsonl").read_text())
        last["turn"] = 2
        earlier = json.loads(json.dumps(last))
        earlier["turn"] = 1
        earlier["response"]["text"] = "<|begin_search_query|>earlier successful turn" + END_SEARCH_QUERY
        refiner = json.loads(json.dumps(earlier))
        refiner["role"] = "refiner"
        refiner["response"]["text"] = "Anonymous refined information"
        (folder / "calls.jsonl").write_text("".join(json.dumps(call) + "\n" for call in (earlier, refiner, last)))
        trace = json.loads((folder / "main_reasoner.json").read_text())
        trace["turns"][-1]["turn"] = 2
        trace["turns"].insert(0, {"turn": 1, "raw_output": earlier["response"]["text"], "output": earlier["response"]["text"],
                                  "finish_reason": "stop", "request": {"query": "earlier successful turn", "complete": True}})
        write_json(folder / "main_reasoner.json", trace)
        slot = self.observe()
        self.assertEqual(slot["classification"], "iterative_query_cache_now_available")
        self.assertEqual(slot["iterative_retrieval_proof"]["source_turn"], 2)
        self.assertEqual(slot["iterative_retrieval_proof"]["query"], self.queries[1])

    def test_provider_error_before_model_request_cannot_be_used_as_current_failure(self):
        self.prepare()
        self.b.parser_cache(self.queries[1], applied=False)
        folder = self.manifests[1].parent / self.method
        events = [json.loads(line) for line in (folder / "retrieval_calls.jsonl").read_text().splitlines()]
        for event in events:
            event["at"] = "2000-01-01T00:00:00+00:00"
        (folder / "retrieval_calls.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
        slot = self.observe()
        self.assertIsNone(slot["iterative_retrieval_proof"])
        self.assertIsNone(slot["retrieval_recheck_candidate"])

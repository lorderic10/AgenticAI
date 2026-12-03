"""Verify the separate empty-D admission rule with local, synthetic Yahoo pages."""

import importlib.metadata
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiments.search_o1_api import empty_docs_eligibility as eligibility
from experiments.search_o1_api import web_retrieval as web
from experiments.search_o1_api.config import RunConfig
from experiments.search_o1_api.data import record_fingerprint
from experiments.search_o1_api.database import profile_fingerprint


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def module_page(label):
    items = "".join(
        f'<div class="paa-item"><div class="paa-ai-body">{label} {i}</div>'
        f'<div class="paa-scout-wrap"><a href="https://search.yahoo.com/scout/chat?i={i}">Scout</a></div></div>'
        for i in range(4)
    )
    return ('<html><body><form action="/search"><input name="p"></form>'
            '<div id="results" class="main-res"><main id="web" class="web-res">'
            '<ol class="searchCenterTop"><li><button>Options</button></li></ol>'
            '<ol class="searchCenterMiddle"><li><div class="genaipaa"><div class="paa-container paa-ai">'
            + items + '</div></div></li></ol></main></div></body></html>')


@unittest.skipUnless(importlib.util.find_spec("ddgs"), "The pinned Yahoo SDK is optional.")
class EmptyDocsEligibilityTests(unittest.TestCase):
    def setUp(self):
        if importlib.metadata.version("ddgs") != "9.16.1":
            self.skipTest("This evidence schema is verified with DDGS 9.16.1.")
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "runs"
        self.cache = Path(directory.name) / "cache"
        self.first = self.create_failure("test_1")

    def create_failure(self, qid):
        question = (qid + " Illustrative question? ") * 50
        record = {"dataset": "livecodebench", "split": "test", "id": qid, "question": question}
        config = RunConfig(dataset="livecodebench", split="test", run_id="attempt-1", paper_defaults=True,
                           retrieval_backend="web", web_provider="yahoo", top_k_docs=10,
                           web_timeout_s=1, web_cache_dir=str(self.cache))
        directory = self.root / "livecodebench" / qid / config.run_id
        method = directory / "std_rag"
        method.mkdir(parents=True)
        query = question[:500]
        retriever = web.WebRetriever(config, log_path=method / "retrieval_calls.jsonl")
        with patch("ddgs.http_client.HttpClient.request", return_value=SimpleNamespace(status_code=200, text=module_page(qid))) as http:
            with self.assertRaises(web.SearchError):
                retriever.search(query, 10)
            http.assert_called_once()
            self.assertEqual(http.call_args.kwargs["params"]["p"], query)
        write_json(directory / "record.json", record)
        failure = {"status": "error", "answer": "", "calls": 0,
                   "evaluation": {"outcome": "execution_error", "error_type": "SearchError"}}
        manifest = {"run_id": config.run_id, "started_at": "2026-01-01T10:00:00Z", "finished_at": "2026-01-01T10:01:00Z",
                    "benchmark": {"dataset": "livecodebench", "split": "test", "id": qid, "record_sha256": record_fingerprint(record)},
                    "sample_plan": {"sha256": "frozen-plan"}, "config": config.public_dict(), "methods": {"std_rag": failure}}
        write_json(directory / "manifest.json", manifest)
        write_json(method / "retrieval.json", {"dataset": "livecodebench", "split": "test", "qid": qid, "query": query,
                                              "top_k": 10, "backend": "web", "status": "error", "documents": []})
        (method / "calls.jsonl").touch()
        self.profile = profile_fingerprint(config)
        return directory / "manifest.json"

    def diagnose(self, manifest=None, **options):
        return eligibility.diagnose_empty_docs_eligibility(manifest or self.first, runs_root=self.root, cache_root=self.cache,
                **{"expected_profile_sha256": self.profile, "expected_sample_plan_sha256": "frozen-plan", **options})

    def test_own_response_and_shared_representative_are_distinguished(self):
        own = self.diagnose()
        self.assertTrue(own["eligible"], own)
        self.assertTrue(own["representative_same_response"])
        self.assertEqual(own["query_rule"], "first_500_characters")
        self.assertEqual(own["diagnostic_summary"]["declared_external_http_anchors"], 0)
        self.assertEqual(self.diagnose()["eligibility_uid"], own["eligibility_uid"])
        second = self.diagnose(self.create_failure("test_2"))
        self.assertTrue(second["eligible"], second)
        self.assertFalse(second["representative_same_response"])
        self.assertNotEqual(second["eligibility_uid"], own["eligibility_uid"])
        self.assertNotEqual(second["source_attempt_uid"], own["source_attempt_uid"])
        self.assertEqual(second["representative_data_sha256"], own["representative_data_sha256"])

    def test_incomplete_or_unbound_failures_are_rejected(self):
        method = self.first.parent / "std_rag"
        source = method / "retrieval_calls.jsonl"
        original = source.read_text()
        # A query hash, HTTP response or result count from another request cannot qualify a cell.
        cases = [
            ("search", ("query",), "rewritten query"),
            ("search_provider_attempt", ("requested_k",), 5),
            ("search_provider_attempt", ("query_sha256",), "another question"),
            ("search_provider_attempt", ("backend",), "another backend"),
            ("search_provider_attempt", ("diagnostics", "http_statuses"), [429]),
            ("search_provider_attempt", ("diagnostics", "engine_result_counts"), [2]),
            ("search_provider_attempt", ("diagnostics", "sdk_http_observer_available"), False),
            ("search_provider_attempt", ("diagnostics", "yahoo_dom_extraction", 0, "page_diagnostics", "challenge_form_count"), 1),
            ("search_provider_attempt", ("diagnostics", "yahoo_dom_extraction", 0, "page_diagnostics", "json_result_key_script_count"), 1),
            ("search_provider_attempt", ("diagnostics", "yahoo_dom_extraction", 0, "page_diagnostics", "iframe_count"), 1),
            ("search_provider_attempt", ("diagnostics", "yahoo_dom_extraction", 0, "page_diagnostics",
                                         "result_area_links", "external_http_anchor_count"), 1),
            ("search_provider_attempt", ("diagnostics", "yahoo_skeleton_capture"), []),
        ]
        for operation, keys, replacement in cases:
            with self.subTest(field=keys):
                rows = [json.loads(line) for line in original.splitlines()]
                data = next(row for row in rows if row["operation"] == operation)
                for key in keys[:-1]:
                    data = data[key]
                data[keys[-1]] = replacement
                source.write_text("".join(json.dumps(row) + "\n" for row in rows))
                self.assertFalse(self.diagnose()["eligible"])
        source.write_text(original)
        self.assertTrue(self.diagnose()["eligible"])
        self.assertFalse(self.diagnose(expected_profile_sha256="changed")["eligible"])
        self.assertFalse(self.diagnose(expected_sample_plan_sha256="changed")["eligible"])
        (method / "calls.jsonl").write_text('{"operation":"model_call"}\n')
        self.assertFalse(self.diagnose()["eligible"])
        (method / "calls.jsonl").unlink()
        self.assertFalse(self.diagnose()["eligible"])

    def test_snapshot_rehashed_after_collection_is_rejected(self):
        snapshot, = (self.cache / "diagnostics").glob("*.json")
        envelope = json.loads(snapshot.read_text())
        envelope["data"]["signals"]["interactive_without_href_outside_modules"] += 1
        envelope["sha256"] = web._hash(envelope["data"])
        write_json(snapshot, envelope)
        self.assertEqual(self.diagnose()["reasons"], ["representative_source_capture_mismatch"])

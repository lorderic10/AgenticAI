"""Slim retrieval metadata distinguishes read policy from cache-content provenance."""

import json
import sqlite3
import unittest

from experiments.search_o1_api.retrieval_observations import collect_web_observations, unknown_web_observations


class RetrievalObservationTests(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        self.addCleanup(self.conn.close)
        self.conn.execute("CREATE TABLE tool_events(attempt_id TEXT,source_path TEXT,payload_json TEXT)")

    def event(self, uid, **payload):
        payload.update(url="https://private.example/path",query="DO_NOT_PROJECT_QUERY",documents=[{"text":"DO_NOT_PROJECT_DOCUMENT"}])
        self.conn.execute("INSERT INTO tool_events VALUES (?,?,?)",(uid,"dataset/id/run/method/retrieval_calls.jsonl",json.dumps(payload)))

    def test_missing_and_old_events_leave_unobservable_provider_counts_unknown(self):
        self.assertEqual(collect_web_observations(self.conn),{})
        self.assertIsNone(unknown_web_observations()["provider_search_attempts_observed"])
        self.event("old",operation="search",status="ok",cache_hit=False)
        old = collect_web_observations(self.conn)["old"]
        self.assertIsNone(old["event_search_policies"])
        self.assertIsNone(old["provider_search_attempts_observed"])
        self.assertEqual(old["search_cache_misses_observed"],1)
        self.assertEqual(old["content_policy_unknown_events"],1)

    def test_new_reader_policy_does_not_replace_old_captured_content_policy(self):
        self.event("cache",operation="search",status="ok",cache_hit=True,search_policy="parser-v3",
                   captured_search_policy="parser-v1",captured_provider_attempts=[{"status":"error"},{"status":"ok"}])
        self.event("cache",operation="fetch",status="snippet_fallback",cache_hit=True,search_policy="parser-v3")
        value = collect_web_observations(self.conn)["cache"]
        self.assertEqual(value["event_search_policies"],["parser-v3"])
        self.assertEqual(value["provider_attempt_search_policies"],[])
        self.assertEqual(value["captured_content_search_policies"],["parser-v1"])
        self.assertEqual(value["provider_search_attempts_observed"],0)
        self.assertEqual(value["provider_search_errors_observed"],0)
        self.assertEqual(value["search_cache_hits_observed"],1)
        self.assertEqual(value["page_cache_hits_observed"],1)
        self.assertEqual(value["snippet_fallbacks_observed"],1)
        encoded = json.dumps(value)
        self.assertNotIn("https://",encoded)
        self.assertNotIn("DO_NOT_PROJECT",encoded)

    def test_live_provider_attempts_are_counted_without_cached_attempt_history(self):
        self.event("new",operation="search_provider_attempt",status="error",search_policy="parser-v3")
        self.event("new",operation="search_provider_attempt",status="ok",search_policy="parser-v3")
        self.event("new",operation="search",status="ok",cache_hit=False,search_policy="parser-v3",captured_search_policy="parser-v3")
        value = collect_web_observations(self.conn)["new"]
        self.assertEqual((value["provider_search_attempts_observed"],value["provider_search_errors_observed"]),(2,1))
        self.assertEqual(value["provider_attempt_search_policies"],["parser-v3"])
        self.assertEqual(value["captured_content_search_policies"],["parser-v3"])

    def test_legacy_cache_sentinel_is_unknown_not_a_proven_content_version(self):
        self.event("legacy-cache",operation="search_snippets",status="ok",cache_hit=True,
                   search_policy="parser-v3",captured_search_policy="legacy-single-attempt")
        value = collect_web_observations(self.conn)["legacy-cache"]
        self.assertIsNone(value["captured_content_search_policies"])
        self.assertEqual(value["content_policy_unknown_events"],1)

    def test_only_a_returned_page_batch_establishes_an_omission(self):
        marked = {"operation":"search", "page_selection_policy":"ranked-pages-or-labelled-snippets-v2"}
        self.event("affected", **marked, status="ok", results=[{"rank":2}], omitted_page_hits=[{"rank":1}])
        self.event("all_failed", **marked, status="error", results=[], omitted_page_hits=[{"rank":1}])
        self.event("complete", **marked, status="ok", results=[{"rank":1}], omitted_page_hits=[])
        self.event("legacy", operation="search", status="ok", results=[{"rank":2}])
        self.event("mixed_versions", **marked, status="ok", results=[{"rank":1}], omitted_page_hits=[])
        self.event("mixed_versions", operation="search", status="ok", results=[{"rank":2}])
        self.event("snippets", operation="search_snippets", status="ok", results=[{"rank":2}])
        values = collect_web_observations(self.conn)
        self.assertEqual({key:value["returned_batch_with_omitted_page_hits"] for key,value in values.items()},
                         {"affected":True, "all_failed":False, "complete":False, "legacy":None, "mixed_versions":None, "snippets":None})


if __name__ == "__main__":
    unittest.main()

"""Deterministic offline regression for the pinned SDK's lost late future.

Only the HTTP boundary and completion scheduling are mocked. Actual Yahoo
extraction, DDGS orchestration, normalization, aggregation and ranking run.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from experiments.search_o1_api import web_retrieval as web


URL = "https://www.example.org/fact"
HTML = (f'<html><div class="relsrch"><div class="Title"><h3><a href="{URL}">Ada</a></h3></div>'
        '<div class="Text">A safe fact.</div></div></html>')


@contextmanager
def late_http_response(html=HTML):
    """The engine completes after both finite SDK waits, during executor join."""
    release, returned = Event(), Event()
    waits = []

    def http_response(*args, **kwargs):
        if not release.wait(1):
            raise TimeoutError("Offline completion barrier was not released.")
        returned.set()
        return SimpleNamespace(status_code=200, text=html)

    def deadline_expired(futures, timeout=None, return_when=None):
        waits.append(timeout)
        if len(waits) == 2:
            release.set()
        return set(), set(futures)

    with patch("ddgs.http_client.HttpClient.request", side_effect=http_response) as http, \
            patch("ddgs.ddgs.wait", side_effect=deadline_expired):
        yield SimpleNamespace(http=http, waits=waits, returned=returned)
    release.set()


@unittest.skipUnless(importlib.util.find_spec("ddgs"), "Optional pinned DDGS is not installed")
class TestInstalledSDKLateResult(unittest.TestCase):
    def setUp(self):
        if importlib.metadata.version("ddgs") != "9.16.1":
            self.skipTest("This regression identifies the exact DDGS 9.16.1 implementation.")
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        cfg = SimpleNamespace(web_provider="yahoo", web_timeout_s=1,
                              web_cache_dir=str(self.root / "cache"), max_doc_chars=3000)
        self.retriever = web.WebRetriever(cfg, log_path=self.root / "retrieval.jsonl")

    def events(self):
        return [json.loads(line) for line in (self.root / "retrieval.jsonl").read_text().splitlines()]

    def test_upstream_sdk_loses_a_successfully_completed_late_engine_result(self):
        from ddgs.ddgs import DDGS
        from ddgs.exceptions import DDGSException
        with late_http_response() as scenario:
            with self.assertRaisesRegex(DDGSException, "No results found"):
                DDGS(timeout=1).text("Ada", backend="yahoo", max_results=3)
        self.assertTrue(scenario.returned.is_set())
        self.assertEqual(scenario.waits, [1, 1])
        self.assertEqual(scenario.http.call_count, 1)

    def test_recovers_actual_late_hits_with_unchanged_http_and_finite_sdk_timeouts(self):
        from ddgs.ddgs import DDGS
        sdk = DDGS(timeout=1)
        self.assertTrue(web._supports_sdk_late_result_recovery(sdk, "9.16.1"))
        # HttpClient construction is spied without creating a real transport.
        with late_http_response() as scenario, \
                patch.object(web, "_sdk_class", return_value=Mock(return_value=sdk)), \
                patch("ddgs.http_client.primp.Client") as transport, \
                patch.object(web.time, "sleep") as sleep:
            docs = self.retriever.search_snippets("Ada", 3)
        self.assertEqual([(doc.title, doc.url) for doc in docs], [("Ada", URL)])
        self.assertEqual(scenario.waits, [1, 1])
        self.assertEqual(sdk._timeout, 1)
        self.assertEqual(transport.call_args.kwargs["timeout"], 1)
        self.assertEqual(scenario.http.call_count, 1)
        self.assertEqual(scenario.http.call_args.kwargs["params"]["p"], "Ada")
        self.assertTrue(scenario.http.call_args.args[1].startswith("https://search.yahoo.com/search"))
        sleep.assert_not_called()
        attempt = self.events()[0]
        self.assertEqual(attempt["status"], "ok")
        self.assertEqual(attempt["http_statuses"], [200])
        recovery = attempt["sdk_late_result_recovery"][0]
        self.assertEqual(recovery["reason"], "completed_future_not_collected")
        self.assertEqual(recovery["additional_wait_s"], 0)
        self.assertEqual(recovery["sdk_timeout_s"], 1)
        self.assertEqual(recovery["sdk_search_source_sha256"], web.DDGS_LATE_RESULT_SOURCE_SHA256["search"])
        self.assertEqual(self.events()[-1]["captured_search_policy"], web.SEARCH_POLICY_VERSION)

    def test_late_http_200_without_hits_stays_an_error_and_is_not_cached(self):
        with late_http_response("<html>No matching structure.</html>") as scenario, patch.object(web.time, "sleep") as sleep:
            with self.assertRaises(web.SearchError) as raised:
                self.retriever.search_snippets("Ada", 3)
        self.assertEqual(raised.exception.reason, "sdk_empty_or_unparsed_response")
        self.assertEqual(scenario.waits, [1, 1])
        self.assertFalse((self.root / "cache").exists())
        self.assertNotIn("sdk_late_result_recovery", self.events()[0])
        sleep.assert_not_called()

    def test_hits_that_original_ranker_excludes_are_not_promoted_to_success(self):
        excluded = HTML.replace(URL, "https://en.wikipedia.org/wiki/Category:Science").replace(">Ada<", ">Category: Wikimedia<")
        with late_http_response(excluded), patch.object(web.time, "sleep") as sleep:
            with self.assertRaises(web.SearchError) as raised:
                self.retriever.search_snippets("Ada", 3)
        self.assertEqual(raised.exception.reason, "sdk_empty_or_unparsed_response")
        self.assertEqual(self.events()[0]["diagnostics"]["engine_result_counts"], [1])
        self.assertFalse((self.root / "cache").exists())
        sleep.assert_not_called()

    def test_other_version_or_code_does_not_activate_recovery(self):
        from ddgs.ddgs import DDGS
        sdk = DDGS(timeout=1)
        self.assertFalse(web._supports_sdk_late_result_recovery(sdk, "9.16.2"))
        with patch.object(web, "DDGS_LATE_RESULT_SOURCE_SHA256", {"search": "different"}):
            self.assertFalse(web._supports_sdk_late_result_recovery(sdk, "9.16.1"))
        sdk._search_sync = Mock()
        self.assertFalse(web._supports_sdk_late_result_recovery(sdk, "9.16.1"))
        with late_http_response(), patch.object(web.importlib.metadata, "version", return_value="9.16.2"):
            with self.assertRaises(web.SearchError):
                self.retriever.search_snippets("Ada", 3)
        self.assertNotIn("sdk_late_result_recovery", self.events()[0])

    def test_existing_http_failure_retry_keeps_observer_and_does_not_claim_late_recovery(self):
        responses = [SimpleNamespace(status_code=503, text="Unavailable"), SimpleNamespace(status_code=200, text=HTML)]
        with patch("ddgs.http_client.HttpClient.request", side_effect=responses) as http, patch.object(web.time, "sleep") as sleep:
            self.assertEqual(self.retriever.search_snippets("Ada", 3)[0].url, URL)
        self.assertEqual(http.call_count, 2)
        sleep.assert_called_once_with(1)
        first, second = self.events()[:2]
        self.assertTrue(first["diagnostics"]["sdk_http_observer_available"])
        self.assertTrue(second["sdk_http_observer_available"])
        self.assertEqual(first["diagnostics"]["http_statuses"], [503])
        self.assertEqual(second["http_statuses"], [200])
        self.assertNotIn("sdk_late_result_recovery", first)
        self.assertNotIn("sdk_late_result_recovery", second)

    def test_cached_recovered_snapshot_replays_without_any_search_or_wait(self):
        with late_http_response():
            first = self.retriever.search_snippets("Ada", 3)
        with patch.object(web, "_sdk_class") as sdk, patch.object(web.time, "sleep") as sleep:
            self.assertEqual(self.retriever.search_snippets("Ada", 3), first)
        sdk.assert_not_called()
        sleep.assert_not_called()
        replay = self.events()[-1]
        self.assertTrue(replay["cache_hit"])
        self.assertEqual(len(replay["captured_provider_attempts"][0]["sdk_late_result_recovery"]), 1)


if __name__ == "__main__":
    unittest.main()

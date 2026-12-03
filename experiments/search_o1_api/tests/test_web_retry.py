"""Offline provider failures, retry limits and content-free SDK diagnostics."""

from __future__ import annotations

import importlib.util
import json
import socket
import ssl
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from experiments.search_o1_api import web_retrieval as web


URL = "https://www.example.org/fact"
RESULT = {"url": URL, "title": "Fact page", "body": "A safe fact."}
SECRET = "DO-NOT-LOG-REQUEST-OR-RESPONSE-SECRETS"


class DDGSException(Exception):
    pass


class DNSError(Exception):
    pass


class ScriptedSDK:
    """Model the actual SDK's non-200 -> None -> generic no-results path."""

    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []
        client = SimpleNamespace(request=self._request)
        self.engine = SimpleNamespace(name="yahoo", http_client=client)
        self.engine.search = self._engine_search

    def _request(self, *args, **kwargs):
        result = next(self.responses)
        if isinstance(result, Exception):
            raise result
        return result

    def _engine_search(self, *args, **kwargs):
        response = self.engine.http_client.request("GET", "https://search.yahoo.com/search", headers={"Authorization": SECRET})
        return response.results if response.status_code == 200 else None

    def _get_engines(self, category, backend):
        return [self.engine]

    def text(self, query, **kwargs):
        self.calls.append((query, kwargs))
        try:
            results = self._get_engines("text", kwargs["backend"])[0].search(query)
        except Exception as exc:
            # DDGS stores engine errors inside the generic exception's args.
            raise DDGSException(exc) from None
        if not results:
            raise DDGSException("No results found.")
        return results


def response(status=200, *, results=None, retry_after=None):
    return SimpleNamespace(status_code=status, results=[RESULT] if results is None else results,
                           text=SECRET, headers={"Authorization": SECRET, **({"Retry-After": retry_after} if retry_after else {})})


class TestSearchRetries(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cfg = SimpleNamespace(web_provider="yahoo", web_timeout_s=7,
                                   web_cache_dir=str(self.root / "cache"), max_doc_chars=3000)
        self.retriever = web.WebRetriever(self.cfg, log_path=self.root / "retrieval.jsonl")

    def events(self):
        return [json.loads(line) for line in (self.root / "retrieval.jsonl").read_text().splitlines()]

    def sdk_search(self, responses):
        sdk = ScriptedSDK(responses)
        factory = Mock(return_value=sdk)
        return sdk, factory, patch.object(web, "_sdk_class", return_value=factory)

    def test_hidden_http_503_is_retried_with_identical_query_and_backend(self):
        sdk, factory, patched = self.sdk_search([response(503), response()])
        with patched, patch.object(web.time, "sleep") as sleep:
            documents = self.retriever.search_snippets("unchanged query", 3)
        self.assertEqual(documents[0].url, URL)
        factory.assert_called_once_with(timeout=7.0)
        self.assertEqual(sdk.calls, [("unchanged query", {"max_results": 3, "backend": "yahoo"})] * 2)
        sleep.assert_called_once_with(1.0)
        attempts = [row for row in self.events() if row["operation"] == "search_provider_attempt"]
        self.assertEqual(attempts[0]["diagnostics"]["http_statuses"], [503])
        self.assertTrue(attempts[0]["retry_scheduled"])
        self.assertEqual(self.events()[-1]["captured_search_policy"], web.SEARCH_POLICY_VERSION)
        contents = "\n".join(path.read_text() for path in self.root.rglob("*.json*"))
        self.assertNotIn(SECRET, contents)
        self.assertNotIn("headers", json.dumps(attempts))

    def test_access_denied_is_not_retried_or_cached_as_empty_success(self):
        sdk, _, patched = self.sdk_search([response(403)])
        with patched, patch.object(web.time, "sleep") as sleep:
            with self.assertRaises(web.SearchError) as raised:
                self.retriever.search_snippets("blocked", 3)
        self.assertEqual(raised.exception.reason, "http_access_or_request_rejected")
        self.assertEqual(len(sdk.calls), 1)
        sleep.assert_not_called()
        self.assertFalse(list((self.root / "cache").rglob("*.json")))
        self.assertEqual(self.events()[-1]["error"]["search_attempts"], 1)

    def test_http_200_without_parsed_hits_remains_an_explicit_ambiguous_failure(self):
        sdk, _, patched = self.sdk_search([response(results=[])])
        with patched, patch.object(web.time, "sleep") as sleep:
            with self.assertRaises(web.SearchError) as raised:
                self.retriever.search_snippets("possibly empty or changed markup", 3)
        self.assertEqual(raised.exception.reason, "sdk_empty_or_unparsed_response")
        self.assertEqual(self.events()[0]["diagnostics"]["engine_result_counts"], [0])
        self.assertFalse((self.root / "cache").exists())
        sleep.assert_not_called()

    def test_generic_sdk_empty_message_without_http_evidence_is_not_assumed_empty(self):
        sdk = Mock()
        sdk.text.side_effect = DDGSException("No results found.")
        with patch.object(web, "_sdk_class", return_value=Mock(return_value=sdk)):
            with self.assertRaises(web.SearchError) as raised:
                self.retriever.search_snippets("query", 3)
        self.assertEqual(raised.exception.reason, "sdk_empty_or_unparsed_response")
        self.assertFalse((self.root / "cache").exists())

    def test_timeout_retry_budget_is_bounded_and_exception_messages_are_not_logged(self):
        sdk, _, patched = self.sdk_search([TimeoutError(SECRET)] * 3)
        with patched, patch.object(web.time, "sleep") as sleep:
            with self.assertRaises(web.SearchError) as raised:
                self.retriever.search_snippets("query", 3)
        self.assertEqual(raised.exception.reason, "timeout")
        self.assertEqual(raised.exception.search_attempts, 3)
        self.assertEqual(len(sdk.calls), 3)
        self.assertEqual([call.args for call in sleep.call_args_list], [(1.0,), (2.0,)])
        self.assertNotIn(SECRET, (self.root / "retrieval.jsonl").read_text())
        self.assertNotIn(SECRET, str(raised.exception))
        self.assertFalse((self.root / "cache").exists())

    def test_retry_after_is_respected_within_bound_and_aborts_above_bound(self):
        sdk, _, patched = self.sdk_search([response(429, retry_after="3"), response()])
        with patched, patch.object(web.time, "sleep") as sleep:
            self.retriever.search_snippets("short wait", 3)
        sleep.assert_called_once_with(3.0)
        sdk, _, patched = self.sdk_search([response(429, retry_after="120")])
        with patched, patch.object(web.time, "sleep") as sleep:
            with self.assertRaises(web.SearchError):
                self.retriever.search_snippets("long wait", 3)
        sleep.assert_not_called()
        attempt = [row for row in self.events() if row["operation"] == "search_provider_attempt"][-1]
        self.assertEqual(attempt["diagnostics"]["retry_skipped_reason"], "server_backoff_exceeds_bound")
        self.assertEqual(len(sdk.calls), 1)

    def test_tls_and_nontransient_dns_errors_are_not_retried(self):
        for error in (ssl.SSLCertVerificationError(SECRET), socket.gaierror(socket.EAI_NONAME, SECRET)):
            sdk, _, patched = self.sdk_search([error])
            with patched, patch.object(web.time, "sleep") as sleep:
                with self.assertRaises(web.SearchError):
                    self.retriever.search_snippets(type(error).__name__, 3)
            self.assertEqual(len(sdk.calls), 1)
            sleep.assert_not_called()

    def test_temporary_dns_error_can_recover(self):
        sdk, _, patched = self.sdk_search([socket.gaierror(socket.EAI_AGAIN, SECRET), response()])
        with patched, patch.object(web.time, "sleep"):
            self.assertEqual(len(self.retriever.search_snippets("query", 3)), 1)
        self.assertEqual(len(sdk.calls), 2)

    def test_rnet_dns_error_without_temporary_evidence_is_classified_without_retry(self):
        sdk, _, patched = self.sdk_search([DNSError(SECRET)])
        with patched, patch.object(web.time, "sleep") as sleep:
            with self.assertRaises(web.SearchError) as raised:
                self.retriever.search_snippets("query", 3)
        self.assertEqual(raised.exception.reason, "dns_failure")
        self.assertIn("DNSError", self.events()[0]["diagnostics"]["exception_types"])
        self.assertEqual(len(sdk.calls), 1)
        sleep.assert_not_called()
        self.assertNotIn(SECRET, (self.root / "retrieval.jsonl").read_text())

    def test_cache_replay_retains_historical_attempts_and_never_retries(self):
        _, _, patched = self.sdk_search([response(503), response()])
        with patched, patch.object(web.time, "sleep"):
            first = self.retriever.search_snippets("query", 3)
        self.cfg.web_cache_only = True
        replay = web.WebRetriever(self.cfg, log_path=self.root / "replay.jsonl")
        with patch.object(web, "_sdk_class") as sdk, patch.object(web, "_download") as network, patch.object(web.time, "sleep") as sleep:
            self.assertEqual(replay.search_snippets("query", 3), first)
        sdk.assert_not_called()
        network.assert_not_called()
        sleep.assert_not_called()
        records = [json.loads(line) for line in (self.root / "replay.jsonl").read_text().splitlines()]
        self.assertEqual(len(records), 1)
        self.assertEqual(len(records[0]["captured_provider_attempts"]), 2)
        self.assertTrue(records[0]["cache_hit"])

    def test_true_brave_empty_response_is_cached_without_retry(self):
        self.cfg.web_provider = "brave"
        retriever = web.WebRetriever(self.cfg, log_path=self.root / "retrieval.jsonl")
        payload = {"body": b'{"web":{"results":[]}}'}
        with patch.object(web, "_brave_key", return_value=SECRET), patch.object(web, "_download", return_value=payload) as network, patch.object(web.time, "sleep") as sleep:
            self.assertEqual(retriever.search("no hits", 3), [])
        network.assert_called_once()
        sleep.assert_not_called()
        self.assertEqual(self.events()[-1]["status"], "no_results")
        self.assertEqual(len(list((self.root / "cache" / "queries").glob("*.json"))), 1)

    def test_brave_transient_status_retries_but_invalid_payload_does_not(self):
        self.cfg.web_provider = "brave"
        retriever = web.WebRetriever(self.cfg, log_path=self.root / "retrieval.jsonl")
        payload = {"body": json.dumps({"web": {"results": [RESULT]}}).encode()}
        with patch.object(web, "_brave_key", return_value=SECRET), patch.object(web, "_download", side_effect=[web.HTTPFailure(503), payload]) as network, patch.object(web.time, "sleep"):
            self.assertEqual(len(retriever.search_snippets("query", 3)), 1)
        self.assertEqual(network.call_count, 2)
        with patch.object(web, "_brave_key", return_value=SECRET), patch.object(web, "_download", return_value={"body": SECRET.encode()}) as network, patch.object(web.time, "sleep") as sleep:
            with self.assertRaises(web.SearchError):
                retriever.search_snippets("invalid response", 3)
        network.assert_called_once()
        sleep.assert_not_called()
        self.assertNotIn(SECRET, (self.root / "retrieval.jsonl").read_text())

    def test_no_retry_after_a_transient_failure_changes_to_access_denied(self):
        sdk, _, patched = self.sdk_search([response(503), response(403)])
        with patched, patch.object(web.time, "sleep") as sleep:
            with self.assertRaises(web.SearchError) as raised:
                self.retriever.search_snippets("query", 3)
        self.assertEqual(len(sdk.calls), 2)
        self.assertEqual(raised.exception.reason, "http_access_or_request_rejected")
        sleep.assert_called_once_with(1.0)

    def test_unexpected_sdk_backend_is_rejected_before_it_can_request_anything(self):
        sdk, _, patched = self.sdk_search([response()])
        sdk.engine.name = "duckduckgo"
        with patched, patch.object(sdk.engine.http_client, "request") as network, patch.object(web.time, "sleep") as sleep:
            with self.assertRaises(web.SearchError) as raised:
                self.retriever.search_snippets("query", 3)
        self.assertEqual(raised.exception.reason, "unexpected_backend")
        network.assert_not_called()
        sleep.assert_not_called()

    def test_successful_explicit_empty_sdk_return_is_distinct_from_sdk_exception(self):
        sdk = Mock()
        sdk.text.return_value = []
        with patch.object(web, "_sdk_class", return_value=Mock(return_value=sdk)), patch.object(web.time, "sleep") as sleep:
            self.assertEqual(self.retriever.search_snippets("query", 3), [])
        sleep.assert_not_called()
        self.assertEqual(self.events()[-1]["status"], "no_results")
        self.assertEqual(len(list((self.root / "cache" / "queries").glob("*.json"))), 1)

    def test_download_retains_only_safe_retry_after_for_http_failure(self):
        connection = Mock()
        connection.getresponse.return_value = Mock(status=429)
        connection.getresponse.return_value.getheader.side_effect = lambda name: "120" if name == "Retry-After" else SECRET
        with patch.object(web, "_addresses", return_value=["93.184.216.34"]), patch.object(web, "_connection", return_value=connection):
            with self.assertRaises(web.HTTPFailure) as raised:
                web._download(URL, timeout=1)
        self.assertEqual(raised.exception.retry_after_s, 120.0)
        self.assertNotIn(SECRET, str(raised.exception))


@unittest.skipUnless(importlib.util.find_spec("ddgs"), "Optional ddgs is not installed")
class TestInstalledDDGSOffline(unittest.TestCase):
    """The real pinned SDK is exercised with its HTTP boundary mocked offline."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        cfg = SimpleNamespace(web_provider="yahoo", web_timeout_s=1,
                              web_cache_dir=str(self.root / "cache"), max_doc_chars=3000)
        self.retriever = web.WebRetriever(cfg, log_path=self.root / "retrieval.jsonl")

    def test_real_sdk_recovers_from_hidden_non_200_without_changing_result_extraction(self):
        html = (f'<html><div class="relsrch"><div class="Title"><h3><a href="{URL}">Ada</a></h3></div>'
                '<div class="Text">A safe fact.</div></div></html>')
        responses = [SimpleNamespace(status_code=503, text=SECRET), SimpleNamespace(status_code=200, text=html)]
        with patch("ddgs.http_client.HttpClient.request", side_effect=responses) as http, patch.object(web.time, "sleep") as sleep:
            docs = self.retriever.search_snippets("Ada", 3)
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].title, "Ada")
        self.assertEqual(docs[0].url, URL)
        self.assertEqual(http.call_count, 2)
        sleep.assert_called_once_with(1.0)
        self.assertNotIn(SECRET, (self.root / "retrieval.jsonl").read_text())

    def test_real_sdk_http_200_with_zero_extracted_results_is_not_frozen_as_success(self):
        with patch("ddgs.http_client.HttpClient.request", return_value=SimpleNamespace(status_code=200, text="<html>No matching structure.</html>")) as http, patch.object(web.time, "sleep") as sleep:
            with self.assertRaises(web.SearchError) as raised:
                self.retriever.search_snippets("query", 3)
        self.assertEqual(raised.exception.reason, "sdk_empty_or_unparsed_response")
        http.assert_called_once()
        sleep.assert_not_called()
        self.assertFalse((self.root / "cache").exists())


if __name__ == "__main__":
    unittest.main()

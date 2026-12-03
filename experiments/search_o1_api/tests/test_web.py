"""Offline tests for real retrieval semantics, reproducible caches and URL limits."""

from __future__ import annotations

import io
import errno
import importlib.machinery
import json
import socket
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from experiments.search_o1_api.data import Document
from experiments.search_o1_api.retrieval import BM25Retriever
from experiments.search_o1_api import web_retrieval as web


URL = "https://www.example.org/article"
HTML = b"""<html><head><title>Article title</title><style>hidden CSS</style></head>
<body><nav>menu noise</nav><article><h1>Ada Lovelace</h1><p>Ada wrote an algorithm
for the Analytical Engine.</p><script>hidden script</script></article>
<footer>footer noise</footer></body></html>"""


def page(body=HTML, *, url=URL, content_type="text/html; charset=utf-8"):
    return {"body": body, "url": url, "content_type": content_type, "status": 200}


def mock_sdk(instance, *, provider="duckduckgo", registered=True, disabled=False):
    """Model ddgs.engines.ENGINES[category][name] -> engine class."""
    module = types.ModuleType("ddgs")
    module.__path__ = []
    module.__spec__ = importlib.machinery.ModuleSpec("ddgs", loader=None, is_package=True)
    module.DDGS = Mock(return_value=instance)
    engines = types.ModuleType("ddgs.engines")
    engine = type("FakeTextEngine", (), {"name": provider, "category": "text", "disabled": disabled})
    engines.ENGINES = {"text": {provider: engine} if registered else {}}
    return {"ddgs": module, "ddgs.engines": engines}


class FakeResponse:
    def __init__(self, body=b"", status=200, headers=None):
        self.status = status
        self.headers = headers or {}
        self.body = io.BytesIO(body)

    def getheader(self, name):
        return next((v for k, v in self.headers.items() if k.lower() == name.lower()), None)

    def read1(self, size):
        return self.body.read(size)


class TestWebRetriever(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cfg = SimpleNamespace(retrieval_backend="web", web_provider="duckduckgo",
                                   web_api_key_env="FAKE_BRAVE_KEY", web_timeout_s=7,
                                   web_cache_dir=str(self.root / "cache"), max_doc_chars=3000)
        self.retriever = self.make_retriever()

    def make_retriever(self, name="retrieval_calls.jsonl"):
        return web.WebRetriever(self.cfg, log_path=self.root / name)

    def events(self, name="retrieval_calls.jsonl"):
        return [json.loads(line) for line in (self.root / name).read_text().splitlines()]

    def results(self, snippet="A useful search snippet."):
        return ([{"title": "Search title", "href": URL, "body": snippet}], {"test_provider": True})

    def test_constructor_does_not_contact_provider_or_read_keys(self):
        self.cfg.web_provider = "brave"
        with patch.object(web, "_download") as fetch, patch.object(web, "_brave_key") as key:
            self.make_retriever()
        fetch.assert_not_called()
        key.assert_not_called()
        self.assertFalse((self.root / "cache").exists())

    def test_second_worker_reuses_first_committed_snapshot(self):
        first = self.retriever._write_cache("pages", {"url": "https://example.org"}, {"text": "first"})
        other = self.make_retriever()._write_cache("pages", {"url": "https://example.org"}, {"text": "second"})
        self.assertEqual(other, first)
        self.assertEqual(self.retriever._read_cache("pages", {"url": "https://example.org"}), first)

    def test_snippets_are_separate_from_page_fetch(self):
        with patch.object(self.retriever, "_provider_search", return_value=self.results()) as provider, patch.object(web, "_download") as fetch:
            docs = self.retriever.search_snippets("Ada", 3)
        provider.assert_called_once_with("Ada", 3)
        fetch.assert_not_called()
        self.assertEqual(docs[0].context, "")
        self.assertEqual(docs[0].text, docs[0].snippet)
        self.assertFalse(docs[0].gold)
        self.assertEqual(docs[0].rank, 1)

    def test_search_fetches_extracts_and_keeps_identity(self):
        with patch.object(self.retriever, "_provider_search", return_value=self.results()), patch.object(web, "_download", return_value=page()):
            docs = self.retriever.search("Ada", 1)
            fetched = self.retriever.fetch(URL)
        self.assertIn("Analytical Engine", docs[0].context)
        for noise in ["hidden CSS", "menu noise", "hidden script", "footer noise"]:
            self.assertNotIn(noise, docs[0].context)
        self.assertEqual((docs[0].doc_id, docs[0].rank), (fetched.doc_id, fetched.rank))
        self.assertTrue(all(not doc.gold for doc in docs))
        self.assertEqual([e["operation"] for e in self.events()], ["fetch", "search", "fetch"])

    def test_new_method_reuses_query_and_page_cache_without_network(self):
        with patch.object(self.retriever, "_provider_search", return_value=self.results()), patch.object(web, "_download", return_value=page()):
            first = self.retriever.search("Ada", 1)[0]
        self.cfg.max_doc_chars = 24
        other = self.make_retriever("other.jsonl")
        with patch.object(other, "_provider_search", side_effect=AssertionError("No search allowed")), patch.object(web, "_download", side_effect=AssertionError("No fetch allowed")):
            second = other.search("Ada", 1)[0]
        self.assertEqual(first.doc_id, second.doc_id)
        self.assertEqual(second.context, first.context[:24])
        self.assertTrue(all(e["cache_hit"] for e in self.events("other.jsonl")))
        for p in (self.root / "cache").rglob("*.json"):
            record = json.loads(p.read_text())
            self.assertIn("created_at", record)
            self.assertEqual(record["sha256"], web._hash(record["data"]))

    def test_fetch_error_preserves_snippet_and_never_logs_exception_secrets(self):
        with patch.object(self.retriever, "_provider_search", return_value=self.results()), patch.object(web, "_download", side_effect=TimeoutError("DO-NOT-LOG-SECRET")):
            doc = self.retriever.search("Ada", 1)[0]
        self.assertIn("Snippet fallback", doc.context)
        self.assertIn("A useful search snippet", doc.context)
        event = self.events()[0]
        self.assertEqual(event["status"], "snippet_fallback")
        self.assertEqual(event["error"]["type"], "TimeoutError")
        self.assertEqual(event["retained_snippet"], "A useful search snippet.")
        self.assertNotIn("DO-NOT-LOG-SECRET", (self.root / "retrieval_calls.jsonl").read_text())
        with patch.object(web, "_download", side_effect=AssertionError("Failure is frozen")):
            self.assertEqual(self.retriever.fetch(URL).context, doc.context)

    def test_empty_html_is_a_failed_page_not_an_empty_document(self):
        with patch.object(web, "_download", return_value=page(b"<html><script>js()</script></html>")):
            with self.assertRaises(web.FetchError):
                self.retriever.fetch(URL)
        self.assertEqual(self.events()[-1]["status"], "error")
        self.assertEqual(self.events()[-1]["source_error"]["reason"], "empty_page_text")

    def test_unavailable_page_does_not_discard_other_ranks_or_refill_from_lower_hits(self):
        hits = [{"href": f"{URL}/{i}", "title": str(i), "body": "Evidence." if i == 1 else ""}
                for i in range(1, 5)]
        self.cfg.paper_defaults = True
        live = self.make_retriever()
        pages = [web.HTTPFailure(412), web.HTTPFailure(403), page(url=hits[2]["href"])]
        with patch.object(live, "_provider_search", return_value=(hits, {})) as provider, \
                patch.object(web, "_download", side_effect=pages) as download:
            docs = live.search("Ada", 3)
        provider.assert_called_once_with("Ada", 10)
        self.assertEqual([call.args[0] for call in download.call_args_list], [hit["href"] for hit in hits[:3]])
        self.assertEqual([doc.rank for doc in docs], [1, 3])
        self.assertTrue(docs[0].context.startswith("[Snippet fallback] Evidence."))
        self.assertIn("Analytical Engine", docs[1].context)
        fetch_1, fetch_2, fetch_3, result = self.events()
        self.assertEqual([e["status"] for e in (fetch_1, fetch_2, fetch_3, result)],
                         ["snippet_fallback", "error", "ok", "ok"])
        self.assertEqual(result["page_selection_policy"], web.PAGE_SELECTION_POLICY)
        self.assertEqual([item["rank"] for item in result["results"]], [1, 3])
        self.assertEqual([item["context_sha256"] for item in result["results"]], [web._hash(d.context) for d in docs])
        self.assertEqual(result["omitted_page_hits"], [{
            "rank": 2, "url": hits[1]["href"], "doc_id": "web-" + web._hash(hits[1]["href"])[:20],
            "reason": "no_page_or_snippet", "source_error": {"type": "HTTPFailure", "http_status": 403},
            "page_cache_sha256": fetch_2["cache_sha256"]}])
        self.cfg.web_cache_only = True
        replay = self.make_retriever("replay.jsonl")
        with patch.object(replay, "_provider_search") as provider, patch.object(web, "_download") as download:
            self.assertEqual(replay.search("Ada", 3), docs)
            with self.assertRaises(web.PageEvidenceUnavailable):
                replay.fetch(hits[1]["href"])
        provider.assert_not_called()
        download.assert_not_called()
        self.assertTrue(all(e["cache_hit"] for e in self.events("replay.jsonl")))
        self.assertEqual(self.events("replay.jsonl")[3]["omitted_page_hits"], result["omitted_page_hits"])

    def test_ranked_hits_without_any_usable_evidence_remain_an_explicit_failure(self):
        hits = [{"href": URL, "body": ""}, {"href": URL + "/blank", "body": ""}]
        with patch.object(self.retriever, "_provider_search", return_value=(hits, {})), \
                patch.object(web, "_download", side_effect=[web.HTTPFailure(404), page(b"<html></html>")]):
            with self.assertRaises(web.SearchError) as error:
                self.retriever.search("Ada", 2)
        self.assertEqual(error.exception.reason, "no_usable_page_evidence")
        result = self.events()[-1]
        self.assertEqual((result["status"], result["results"]), ("error", []))
        self.assertEqual([hit["rank"] for hit in result["omitted_page_hits"]], [1, 2])
        self.assertEqual(result["omitted_page_hits"][1]["source_error"]["reason"], "empty_page_text")

    def test_proxy_authentication_and_missing_replay_inputs_abort_the_whole_search(self):
        hits = [{"href": URL, "body": ""}, {"href": URL + "/second", "body": "A snippet."}]
        with patch.object(self.retriever, "_provider_search", return_value=(hits, {})), \
                patch.object(web, "_download", side_effect=[page(), web.HTTPFailure(407)]):
            with self.assertRaises(web.SearchError):
                self.retriever.search("Ada", 2)
        first, second, result = self.events()
        self.assertEqual(first["status"], "ok")
        self.assertEqual(second["source_error"]["http_status"], 407)
        self.assertEqual((result["status"], result["omitted_page_hits"], result["results"]), ("error", [], []))
        Path(second["cache_path"]).unlink()
        self.cfg.web_cache_only = True
        replay = self.make_retriever("replay.jsonl")
        with patch.object(web, "_download") as download, self.assertRaises(web.CacheMissError):
            replay.search("Ada", 2)
        download.assert_not_called()
        self.assertEqual(self.events("replay.jsonl")[-1]["omitted_page_hits"], [])

    def test_provider_failure_raises_and_is_not_cached_as_empty_success(self):
        with patch.object(self.retriever, "_provider_search", side_effect=RuntimeError("DO-NOT-LOG-SECRET")):
            with self.assertRaises(web.SearchError) as raised:
                self.retriever.search_snippets("Ada", 1)
        self.assertNotIn("DO-NOT-LOG-SECRET", str(raised.exception))
        self.assertEqual(self.events()[0]["status"], "error")
        self.assertFalse(list((self.root / "cache").rglob("*.json")))

    def test_legitimate_no_results_is_explicit(self):
        with patch.object(self.retriever, "_provider_search", return_value=([], {})):
            self.assertEqual(self.retriever.search("nothing", 1), [])
        self.assertEqual(self.events()[0]["status"], "no_results")

    def test_zero_k_never_calls_provider(self):
        with patch.object(self.retriever, "_provider_search") as provider:
            self.assertEqual(self.retriever.search("Ada", 0), [])
        provider.assert_not_called()

    def test_search_filters_unsafe_urls_and_deduplicates_fragments(self):
        raw = [{"url": "http://127.0.0.1/private", "title": "unsafe"},
               {"url": URL + "#one", "title": "one", "description": "public"},
               {"url": URL + "#two", "title": "two", "description": "duplicate"}]
        with patch.object(self.retriever, "_provider_search", return_value=(raw, {})):
            docs = self.retriever.search_snippets("query", 3)
        self.assertEqual([d.url for d in docs], [URL])
        self.assertEqual(self.events()[0]["rejected_count"], 1)

    def test_raw_provider_metadata_redacts_credentials(self):
        raw = [{"url": URL, "title": "Ada", "description": "Fact", "api_key": "RAW-SECRET"},
               {"url": "https://user:URL-SECRET@www.example.org/", "title": "Rejected"}]
        with patch.object(self.retriever, "_provider_search", return_value=(raw, {})):
            self.retriever.search_snippets("query", 3)
        content = "\n".join(p.read_text() for p in self.root.rglob("*.json*"))
        self.assertNotIn("RAW-SECRET", content)
        self.assertNotIn("URL-SECRET", content)

    def test_failed_standalone_fetch_logs_public_url_without_empty_document(self):
        with patch.object(web, "_download", side_effect=TimeoutError("not logged")):
            with self.assertRaises(web.FetchError):
                self.retriever.fetch(URL)
        self.assertEqual(self.events()[-1]["url"], URL)

    def test_bare_page_download_oserror_records_only_structured_diagnostics(self):
        private = "secret-host-and-filename"
        failure = OSError(errno.ENETUNREACH, private, private)
        failure.__cause__ = socket.gaierror(socket.EAI_AGAIN, private)
        connection = Mock()
        connection.request.side_effect = failure
        with patch.object(web, "_addresses", return_value=["93.184.216.34"]), \
                patch.object(web, "_connection", return_value=connection), self.assertRaises(web.FetchError):
            self.retriever.fetch(URL)
        event = self.events()[-1]
        expected = {"type": "OSError", "os_errno": "ENETUNREACH", "cause_type": "gaierror"}
        self.assertEqual(event["source_error"], expected)
        self.assertEqual(json.loads(Path(event["cache_path"]).read_text())["data"]["error"], expected)
        self.assertNotIn(private, "".join(p.read_text() for p in self.root.rglob("*") if p.is_file()))
        with patch.object(web, "_download") as fetch, self.assertRaises(web.FetchError):
            self.retriever.fetch(URL)
        fetch.assert_not_called()
        self.assertEqual(self.events()[-1]["source_error"], expected)

    def test_oserror_without_known_errno_or_explicit_cause_stays_unclassified(self):
        for i, failure in enumerate((OSError("private"), OSError(999999, "private"),
                                     socket.gaierror(socket.EAI_NONAME, "private"), web.ssl.SSLError(1, "private"))):
            failure.__context__ = PermissionError("private")
            with self.subTest(kind=type(failure).__name__), patch.object(web, "_download", side_effect=failure), \
                    self.assertRaises(web.FetchError):
                self.retriever.fetch(f"{URL}/{i}")
            self.assertEqual(self.events()[-1]["source_error"], {"type": type(failure).__name__})
        with patch.object(web, "_download", return_value=page()), \
                patch.object(web, "_extract", side_effect=OSError(errno.ENETUNREACH, "private")), \
                self.assertRaises(web.FetchError):
            self.retriever.fetch(URL)
        self.assertEqual(self.events()[-1]["source_error"], {"type": "OSError"})

    def test_modified_cache_is_not_silently_accepted_or_refreshed(self):
        with patch.object(self.retriever, "_provider_search", return_value=self.results()):
            self.retriever.search_snippets("Ada", 1)
        cache = next((self.root / "cache" / "queries").glob("*.json"))
        data = json.loads(cache.read_text())
        data["data"]["hits"][0]["snippet"] = "changed"
        cache.write_text(json.dumps(data))
        with patch.object(self.retriever, "_provider_search") as provider:
            with self.assertRaises(web.SearchError):
                self.retriever.search_snippets("Ada", 1)
        provider.assert_not_called()

    def test_brave_request_and_cache_never_store_api_key(self):
        self.cfg.web_provider = "brave"
        retriever = self.make_retriever()
        payload = {"web": {"results": [{"url": URL, "title": "Ada", "description": "Useful fact"}]}}
        with patch.dict("os.environ", {"FAKE_BRAVE_KEY": "ONLY-FOR-TEST-SECRET"}), patch.object(web, "_download", return_value=page(json.dumps(payload).encode(), content_type="application/json")) as download:
            docs = retriever.search_snippets("Ada", 40)
        args, kwargs = download.call_args
        self.assertTrue(args[0].startswith(web.BRAVE_ENDPOINT))
        self.assertIn("count=20", args[0])
        self.assertEqual(kwargs["headers"]["X-Subscription-Token"], "ONLY-FOR-TEST-SECRET")
        self.assertFalse(kwargs["redirects"])
        self.assertEqual(docs[0].snippet, "Useful fact")
        self.assertEqual(self.events()[-1]["effective_k"], 20)
        for p in self.root.rglob("*.json*"):
            self.assertNotIn("ONLY-FOR-TEST-SECRET", p.read_text())

    def test_brave_error_response_is_not_zero_results(self):
        self.cfg.web_provider = "brave"
        with patch.object(web, "_brave_key", return_value="fake"), patch.object(web, "_download", return_value=page(b'{"error":{"code":"QUOTA_LIMITED"}}')):
            with self.assertRaises(web.SearchError):
                self.make_retriever().search_snippets("query", 1)

    def test_ddgs_is_lazy_and_uses_only_requested_search_backend(self):
        instance = Mock()
        instance.text.return_value = self.results()[0]
        modules = mock_sdk(instance)
        with patch.dict(sys.modules, modules), patch.object(web.importlib.metadata, "version", return_value="9.16.1"):
            self.retriever.search_snippets("Ada", 3)
        modules["ddgs"].DDGS.assert_called_once_with(timeout=7.0)
        instance.text.assert_called_once_with("Ada", max_results=3, backend="duckduckgo")
        event = self.events()[0]
        self.assertEqual((event["provider"], event["backend"], event["library"]),
                         ("duckduckgo", "duckduckgo", "ddgs"))

    def test_yahoo_uses_explicit_registered_engine_without_a_key(self):
        self.cfg.web_provider = "yahoo"
        instance = Mock()
        instance.text.return_value = self.results()[0]
        modules = mock_sdk(instance, provider="yahoo")
        with patch.dict(sys.modules, modules), patch.object(web.importlib.metadata, "version", return_value="9.16.1"), patch.object(web, "_brave_key") as key:
            retriever = self.make_retriever()
            web.WebRetriever.validate_config(self.cfg)
            docs = retriever.search_snippets("Ada", 2)
        self.assertEqual(len(docs), 1)
        modules["ddgs"].DDGS.assert_called_once_with(timeout=7.0)
        instance.text.assert_called_once_with("Ada", max_results=2, backend="yahoo")
        key.assert_not_called()
        event = self.events()[0]
        self.assertEqual((event["provider"], event["backend"], event["library"], event["library_version"]),
                         ("yahoo", "yahoo", "ddgs", "9.16.1"))

    def test_missing_or_disabled_sdk_engine_never_reaches_sdk_auto_fallback(self):
        for provider in ("yahoo", "duckduckgo"):
            for registered, disabled in ((False, False), (True, True)):
                with self.subTest(provider=provider, registered=registered, disabled=disabled):
                    self.cfg.web_provider = provider
                    instance = Mock()
                    modules = mock_sdk(instance, provider=provider, registered=registered, disabled=disabled)
                    with patch.dict(sys.modules, modules):
                        with self.assertRaisesRegex(web.SearchError, "fallback is refused"):
                            web.WebRetriever.validate_config(self.cfg)
                        with self.assertRaisesRegex(web.SearchError, "fallback is refused"):
                            self.make_retriever().search_snippets("Ada", 2)
                    modules["ddgs"].DDGS.assert_not_called()
                    instance.text.assert_not_called()

    def test_unknown_provider_is_rejected_instead_of_falling_through_to_brave(self):
        self.cfg.web_provider = "bing"
        with patch.object(web, "_brave_key") as key:
            with self.assertRaises(ValueError):
                self.make_retriever()
            self.retriever.provider = "bing"
            with self.assertRaises(web.SearchError):
                self.retriever.search_snippets("Ada", 1)
        key.assert_not_called()

    def test_local_preflight_does_not_search_or_create_cache(self):
        with patch.object(web.importlib.util, "find_spec", return_value=None), patch.object(web, "_download") as download:
            with self.assertRaises(web.SearchError):
                web.WebRetriever.validate_config(self.cfg)
        download.assert_not_called()
        self.assertFalse((self.root / "cache").exists())
        self.cfg.web_provider = "brave"
        with patch.dict("os.environ", {}, clear=True), patch("dotenv.load_dotenv"):
            with self.assertRaisesRegex(web.SearchError, "FAKE_BRAVE_KEY"):
                web.WebRetriever.validate_config(self.cfg)

    def test_cache_only_preflight_needs_no_sdk_or_api_key(self):
        self.cfg.web_cache_only = True
        with patch.object(web.importlib.util, "find_spec") as find_spec, patch.object(web, "_sdk_class") as sdk, patch.object(web, "_brave_key") as key:
            for provider in ("yahoo", "duckduckgo", "brave"):
                self.cfg.web_provider = provider
                web.WebRetriever.validate_config(self.cfg)
        find_spec.assert_not_called()
        sdk.assert_not_called()
        key.assert_not_called()
        self.cfg.web_provider = "unknown"
        with self.assertRaises(ValueError):
            web.WebRetriever.validate_config(self.cfg)

    def test_cache_only_query_miss_is_explicit_and_never_contacts_network(self):
        self.cfg.web_cache_only = True
        replay = self.make_retriever()
        with patch.object(replay, "_provider_search") as provider, patch.object(web, "_download") as download:
            with self.assertRaisesRegex(web.CacheMissError, r"cache miss \(queries\)"):
                replay.search_snippets("not captured", 3)
        provider.assert_not_called()
        download.assert_not_called()
        self.assertFalse((self.root / "cache").exists())
        self.assertEqual(self.events()[-1]["error"]["cache_kind"], "queries")
        self.assertEqual(self.events()[-1]["status"], "error")

    def test_cache_only_page_miss_cannot_become_a_snippet_fallback(self):
        with patch.object(self.retriever, "_provider_search", return_value=self.results()):
            self.retriever.search_snippets("Ada", 1)
        self.cfg.web_cache_only = True
        replay = self.make_retriever("replay.jsonl")
        with patch.object(replay, "_provider_search") as provider, patch.object(web, "_download") as download:
            with self.assertRaisesRegex(web.CacheMissError, r"cache miss \(pages\)"):
                replay.search("Ada", 1)
        provider.assert_not_called()
        download.assert_not_called()
        self.assertFalse((self.root / "cache" / "pages").exists())
        self.assertEqual([e["status"] for e in self.events("replay.jsonl")], ["error", "error"])

    def test_cache_only_reuses_legacy_query_and_page_records(self):
        with patch.object(self.retriever, "_provider_search", return_value=self.results()), patch.object(web, "_download", return_value=page()):
            first = self.retriever.search("Ada", 1)
        before = {p: p.read_bytes() for p in (self.root / "cache").rglob("*.json")}
        self.cfg.web_cache_only = True
        replay = self.make_retriever("replay.jsonl")
        with patch.object(replay, "_provider_search") as provider, patch.object(web, "_download") as download:
            self.assertEqual(replay.search("Ada", 1), first)
        provider.assert_not_called()
        download.assert_not_called()
        self.assertEqual(before, {p: p.read_bytes() for p in (self.root / "cache").rglob("*.json")})
        self.assertTrue(all(e["cache_hit"] and e["web_cache_only"] for e in self.events("replay.jsonl")))

    def test_cache_only_preserves_captured_empty_results_and_labelled_failures(self):
        with patch.object(self.retriever, "_provider_search", return_value=([], {})):
            self.retriever.search_snippets("empty", 1)
        with patch.object(self.retriever, "_provider_search", return_value=self.results()), patch.object(web, "_download", side_effect=TimeoutError()):
            failed_page = self.retriever.search("Ada", 1)
        self.cfg.web_cache_only = True
        replay = self.make_retriever("replay.jsonl")
        with patch.object(replay, "_provider_search") as provider, patch.object(web, "_download") as download:
            self.assertEqual(replay.search("empty", 1), [])
            self.assertEqual(replay.search("Ada", 1), failed_page)
        provider.assert_not_called()
        download.assert_not_called()
        self.assertEqual(self.events("replay.jsonl")[0]["status"], "no_results")
        self.assertEqual(self.events("replay.jsonl")[1]["status"], "snippet_fallback")

    def test_paper_mode_shares_top_ten_capture_but_exposes_only_requested_hits(self):
        self.cfg.paper_defaults = True
        first = self.make_retriever()
        raw = [{"url": f"{URL}/{i}", "title": f"Result {i}", "description": f"Snippet {i}"}
               for i in range(10)]
        with patch.object(first, "_provider_search", return_value=(raw, {})) as provider:
            three = first.search_snippets("shared", 3)
        provider.assert_called_once_with("shared", 10)
        self.cfg.web_cache_only = True
        second = self.make_retriever("replay.jsonl")
        with patch.object(second, "_provider_search") as provider, patch.object(web, "_download") as download:
            ten = second.search_snippets("shared", 10)
            one = second.search_snippets("shared", 1)
        provider.assert_not_called()
        download.assert_not_called()
        self.assertEqual(three, ten[:3])
        self.assertEqual(one, ten[:1])
        self.assertEqual(len(ten), 10)
        self.assertEqual(len(list((self.root / "cache" / "queries").glob("*.json"))), 1)
        self.assertEqual((self.events()[0]["effective_k"], self.events()[0]["cache_request_k"]), (3, 10))

    def test_paper_mode_does_not_relabel_a_short_legacy_capture_as_top_ten(self):
        with patch.object(self.retriever, "_provider_search", return_value=self.results()):
            self.retriever.search_snippets("Ada", 3)
        self.cfg.paper_defaults = True
        self.cfg.web_cache_only = True
        replay = self.make_retriever("replay.jsonl")
        with patch.object(replay, "_provider_search") as provider:
            with self.assertRaises(web.CacheMissError):
                replay.search_snippets("Ada", 3)
        provider.assert_not_called()

    def test_paper_explicit_fetch_uses_eight_thousand_chars_and_same_page_cache(self):
        self.cfg.paper_defaults = True
        retriever = self.make_retriever()
        source = "Useful page text. " * 700
        with patch.object(web, "_download", return_value=page(source.encode(), content_type="text/plain")):
            full = retriever.fetch(URL)
        self.assertEqual(full.context, source[:8000])
        self.cfg.paper_defaults = False
        self.cfg.web_cache_only = True
        ordinary = self.make_retriever("ordinary.jsonl")
        with patch.object(web, "_download") as download:
            self.assertEqual(ordinary.fetch(URL).context, source[:3000])
        download.assert_not_called()

    def test_paper_automatic_search_uses_snippet_window_not_explicit_fetch_prefix(self):
        self.cfg.paper_defaults = True
        self.cfg.max_doc_chars = 80
        retriever = self.make_retriever()
        snippet = "Ada designed the Analytical Engine algorithm."
        source = "Unrelated background. " * 220 + snippet + " More unrelated background." * 200
        with patch.object(retriever, "_provider_search", return_value=self.results(snippet)), patch.object(web, "_download", return_value=page(source.encode(), content_type="text/plain")):
            automatic = retriever.search("Ada", 1)[0]
            explicit = retriever.fetch(URL)
        at = source.index(snippet)
        self.assertEqual(automatic.context, source[at - 80:at + len(snippet) + 80])
        self.assertEqual(explicit.context, source[:8000])
        self.assertNotIn(snippet, explicit.context[:80])
        self.assertEqual(self.events()[1]["results"][0]["context_mode"], "snippet_window")

    def test_paper_window_prefix_fallback_and_source_bound_are_explicit(self):
        source = "Completely unrelated text. " * 400
        self.assertEqual(web._snippet_window(source, "missing fact", 100), (source[:200], False))
        later = " Special matching fact."
        text, matched = web._snippet_window(source[:8000] + later, later, 5000)
        self.assertFalse(matched)
        self.assertEqual(text, source[:8000])
        self.assertNotIn(later, text)

    def test_paper_search_retains_failed_page_label_instead_of_windowing_the_snippet(self):
        self.cfg.paper_defaults = True
        retriever = self.make_retriever()
        with patch.object(retriever, "_provider_search", return_value=self.results()), patch.object(web, "_download", side_effect=TimeoutError()):
            doc = retriever.search("Ada", 1)[0]
        self.assertTrue(doc.context.startswith("[Snippet fallback] "))
        self.assertEqual(self.events()[-1]["results"][0]["context_mode"], "snippet_fallback")


class TestBoundedPublicHTTP(unittest.TestCase):
    def test_unicode_urls_are_encoded_and_fragments_do_not_change_identity(self):
        self.assertEqual(web.canonical_url("https://WWW.EXAMPLE.org/café?q=é#part"),
                         "https://www.example.org/caf%C3%A9?q=%C3%A9")

    def test_internal_and_non_web_urls_are_rejected_before_dns(self):
        urls = ["file:///etc/passwd", "ftp://public.example.org/file", "http://127.0.0.1/",
                "http://10.1.2.3/", "http://169.254.169.254/latest/", "http://[::1]/",
                "http://[::ffff:127.0.0.1]/", "http://224.0.0.1/", "http://localhost/",
                "http://server.internal/", "https://user:secret@www.example.org/",
                "https://www.example.org/\r\nInjected: secret"]
        with patch.object(web.socket, "getaddrinfo") as dns:
            for url in urls:
                with self.subTest(url=url), self.assertRaises(web.UnsafeURLError):
                    web._download(url, timeout=1)
        dns.assert_not_called()

    def test_hostname_resolving_to_private_ip_is_not_contacted(self):
        answer = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))]
        with patch.object(web.socket, "getaddrinfo", return_value=answer), patch.object(web, "_connection") as connect:
            with self.assertRaises(web.UnsafeURLError):
                web._download(URL, timeout=1)
        connect.assert_not_called()

    def test_private_redirect_is_blocked_before_second_connection(self):
        connection = Mock()
        connection.getresponse.return_value = FakeResponse(status=302, headers={"Location": "http://127.0.0.1/"})
        with patch.object(web, "_addresses", return_value=["93.184.216.34"]), patch.object(web, "_connection", return_value=connection) as connect:
            with self.assertRaises(web.UnsafeURLError):
                web._download(URL, timeout=1)
        self.assertEqual(connect.call_count, 1)
        connection.close.assert_called_once()

    def test_public_redirect_is_resolved_and_recorded(self):
        first, second = Mock(), Mock()
        first.getresponse.return_value = FakeResponse(status=302, headers={"Location": "/new"})
        second.getresponse.return_value = FakeResponse(b"Useful text", headers={"Content-Type": "text/plain"})
        with patch.object(web, "_addresses", return_value=["93.184.216.34"]) as resolve, patch.object(web, "_connection", side_effect=[first, second]):
            result = web._download(URL, timeout=1)
        self.assertEqual(result["url"], "https://www.example.org/new")
        self.assertEqual(result["body"], b"Useful text")
        self.assertEqual(resolve.call_count, 2)

    def test_connection_pins_checked_ip_and_tls_uses_original_hostname(self):
        connection = web._PinnedHTTPS("www.example.org", 443, "93.184.216.34", 2)
        connection._context = Mock()
        with patch.object(web.socket, "create_connection") as create:
            connection.connect()
        create.assert_called_once_with(("93.184.216.34", 443), 2)
        connection._context.wrap_socket.assert_called_once_with(create.return_value, server_hostname="www.example.org")

    def test_oversized_stream_is_rejected_and_closed(self):
        connection = Mock()
        connection.getresponse.return_value = FakeResponse(b"x" * 33)
        with patch.object(web, "MAX_RESPONSE_BYTES", 32), patch.object(web, "_addresses", return_value=["93.184.216.34"]), patch.object(web, "_connection", return_value=connection):
            with self.assertRaises(web.FetchError):
                web._download(URL, timeout=1)
        connection.close.assert_called_once()


class TestPoolContract(unittest.TestCase):
    def test_snippet_search_then_fetch_keeps_full_pool_document(self):
        doc = Document(doc_id="pool-1", title="Ada", text="Full useful paragraph.",
                       url="benchmark://ada", snippet="A short snippet.",
                       context="Full useful paragraph.", gold=True)
        retriever = BM25Retriever([doc])
        snippet = retriever.search_snippets("Ada", 1)[0]
        self.assertEqual(snippet.context, "")
        self.assertNotIn("Full useful paragraph", snippet.text)
        self.assertEqual(retriever.fetch(doc.url).context, doc.context)
        self.assertEqual(retriever.fetch(doc.url).rank, snippet.rank)
        with self.assertRaises(KeyError):
            retriever.fetch("benchmark://missing")


if __name__ == "__main__":
    unittest.main()

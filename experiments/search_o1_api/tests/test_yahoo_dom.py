"""Offline regression for a verified Yahoo organic-result DOM variant."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiments.search_o1_api import web_retrieval as web


FIXTURE = Path(web.__file__).with_name("fixtures") / "yahoo_algo_v1.html"
FIRST = "https://www.freeflows.org/problem/gcf-increase-result"
SECOND = "https://homework.study.com/explanation/if-y-is-the-greatest-common-factor-of-6-432-and-132-what-is-y-plus-11.html"


@unittest.skipUnless(importlib.util.find_spec("ddgs"), "Optional pinned DDGS is not installed")
class YahooDOMTests(unittest.TestCase):
    def setUp(self):
        if importlib.metadata.version("ddgs") != "9.16.1":
            self.skipTest("This regression targets the audited pinned SDK.")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.fixture = FIXTURE.read_text()
        cfg = SimpleNamespace(web_provider="yahoo", web_timeout_s=1,
                              web_cache_dir=str(self.root / "cache"), max_doc_chars=3000)
        self.retriever = web.WebRetriever(cfg, log_path=self.root / "retrieval.jsonl")

    def events(self):
        return [json.loads(line) for line in (self.root / "retrieval.jsonl").read_text().splitlines()]

    def test_upstream_sdk_misses_the_observed_alternate_dom(self):
        from ddgs.ddgs import DDGS
        from ddgs.exceptions import DDGSException
        with patch("ddgs.http_client.HttpClient.request", return_value=SimpleNamespace(status_code=200, text=self.fixture)) as http:
            with self.assertRaisesRegex(DDGSException, "No results found"):
                DDGS(timeout=1).text("unchanged", backend="yahoo", max_results=10)
        http.assert_called_once()

    def test_real_sdk_adapter_parses_actual_nested_structure_and_marks_its_path(self):
        with patch("ddgs.http_client.HttpClient.request", return_value=SimpleNamespace(status_code=200, text=self.fixture)) as http:
            documents = self.retriever.search_snippets("unchanged", 10)
        http.assert_called_once()
        self.assertEqual(http.call_args.kwargs["params"]["p"], "unchanged")
        self.assertEqual([(doc.title, doc.url) for doc in documents], [("Freeflows", FIRST), ("Second result", SECOND)])
        self.assertNotIn("Second result", documents[0].snippet)
        self.assertNotIn("freeflows.org", documents[0].title)
        event = self.events()[0]
        self.assertEqual(event["search_policy"], "bounded-transient-yahoo-dom-v3")
        extraction = event["yahoo_dom_extraction"][0]
        self.assertEqual(extraction["extractor_version"], "yahoo-algo-v1")
        self.assertEqual(extraction["candidate_count"], 2)
        self.assertEqual(extraction["parsed_count"], 2)
        self.assertEqual(extraction["legacy_result_count"], 0)
        self.assertEqual(extraction["fixture_sha256"], web.YAHOO_FIXTURE_SHA256)
        self.assertEqual(extraction["html_sha256"], hashlib.sha256(self.fixture.encode()).hexdigest())
        self.assertEqual(extraction["known_class_counts"]["s-algo"], 2)
        self.assertTrue(extraction["applied"])

    def test_missing_outer_fields_never_borrow_fields_from_a_later_nested_result(self):
        from lxml import html
        for field in ("compTitle", "compText"):
            tree = html.fromstring(self.fixture)
            node = tree.xpath(".//*[contains(concat(' ',normalize-space(@class),' '),' " + field + " ')]")[0]
            node.getparent().remove(node)
            rows, meta = web._extract_yahoo_algo(html.tostring(tree, encoding="unicode"))
            self.assertEqual([(row["title"], row["href"]) for row in rows], [("Second result", SECOND)])
            self.assertEqual(meta["candidate_count"], 2)

    def test_class_tokens_and_complete_public_link_fields_are_required(self):
        for replacement in (
            self.fixture.replace("algo s-algo", "notalgo s-algo"),
            self.fixture.replace("s-title", "different-title"),
            self.fixture.replace("https://", "javascript:"),
            self.fixture.replace("https://", "https://user:password@"),
        ):
            self.assertEqual(web._extract_yahoo_algo(replacement)[0], [])
        self.assertEqual(web._extract_yahoo_algo("")[0], [])
        self.assertEqual(web._extract_yahoo_algo("<html>Unknown structure</html>")[0], [])

    def test_unknown_200_nohits_consent_or_captcha_remains_a_visible_error(self):
        for name, body in (
            ("empty", "<html>No results found</html>"),
            ("captcha", '<html><form id="captcha">Verify you are human</form></html>'),
            ("consent", "<html><title>Consent</title><form>Please agree</form></html>"),
        ):
            with patch("ddgs.http_client.HttpClient.request", return_value=SimpleNamespace(status_code=200, text=body)) as http:
                with self.assertRaises(web.SearchError) as raised:
                    self.retriever.search_snippets(name, 10)
            self.assertEqual(raised.exception.reason, "sdk_empty_or_unparsed_response")
            http.assert_called_once()
        self.assertFalse((self.root / "cache").exists())
        attempts = [event for event in self.events() if event["operation"] == "search_provider_attempt"]
        self.assertTrue(all(not row["diagnostics"]["yahoo_dom_extraction"][0]["applied"] for row in attempts))

    def test_classic_dom_is_left_to_the_original_sdk(self):
        classic = f'<html><div class="relsrch"><div class="Title"><h3><a href="{FIRST}">Original title</a></h3></div><div class="Text">Original snippet.</div></div></html>'
        with patch("ddgs.http_client.HttpClient.request", return_value=SimpleNamespace(status_code=200, text=classic)):
            documents = self.retriever.search_snippets("unchanged", 10)
        self.assertEqual(documents[0].title, "Original title")
        self.assertNotIn("yahoo_dom_extraction", self.events()[0])

    def test_original_sdk_post_filter_still_excludes_ad_redirects(self):
        body = self.fixture.replace(FIRST, "https://www.bing.com/aclick?ad=example")
        with patch("ddgs.http_client.HttpClient.request", return_value=SimpleNamespace(status_code=200, text=body)):
            documents = self.retriever.search_snippets("unchanged", 10)
        self.assertEqual([doc.url for doc in documents], [SECOND])

    def test_capability_is_a_real_selfcheck_and_unknown_sdk_or_engine_does_not_activate(self):
        capability = web.yahoo_parser_capability()
        self.assertTrue(capability["verified"])
        self.assertEqual(capability["fixture_sha256"], web.YAHOO_FIXTURE_SHA256)
        self.assertRegex(capability["implementation_sha256"], r"^[0-9a-f]{64}$")
        with patch.object(web, "_extract_yahoo_algo", return_value=([], {})):
            self.assertFalse(web.yahoo_parser_capability()["verified"])
        with patch.object(web, "YAHOO_ENGINE_SOURCE_SHA256", {"engine": "not the source hash"}):
            self.assertFalse(web.yahoo_parser_capability()["verified"])
            with patch("ddgs.http_client.HttpClient.request", return_value=SimpleNamespace(status_code=200, text=self.fixture)):
                with self.assertRaises(web.SearchError):
                    self.retriever.search_snippets("unchanged", 10)
        self.assertEqual(self.events()[0]["diagnostics"]["yahoo_dom_extraction"], [])

    def test_cache_replay_retains_new_extraction_provenance_without_network(self):
        with patch("ddgs.http_client.HttpClient.request", return_value=SimpleNamespace(status_code=200, text=self.fixture)):
            first = self.retriever.search_snippets("unchanged", 10)
        with patch.object(web, "_sdk_class") as sdk:
            self.assertEqual(self.retriever.search_snippets("unchanged", 10), first)
        sdk.assert_not_called()
        self.assertTrue(self.events()[-1]["cache_hit"])
        self.assertTrue(self.events()[-1]["captured_provider_attempts"][0]["yahoo_dom_extraction"][0]["applied"])

    def test_unknown_serp_diagnostics_are_structural_and_do_not_leak_text_values_or_urls(self):
        body = '''<html><body><form action="https://search.yahoo.com/search"><input name="p" value="SECRET-QUERY"><input name="token" value="SECRET-TOKEN"></form><main id="web"><h3><a href="https://example.org/SECRET-PATH?token=SECRET">SECRET-TITLE</a></h3></main><script type="application/json">{"results":[],"token":"SECRET-SCRIPT"}</script></body></html>'''
        rows, meta = web._extract_yahoo_algo(body)
        self.assertEqual(rows, [])
        diag = meta["page_diagnostics"]
        self.assertEqual(diag["classification"], "unclassified_hints_only")
        self.assertEqual(diag["yahoo_search_form_count"], 1)
        self.assertEqual(diag["query_input_count"], 1)
        self.assertTrue(diag["serp_frame_markers"]["web"])
        self.assertEqual(diag["external_linked_h2_h3_count"], 1)
        self.assertEqual(diag["json_result_key_script_count"], 1)
        self.assertNotIn("SECRET", json.dumps(meta))
        self.assertNotIn("https://", json.dumps(meta))

    def test_nohits_with_search_frame_is_only_a_hint_and_still_not_cached_as_empty(self):
        body = '<html><body><form action="/search"><input name="p" value="example"></form><main id="web"><div class="compNoResults">We did not find results for this query.</div></main></body></html>'
        with patch("ddgs.http_client.HttpClient.request", return_value=SimpleNamespace(status_code=200, text=body)):
            with self.assertRaises(web.SearchError):
                self.retriever.search_snippets("unchanged", 10)
        diag = self.events()[0]["diagnostics"]["yahoo_dom_extraction"][0]["page_diagnostics"]
        self.assertEqual(diag["text_indicators"]["no_results_en"], 1)
        self.assertEqual(diag["no_results_container_count"], 1)
        self.assertEqual(diag["yahoo_search_form_count"], 1)
        self.assertFalse(list((self.root / "cache/queries").glob("*.json")))

    def test_challenge_consent_and_service_indicators_are_separate_from_result_frames(self):
        body = '<html><body><form action="https://guce.yahoo.com/consent">Before you continue</form><form action="https://search.yahoo.com/captcha">Verify you are human</form><iframe src="https://example.org/recaptcha?secret=SECRET"></iframe><p>Service unavailable. Try again later.</p><footer>Accept all cookies</footer></body></html>'
        rows, meta = web._extract_yahoo_algo(body)
        self.assertEqual(rows, [])
        diag = meta["page_diagnostics"]
        self.assertEqual(diag["consent_form_count"], 1)
        self.assertEqual(diag["challenge_form_count"], 1)
        self.assertEqual(diag["challenge_resource_count"], 1)
        self.assertEqual(diag["text_indicators"]["challenge"], 1)
        self.assertEqual(diag["text_indicators"]["consent"], 1)  # Footer boilerplate is excluded.
        self.assertEqual(diag["text_indicators"]["service_error"], 2)
        self.assertNotIn("SECRET", json.dumps(diag))

    def test_optional_diagnostics_never_change_valid_extraction_on_internal_error(self):
        with patch.object(web, "_yahoo_page_diagnostics", side_effect=AttributeError("SECRET")):
            rows, meta = web._extract_yahoo_algo(self.fixture)
        self.assertEqual(len(rows), 2)
        self.assertEqual(meta["page_diagnostics"]["classification"], "diagnostics_unavailable")
        self.assertNotIn("SECRET", json.dumps(meta))

    def test_ui_banner_excludes_query_links_hidden_copy_and_result_descriptions(self):
        query = "Find the SECRET-QUERY value of 123"
        body = f'''<html><body><nav>Please SECRET-NAV</nav><div id="results" class="main-res"><form action="/search"><input name="p" value="{query}"></form><main id="web" class="web-res"><h2>Search Results</h2><div class="compNoResults">We did not find results for:</div><b>{query}</b><p>Try different keywords.</p><p>Please visit https://example.org/SECRET-URL</p><p>No results for SECRET-QUERY</p><p hidden>Please SECRET-HIDDEN</p><div><h4><a href="https://example.org/SECRET-LINK">Title</a></h4><p>No results were found in SECRET-ARTICLE</p></div><script>Please SECRET-SCRIPT</script><footer>Please SECRET-FOOTER</footer></main></div></body></html>'''
        capture = web._yahoo_ui_banner(body, query)
        self.assertEqual(capture["container"]["marker"], "web")
        self.assertEqual(capture["strings"], ["Search Results", "We did not find results for:", "Try different keywords."])
        self.assertNotIn("SECRET", json.dumps(capture))
        self.assertNotIn("123", json.dumps(capture))
        self.assertLessEqual(sum(len(value.split()) for value in capture["strings"]), 25)

    def test_ui_diagnostic_is_captured_once_per_signature_and_never_used_as_empty_success(self):
        body = '<html><body><form action="/search"><input name="p"></form><main id="web"><div>We did not find results for:</div><p>Try different keywords.</p></main></body></html>'
        with patch("ddgs.http_client.HttpClient.request", return_value=SimpleNamespace(status_code=200, text=body)):
            for query in ("first unrelated query", "second unrelated query"):
                with self.assertRaises(web.SearchError) as raised:
                    self.retriever.search_snippets(query, 10)
                self.assertEqual(raised.exception.reason, "sdk_empty_or_unparsed_response")
        attempts = [row for row in self.events() if row["operation"] == "search_provider_attempt"]
        first = attempts[0]["diagnostics"]["yahoo_ui_capture"][0]
        second = attempts[1]["diagnostics"]["yahoo_ui_capture"][0]
        self.assertEqual(first["status"], "captured")
        self.assertFalse(first["capture_reused"])
        self.assertTrue(second["capture_reused"])
        self.assertEqual(first["path"], second["path"])
        record = json.loads(Path(first["path"]).read_text())
        self.assertEqual(record["sha256"], web._hash(record["data"]))
        self.assertFalse(record["data"]["automatic_classification"])
        self.assertNotIn("first unrelated query", json.dumps(record))
        self.assertEqual(len(list((self.root / "cache/diagnostics").glob("*.json"))), 1)
        self.assertFalse(list((self.root / "cache/queries").glob("*.json")))
        self.assertEqual(attempts[0]["diagnostics"]["http_statuses"], [200])

    def test_ui_diagnostic_write_error_never_masks_the_real_search_failure(self):
        body = '<html><body><form action="/search"><input name="p"></form><main id="web"><p>We did not find results.</p></main></body></html>'
        with patch("ddgs.http_client.HttpClient.request", return_value=SimpleNamespace(status_code=200, text=body)), \
                patch.object(self.retriever, "_write_cache", side_effect=PermissionError("SECRET")):
            with self.assertRaises(web.SearchError) as raised:
                self.retriever.search_snippets("unrelated", 10)
        self.assertEqual(raised.exception.reason, "sdk_empty_or_unparsed_response")
        capture = self.events()[0]["diagnostics"]["yahoo_ui_capture"][0]
        self.assertEqual(capture["status"], "capture_unavailable")
        self.assertNotIn("SECRET", json.dumps(self.events()))

    def test_ui_tail_text_keeps_its_actual_container_location(self):
        body = '<html><body><main id="web"><a href="https://search.yahoo.com/search">Search</a>We did not find results.</main></body></html>'
        capture = web._yahoo_ui_banner(body, "unrelated")
        self.assertEqual(capture["strings"], ["We did not find results."])
        self.assertEqual(capture["nodes"][0]["tag_path_from_container"], ["main"])

    def test_ui_capture_accepts_observed_search_center_middle_without_web_res(self):
        body = '<html><body><form action="/search"><input name="p"></form><section class="searchCenterMiddle"><p>We did not find results.</p></section></body></html>'
        capture = web._yahoo_ui_banner(body, "unrelated")
        self.assertEqual(capture["container"], {"tag": "section", "marker": "searchCenterMiddle"})
        self.assertEqual(capture["strings"], ["We did not find results."])
        with patch("ddgs.http_client.HttpClient.request", return_value=SimpleNamespace(status_code=200, text=body)):
            with self.assertRaises(web.SearchError) as raised:
                self.retriever.search_snippets("unrelated", 10)
        self.assertEqual(raised.exception.reason, "sdk_empty_or_unparsed_response")
        self.assertEqual(self.events()[0]["diagnostics"]["yahoo_ui_capture"][0]["status"], "captured")

    def test_heading_only_first_root_does_not_hide_a_later_service_banner(self):
        body = '<html><body><form action="/search"><input name="p"></form><div id="results"><div id="web"><h2>Search Results</h2></div><section class="searchCenterMiddle"><p>Service temporarily unavailable.</p></section></div></body></html>'
        capture = web._yahoo_ui_banner(body, "unrelated")
        self.assertEqual(capture["container"]["marker"], "searchCenterMiddle")
        self.assertEqual(capture["strings"], ["Service temporarily unavailable."])
        self.assertEqual(capture["capture_kind"], "ui_text")
        with patch("ddgs.http_client.HttpClient.request", return_value=SimpleNamespace(status_code=200, text=body)):
            with self.assertRaises(web.SearchError) as raised:
                self.retriever.search_snippets("unrelated", 10)
        self.assertEqual(raised.exception.reason, "sdk_empty_or_unparsed_response")
        event = self.events()[0]["diagnostics"]["yahoo_ui_capture"][0]
        saved = json.loads(Path(event["path"]).read_text())["data"]
        self.assertEqual(saved["strings"], capture["strings"])
        self.assertFalse(list((self.root / "cache/queries").glob("*.json")))

    def test_nested_heading_root_does_not_hide_banner_in_outer_result_root(self):
        body = '<html><body><div id="results"><main id="web"><h2>Search Results</h2></main><p>We did not find results.</p></div></body></html>'
        capture = web._yahoo_ui_banner(body, "unrelated")
        self.assertEqual(capture["container"]["marker"], "results")
        self.assertIn("We did not find results.", capture["strings"])
        self.assertEqual(capture["capture_kind"], "ui_text")

    def test_heading_is_preserved_as_explicit_fallback_when_no_banner_is_available(self):
        body = '<html><body><div id="results"><div id="web"><h2>Search Results</h2></div></div></body></html>'
        capture = web._yahoo_ui_banner(body, "unrelated")
        self.assertEqual(capture["strings"], ["Search Results"])
        self.assertEqual(capture["container"]["marker"], "web")
        self.assertEqual(capture["capture_kind"], "heading_only")

    def test_result_area_counts_plain_article_targets_separately_from_serp_modules(self):
        # Synthetic diagnostic fixture: no claim about the unretained AMC DOM.
        body = '''<html><body><nav><a href="https://nav.example/SECRET">Navigation</a></nav><div id="results"><main id="web" class="web-res"><a class="s-link SECRET-CLASS" href="https://article.example/SECRET?token=SECRET" rel="nofollow noopener SECRET-REL"><span>SECRET-TITLE</span></a><section class="paa-container"><h4>People also ask</h4><div class="paa-ai"><p>SECRET-ANSWER</p><a href="https://citation.example/SECRET">Reference</a><a href="https://search.yahoo.com/scout/chat">Yahoo Scout</a></div></section><div class="algo"><a href="https://result.example/SECRET"><h4>SECRET-HEADING</h4></a></div><a href="https://www.bing.com/aclick?SECRET" rel="sponsored">Ad</a></main></div><footer><a href="https://footer.example/SECRET">Footer</a></footer></body></html>'''
        rows, meta = web._extract_yahoo_algo(body)
        self.assertEqual(rows, [])
        self.assertEqual(meta["page_diagnostics"]["external_linked_h2_h3_count"], 0)
        links = meta["page_diagnostics"]["result_area_links"]
        self.assertEqual(links["external_http_anchor_count"], 4)
        self.assertEqual(links["external_context_counts"], {"known_serp_module": 1, "known_result_container": 1, "unscoped": 2})
        self.assertEqual(links["non_sponsored_external_outside_known_modules_count"], 2)
        self.assertEqual(links["external_heading_tag_counts"]["h4"], 1)
        self.assertEqual(links["external_heading_tag_counts"]["no_heading"], 3)
        self.assertEqual(links["scout_target_anchor_count"], 1)
        self.assertEqual(links["module_label_hints"], {"people_also_ask": 1, "yahoo_scout": 1})
        self.assertNotIn("SECRET", json.dumps(meta))
        self.assertNotIn("https://", json.dumps(meta))

    def test_result_link_diagnostics_deduplicate_roots_and_report_href_duplicates_as_counts(self):
        body = '<html><body><div id="results"><main id="web"><div class="searchCenterMiddle"><a class="s-title" href="https://example.org/article"><span>First</span></a><a class="thmb" href="https://example.org/article">Icon</a></div></main></div></body></html>'
        _, meta = web._extract_yahoo_algo(body)
        links = meta["page_diagnostics"]["result_area_links"]
        self.assertEqual(links["href_anchor_count"], 2)
        self.assertEqual(links["external_http_anchor_count"], 2)
        self.assertEqual(links["external_unique_declared_target_count"], 1)

    def test_module_only_structure_is_not_a_positive_or_empty_search_result(self):
        body = '<html><body><form action="/search"><input name="p"></form><main id="web"><section class="paa-container"><h4>People also ask</h4><p class="compText">PRIVATE-ANSWER</p><a href="https://search.yahoo.com/scout/chat">Yahoo Scout</a></section></main></body></html>'
        with patch("ddgs.http_client.HttpClient.request", return_value=SimpleNamespace(status_code=200, text=body)):
            with self.assertRaises(web.SearchError) as raised:
                self.retriever.search_snippets("unrelated", 10)
        self.assertEqual(raised.exception.reason, "sdk_empty_or_unparsed_response")
        links = self.events()[0]["diagnostics"]["yahoo_dom_extraction"][0]["page_diagnostics"]["result_area_links"]
        self.assertEqual(links["external_http_anchor_count"], 0)
        self.assertEqual(links["module_class_counts"]["paa-container"], 1)
        self.assertFalse(list((self.root / "cache/queries").glob("*.json")))

    @staticmethod
    def paa_scout_family(extra=""):
        # Synthetic family fixture for the diagnostic guard, not a live page.
        items = ''.join(f'''<div class="paa-item"><div class="paa-summary" role="button" onclick="SECRET-HANDLER"><h4>SECRET-QUESTION-{index}</h4></div><div class="paa-details"><div class="paa-ai-body"><p class="{'compText' if index == 0 else 'paa-ai-text'}">SECRET-ANSWER</p><pre><code>SECRET-CODE</code></pre></div><div class="paa-scout-wrap"><a href="https://search.yahoo.com/scout/chat?token=SECRET-TRACKING">SECRET-SCOUT-TEXT</a></div></div></div>''' for index in range(4))
        return f'''<html><body><form action="/search"><input name="p" value="SECRET-QUERY"></form><div id="results" class="main-res"><main id="web" class="web-res"><section class="searchCenterMiddle"><section class="genaipaa"><div class="paa-container paa-ai"><div class="paa-list">{items}</div></div></section>{extra}</section></main></div><script>SECRET-SCRIPT</script></body></html>'''

    def test_scout_family_skeleton_is_content_free_and_detects_unresolved_outside_targets(self):
        body = self.paa_scout_family('<div class="ajax-loading SECRET-CLASS" aria-busy="true" onclick="SECRET" data-url="https://article.example/SECRET" data-other="SECRET"></div>')
        _, meta = web._extract_yahoo_algo(body)
        self.assertTrue(web._yahoo_paa_scout_candidate(meta))
        sample = web._yahoo_paa_scout_skeleton(body, meta)
        self.assertEqual(sample["html_sha256"], hashlib.sha256(body.encode()).hexdigest())
        self.assertEqual(sample["signals"]["loading"], 1)
        self.assertEqual(sample["signals"]["data_external_targets_outside_modules"], 1)
        self.assertEqual(sample["signals"]["onclick_nodes_outside_modules"], 1)
        self.assertEqual(sample["signals"]["opaque_data_attribute_nodes_outside_modules"], 1)
        self.assertEqual(sample["signals"]["onclick_nodes_inside_modules"], 4)
        self.assertFalse(sample["automatic_classification"])
        self.assertNotIn("SECRET", json.dumps(sample))
        self.assertNotIn("https://", json.dumps(sample))
        self.assertEqual(sample["response_completeness"], "not_established_by_static_skeleton")

    def test_skeleton_once_per_family_retains_real_search_failure(self):
        body = self.paa_scout_family()
        with patch("ddgs.http_client.HttpClient.request", return_value=SimpleNamespace(status_code=200, text=body)):
            for query in ("unrelated first", "unrelated second"):
                with self.assertRaises(web.SearchError) as raised:
                    self.retriever.search_snippets(query, 10)
                self.assertEqual(raised.exception.reason, "sdk_empty_or_unparsed_response")
        attempts = [row for row in self.events() if row["operation"] == "search_provider_attempt"]
        first = attempts[0]["diagnostics"]["yahoo_skeleton_capture"][0]
        second = attempts[1]["diagnostics"]["yahoo_skeleton_capture"][0]
        self.assertFalse(first["capture_reused"])
        self.assertTrue(second["capture_reused"])
        self.assertEqual(first["path"], second["path"])
        record = json.loads(Path(first["path"]).read_text())
        self.assertEqual(record["sha256"], web._hash(record["data"]))
        self.assertNotIn("SECRET", json.dumps(record))
        self.assertFalse(list((self.root / "cache/queries").glob("*.json")))

    def test_skeleton_guard_refuses_other_families_and_stale_metadata(self):
        body = self.paa_scout_family()
        _, meta = web._extract_yahoo_algo(body)
        changed = body.replace('https://search.yahoo.com/scout/chat?token=SECRET-TRACKING', 'https://article.example/SECRET', 1)
        _, changed_meta = web._extract_yahoo_algo(changed)
        self.assertFalse(web._yahoo_paa_scout_candidate(changed_meta))
        self.assertIsNone(web._yahoo_paa_scout_skeleton(changed, meta))
        self.assertIsNone(web._yahoo_paa_scout_skeleton(body.replace("SECRET-ANSWER", "DIFFERENT-ANSWER"), meta))

    def test_skeleton_limits_are_explicit_instead_of_claiming_complete_structure(self):
        body = self.paa_scout_family('<div>' * 30 + '<span>SECRET</span>' + '</div>' * 30)
        _, meta = web._extract_yahoo_algo(body)
        sample = web._yahoo_paa_scout_skeleton(body, meta)
        self.assertTrue(sample["limits"]["depth_limit_reached"])
        self.assertFalse(sample["automatic_classification"])


if __name__ == "__main__":
    unittest.main()

"""Search-engine results and bounded, deterministic webpage extraction.

Yahoo/DuckDuckGo use optional ``ddgs==9.16.1`` with an explicitly checked backend.
Brave uses GET https://api.search.brave.com/res/v1/web/search (web.results),
documented at https://api-dashboard.search.brave.com/api-reference/web/search/get.
No search provider or page is contacted by the constructor.
"""

from __future__ import annotations

import gzip
import copy
import errno
import hashlib
import http.client
import importlib.metadata
import importlib.util
import inspect
import io
import ipaddress
import json
import math
import marshal
import os
import re
import socket
import ssl
import string
import tempfile
import time
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote_plus, urlencode, urljoin, urlsplit, urlunsplit

from .data import Document


MAX_RESPONSE_BYTES = 2_000_000
MAX_CACHE_BYTES = 8_000_000
MAX_EXTRACT_CHARS = 200_000
MAX_REDIRECTS = 5
EXTRACTOR_VERSION = "htmlparser-v1"
PAPER_PAGE_CHARS = 8000
PAPER_MIN_RESULTS = 10
BRAVE_ENDPOINT = "https://api.search.brave.com/res/v1/web/search"
SDK_PROVIDERS = frozenset({"yahoo", "duckduckgo"})
WEB_PROVIDERS = SDK_PROVIDERS | {"brave"}
SEARCH_POLICY_VERSION = "bounded-transient-yahoo-dom-v3"
# Applied after the ranked query and individual page snapshots are read. The
# paper can pass per-URL error text to its refiner. Our evidence consists of
# page text or a labelled snippet; omitted hits retain their original rank.
PAGE_SELECTION_POLICY = "ranked-pages-or-labelled-snippets-v2"
SEARCH_MAX_ATTEMPTS = 3
SEARCH_MAX_RETRY_DELAY_S = 10.0
TRANSIENT_SEARCH_HTTP = frozenset({408, 425, 429, 500, 502, 503, 504})
# Exact source recognition confines the workaround to the audited SDK algorithm.
# No SDK wait deadline or underlying HTTP transport timeout is changed.
DDGS_LATE_RESULT_SOURCE_SHA256 = {
    "search": "94f74eb8961221179e7fa8676a3d5f4b8410c109b9e3f94a49a68d7be2d5a0b8",
    "text": "48fd1995894df65130394f1ca3090276ed607202f909ed20fb52fa2ed95295bf",
    "engines": "ae1facae63294223db353cf9e09e0b3c8e84a01fb9338c1d1ded2f4dc3aabeff",
    "aggregator": "919f4ebbbf684c12e8147fedce37aa43a163fab41356d828db047a1e9530e359",
    "ranker": "d95e19a2088e3e4328ddb8c64f90e511461e5f4fa4e5a700948807c153b30bc1",
}
YAHOO_EXTRACTOR_VERSION = "yahoo-algo-v1"
YAHOO_DIAGNOSTICS_VERSION = "yahoo-structure-v1"
YAHOO_UI_DIAGNOSTICS_VERSION = "yahoo-ui-banner-v1"
YAHOO_SKELETON_VERSION = "yahoo-paa-scout-skeleton-v1"
YAHOO_FIXTURE_SHA256 = "29691fead34e0308a03492b356e4735fbd919601891a2b23ffc38a01e356a3fa"
YAHOO_ENGINE_SOURCE_SHA256 = {
    "engine": "a1d8a447545a2bb4c018b930b8b67b628e1a34a237461ee87cda2445e15d9460",
    "search": "72bdd8b92df16ecb327352a0b69226f301f759bb9d897b7057a194939570b77e",
    "extract": "133dbbc9cda58e54aa94942af109043905a3935b548661426209f5d8f1c03860",
}


class RetrievalError(RuntimeError):
    pass


class SearchError(RetrievalError):
    def __init__(self, message: str, *, reason: str | None = None,
                 search_attempts: int | None = None):
        self.reason = reason
        self.search_attempts = search_attempts
        super().__init__(message)


class FetchError(RetrievalError):
    def __init__(self, message: str, *, reason: str | None = None):
        self.reason = reason
        super().__init__(message)


class UnsafeURLError(FetchError):
    pass


class PageEvidenceUnavailable(FetchError):
    """A captured failure for this individual URL and no usable search snippet."""

    def __init__(self, record: dict):
        super().__init__("Page retrieval failed and no search snippet is available.", reason="no_page_or_snippet")
        self.source_error = record["data"]["error"]
        self.page_cache_sha256 = record["sha256"]


def _individual_page_failure(error: dict) -> bool:
    # These are errors from fetching the target page, after a successful SERP.
    # A proxy authentication failure, unknown internal error or cache fault may
    # apply to all URLs and cannot be bypassed using this per-result rule.
    if error.get("type") == "HTTPFailure":
        code = error.get("http_status")
        return type(code) is int and code >= 400 and code != 407
    return error.get("type") in {
        "FetchError", "UnsafeURLError", "TimeoutError", "RemoteDisconnected",
        "ConnectionError", "ConnectionResetError", "ConnectionRefusedError", "gaierror",
        "SSLCertVerificationError", "SSLError", "BadGzipFile", "IncompleteRead",
    }


class CacheError(RetrievalError):
    pass


class CacheMissError(CacheError, SearchError):
    """A missing replay entry, distinct from a cached empty search result."""

    def __init__(self, kind: str):
        self.kind = kind
        super().__init__(f"Retrieval cache miss ({kind}); web_cache_only forbids network retrieval.")


class HTTPFailure(FetchError):
    def __init__(self, status: int, *, retry_after_s: float | None = None):
        self.status = status
        self.retry_after_s = retry_after_s
        super().__init__(f"HTTP status {status}")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hash(value: Any) -> str:
    if not isinstance(value, bytes):
        value = json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def _error_info(exc: Exception) -> dict[str, Any]:
    # Provider exception messages/bodies can echo request headers. Never persist them.
    result: dict[str, Any] = {"type": type(exc).__name__}
    if isinstance(exc, HTTPFailure):
        result["http_status"] = exc.status
    if isinstance(exc, FetchError) and exc.reason:
        result["reason"] = exc.reason
    if isinstance(exc, SearchError) and exc.reason:
        result["reason"] = exc.reason
        result["search_attempts"] = exc.search_attempts
    if isinstance(exc, CacheMissError):
        result["cache_kind"] = exc.kind
    return result


def _retry_after(value: Any) -> float | None:
    """Parse only Retry-After; never retain response headers or error bodies."""
    if not isinstance(value, str) or len(value) > 100:
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        try:
            date = parsedate_to_datetime(value)
            if date.tzinfo is None:
                date = date.replace(tzinfo=timezone.utc)
            seconds = (date - datetime.now(timezone.utc)).total_seconds()
        except (ValueError, TypeError, OverflowError):
            return None
    return max(0.0, seconds) if math.isfinite(seconds) else None


def _exception_chain(exc: Exception) -> list[BaseException]:
    """DDGS sometimes stores an exception in args instead of __cause__."""
    pending, chain, seen = [exc], [], set()
    while pending and len(chain) < 8:
        current = pending.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))
        chain.append(current)
        pending.extend(item for item in (current.__cause__, current.__context__, *current.args)
                       if isinstance(item, BaseException))
    return chain


@contextmanager
def _observe_sdk(instance, provider: str, *, completed_results: list | None = None, yahoo_dom=False, capture_yahoo_ui=None, capture_yahoo_skeleton=None):
    """Observe this DDGS instance; diagnostics retain no body, URL or headers.

    DDGS 9.16.1 hides non-200 responses behind a generic empty-results error.
    Wrapping its existing per-instance methods preserves its request, parsing,
    ranking and provider selection. Unsupported SDK layouts simply report no
    observations; no alternative engine or extra diagnostic request is made.
    Optional completed results stay in memory for one SDK call only.
    """
    events, restore, watched = [], [], set()
    original_get = getattr(instance, "_get_engines", None)

    def install(obj, name, replacement):
        original = getattr(obj, name)
        restore.append((obj, name, original))
        setattr(obj, name, replacement)

    def watch(engine):
        if getattr(engine, "name", None) != provider:
            raise SearchError("DDGS selected a different backend; automatic fallback is refused.", reason="unexpected_backend")
        client = getattr(engine, "http_client", None)
        request = getattr(client, "request", None)
        # A cached engine remains observed on every retry, even though its
        # wrapper is installed only once for this SDK instance.
        events.append({"kind": "sdk_observer", "http_hook": callable(request)})
        if id(engine) in watched:
            return
        watched.add(id(engine))
        alternate_yahoo = yahoo_dom and _supports_yahoo_engine(engine)
        response_html = []
        if callable(request):
            def observed_request(*args, **kwargs):
                event = {"kind": "http"}
                events.append(event)
                try:
                    response = request(*args, **kwargs)
                    status = getattr(response, "status_code", None)
                    if isinstance(status, int) and not isinstance(status, bool) and 100 <= status <= 599:
                        event["status"] = status
                    if alternate_yahoo and status == 200:
                        body = getattr(response, "text", None)
                        if isinstance(body, str) and len(body) <= MAX_RESPONSE_BYTES:
                            response_html[:] = [body]
                    headers = getattr(response, "headers", None)
                    if not isinstance(headers, Mapping):
                        headers = getattr(getattr(response, "_resp", None), "headers", None)
                    if isinstance(headers, Mapping):
                        value = next((v for k, v in headers.items() if str(k).lower() == "retry-after"), None)
                        delay = _retry_after(value)
                        if delay is not None:
                            event["retry_after_s"] = delay
                    return response
                except Exception as exc:
                    event["exception_types"] = [type(item).__name__ for item in _exception_chain(exc)]
                    raise
            install(client, "request", observed_request)
        search = getattr(engine, "search", None)
        if callable(search):
            def observed_search(*args, **kwargs):
                response_html.clear()
                result = search(*args, **kwargs)
                if alternate_yahoo and not result and response_html:
                    rows, meta = _extract_yahoo_algo(response_html[0])
                    if rows:
                        converted = []
                        for row in rows:
                            item = engine.result_type()
                            for key, value in row.items():
                                setattr(item, key, value)
                            converted.append(item)
                        result = engine.post_extract_results(converted)
                    events.append({"kind": "yahoo_dom_extraction", **meta, "applied": bool(result),
                                   "legacy_result_count": 0, "result_count": len(result) if isinstance(result, list) else 0,
                                   "fixture_sha256": YAHOO_FIXTURE_SHA256})
                    page = meta.get("page_diagnostics", {})
                    if (not result and callable(capture_yahoo_ui) and page.get("yahoo_search_form_count")
                            and any(page.get("serp_frame_markers", {}).values()) and not page.get("external_linked_h2_h3_count")):
                        try:
                            query = args[0] if args else kwargs.get("query", "")
                            events.append({"kind": "yahoo_ui_capture", **capture_yahoo_ui(response_html[0], query, meta)})
                        except Exception as exc:
                            events.append({"kind": "yahoo_ui_capture", "status": "capture_unavailable", "error_type": type(exc).__name__})
                    if not result and callable(capture_yahoo_skeleton) and _yahoo_paa_scout_candidate(meta):
                        try:
                            query = args[0] if args else kwargs.get("query", "")
                            events.append({"kind": "yahoo_skeleton_capture", **capture_yahoo_skeleton(response_html[0], query, meta)})
                        except Exception as exc:
                            events.append({"kind": "yahoo_skeleton_capture", "status": "capture_unavailable", "error_type": type(exc).__name__})
                response_html.clear()
                if completed_results is not None:
                    # In-memory only. Result bodies never enter diagnostics.
                    completed_results.append(result)
                events.append({"kind": "engine_result", "count": len(result) if isinstance(result, list) else None})
                return result
            install(engine, "search", observed_search)

    if callable(original_get):
        def observed_get(*args, **kwargs):
            engines = original_get(*args, **kwargs)
            if isinstance(engines, list):
                for engine in engines:
                    watch(engine)
            return engines
        install(instance, "_get_engines", observed_get)
    try:
        yield events
    finally:
        for obj, name, original in reversed(restore):
            setattr(obj, name, original)


def _supports_sdk_late_result_recovery(instance, version: str) -> bool:
    """Recognize the precise single-provider SDK implementation audited offline."""
    if version != "9.16.1":
        return False
    timeout = getattr(instance, "_timeout", None)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        return False
    try:
        from ddgs.ddgs import DDGS
        from ddgs.results import ResultsAggregator
        from ddgs.similarity import SimpleFilterRanker
        if type(instance) is not DDGS:
            return False
        if any(getattr(getattr(instance, name, None), "__func__", None) is not getattr(DDGS, name)
               for name in ("_search_sync", "text", "_get_engines")):
            return False
        objects = {"search": DDGS._search_sync, "text": DDGS.text, "engines": DDGS._get_engines,
                   "aggregator": ResultsAggregator, "ranker": SimpleFilterRanker.rank}
        return all(hashlib.sha256(inspect.getsource(obj).encode("utf-8")).hexdigest() == DDGS_LATE_RESULT_SOURCE_SHA256[name]
                   for name, obj in objects.items())
    except (ImportError, OSError, TypeError):
        return False


def _supports_yahoo_engine(engine=None) -> bool:
    try:
        from ddgs.engines.yahoo import Yahoo
        from ddgs.base import BaseSearchEngine
        if engine is not None and type(engine) is not Yahoo:
            return False
        objects = {"engine": Yahoo, "search": BaseSearchEngine.search, "extract": BaseSearchEngine.extract_results}
        return all(hashlib.sha256(inspect.getsource(obj).encode()).hexdigest() == YAHOO_ENGINE_SOURCE_SHA256[name]
                   for name, obj in objects.items())
    except (ImportError, OSError, TypeError):
        return False


def _yahoo_result_link_diagnostics(tree) -> dict:
    """Count declared links inside result areas, without retaining their data.

    An external href is a structural clue, not proof of an organic article or
    successful retrieval. PAA/Scout citations and ad links remain separate.
    No URLs, text, arbitrary classes/rel values or script data are returned.
    """
    nodes = list(tree.iter())
    tokens = lambda node: set((node.get("class") or "").split())
    root_ids = {"web", "results", "web-res", "main-res", "searchCenterMiddle"}
    root_classes = {"web-res", "main-res", "searchCenterMiddle"}
    roots = {node for node in nodes if node.get("id") in root_ids or tokens(node) & root_classes}
    module_classes = ("genaipaa", "paa-container", "paa-item", "paa-ai", "paa-ai-body", "paa-scout-wrap")
    anchor_classes = ("s-title", "thmb", "algo-favicon", "s-link")
    rel_types = ("nofollow", "sponsored", "ugc", "noopener", "noreferrer", "external")
    tag_types = ("h1", "h2", "h3", "h4", "h5", "h6", "span", "div", "p", "img", "svg")
    excluded = {"nav", "header", "footer", "form", "script", "style", "button"}
    def inside(node):
        lineage = [node, *node.iterancestors()]
        return (any(parent in roots for parent in lineage)
                and not any(parent.tag in excluded or parent.get("role") in {"navigation", "banner", "contentinfo"}
                            for parent in lineage))
    area = [node for node in nodes if inside(node)]
    facts = {"version": "yahoo-links-v1", "classification": "structural_hints_only", "result_area_present": bool(roots),
        "href_anchor_count": 0, "http_target_anchor_count": 0, "external_http_anchor_count": 0,
        "external_unique_declared_target_count": 0, "internal_search_anchor_count": 0, "ad_redirect_anchor_count": 0,
        "scout_target_anchor_count": 0, "non_sponsored_external_outside_known_modules_count": 0,
        "external_context_counts": dict.fromkeys(("known_serp_module", "known_result_container", "unscoped"), 0),
        "external_heading_tag_counts": dict.fromkeys(("h1", "h2", "h3", "h4", "h5", "h6", "no_heading"), 0),
        "external_descendant_tag_counts": dict.fromkeys(tag_types, 0), "external_rel_counts": dict.fromkeys(rel_types, 0),
        "anchor_class_counts": {name: 0 for name in anchor_classes},
        "module_class_counts": {name: sum(name in tokens(node) for node in area) for name in module_classes},
        "module_label_hints": {"people_also_ask": 0, "yahoo_scout": 0}}
    for node in area:
        for value in node.xpath("./text()"):
            label = " ".join(str(value).split()).casefold()
            if label == "people also ask":
                facts["module_label_hints"]["people_also_ask"] += 1
            elif label == "yahoo scout":
                facts["module_label_hints"]["yahoo_scout"] += 1
    unique_targets = set()
    for anchor in [node for node in area if node.tag == "a" and node.get("href")]:
        facts["href_anchor_count"] += 1
        for name in anchor_classes:
            facts["anchor_class_counts"][name] += name in tokens(anchor)
        href = anchor.get("href", "")
        try:
            if "/RU=" in href:
                href = unquote_plus(href.split("/RU=", 1)[1].split("/RK=", 1)[0].split("/RS=", 1)[0])
            target = urlsplit(href)
            if ((target.scheme.lower() not in {"http", "https"} and not (not target.scheme and target.netloc))
                    or not target.hostname or target.username is not None):
                continue
            host = target.hostname.lower()
        except ValueError:
            continue
        facts["http_target_anchor_count"] += 1
        if host == "search.yahoo.com":
            facts["internal_search_anchor_count"] += 1
            facts["scout_target_anchor_count"] += target.path.startswith("/scout")
            continue
        ad = (host == "bing.com" or host.endswith(".bing.com")) and target.path.startswith("/aclick")
        facts["ad_redirect_anchor_count"] += ad
        facts["external_http_anchor_count"] += 1
        unique_targets.add((target.scheme.lower(), host, target.path, target.query))
        rel = set((anchor.get("rel") or "").lower().split())
        for name in rel_types:
            facts["external_rel_counts"][name] += name in rel
        context = "unscoped"
        for parent in [anchor, *anchor.iterancestors()]:
            if tokens(parent) & {"algo", "relsrch"}:
                context = "known_result_container"
                break
            if tokens(parent) & set(module_classes):
                context = "known_serp_module"
                break
            if parent in roots:
                break
        facts["external_context_counts"][context] += 1
        facts["non_sponsored_external_outside_known_modules_count"] += context != "known_serp_module" and not ad and "sponsored" not in rel
        headings = {str(node.tag) for node in anchor.iterdescendants() if node.tag in {"h1", "h2", "h3", "h4", "h5", "h6"}}
        headings.update(str(node.tag) for node in anchor.iterancestors() if node.tag in {"h1", "h2", "h3", "h4", "h5", "h6"})
        for name in headings or {"no_heading"}:
            facts["external_heading_tag_counts"][name] += 1
        for node in anchor.iterdescendants():
            if node.tag in facts["external_descendant_tag_counts"]:
                facts["external_descendant_tag_counts"][node.tag] += 1
    facts["external_unique_declared_target_count"] = len(unique_targets)
    return facts


def _yahoo_page_diagnostics(tree) -> dict:
    """Content-free structural hints, never a success/failure classifier.

    Counts and fixed indicator names are retained; queries, input values,
    visible text, arbitrary attributes, URLs and script payloads are not.
    Even a positive no-results hint does not authorize an empty evidence cache.
    """
    nodes = list(tree.iter())
    classes = [token for node in nodes for token in (node.get("class") or "").split()]
    ids = {node.get("id") for node in nodes}
    forms = [node for node in nodes if node.tag == "form"]
    def destination(value):
        try:
            if "/RU=" in value:
                value = unquote_plus(value.split("/RU=", 1)[1].split("/RK=", 1)[0].split("/RS=", 1)[0])
            parts = urlsplit(value)
            if parts.username is not None:
                return "", ""
            return (parts.hostname or "").lower(), parts.path
        except (ValueError, TypeError):
            return "", ""
    search_forms = 0
    consent_forms = challenge_forms = 0
    for form in forms:
        action = form.get("action") or ""
        host, path = destination(action)
        search_forms += (host == "search.yahoo.com" or not host and action.startswith("/search")) and path.startswith("/search")
        consent_forms += host in {"consent.yahoo.com", "guce.yahoo.com"}
        challenge_forms += bool(re.search(r"captcha|challenge|verify", host + path, re.I))
    inputs = [node for node in nodes if node.tag == "input"]
    linked_headings = external_headings = 0
    for heading in [node for node in nodes if node.tag in {"h2", "h3"}]:
        anchors = heading.xpath(".//a[@href] | ancestor::a[@href][1]")
        targets = [destination(anchor.get("href", "")) for anchor in anchors]
        linked_headings += bool(targets)
        external_headings += any(host and host != "search.yahoo.com" and not (host.endswith("bing.com") and path.startswith("/aclick"))
                                 for host, path in targets)
    # Exclude scripts and common footer/navigation copy before looking for UI
    # phrases. These remain heuristic hints, since a result can quote an error.
    text = " ".join(tree.xpath("//body//text()[not(ancestor::script) and not(ancestor::style) and not(ancestor::footer) and not(ancestor::nav)]"))
    if not text:
        text = " ".join(tree.xpath("//text()[not(ancestor::script) and not(ancestor::style)]"))
    text = " ".join(text.split())[:MAX_EXTRACT_CHARS]
    patterns = {
        "no_results_en": r"\b(?:we (?:did not|didn't|could not|couldn't) find (?:any )?results|no (?:search )?results (?:found|for)|did not match any (?:documents|results))\b",
        "no_results_de": r"\bkeine (?:suchergebnisse|treffer)\b",
        "challenge": r"\b(?:verify (?:that )?you are (?:a )?human|unusual traffic|security check|complete the captcha|are you a robot|access denied|request blocked)\b",
        "consent": r"\b(?:before you continue|accept all cookies|agree and proceed|we value your privacy)\b",
        "service_error": r"\b(?:temporarily unavailable|service unavailable|too many requests|try again later|something went wrong|unable to process)\b",
    }
    indicators = {name: min(100, len(re.findall(pattern, text, re.I))) for name, pattern in patterns.items()}
    resources = [str(node.get("src") or "") for node in nodes if node.tag in {"iframe", "script"}]
    scripts = [node for node in nodes if node.tag == "script"]
    json_scripts = [node for node in scripts if (node.get("type") or "").lower() in {"application/json", "application/ld+json"}
                    or node.get("id") == "__NEXT_DATA__"]
    return {"version": YAHOO_DIAGNOSTICS_VERSION, "classification": "unclassified_hints_only",
            "form_count": len(forms), "yahoo_search_form_count": int(search_forms),
            "query_input_count": sum(node.get("name") in {"p", "q", "query"} for node in inputs),
            "serp_frame_markers": {name: name in ids or name in classes for name in (
                "web", "results", "main-res", "web-res", "searchCenterTop", "searchCenterMiddle", "searchBottom")},
            "linked_h2_h3_count": int(linked_headings), "external_linked_h2_h3_count": int(external_headings),
            "visible_text_characters_capped": len(text), "iframe_count": sum(node.tag == "iframe" for node in nodes),
            "script_count": len(scripts), "json_script_count": len(json_scripts),
            "json_result_key_script_count": sum(bool(re.search(r'"(?:results|searchResults|organic)"\s*:', node.text or "")) for node in json_scripts),
            "consent_form_count": int(consent_forms), "challenge_form_count": int(challenge_forms),
            "challenge_resource_count": sum(bool(re.search(r"captcha|recaptcha|hcaptcha|challenge", value, re.I)) for value in resources),
            "text_indicators": indicators,
            "no_results_container_count": sum(token.lower() in {"compnoresults", "noresults", "no-results", "no-result", "empty-results"} for token in classes),
            "result_area_links": _yahoo_result_link_diagnostics(tree)}


def _yahoo_paa_scout_candidate(meta: dict) -> bool:
    links = meta.get("page_diagnostics", {}).get("result_area_links", {})
    expected_modules = {"genaipaa": 1, "paa-container": 1, "paa-item": 4, "paa-ai": 1, "paa-ai-body": 4, "paa-scout-wrap": 4}
    return (meta.get("candidate_count") == 0 and meta.get("parsed_count") == 0
            and links.get("result_area_present") is True and links.get("external_http_anchor_count") == 0
            and all(links.get(key) == 4 for key in ("href_anchor_count", "http_target_anchor_count", "internal_search_anchor_count", "scout_target_anchor_count"))
            and all(links.get("module_class_counts", {}).get(key) == count for key, count in expected_modules.items())
            and all(meta.get("known_class_counts", {}).get(key) == 0 for key in ("algo", "relsrch", "s-algo", "compTitle", "s-title", "title-url")))


def _yahoo_paa_scout_skeleton(body: str, meta: dict) -> dict | None:
    """One content-free static-DOM sample of the narrowly observed family.

    Attributes and text are never copied. Fixed flags and target *types* may
    describe attributes; scripts/styles are omitted, answer-body descendants
    are collapsed to direct-child tag/class summaries. This cannot establish
    that client-side result delivery is complete or that Yahoo has no matches.
    """
    from lxml import html
    if not _yahoo_paa_scout_candidate(meta):
        return None
    body_sha256 = hashlib.sha256(body.encode()).hexdigest()
    if body_sha256 != meta.get("html_sha256"):
        return None
    tree = html.fromstring(body)
    tokens = lambda node: set((node.get("class") or "").split())
    root_names = ("results", "main-res", "web", "web-res", "searchCenterTop", "searchCenterMiddle", "searchBottom")
    module_names = {"genaipaa", "paa-container", "paa-item", "paa-ai", "paa-ai-body", "paa-scout-wrap"}
    allowed_classes = set(root_names) | module_names | {
        "paa-header", "paa-list", "paa-summary", "paa-details", "paa-clip", "paa-clamped", "paa-ai-label", "paa-details-body",
        "paa-ai-text", "paa-ai-sub", "paa-ai-list", "paa-ai-strong", "paa-show-more-wrap", "paa-code-block", "paa-code-copy",
        "grp", "compText", "compTitle", "algo", "s-algo", "relsrch", "Title", "Text", "s-title", "thmb", "algo-favicon", "s-link",
        "hidden", "d-n", "loading", "ajax-loading", "ajax-loading-icon", "skeleton", "placeholder", "spinner", "pending",
        "error", "challenge", "captcha", "consent", "compNoResults", "compPagination", "compJsToggle", "more", "moreText"}
    allowed_tags = set("div section main article aside header footer nav ol ul li h1 h2 h3 h4 h5 h6 p span a button details summary form input select label br hr img svg path pre code table thead tbody tr td th noscript math semantics mrow mi mn mo msup mfrac annotation strong b em i".split())
    nodes = list(tree.iter())
    def frames(node):
        return [name for name in root_names if node.get("id") == name or name in tokens(node)]
    roots = {node for node in nodes if frames(node)}
    if not roots:
        return None
    def scoped(node):
        return any(parent in roots for parent in [node, *node.iterancestors()])
    area = [node for node in nodes if scoped(node)]
    # Recheck source-local metrics; a forged or stale metadata object does not
    # authorize sampling a different response family.
    if _yahoo_result_link_diagnostics(tree) != meta.get("page_diagnostics", {}).get("result_area_links"):
        return None
    def target_kind(value):
        if value is None: return "no_href"
        value = value.strip()
        if not value: return "empty"
        if value.startswith("#"): return "fragment"
        try:
            if "/RU=" in value: value = unquote_plus(value.split("/RU=", 1)[1].split("/RK=", 1)[0].split("/RS=", 1)[0])
            parsed = urlsplit(value)
            if parsed.scheme.lower() == "javascript": return "javascript"
            if parsed.username is not None: return "credential_target"
            if parsed.scheme.lower() in {"http", "https"} or not parsed.scheme and parsed.netloc:
                if parsed.hostname == "search.yahoo.com": return "internal_scout" if parsed.path.startswith("/scout") else "internal_search"
                return "external_http" if parsed.hostname else "invalid_target"
            return "other_scheme" if parsed.scheme else "relative"
        except ValueError:
            return "invalid_target"
    def module(node):
        return any(tokens(parent) & module_names for parent in [node, *node.iterancestors()])
    def explicitly_hidden(node):
        return any(parent.get("hidden") is not None or parent.get("aria-hidden") == "true" or tokens(parent) & {"hidden", "d-n"}
                   or re.search(r"display\s*:\s*none|visibility\s*:\s*hidden", parent.get("style") or "", re.I)
                   for parent in [node, *node.iterancestors()])
    signals = {"loading": 0, "loading_explicitly_hidden": 0, "error": 0, "challenge": 0, "consent": 0,
               "onclick_nodes_inside_modules": 0, "onclick_nodes_outside_modules": 0,
               "interactive_without_href_inside_modules": 0, "interactive_without_href_outside_modules": 0,
               "data_external_targets_inside_modules": 0, "data_external_targets_outside_modules": 0,
               "opaque_data_attribute_nodes_inside_modules": 0, "opaque_data_attribute_nodes_outside_modules": 0,
               "javascript_href_count": 0, "fragment_href_count": 0, "script_nodes_in_area": 0, "noscript_nodes_in_area": 0}
    for node in area:
        cls = tokens(node); inside = "inside_modules" if module(node) else "outside_modules"
        if cls & {"loading", "ajax-loading", "ajax-loading-icon", "skeleton", "placeholder", "spinner", "pending"} or node.get("aria-busy") == "true" or node.get("role") == "progressbar":
            signals["loading_explicitly_hidden" if explicitly_hidden(node) else "loading"] += 1
        for flag, names in {"error": {"error"}, "challenge": {"challenge", "captcha"}, "consent": {"consent"}}.items():
            signals[flag] += bool(cls & names)
        signals["script_nodes_in_area"] += node.tag == "script"
        signals["noscript_nodes_in_area"] += node.tag == "noscript"
        has_click = node.get("onclick") is not None
        signals["onclick_nodes_" + inside] += has_click
        interactive = node.tag in {"button", "summary"} or node.get("role") == "button" or has_click
        signals["interactive_without_href_" + inside] += interactive and node.get("href") is None
        data_kinds = [target_kind(node.get(name)) for name in ("data-href", "data-url", "data-target") if node.get(name) is not None]
        signals["data_external_targets_" + inside] += "external_http" in data_kinds
        signals["opaque_data_attribute_nodes_" + inside] += any(name.startswith("data-") and name not in {"data-href", "data-url", "data-target"} for name in node.attrib)
        if node.tag == "a":
            kind = target_kind(node.get("href"))
            signals["javascript_href_count"] += kind == "javascript"
            signals["fragment_href_count"] += kind == "fragment"
    def summary(node):
        result = {"tag": str(node.tag) if node.tag in allowed_tags else "other", "classes": sorted(tokens(node) & allowed_classes)}
        if frames(node): result["frame_kinds"] = frames(node)
        if node.tag == "a": result["target_kind"] = target_kind(node.get("href"))
        if explicitly_hidden(node): result["explicit_hidden_hint"] = True
        if node.get("onclick") is not None: result["onclick_present"] = True
        kinds = [target_kind(node.get(name)) for name in ("data-href", "data-url", "data-target") if node.get(name) is not None]
        if kinds: result["data_target_kinds"] = sorted(set(kinds))
        result["unlisted_class_token_count"] = len(tokens(node) - allowed_classes)
        return result
    budget = [256]; limits = {"node_limit_reached": False, "depth_limit_reached": False}
    def serialize(node, depth=0):
        if node.tag in {"script", "style"}: return None
        if budget[0] <= 0:
            limits["node_limit_reached"] = True
            return None
        budget[0] -= 1; result = summary(node)
        children = list(node)
        if "paa-ai-body" in tokens(node):
            result.update(collapsed="answer_body", descendant_node_count=sum(1 for _ in node.iterdescendants()),
                          direct_children=[summary(child) for child in children if child.tag not in {"script", "style"}][:24])
            result["direct_children_truncated"] = sum(child.tag not in {"script", "style"} for child in children) > 24
            return result
        if depth >= 18 and children:
            limits["depth_limit_reached"] = True
            return result
        result["children"] = [value for child in children if (value := serialize(child, depth + 1)) is not None]
        return result
    top = [node for node in nodes if node in roots and not any(parent in roots for parent in node.iterancestors())]
    skeleton = [value for node in top if (value := serialize(node)) is not None]
    return {"version": YAHOO_SKELETON_VERSION, "classification": "diagnostic_only_unclassified", "automatic_classification": False,
            "html_sha256": body_sha256, "html_characters": len(body),
            "end_tag_hints": {"html": bool(re.search(r"</html\s*>", body, re.I)), "body": bool(re.search(r"</body\s*>", body, re.I))},
            "response_completeness": "not_established_by_static_skeleton", "result_area_node_count": len(area),
            "source_link_diagnostics": meta["page_diagnostics"]["result_area_links"],
            "signals": signals, "limits": limits, "skeleton": skeleton,
            "frame_direct_children": [{"frame_kinds": frames(node), "direct_child_count": len(node),
                "direct_children_truncated": sum(child.tag not in {"script", "style"} for child in node) > 24,
                "children": [summary(child) for child in node if child.tag not in {"script", "style"}][:24]} for node in nodes if node in roots],
            "transformations": ["All text, tails, URLs and original attributes omitted; only fixed tag/class/frame enums and derived target kinds/flags retained.",
                "Scripts/styles omitted; answer-body descendants collapsed to bounded direct-child summaries; max256 tree nodes/depth18.",
                "No class omission, end tag, absent link or PAA/Scout module proves complete delivery, an empty SERP or zero Yahoo matches."]}


def _yahoo_ui_banner(body: str, query: str) -> dict | None:
    """Keep at most three short provider UI strings from the inner results.

    This is a separate local diagnostic, never model evidence or an automatic
    no-results decision. Linked content, forms, hidden copy and query echoes
    are excluded; only short UI-like prefixes are eligible. A root containing
    only the generic Search Results heading is a fallback: other eligible
    result roots are still inspected for actual banner/instruction text.
    """
    from lxml import html
    tree = html.fromstring(body)
    def classes(node):
        return (node.get("class") or "").split()
    root_ids = {"web-res", "main-res", "web", "results", "searchCenterMiddle"}
    root_classes = ("web-res", "main-res", "searchCenterMiddle")
    roots = [node for node in tree.iter() if node.get("id") in root_ids
             or any(name in classes(node) for name in root_classes)]
    # Prefer the most deeply nested known result root.
    roots.sort(key=lambda node: len(list(node.iterancestors())), reverse=True)
    prefix = re.compile(r"^(?:sorry\b|no\s+(?:results|matches)\b|nothing\s+found\b|we\s+(?:did|could|can|are|weren|were)|your\s+search\b|try\b|check\b|please\b|enable\b|javascript\b|there\s+(?:are|were)\b|something\s+went\b|service\b|temporarily\b|before\s+you\b|verify\b|access\s+denied\b|request\b|search\s+results\b|suggestions\b|make\s+sure\b)", re.I)
    normalize = lambda text: " ".join(text.split())
    normalized_query = normalize(query) if isinstance(query, str) else ""
    query_tokens = set(re.findall(r"\w+", normalized_query.lower()))
    ui_words = set("a an the we your you this that is are were did do not no any result results match matches found find for search query try check please enable javascript there something went service temporarily before verify access denied request suggestions make sure different fewer keywords words spelling all some could couldn t didn unable sorry with and or of to in on".split())
    heading_fallback = None
    for root in roots:
        strings, locations, remaining = [], [], 25
        for value in root.xpath(".//text()[not(ancestor::a) and not(ancestor::form) and not(ancestor::script) and not(ancestor::style) and not(ancestor::nav) and not(ancestor::footer) and not(ancestor::header) and not(ancestor::button)]"):
            parent = value.getparent()
            if value.is_tail:
                parent = parent.getparent()
            if parent is None:
                continue
            ancestors = [parent, *parent.iterancestors()]
            if any(node.get("hidden") is not None or node.get("aria-hidden") == "true"
                   or re.search(r"display\s*:\s*none", node.get("style") or "", re.I)
                   or set(classes(node)) & {"hidden", "d-n", "sr-only", "visually-hidden", "algo", "relsrch", "compText", "Text"}
                   for node in ancestors):
                continue
            # A result description outside its title link must not become a
            # provider banner merely because its prose begins with "No...".
            linked_card = False
            for ancestor in ancestors[:4]:
                if ancestor is root:
                    break
                for anchor in ancestor.xpath(".//a[@href]"):
                    try:
                        host = urlsplit(anchor.get("href", "")).hostname
                    except ValueError:
                        host = None
                    if host and host != "search.yahoo.com":
                        linked_card = True
            if linked_card:
                continue
            text = normalize(str(value))
            if normalized_query:
                text = re.sub(re.escape(normalized_query), "[query]", text, flags=re.I)
            words = re.findall(r"\w+", text.lower())
            overlap = sum(word in query_tokens for word in words)
            if (not prefix.search(text) or not text or len(text) > 160
                    or re.search(r"https?://|www\.", text, re.I)
                    or any(word in query_tokens and word not in ui_words for word in words)
                    or len(words) >= 3 and overlap >= max(2, len(words) * 0.6)):
                continue
            text = " ".join(text.split()[:remaining])
            if not text or text in strings:
                continue
            strings.append(text)
            path = []
            for ancestor in ancestors:
                path.append(str(ancestor.tag))
                if ancestor is root:
                    break
            locations.append({"tag_path_from_container": list(reversed(path)), "class_tokens": [
                token for node in ancestors[:3] for token in classes(node)
                if re.fullmatch(r"[A-Za-z][A-Za-z_-]{0,40}", token)
                and re.match(r"comp[A-Z]|no.?results|error|message|warning|notice|msg|search|text|hint|empty", token)]})
            remaining -= len(text.split())
            if len(strings) == 3 or remaining == 0:
                break
        if strings:
            container = {"tag": str(root.tag), "marker": root.get("id") if root.get("id") in root_ids
                         else next(name for name in root_classes if name in classes(root))}
            heading_only = all(text.casefold().strip(" :.") == "search results" for text in strings)
            capture = {"version": YAHOO_UI_DIAGNOSTICS_VERSION, "container": container, "strings": strings, "nodes": locations,
                       "capture_kind": "heading_only" if heading_only else "ui_text",
                       "selection": "At most3 short provider-UI-prefixed text nodes, at most25 words total; query echoes, links, forms, navigation, scripts and hidden/result-card content excluded. Heading-only roots are fallback after other eligible roots. Not evidence of an empty SERP."}
            if heading_only:
                heading_fallback = heading_fallback or capture
                continue
            return capture
    return heading_fallback


def _extract_yahoo_algo(body: str) -> tuple[list[dict], dict]:
    """Extract the observed alternate organic DOM, never infer an empty SERP.

    Yahoo's recovered HTML can nest later ``section.algo.s-algo`` results
    inside earlier ones. Every title/snippet must belong to its nearest result
    ancestor, preventing cross-result pairing or inclusion of Scout/PAA text.
    Returned rows retain DOM order; DDGS still normalizes, filters and ranks.
    """
    from lxml import html
    meta = {"extractor_version": YAHOO_EXTRACTOR_VERSION, "candidate_count": 0, "parsed_count": 0}
    if not isinstance(body, str) or not body or len(body) > MAX_RESPONSE_BYTES:
        return [], meta
    meta.update(html_sha256=hashlib.sha256(body.encode("utf-8")).hexdigest(), html_characters=len(body))
    try:
        tree = html.fromstring(body)
    except (ValueError, html.etree.ParserError):
        return [], meta
    def has_class(node, name):
        return name in (node.get("class") or "").split()
    def is_result(node):
        return has_class(node, "algo") and has_class(node, "s-algo")
    def owned(node, item):
        return next((ancestor for ancestor in node.iterancestors() if is_result(ancestor)), None) is item
    items = [node for node in tree.iter() if is_result(node)]
    known = {"algo", "s-algo", "relsrch", "compTitle", "compText", "Title", "Text", "s-title", "title-url"}
    meta["known_class_counts"] = {name: sum(has_class(node, name) for node in tree.iter()) for name in sorted(known)}
    try:
        meta["page_diagnostics"] = _yahoo_page_diagnostics(tree)
    except Exception as exc:
        # Optional observation must not change actual result extraction. Never
        # log exception messages that could echo page content or input values.
        meta["page_diagnostics"] = {"version": YAHOO_DIAGNOSTICS_VERSION,
                                    "classification": "diagnostics_unavailable", "error_type": type(exc).__name__}
    meta["candidate_count"] = len(items)
    rows = []
    for item in items:
        titles = [node for node in item.iterdescendants() if has_class(node, "compTitle") and owned(node, item)]
        snippets = [node for node in item.iterdescendants() if has_class(node, "compText") and owned(node, item)]
        if len(titles) != 1 or len(snippets) != 1:
            continue
        links = [node for node in titles[0].xpath(".//h3/a[@href]") if has_class(node, "s-title") and owned(node, item)]
        if len(links) != 1:
            continue
        href = links[0].get("href", "")
        try:
            parts = urlsplit(href)
            valid_scheme = parts.scheme.lower() in {"http", "https"} and bool(parts.hostname) and parts.username is None
        except ValueError:
            valid_scheme = False
        if not valid_scheme:
            continue
        link = copy.deepcopy(links[0])
        for badge in list(link.iterdescendants()):
            if has_class(badge, "title-url"):
                badge.drop_tree()
        title = " ".join(" ".join(link.itertext()).split())
        # Exclude nested organic results/PAA if a malformed response puts them
        # inside a compText element, rather than silently mixing their evidence.
        if any(is_result(node) or has_class(node, "paa-container") for node in snippets[0].iterdescendants()):
            continue
        snippet = " ".join(" ".join(snippets[0].itertext()).split())
        if title and snippet:
            rows.append({"title": title, "href": href, "body": snippet})
    meta["parsed_count"] = len(rows)
    return rows, meta


def yahoo_parser_capability() -> dict:
    """Network-free proof used by prospective repair selection."""
    result = {"search_policy": SEARCH_POLICY_VERSION, "extractor_version": YAHOO_EXTRACTOR_VERSION,
              "verified": False, "fixture_sha256": YAHOO_FIXTURE_SHA256}
    try:
        from ddgs.ddgs import DDGS
        version = importlib.metadata.version("ddgs")
        if not _supports_sdk_late_result_recovery(DDGS(timeout=30), version) or not _supports_yahoo_engine():
            return result
        fixture = (Path(__file__).with_name("fixtures") / "yahoo_algo_v1.html").read_bytes()
        if hashlib.sha256(fixture).hexdigest() != YAHOO_FIXTURE_SHA256:
            return result
        rows, _ = _extract_yahoo_algo(fixture.decode("utf-8"))
        # Bind the function actually loaded in this process, even if a source
        # edit occurs while a long-running campaign is still alive.
        result["implementation_sha256"] = hashlib.sha256(marshal.dumps(_extract_yahoo_algo.__code__)).hexdigest()
        result["verified"] = ([(row["title"], row["href"]) for row in rows] == [
            ("Freeflows", "https://www.freeflows.org/problem/gcf-increase-result"),
            ("Second result", "https://homework.study.com/explanation/if-y-is-the-greatest-common-factor-of-6-432-and-132-what-is-y-plus-11.html")])
    except (ImportError, OSError, ValueError, TypeError, AttributeError):
        pass
    return result


def _recover_sdk_late_results(exc: Exception, completed_results: list, query: str, k: int) -> list[dict] | None:
    """Collect only a completed result lost by DDGS 9.16.1's finite wait loop.

    The SDK executor has already joined before it raises. Its loop can miss a
    future that completes during that join. A single completed engine result
    that survives the *same* aggregator/ranker proves this case; positive raw
    counts alone do not, because the ranker legitimately removes some hits.
    This function performs no request, creates no future, and waits zero extra
    seconds. The configured finite SDK/HTTP timeouts remain unchanged. As in
    unmodified DDGS, HTTP timeouts are not a separate hard process wall clock.
    """
    from ddgs.exceptions import DDGSException
    from ddgs.results import ResultsAggregator
    from ddgs.similarity import SimpleFilterRanker
    if type(exc) is not DDGSException or str(exc) != "No results found." or len(completed_results) != 1:
        return None
    rows = completed_results[0]
    if not isinstance(rows, list) or not rows:
        return None
    aggregator = ResultsAggregator({"href", "image", "url", "embed_url"})
    try:
        aggregator.extend(rows)
        ranked = SimpleFilterRanker().rank(aggregator.extract_dicts(), query)
    except Exception:
        # A changed/malformed result is never promoted into a successful search.
        return None
    return ranked[:k] if ranked else None


def _search_failure(exc: Exception, events: list[dict]) -> dict[str, Any]:
    chain = _exception_chain(exc)
    names = list(dict.fromkeys([
        *(type(item).__name__ for item in chain),
        *(name for event in events for name in event.get("exception_types", [])),
    ]))
    statuses = [event["status"] for event in events if event.get("kind") == "http"
                and isinstance(event.get("status"), int) and not isinstance(event["status"], bool)]
    direct_http = next((item for item in chain if isinstance(item, HTTPFailure)), None)
    if direct_http is not None:
        statuses.append(direct_http.status)
    delays = [event["retry_after_s"] for event in events if "retry_after_s" in event]
    if direct_http is not None and direct_http.retry_after_s is not None:
        delays.append(direct_http.retry_after_s)
    retryable = False
    typed_reason = next((item.reason for item in chain if isinstance(item, SearchError)
                         and item.reason in {"unexpected_backend", "invalid_provider_response"}), None)
    if typed_reason:
        reason = typed_reason
    elif any(status in {401, 402, 403, 404, 407} for status in statuses):
        reason = "http_access_or_request_rejected"
    elif any(status in TRANSIENT_SEARCH_HTTP for status in statuses):
        reason = "http_rate_limit" if 429 in statuses else "http_transient"
        retryable = True
    elif any(status >= 300 for status in statuses):
        reason = "http_nonretryable"
    elif any(isinstance(item, ssl.SSLError) for item in chain):
        reason = "tls_failure"
    elif any(isinstance(item, (TimeoutError, socket.timeout)) for item in chain) or any(
        name in {"TimeoutException", "TimeoutError", "ConnectTimeout", "ReadTimeout"} for name in names
    ):
        reason, retryable = "timeout", True
    elif "RatelimitException" in names:
        reason, retryable = "rate_limit", True
    elif any(isinstance(item, (ConnectionError, http.client.RemoteDisconnected)) for item in chain) or any(
        name in {"ConnectError", "ConnectionResetError", "ConnectionRefusedError"} for name in names
    ):
        reason, retryable = "transport_failure", True
    elif any(isinstance(item, socket.gaierror) and item.errno == socket.EAI_AGAIN for item in chain):
        reason, retryable = "temporary_dns_failure", True
    elif any(isinstance(item, socket.gaierror) for item in chain) or "DNSError" in names:
        # rnet/primp does not always retain an errno. NXDOMAIN and a sandbox
        # DNS denial are not known to be temporary, so do not retry blindly.
        reason = "dns_failure"
    elif any(name == "DDGSException" for name in names) and (
        200 in statuses or any(str(item).strip().lower() == "no results found." for item in chain)
    ):
        # A 200 response may be a changed layout or a bot page. The SDK's
        # message alone is never sufficient evidence for caching an empty SERP.
        reason = "sdk_empty_or_unparsed_response"
    elif isinstance(exc, SearchError):
        reason = exc.reason or "invalid_provider_response"
    else:
        reason = "unclassified_provider_failure"
    return {"reason": reason, "retryable": retryable, "exception_types": names,
            "http_statuses": statuses, "http_requests_observed": sum(event.get("kind") == "http" for event in events),
            "sdk_http_observer_available": any(event.get("kind") == "sdk_observer" and event.get("http_hook") for event in events),
            "engine_result_counts": [event["count"] for event in events if event.get("kind") == "engine_result"],
            "yahoo_dom_extraction": [{key: value for key, value in event.items() if key != "kind"}
                                     for event in events if event.get("kind") == "yahoo_dom_extraction"],
            "yahoo_ui_capture": [{key: value for key, value in event.items() if key != "kind"}
                                 for event in events if event.get("kind") == "yahoo_ui_capture"],
            "yahoo_skeleton_capture": [{key: value for key, value in event.items() if key != "kind"}
                                       for event in events if event.get("kind") == "yahoo_skeleton_capture"],
            "retry_after_s": max(delays) if delays else None}


def _public_raw(value: Any) -> Any:
    """Keep provider payloads, excluding credential-bearing metadata/URLs."""
    if isinstance(value, list):
        return [_public_raw(item) for item in value]
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if re.search(r"authorization|subscription.?token|access.?token|api.?key|password|secret", str(key), re.I):
                result[key] = "[redacted]"
            elif key in {"url", "href"} and isinstance(item, str):
                try:
                    parts = urlsplit(item)
                    result[key] = "[redacted credential URL]" if parts.username is not None else item
                except ValueError:
                    result[key] = "[invalid URL]"
            else:
                result[key] = _public_raw(item)
        return result
    return value


def _brave_key(env_name: str) -> str:
    key = os.environ.get(env_name)
    if not key:
        try:
            from dotenv import load_dotenv
            load_dotenv(Path(__file__).resolve().parents[2] / ".env")
        except ImportError:
            pass
        key = os.environ.get(env_name)
    if not key:
        raise SearchError(f"{env_name} is not set; Brave search cannot run.")
    return key


def _sdk_class(provider: str):
    """Fail closed: DDGS otherwise silently replaces missing engines with auto."""
    try:
        from ddgs import DDGS
        from ddgs.engines import ENGINES
    except ImportError:
        raise SearchError(f"{provider} search requires optional ddgs==9.16.1.") from None
    engines = ENGINES.get("text", {})
    engine = engines.get(provider)
    if engine is None or getattr(engine, "disabled", True):
        raise SearchError(
            f"Requested DDGS text backend '{provider}' is unavailable or disabled; "
            "automatic backend fallback is refused."
        )
    return DDGS


def _is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%", 1)[0])
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return bool(ip.is_global and not ip.is_multicast and not ip.is_reserved
                and not getattr(ip, "is_site_local", False))


def canonical_url(url: str) -> str:
    """Reject non-web URLs, credentials and local hostnames before any network I/O."""
    if not isinstance(url, str) or re.search(r"[\x00-\x20\x7f]", url):
        raise UnsafeURLError("URL contains whitespace or control characters.")
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").rstrip(".").encode("idna").decode("ascii").lower()
        port = parts.port
    except (ValueError, UnicodeError):
        raise UnsafeURLError("Invalid web URL.") from None
    if parts.scheme.lower() not in {"http", "https"} or not host:
        raise UnsafeURLError("Only absolute HTTP(S) URLs are allowed.")
    if parts.username is not None or parts.password is not None:
        raise UnsafeURLError("URLs containing credentials are not allowed.")
    if port is not None and port < 1:
        raise UnsafeURLError("Invalid web port.")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        if "." not in host or host.endswith((".localhost", ".local", ".internal", ".lan", ".home", ".test", ".invalid")):
            raise UnsafeURLError("Local or internal hostname is not allowed.")
    else:
        if not _is_public(host):
            raise UnsafeURLError("Non-public IP address is not allowed.")
    scheme = parts.scheme.lower()
    netloc = f"[{host}]" if ":" in host else host
    if port is not None and port != (443 if scheme == "https" else 80):
        netloc += f":{port}"
    path = quote(parts.path or "/", safe="/%:@!$&'()*+,;=-._~")
    query = quote(parts.query, safe="/%?:@!$&'()*+,;=-._~")
    return urlunsplit((scheme, netloc, path, query, ""))


def _addresses(host: str, port: int) -> list[str]:
    addresses = list(dict.fromkeys(info[4][0] for info in socket.getaddrinfo(
        host, port, type=socket.SOCK_STREAM
    )))
    if not addresses or any(not _is_public(address) for address in addresses):
        raise UnsafeURLError("Hostname resolves to a non-public address.")
    return addresses


class _PinnedHTTP(http.client.HTTPConnection):
    def __init__(self, host: str, port: int, address: str, timeout: float):
        super().__init__(host, port, timeout=timeout)
        self._address = address

    def connect(self) -> None:
        self.sock = socket.create_connection((self._address, self.port), self.timeout)


class _PinnedHTTPS(http.client.HTTPSConnection):
    def __init__(self, host: str, port: int, address: str, timeout: float):
        super().__init__(host, port, timeout=timeout)
        self._address = address

    def connect(self) -> None:
        sock = socket.create_connection((self._address, self.port), self.timeout)
        try:
            self.sock = self._context.wrap_socket(sock, server_hostname=self.host)
        except BaseException:
            sock.close()
            raise


def _connection(scheme: str, host: str, port: int, address: str, timeout: float):
    cls = _PinnedHTTPS if scheme == "https" else _PinnedHTTP
    return cls(host, port, address, timeout)


def _download(url: str, *, timeout: float, headers: dict[str, str] | None = None,
              redirects: bool = True) -> dict[str, Any]:
    """Connect to a checked literal IP; TLS still validates the original hostname.

    This avoids a second DNS lookup between validation and connection, and does
    not inherit proxy settings. Every redirect is independently checked.
    """
    current = canonical_url(url)
    deadline = time.monotonic() + timeout
    request_headers = {"User-Agent": "Search-o1-seminar-retrieval/1.0", "Accept-Encoding": "identity"}
    request_headers.update(headers or {})
    for hop in range(MAX_REDIRECTS + 1):
        parts = urlsplit(current)
        port = parts.port or (443 if parts.scheme == "https" else 80)
        addresses = _addresses(parts.hostname, port)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Web retrieval deadline exceeded.")
        connection = _connection(parts.scheme, parts.hostname, port, addresses[0], remaining)
        try:
            path = urlunsplit(("", "", parts.path, parts.query, ""))
            connection.request("GET", path, headers=request_headers)
            response = connection.getresponse()
            if response.status in {301, 302, 303, 307, 308}:
                if not redirects or hop == MAX_REDIRECTS:
                    raise FetchError("Redirect refused or redirect limit exceeded.")
                location = response.getheader("Location")
                if not location:
                    raise FetchError("Redirect without Location.")
                current = canonical_url(urljoin(current, location))
                continue
            if not 200 <= response.status < 300:
                raise HTTPFailure(response.status, retry_after_s=_retry_after(response.getheader("Retry-After")))
            length = response.getheader("Content-Length")
            if length and length.isdigit() and int(length) > MAX_RESPONSE_BYTES:
                raise FetchError("Response exceeds byte limit.", reason="response_too_large")
            body = bytearray()
            while True:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Web retrieval deadline exceeded.")
                chunk = response.read1(min(65_536, MAX_RESPONSE_BYTES + 1 - len(body)))
                if not chunk:
                    break
                body.extend(chunk)
                if len(body) > MAX_RESPONSE_BYTES:
                    raise FetchError("Response exceeds byte limit.", reason="response_too_large")
            raw = bytes(body)
            encoding = (response.getheader("Content-Encoding") or "identity").lower()
            if encoding == "gzip":
                raw = gzip.GzipFile(fileobj=io.BytesIO(raw)).read(MAX_RESPONSE_BYTES + 1)
                if len(raw) > MAX_RESPONSE_BYTES:
                    raise FetchError("Decompressed response exceeds byte limit.", reason="decompressed_response_too_large")
            elif encoding not in {"", "identity"}:
                raise FetchError("Unsupported response compression.", reason="unsupported_compression")
            return {"body": raw, "url": current,
                    "content_type": response.getheader("Content-Type") or "",
                    "status": response.status}
        finally:
            connection.close()
    raise FetchError("Redirect limit exceeded.")


class _HTMLText(HTMLParser):
    _skip = {"script", "style", "noscript", "nav", "header", "footer", "form", "iframe", "svg", "canvas", "aside", "button"}
    _blocks = {"p", "div", "article", "section", "main", "li", "br", "h1", "h2", "h3", "h4", "tr", "pre", "blockquote"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._ignored: list[str] = []
        self._title = False
        self.title: list[str] = []
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self._skip:
            self._ignored.append(tag)
        if self._ignored:
            return
        if tag == "title":
            self._title = True
        elif tag in self._blocks:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if self._ignored:
            if tag == self._ignored[-1]:
                self._ignored.pop()
            return
        if tag == "title":
            self._title = False
        elif tag in self._blocks:
            self.parts.append("\n")

    def handle_startendtag(self, tag, attrs):
        if not self._ignored and tag in self._blocks:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._ignored:
            (self.title if self._title else self.parts).append(data)

    def result(self) -> tuple[str, str]:
        lines = [re.sub(r"\s+", " ", line).strip() for line in "".join(self.parts).splitlines()]
        return " ".join(self.title).strip(), "\n".join(line for line in lines if line)


def _extract(body: bytes, content_type: str) -> tuple[str, str]:
    mime = content_type.split(";", 1)[0].lower().strip()
    if mime not in {"text/html", "application/xhtml+xml", "text/plain"}:
        raise FetchError("Page is not supported HTML or plain text.", reason="unsupported_content_type")
    match = re.search(r"charset\s*=\s*[\"']?([\w-]+)", content_type, re.I)
    try:
        text = body.decode(match.group(1) if match else "utf-8", errors="replace")
    except LookupError:
        text = body.decode("utf-8", errors="replace")
    if mime == "text/plain":
        title, text = "", text.strip()
    else:
        parser = _HTMLText()
        parser.feed(text)
        title, text = parser.result()
    if not text.strip():
        raise FetchError("No extractable page text.", reason="empty_page_text")
    if any(marker in title.lower() for marker in ("just a moment", "access denied", "captcha")):
        raise FetchError("Page is a bot-check or access-denied response.", reason="bot_check_or_access_denied")
    return title, text[:MAX_EXTRACT_CHARS]


def _snippet_window(text: str, snippet: str, radius: int) -> tuple[str, bool]:
    """Approximate upstream sentence/F1 selection without NLTK resources.

    The source is the first 8000 characters. ``radius`` is the context on
    either side of the best sentence, not a total output character limit.
    Sentence boundaries use punctuation/whitespace rather than NLTK Punkt;
    set-word F1, the strict >0.2 threshold and prefix fallback follow upstream.
    """
    text = text[:PAPER_PAGE_CHARS]
    punctuation = str.maketrans("", "", string.punctuation)
    snippet_words = set(snippet.lower().translate(punctuation).split())
    best, best_f1 = None, 0.2
    for sentence in re.finditer(r"\S.*?(?:[.!?](?=\s|$)|$)", text, re.DOTALL):
        words = set(sentence.group().lower().translate(punctuation).split())
        overlap = len(snippet_words & words)
        f1 = 2 * overlap / (len(snippet_words) + len(words)) if overlap else 0.0
        if f1 > best_f1:
            best, best_f1 = sentence, f1
    if best is None:
        return text[:2 * radius], False
    return text[max(0, best.start() - radius):min(len(text), best.end() + radius)], True


class WebRetriever:
    backend = "web"
    is_web = True

    @staticmethod
    def validate_config(cfg) -> None:
        """Local preflight before model billing; intentionally not called by init."""
        provider = getattr(cfg, "web_provider", "yahoo")
        if provider not in WEB_PROVIDERS:
            raise ValueError("web_provider must be yahoo, duckduckgo or brave.")
        if getattr(cfg, "web_cache_only", False):
            return
        if provider in SDK_PROVIDERS:
            if importlib.util.find_spec("ddgs") is None:
                raise SearchError(f"{provider} search requires optional ddgs==9.16.1.")
            _sdk_class(provider)
        else:
            _brave_key(getattr(cfg, "web_api_key_env", "BRAVE_SEARCH_API_KEY"))

    def __init__(self, cfg, *, log_path: Path):
        self.provider = getattr(cfg, "web_provider", "yahoo")
        self.key_env = getattr(cfg, "web_api_key_env", "BRAVE_SEARCH_API_KEY")
        self.cache_dir = Path(getattr(cfg, "web_cache_dir", "tests/_web_cache"))
        self.timeout = float(getattr(cfg, "web_timeout_s", 30))
        self.max_doc_chars = int(getattr(cfg, "max_doc_chars", 3000))
        self.cache_only = bool(getattr(cfg, "web_cache_only", False))
        self.paper_defaults = bool(getattr(cfg, "paper_defaults", False))
        if self.provider not in WEB_PROVIDERS:
            raise ValueError("web_provider must be yahoo, duckduckgo or brave.")
        if not math.isfinite(self.timeout) or self.timeout <= 0 or self.max_doc_chars <= 0:
            raise ValueError("Web timeout and max_doc_chars must be positive.")
        self.log_path = Path(log_path)
        self._known: dict[str, Document] = {}

    def _log(self, operation: str, **data) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        event = {"at": _now(), "operation": operation, "provider": self.provider,
                 "web_cache_only": self.cache_only, "paper_defaults": self.paper_defaults,
                 "search_policy": SEARCH_POLICY_VERSION, **data}
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    def _cache_path(self, kind: str, key: Any) -> Path:
        return self.cache_dir / kind / (_hash(key) + ".json")

    def _read_cache(self, kind: str, key: Any) -> dict | None:
        path = self._cache_path(kind, key)
        if not path.exists():
            return None
        try:
            if path.stat().st_size > MAX_CACHE_BYTES:
                raise ValueError("Oversized cache.")
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["kind"] != kind or record["key"] != key or record["sha256"] != _hash(record["data"]):
                raise ValueError("Invalid cache metadata/hash.")
            return record
        except (ValueError, KeyError, TypeError):
            raise CacheError("Invalid retrieval cache; archive/remove it before retrying.") from None

    def _write_cache(self, kind: str, key: Any, data: dict) -> dict:
        path = self._cache_path(kind, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {"version": 1, "kind": kind, "key": key, "created_at": _now(),
                  "sha256": _hash(data), "data": data}
        temporary = None
        try:
            with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as handle:
                temporary = Path(handle.name)
                json.dump(record, handle, ensure_ascii=False)
            # Concurrent benchmark workers can fetch the same query or URL.
            # Publish the first complete snapshot so every worker uses the same evidence.
            try:
                os.link(temporary, path)
            except FileExistsError:
                existing = self._read_cache(kind, key)
                if existing is None:
                    raise CacheError("Cache entry disappeared while publishing a snapshot.")
                return existing
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return record

    def _capture_yahoo_ui(self, body: str, query: str, meta: dict) -> dict:
        capture = _yahoo_ui_banner(body, query)
        if capture is None:
            return {"status": "no_safe_ui_candidate", "version": YAHOO_UI_DIAGNOSTICS_VERSION}
        key = {"version": YAHOO_UI_DIAGNOSTICS_VERSION, "provider": "yahoo",
               "ui_signature_sha256": _hash({key: capture[key] for key in ("container", "strings", "nodes")})}
        existing = self._read_cache("diagnostics", key)
        record = existing or self._write_cache("diagnostics", key, {**capture, "query_sha256": _hash(query),
            "html_sha256": meta.get("html_sha256"), "captured_at": _now(), "automatic_classification": False})
        return {"status": "captured", "version": YAHOO_UI_DIAGNOSTICS_VERSION,
                "capture_kind": capture["capture_kind"],
                "capture_reused": existing is not None, "path": str(self._cache_path("diagnostics", key)),
                "sha256": record["sha256"], "current_html_sha256": meta.get("html_sha256"),
                "snapshot_html_sha256": record["data"]["html_sha256"], "string_count": len(capture["strings"])}

    def _capture_yahoo_skeleton(self, body: str, query: str, meta: dict) -> dict:
        key = {"version": YAHOO_SKELETON_VERSION, "provider": "yahoo", "family": "four_scout_paa_no_external_or_known_result"}
        existing = self._read_cache("diagnostics", key)
        if existing is None:
            capture = _yahoo_paa_scout_skeleton(body, meta)
            if capture is None:
                return {"status": "source_recheck_failed", "version": YAHOO_SKELETON_VERSION}
            capture.update(query_sha256=_hash(query), source_log=str(self.log_path), captured_at=_now())
            record = self._write_cache("diagnostics", key, capture)
        else:
            record = existing
        return {"status": "captured", "version": YAHOO_SKELETON_VERSION, "capture_reused": existing is not None,
                "path": str(self._cache_path("diagnostics", key)), "sha256": record["sha256"],
                "current_html_sha256": meta.get("html_sha256"), "snapshot_html_sha256": record["data"]["html_sha256"]}

    def _provider_search(self, query: str, k: int) -> tuple[list[dict], dict]:
        if self.provider not in WEB_PROVIDERS:
            raise SearchError("Unsupported web provider; automatic fallback is refused.")
        if self.provider in SDK_PROVIDERS:
            DDGS = _sdk_class(self.provider)
            sdk = DDGS(timeout=self.timeout)
            try:
                version = importlib.metadata.version("ddgs")
            except importlib.metadata.PackageNotFoundError:
                version = "unknown"
            provider_info = {"library": "ddgs", "version": version, "backend": self.provider}
            recover_late = _supports_sdk_late_result_recovery(sdk, version)
            completed_results = [] if recover_late else None
            observation = _observe_sdk(sdk, self.provider, completed_results=completed_results,
                                       yahoo_dom=self.provider == "yahoo" and recover_late,
                                       capture_yahoo_ui=self._capture_yahoo_ui, capture_yahoo_skeleton=self._capture_yahoo_skeleton)
            def request():
                if completed_results is not None:
                    completed_results.clear()
                try:
                    return list(sdk.text(query, max_results=k, backend=self.provider))
                except Exception as exc:
                    recovered = _recover_sdk_late_results(exc, completed_results, query, k) if recover_late else None
                    if recovered is None:
                        raise
                    observed.append({"kind": "sdk_late_result_recovery", "original_exception_type": type(exc).__name__,
                                     "sdk_version": version, "sdk_search_source_sha256": DDGS_LATE_RESULT_SOURCE_SHA256["search"],
                                     "result_count": len(recovered), "additional_wait_s": 0.0,
                                     "sdk_timeout_s": sdk._timeout, "reason": "completed_future_not_collected"})
                    return recovered
        else:
            if len(query) > 600 or len(query.split()) > 75:
                raise SearchError("Brave query exceeds its 600-character/75-word limit.")
            key = _brave_key(self.key_env)
            provider_info = {"endpoint": BRAVE_ENDPOINT, "library": "stdlib-http.client", "backend": "brave"}
            brave_events = []
            observation = nullcontext(brave_events)
            def request():
                event = {"kind": "http"}
                brave_events.append(event)
                response = _download(BRAVE_ENDPOINT + "?" + urlencode({"q": query, "count": k}),
                                     timeout=self.timeout, headers={"Accept": "application/json", "X-Subscription-Token": key},
                                     redirects=False)
                if isinstance(response.get("status"), int):
                    event["status"] = response["status"]
                try:
                    payload = json.loads(response["body"])
                except (ValueError, TypeError):
                    raise SearchError("Brave returned invalid JSON.", reason="invalid_provider_response") from None
                if not isinstance(payload, dict) or "error" in payload or not isinstance(payload.get("web", {}), dict):
                    raise SearchError("Brave returned an invalid/error response.", reason="invalid_provider_response")
                return payload.get("web", {}).get("results", [])
        attempt_records = []
        with observation as observed:
            for attempt in range(1, SEARCH_MAX_ATTEMPTS + 1):
                first_event = len(observed)
                started = time.monotonic()
                try:
                    results = request()
                    if not isinstance(results, list) or any(not isinstance(row, dict) for row in results):
                        raise SearchError("Search provider returned malformed results.", reason="invalid_provider_response")
                except Exception as exc:
                    diagnostics = _search_failure(exc, observed[first_event:])
                    retry = diagnostics["retryable"] and attempt < SEARCH_MAX_ATTEMPTS
                    delay = max(float(2 ** (attempt - 1)), diagnostics["retry_after_s"] or 0.0) if retry else None
                    if delay is not None and delay > SEARCH_MAX_RETRY_DELAY_S:
                        retry, delay = False, None
                        diagnostics["retry_skipped_reason"] = "server_backoff_exceeds_bound"
                    record = {"attempt": attempt, "status": "error", "diagnostics": diagnostics,
                              "retry_scheduled": retry, "retry_delay_s": delay,
                              "latency_s": time.monotonic() - started}
                    attempt_records.append(record)
                    self._log("search_provider_attempt", query_sha256=_hash(query), requested_k=k,
                              library=provider_info["library"], library_version=provider_info.get("version"),
                              backend=self.provider, **record)
                    if retry:
                        time.sleep(delay)
                        continue
                    raise SearchError(
                        f"{self.provider} search failed ({diagnostics['reason']}) after {attempt} attempt(s); see retrieval log.",
                        reason=diagnostics["reason"], search_attempts=attempt,
                    ) from None
                events = observed[first_event:]
                recoveries = [{key: value for key, value in event.items() if key != "kind"}
                              for event in events if event.get("kind") == "sdk_late_result_recovery"]
                record = {"attempt": attempt, "status": "ok" if results else "no_results",
                          "http_statuses": [event["status"] for event in events if event.get("kind") == "http"
                                            and isinstance(event.get("status"), int) and not isinstance(event["status"], bool)],
                          "http_requests_observed": sum(event.get("kind") == "http" for event in events),
                          "sdk_http_observer_available": any(event.get("kind") == "sdk_observer" and event.get("http_hook") for event in events),
                          "result_count": len(results), "latency_s": time.monotonic() - started}
                if recoveries:
                    record["sdk_late_result_recovery"] = recoveries
                extractions = [{key: value for key, value in event.items() if key != "kind"}
                               for event in events if event.get("kind") == "yahoo_dom_extraction"]
                if extractions:
                    record["yahoo_dom_extraction"] = extractions
                attempt_records.append(record)
                self._log("search_provider_attempt", query_sha256=_hash(query), requested_k=k,
                          library=provider_info["library"], library_version=provider_info.get("version"),
                          backend=self.provider, **record)
                return results, {**provider_info, "search_policy": SEARCH_POLICY_VERSION, "attempts": attempt_records}
        raise AssertionError("Search attempt loop ended without a result or error.")

    def _lookup(self, query: str, k: int) -> tuple[list[Document], dict]:
        effective_k = min(k, 20 if self.provider == "brave" else 200)
        # Common ranks for all usual method limits: e.g. k=3 and k=10 both
        # consume the same captured top-10 result list in paper mode.
        request_k = max(PAPER_MIN_RESULTS, effective_k) if self.paper_defaults else effective_k
        key = {"version": 1, "provider": self.provider, "query": query, "k": request_k}
        record = self._read_cache("queries", key)
        cached = record is not None
        if record is None:
            if self.cache_only:
                raise CacheMissError("queries")
            with getattr(self, "provider_gate", None) or nullcontext():
                raw, provider_info = self._provider_search(query, request_k)
            if not isinstance(raw, list) or any(not isinstance(row, dict) for row in raw):
                raise SearchError("Search provider returned malformed results.")
            hits, rejected, seen = [], [], set()
            for row in raw:
                try:
                    url = canonical_url(row.get("href") or row.get("url") or "")
                except UnsafeURLError:
                    rejected.append({"reason": "unsafe_or_invalid_url"})
                    continue
                if url in seen:
                    continue
                seen.add(url)
                title = row.get("title") or urlsplit(url).hostname
                snippet = row.get("body") or row.get("description") or ""
                if not isinstance(title, str) or not isinstance(snippet, str):
                    raise SearchError("Search result title/snippet is not text.")
                parser = _HTMLText()
                parser.feed(snippet)
                _, snippet_text = parser.result()
                hits.append({"title": title, "url": url, "snippet": snippet_text,
                             "rank": len(hits) + 1})
                if len(hits) >= request_k:
                    break
            data = {"raw_results": _public_raw(raw), "hits": hits, "rejected": rejected, "provider_info": _public_raw(provider_info)}
            record = self._write_cache("queries", key, data)
        docs = [Document(doc_id="web-" + _hash(row["url"])[:20], title=row["title"],
                         url=canonical_url(row["url"]), text=row["snippet"][:self.max_doc_chars],
                         snippet=row["snippet"][:self.max_doc_chars], context="", rank=row["rank"], gold=False)
                for row in record["data"]["hits"][:effective_k]]
        self._known.update({doc.url: doc for doc in docs})
        provider_info = record["data"]["provider_info"]
        return docs, {"cache_hit": cached, "cache_path": str(self._cache_path("queries", key)),
                      "cache_sha256": record["sha256"], "cached_at": record["created_at"],
                      "library": provider_info.get("library"), "library_version": provider_info.get("version"),
                      "backend": provider_info.get("backend", self.provider),
                      "captured_search_policy": provider_info.get("search_policy", "legacy-single-attempt"),
                      "captured_provider_attempts": provider_info.get("attempts", []),
                      "requested_k": k, "effective_k": effective_k,
                      "cache_request_k": request_k,
                      "rejected_count": len(record["data"]["rejected"])}

    def search_snippets(self, query: str, k: int) -> list[Document]:
        return self._search(query, k, fetch_pages=False)

    def search(self, query: str, k: int) -> list[Document]:
        return self._search(query, k, fetch_pages=True)

    def _search(self, query: str, k: int, *, fetch_pages: bool) -> list[Document]:
        operation = "search" if fetch_pages else "search_snippets"
        started = time.monotonic()
        omitted = []
        metadata = {"page_selection_policy": PAGE_SELECTION_POLICY, "omitted_page_hits": omitted} if fetch_pages else {}
        try:
            if not isinstance(query, str) or not query.strip():
                raise SearchError("Search query must be nonempty text.")
            k = max(0, int(k))
            if k == 0:
                self._log(operation, query=query, status="zero_limit", requested_k=0, results=[], **metadata)
                return []
            docs, lookup = self._lookup(query, k)
            metadata.update(lookup)
            selections = {}
            if fetch_pages:
                expanded = []
                for doc in docs:
                    try:
                        page = self.fetch(doc.url)
                    except PageEvidenceUnavailable as exc:
                        omitted.append({"rank": doc.rank, "doc_id": doc.doc_id, "url": doc.url,
                                        "reason": exc.reason, "source_error": exc.source_error,
                                        "page_cache_sha256": exc.page_cache_sha256})
                        continue
                    context = page.context
                    if context.startswith("[Snippet fallback] "):
                        # This is a labelled search snippet, not a fetched page.
                        # Keep that distinction visible instead of windowing it away.
                        selections[doc.url] = "snippet_fallback"
                    elif self.paper_defaults:
                        context, matched = _snippet_window(context, doc.snippet, self.max_doc_chars)
                        selections[doc.url] = "snippet_window" if matched else "prefix_fallback"
                    else:
                        selections[doc.url] = "prefix"
                    expanded.append(replace(doc, text=context, context=context))
                docs = expanded
                if omitted and not docs:
                    raise SearchError("No ranked result provided page text or a search snippet.",
                                      reason="no_usable_page_evidence")
            self._log(operation, query=query, status="ok" if docs else "no_results", **metadata,
                      context_radius=self.max_doc_chars if self.paper_defaults and fetch_pages else None,
                      results=[{"doc_id": d.doc_id, "url": d.url, "rank": d.rank,
                                "context_mode": selections.get(d.url), "context_sha256": _hash(d.context)} for d in docs],
                      latency_s=time.monotonic() - started)
            return docs
        except Exception as exc:
            self._log(operation, query=query if isinstance(query, str) else None, status="error",
                      error=_error_info(exc), **metadata, results=[], latency_s=time.monotonic() - started)
            if isinstance(exc, SearchError):
                raise
            raise SearchError(f"Web search failed ({type(exc).__name__}); see retrieval log.") from None

    def fetch(self, url: str) -> Document:
        started = time.monotonic()
        original_url = url
        safe_url = None
        record = None
        try:
            url = canonical_url(url)
            safe_url = url
            known = self._known.get(url)
            key = {"url": url, "extractor": EXTRACTOR_VERSION}
            record = self._read_cache("pages", key)
            cached = record is not None
            if record is None:
                if self.cache_only:
                    raise CacheMissError("pages")
                response = None
                try:
                    response = _download(url, timeout=self.timeout)
                    title, text = _extract(response["body"], response["content_type"])
                    data = {"status": "ok", "url": url, "final_url": response["url"], "title": title,
                            "text": text, "content_type": response["content_type"], "body_sha256": _hash(response["body"])}
                except Exception as exc:
                    error = _error_info(exc)
                    if response is None and type(exc) is OSError:
                        # Only plain OS errors from _download. DNS and TLS subclasses
                        # have their own numeric code spaces; exception text can embed URLs.
                        if type(exc.errno) is int and exc.errno in errno.errorcode:
                            error["os_errno"] = errno.errorcode[exc.errno]
                        cause = type(exc.__cause__)
                        if cause in (socket.gaierror, TimeoutError, ConnectionRefusedError, ConnectionResetError,
                                     BrokenPipeError, ssl.SSLError, ssl.SSLCertVerificationError, PermissionError):
                            error["cause_type"] = cause.__name__
                    data = {"status": "error", "url": url, "error": error}
                    if response is not None:
                        data.update(final_url=response["url"], content_type=response["content_type"],
                                    body_sha256=_hash(response["body"]))
                record = self._write_cache("pages", key, data)
            data = record["data"]
            page_limit = PAPER_PAGE_CHARS if self.paper_defaults else self.max_doc_chars
            if data["status"] == "ok":
                text, status = data["text"][:page_limit], "ok"
                if not text.strip():
                    raise FetchError("Cached page has no usable text.")
                title = (known.title if known else "") or data["title"] or urlsplit(url).hostname
            elif data["status"] != "error" or not isinstance(data.get("error"), dict):
                raise CacheError("Invalid page status or missing source error.")
            elif not _individual_page_failure(data["error"]):
                raise FetchError("Page retrieval failed without a confirmed URL-specific cause.")
            elif known and known.snippet.strip():
                marker = "[Snippet fallback] "
                if page_limit <= len(marker):
                    raise FetchError("Document character limit is too small for a labelled snippet fallback.")
                text = (marker + known.snippet)[:page_limit]
                title, status = known.title, "snippet_fallback"
            else:
                raise PageEvidenceUnavailable(record)
            document = Document(doc_id="web-" + _hash(url)[:20], title=title, url=url,
                                text=text, context=text, snippet=known.snippet if known else text[:300],
                                rank=known.rank if known else 0, gold=False)
            self._log("fetch", url=url, status=status, cache_hit=cached, cached_at=record["created_at"],
                      cache_path=str(self._cache_path("pages", key)), cache_sha256=record["sha256"],
                      final_url=data.get("final_url"), error=data.get("error"), retained_snippet=known.snippet if status == "snippet_fallback" else None,
                      page_char_limit=page_limit,
                      doc_id=document.doc_id, context_sha256=_hash(text), latency_s=time.monotonic() - started)
            return document
        except Exception as exc:
            # Do not log a raw rejected URL: it could itself contain credentials.
            self._log("fetch", url=safe_url, url_hash=_hash(str(original_url)), status="error", error=_error_info(exc),
                      source_error=record["data"].get("error") if record else None,
                      **({"cache_hit": cached, "cached_at": record["created_at"],
                          "cache_path": str(self._cache_path("pages", key)), "cache_sha256": record["sha256"]}
                         if record else {}),
                      latency_s=time.monotonic() - started)
            if isinstance(exc, (FetchError, CacheError)):
                raise
            raise FetchError(f"Page retrieval failed ({type(exc).__name__}); see retrieval log.") from None

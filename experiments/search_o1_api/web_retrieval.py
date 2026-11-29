"""Search-engine results and bounded, deterministic webpage extraction.

Yahoo/DuckDuckGo use optional ``ddgs==9.16.1`` with an explicitly checked backend.
Brave uses GET https://api.search.brave.com/res/v1/web/search (web.results),
documented at https://api-dashboard.search.brave.com/api-reference/web/search/get.
No search provider or page is contacted by the constructor.
"""

from __future__ import annotations

import gzip
import hashlib
import http.client
import importlib.metadata
import importlib.util
import io
import ipaddress
import json
import math
import os
import re
import socket
import string
import tempfile
import time
from dataclasses import replace
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode, urljoin, urlsplit, urlunsplit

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


class RetrievalError(RuntimeError):
    pass


class SearchError(RetrievalError):
    pass


class FetchError(RetrievalError):
    def __init__(self, message: str, *, reason: str | None = None):
        self.reason = reason
        super().__init__(message)


class UnsafeURLError(FetchError):
    pass


class CacheError(RetrievalError):
    pass


class CacheMissError(CacheError, SearchError):
    """A missing replay entry, distinct from a cached empty search result."""

    def __init__(self, kind: str):
        self.kind = kind
        super().__init__(f"Retrieval cache miss ({kind}); web_cache_only forbids network retrieval.")


class HTTPFailure(FetchError):
    def __init__(self, status: int):
        self.status = status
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
    if isinstance(exc, CacheMissError):
        result["cache_kind"] = exc.kind
    return result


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
                raise HTTPFailure(response.status)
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
                 "web_cache_only": self.cache_only, "paper_defaults": self.paper_defaults, **data}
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

    def _provider_search(self, query: str, k: int) -> tuple[list[dict], dict]:
        if self.provider not in WEB_PROVIDERS:
            raise SearchError("Unsupported web provider; automatic fallback is refused.")
        if self.provider in SDK_PROVIDERS:
            DDGS = _sdk_class(self.provider)
            results = DDGS(timeout=self.timeout).text(query, max_results=k, backend=self.provider)
            try:
                version = importlib.metadata.version("ddgs")
            except importlib.metadata.PackageNotFoundError:
                version = "unknown"
            return list(results), {"library": "ddgs", "version": version, "backend": self.provider}
        if len(query) > 600 or len(query.split()) > 75:
            raise SearchError("Brave query exceeds its 600-character/75-word limit.")
        key = _brave_key(self.key_env)
        response = _download(BRAVE_ENDPOINT + "?" + urlencode({"q": query, "count": k}),
                             timeout=self.timeout, headers={"Accept": "application/json", "X-Subscription-Token": key},
                             redirects=False)
        payload = json.loads(response["body"])
        if not isinstance(payload, dict) or "error" in payload or not isinstance(payload.get("web", {}), dict):
            raise SearchError("Brave returned an invalid/error response.")
        results = payload.get("web", {}).get("results", [])
        if not isinstance(results, list):
            raise SearchError("Brave returned invalid search results.")
        return results, {"endpoint": BRAVE_ENDPOINT, "library": "stdlib-http.client", "backend": "brave"}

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
        try:
            if not isinstance(query, str) or not query.strip():
                raise SearchError("Search query must be nonempty text.")
            k = max(0, int(k))
            if k == 0:
                self._log(operation, query=query, status="zero_limit", requested_k=0, results=[])
                return []
            docs, metadata = self._lookup(query, k)
            selections = {}
            if fetch_pages:
                expanded = []
                for doc in docs:
                    page = self.fetch(doc.url)
                    context = page.context
                    if self.paper_defaults and context.startswith("[Snippet fallback] "):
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
            self._log(operation, query=query, status="ok" if docs else "no_results", **metadata,
                      context_radius=self.max_doc_chars if self.paper_defaults and fetch_pages else None,
                      results=[{"doc_id": d.doc_id, "url": d.url, "rank": d.rank,
                                "context_mode": selections.get(d.url), "context_sha256": _hash(d.context)} for d in docs],
                      latency_s=time.monotonic() - started)
            return docs
        except Exception as exc:
            self._log(operation, query=query if isinstance(query, str) else None, status="error",
                      error=_error_info(exc), latency_s=time.monotonic() - started)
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
                    data = {"status": "error", "url": url, "error": _error_info(exc)}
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
            elif known and known.snippet.strip():
                marker = "[Snippet fallback] "
                if page_limit <= len(marker):
                    raise FetchError("Document character limit is too small for a labelled snippet fallback.")
                text = (marker + known.snippet)[:page_limit]
                title, status = known.title, "snippet_fallback"
            else:
                raise FetchError("Page retrieval failed and no search snippet is available.")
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
                      latency_s=time.monotonic() - started)
            if isinstance(exc, (FetchError, CacheError)):
                raise
            raise FetchError(f"Page retrieval failed ({type(exc).__name__}); see retrieval log.") from None

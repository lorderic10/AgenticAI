"""Frozen-pool BM25 retrieval.

The original Search-o1 code uses Bing plus Jina.  For the controlled test we
use the ten HotpotQA paragraphs shipped with each question and rank them with a
small, deterministic BM25 implementation.  No network and no external index.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import replace
from typing import Iterable, Protocol

from .data import Document


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class RetrievalBackend(Protocol):
    """Shared pool/web interface; only ``search`` automatically fetches pages."""

    def search(self, query: str, k: int) -> list[Document]: ...

    def search_snippets(self, query: str, k: int) -> list[Document]: ...

    def fetch(self, url: str) -> Document: ...


class BM25Retriever:
    backend = "pool"
    is_web = False

    def __init__(self, documents: list[Document], *, k1: float = 1.5, b: float = 0.75):
        self.documents = list(documents)
        self._selected: dict[str, Document] = {}
        self.k1 = k1
        self.b = b
        self._tokens = [tokenize(d.title + "\n" + d.text) for d in self.documents]
        self._lengths = [len(t) for t in self._tokens]
        self._avgdl = sum(self._lengths) / max(1, len(self._lengths))
        self._df: Counter[str] = Counter()
        for toks in self._tokens:
            self._df.update(set(toks))
        n = len(self.documents)
        self._idf = {
            term: math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            for term, df in self._df.items()
        }

    def _score(self, query_tokens: list[str], idx: int) -> float:
        if not query_tokens:
            return 0.0
        tf = Counter(self._tokens[idx])
        dl = self._lengths[idx]
        score = 0.0
        for term in query_tokens:
            freq = tf.get(term, 0)
            if not freq:
                continue
            idf = self._idf.get(term, 0.0)
            denom = freq + self.k1 * (1.0 - self.b + self.b * dl / max(self._avgdl, 1e-9))
            score += idf * (freq * (self.k1 + 1.0)) / denom
        return score

    def search(self, query: str, k: int) -> list[Document]:
        q_tokens = tokenize(query)
        scored = [(self._score(q_tokens, i), i) for i in range(len(self.documents))]
        scored.sort(key=lambda x: (-x[0], x[1]))
        if all(score <= 0.0 for score, _ in scored):
            # Deterministic fallback: the first k paragraphs in dataset order.
            scored = [(0.0, i) for i in range(len(self.documents))]
        out: list[Document] = []
        for rank, (score, idx) in enumerate(scored[: max(0, k)], start=1):
            out.append(self.documents[idx].with_rank(rank, score))
        self._selected.update({doc.url: doc for doc in out})
        return out

    def search_snippets(self, query: str, k: int) -> list[Document]:
        return [replace(doc, text=doc.snippet, context="") for doc in self.search(query, k)]

    def fetch(self, url: str) -> Document:
        if url in self._selected:
            return self._selected[url]
        for doc in self.documents:
            if doc.url == url:
                return doc
        raise KeyError("URL is not present in this question's document pool.")


def retrieval_recall(docs: Iterable[Document], supporting_titles: Iterable[str]) -> float:
    wanted = {t.strip() for t in supporting_titles if t.strip()}
    if not wanted:
        return 0.0
    got = {d.title.strip() for d in docs}
    return len(wanted & got) / len(wanted)


def format_documents_for_rag(docs: Iterable[Document]) -> str:
    """Mirror the original run_naive_rag.py document block."""
    blocks: list[str] = []
    for i, doc in enumerate(docs, start=1):
        blocks.append(
            f"**Document {i}:**\n"
            f"**Title:** {doc.title}\n"
            f"**URL:** {doc.url}\n"
            f"**Snippet:** {doc.snippet}\n"
            f"**Content:** {doc.context}\n"
        )
    return "\n".join(blocks)


def format_documents_for_refiner(docs: Iterable[Document]) -> str:
    """Mirror the JSON blocks passed to Reason-in-Documents."""
    blocks: list[str] = []
    for i, doc in enumerate(docs, start=1):
        blocks.append(
            f"**Web Page {i}:**\n"
            + json.dumps(doc.to_prompt_dict(), ensure_ascii=False, indent=2)
            + "\n"
        )
    return "\n".join(blocks)

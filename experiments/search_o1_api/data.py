"""Benchmark loading through the unified ``benchmarks`` package."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlsplit

from benchmarks import get_question, list_benchmarks, load_questions

from .config import RunConfig


def slugify(text: str, max_len: int = 60) -> str:
    """A filesystem- and URL-safe slug with no path separators."""
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    text = re.sub(r"-+", "-", text).strip("-")
    if not text:
        text = "item"
    return text[:max_len].rstrip("-")


def safe_key(text: str, max_len: int = 80) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("._-")
    return (text or "item")[:max_len]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    url: str
    snippet: str
    context: str
    score: float = 0.0
    rank: int = 0
    gold: bool = False

    def to_prompt_dict(self) -> dict[str, Any]:
        return {
            "id": self.rank or 0,
            "title": self.title,
            "url": self.url,
            "site_name": urlsplit(self.url).hostname if self.url.startswith(("https://", "http://")) else "benchmark",
            "date": "",
            "snippet": self.snippet,
            "context": self.context,
        }

    def with_rank(self, rank: int, score: float) -> "Document":
        return replace(self, rank=rank, score=score)


@dataclass
class BenchmarkQuestion:
    dataset: str
    split: str
    qid: str
    question: str
    category: str
    task_type: str
    subject: str | None
    difficulty: str | None
    choices: dict[str, str]
    gold_answers: list[str]
    reference_solution: str | None
    documents: list[Document]
    supporting_facts: list[dict[str, Any]]
    test_cases: list[dict[str, Any]]
    metadata: dict[str, Any]
    source: dict[str, Any]
    retrieval_pool: str
    record: dict[str, Any]

    @property
    def question_key(self) -> str:
        return f"{safe_key(self.dataset)}__{safe_key(self.split)}__{safe_key(self.qid)}"

    @property
    def has_documents(self) -> bool:
        return bool(self.documents)

    @property
    def supporting_titles(self) -> list[str]:
        return [
            str(fact.get("title", ""))
            for fact in self.supporting_facts
            if fact.get("title")
        ]

    @property
    def missing_gold_titles(self) -> list[str]:
        pool_titles = {d.title for d in self.documents}
        return [t for t in self.supporting_titles if t not in pool_titles]

    @property
    def question_with_choices(self) -> str:
        if not self.choices:
            return self.question
        lines = [self.question.strip(), "", "Choices:"]
        for label in sorted(self.choices):
            lines.append(f"{label}. {self.choices[label].strip()}")
        return "\n".join(lines)

    @property
    def is_code(self) -> bool:
        return self.task_type == "code_generation"

    @property
    def is_choice(self) -> bool:
        return self.task_type == "multiple_choice"


def _first_snippet(text: str, limit: int = 320) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit]
    m = re.search(r"[.!?](?:\s|$)", cut)
    if m:
        return cut[: m.end()].strip()
    return cut.rstrip() + "..."


def _paragraph_context(text: str, max_doc_chars: int) -> str:
    text = text.strip()
    if len(text) <= max_doc_chars:
        return text
    cut = text[:max_doc_chars]
    m = re.search(r"[.!?](?:\s|$)", cut)
    if m and m.end() > max_doc_chars // 2:
        cut = cut[: m.end()]
    return cut.rstrip() + "\n\n[... truncated by the test harness ...]"


def _document_from_record(
    record: dict[str, Any],
    qid: str,
    index: int,
    supporting_titles: set[str],
    cfg: RunConfig,
) -> Document:
    title = str(record.get("title") or f"Document {index + 1}")
    text = str(record.get("text") or "")
    if not text and record.get("sentences"):
        text = " ".join(str(s).strip() for s in record["sentences"])
    url = record.get("url") or f"pool://{qid}/{slugify(title)}-{index + 1}"
    return Document(
        doc_id=str(record.get("id") or f"{qid}::{index}"),
        title=title,
        text=text,
        url=str(url),
        snippet=_first_snippet(text),
        context=_paragraph_context(text, cfg.max_doc_chars),
        gold=title in supporting_titles,
    )


def build_question(record: dict[str, Any], cfg: RunConfig) -> BenchmarkQuestion:
    metadata = record.get("metadata") or {}
    supporting = list(record.get("supporting_facts") or [])
    supporting_titles = {
        str(fact.get("title", "")) for fact in supporting if fact.get("title")
    }
    docs = [
        _document_from_record(doc, str(record["id"]), i, supporting_titles, cfg)
        for i, doc in enumerate(record.get("documents") or [])
    ]
    gold = record.get("gold_answers")
    if isinstance(gold, str):
        gold = [gold]
    return BenchmarkQuestion(
        dataset=str(record["dataset"]),
        split=str(record["split"]),
        qid=str(record["id"]),
        question=str(record["question"]),
        category=str(record.get("category") or ""),
        task_type=str(record.get("task_type") or "short_answer"),
        subject=record.get("subject"),
        difficulty=record.get("difficulty"),
        choices={str(k): str(v) for k, v in (record.get("choices") or {}).items()},
        gold_answers=[str(g) for g in (gold or [])],
        reference_solution=record.get("reference_solution"),
        documents=docs,
        supporting_facts=supporting,
        test_cases=list(record.get("test_cases") or []),
        metadata=metadata,
        source=dict(record.get("source") or {}),
        retrieval_pool=(
            str(metadata.get("retrieval_pool") or "provided_context")
            if docs
            else "none"
        ),
        record=record,
    )


def benchmark_catalog(root: str | Path | None = None) -> dict[str, dict[str, Any]]:
    return {entry["id"]: entry for entry in list_benchmarks(root=root)}


def default_split(dataset: str, root: str | Path | None = None) -> str:
    return benchmark_catalog(root)[dataset]["default_split"]


def load_benchmark_questions(
    dataset: str,
    *,
    split: str | None = None,
    ids: Iterable[str | int] | None = None,
    limit: int | None = None,
    task_type: str | None = None,
    subject: str | None = None,
    difficulty: str | None = None,
    root: str | Path | None = None,
) -> list[BenchmarkQuestion]:
    records = load_questions(
        dataset,
        split=split,
        ids=list(ids) if ids else None,
        limit=limit,
        task_type=task_type,
        subject=subject,
        difficulty=difficulty,
        root=root,
    )
    return [build_question(record, RunConfig()) for record in records]


def load_one(
    dataset: str,
    qid: str | int,
    *,
    split: str | None = None,
    cfg: RunConfig | None = None,
    root: str | Path | None = None,
) -> BenchmarkQuestion:
    record = get_question(dataset, qid, split=split, root=root)
    return build_question(record, cfg or RunConfig())


def record_fingerprint(record: dict[str, Any]) -> str:
    return sha256_text(
        json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )


def document_fingerprint(docs: Iterable[Document]) -> str:
    payload = [
        {
            "doc_id": d.doc_id,
            "title": d.title,
            "url": d.url,
            "context_sha256": sha256_text(d.context),
        }
        for d in docs
    ]
    return sha256_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )

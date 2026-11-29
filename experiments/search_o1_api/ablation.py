"""Evidence matching and strict replay for the Search-o1 refiner ablation.

A shared retrieval cache does not establish equal evidence: generated queries
can diverge. This module compares ordered, exact prompt-visible documents and
queries, and can replay a captured sequence only when each request matches.
Historical prompt pairs are counterfactual inputs, not new model outcomes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .data import BenchmarkQuestion, Document
from .markdown import code_block
from .prompting import search_result_block
from .records import append_jsonl, sha256_text, write_json, write_text
from .retrieval import format_documents_for_refiner


class EvidenceMismatchError(RuntimeError):
    """A replay request does not match the next captured evidence step."""


def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()


def _question_hash(question: str, choices: dict) -> str:
    return _hash({"question": question, "choices": choices})


def question_identity(q: BenchmarkQuestion) -> dict[str, str]:
    return {"dataset": q.dataset, "split": q.split, "qid": q.qid,
            "question_sha256": _question_hash(q.question, q.choices)}


def control_settings(cfg) -> dict[str, Any]:
    """Settings that must agree before treating runs as a controlled pair."""
    names = (
        "model", "tokenizer_path", "prompt_family", "thinking", "temperature",
        "top_p", "top_k", "repetition_penalty", "seed", "max_tokens_per_call",
        "max_refiner_tokens", "max_context_tokens", "max_total_output_tokens",
        "max_search_limit", "max_turns", "top_k_docs", "max_doc_chars",
        "retrieval_backend", "web_provider", "paper_defaults",
    )
    return {name: getattr(cfg, name) for name in names}


def evidence_step(q: BenchmarkQuestion, *, method: str, query: str, index: int,
                  turn: int, top_k: int, backend: str,
                  documents: list[Document]) -> dict[str, Any]:
    payload = [doc.to_prompt_dict() for doc in documents]
    record = {"schema_version": 1, **question_identity(q), "method": method,
              "query_index": index, "turn": turn, "query": query,
              "top_k": top_k, "backend": backend, "documents": payload,
              "documents_sha256": _hash(payload)}
    record["evidence_sha256"] = _hash({
        "query": query, "top_k": top_k, "documents": payload,
    })
    return record


def _validate_step(record: dict) -> dict:
    if (not isinstance(record.get("query"), str)
            or not isinstance(record.get("documents"), list)
            or not isinstance(record.get("top_k"), int)
            or isinstance(record["top_k"], bool) or record["top_k"] <= 0):
        raise ValueError("Malformed captured evidence step.")
    documents_hash = _hash(record["documents"])
    evidence_hash = _hash({key: record[key] for key in ("query", "top_k", "documents")})
    for key, expected in (("documents_sha256", documents_hash), ("evidence_sha256", evidence_hash)):
        if key in record and record[key] != expected:
            raise ValueError(f"Captured evidence has an invalid {key}.")
        record[key] = expected
    return record


def _manifest_identity(method_dir: Path) -> dict[str, Any]:
    current_metadata = method_dir / "ablation.json"
    if current_metadata.is_file():
        metadata = json.loads(current_metadata.read_text(encoding="utf-8"))
        if metadata.get("question_identity"):
            return metadata["question_identity"]
    manifest = method_dir.parent / "manifest.json"
    if not manifest.is_file():
        return {}
    saved = json.loads(manifest.read_text(encoding="utf-8"))
    benchmark, question = saved.get("benchmark", {}), saved.get("question", {})
    identity = {"dataset": benchmark.get("dataset"), "split": benchmark.get("split"),
                "qid": benchmark.get("id")}
    if isinstance(question.get("question"), str):
        identity["question_sha256"] = _question_hash(question["question"], question.get("choices", {}))
    return {key: value for key, value in identity.items() if value is not None}


def load_evidence(method_dir: str | Path) -> list[dict[str, Any]]:
    """Read current evidence logs or reconstruct historical qNN records.

    An existing empty evidence log is authoritative (e.g. a dry run), so stale
    qNN files from an older run are never substituted for it.
    """
    method_dir = Path(method_dir)
    identity = _manifest_identity(method_dir)
    path = method_dir / "evidence.jsonl"
    if path.is_file():
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        records = []
        for source in method_dir.glob("q*.json"):
            saved = json.loads(source.read_text(encoding="utf-8"))
            if "query_index" not in saved or "retrieval" not in saved:
                continue
            retrieval = saved["retrieval"]
            record = {**identity, **{key: saved[key] for key in ("dataset", "split", "qid") if key in saved},
                      "schema_version": 1, "method": method_dir.name,
                      "query_index": saved["query_index"], "turn": saved["turn"],
                      "query": saved["query"], "top_k": retrieval["top_k"],
                      "backend": retrieval["backend"], "documents": retrieval["documents"],
                      "source_file": source.name, "reconstructed": True}
            records.append(record)
        records.sort(key=lambda row: row["query_index"])
    for index, record in enumerate(records, start=1):
        if record.get("query_index") != index:
            raise ValueError("Evidence steps must be consecutive and unique, starting at one.")
        _validate_step(record)
        for key, expected in identity.items():
            if key in record and record[key] != expected:
                raise ValueError("Evidence identity conflicts with its run manifest.")
            record.setdefault(key, expected)
    return records


def _document(payload: dict) -> Document:
    """Reconstruct exactly the fields the existing Document prompt format emits."""
    doc = Document(doc_id="replay-" + _hash(payload)[:20], title=payload["title"],
                   text=payload["context"], context=payload["context"],
                   url=payload["url"], snippet=payload["snippet"], rank=payload["id"])
    if doc.to_prompt_dict() != payload:
        raise ValueError("Captured document cannot be replayed without changing prompt-visible fields.")
    return doc


class EvidenceReplayRetriever:
    """Replay exact query/k steps; never substitute documents or contact a service."""

    backend = "evidence_replay"
    is_web = False

    def __init__(self, source: Path, steps: list[dict], *, log_path: Path | None = None):
        self.source = source
        self.steps = steps
        self.position = 0
        self.log_path = log_path

    @classmethod
    def from_method_dir(cls, source: str | Path, *, question: BenchmarkQuestion,
                        log_path: Path | None = None) -> "EvidenceReplayRetriever":
        source = Path(source)
        if not source.is_dir():
            raise ValueError("Replay source must be an existing method directory.")
        steps = load_evidence(source)
        expected = question_identity(question)
        identity = _manifest_identity(source)
        for row in steps:
            for key in expected:
                if key not in row:
                    raise ValueError("Replay source lacks a verifiable question identity.")
                if row[key] != expected[key]:
                    raise EvidenceMismatchError(f"Replay source has a different {key}.")
            for payload in row["documents"]:
                _document(payload)
        if not steps and identity != expected:
            raise ValueError("Empty replay source lacks the expected question identity.")
        return cls(source, steps, log_path=log_path)

    @property
    def replay_status(self) -> dict[str, Any]:
        return {"source": str(self.source), "consumed_steps": self.position,
                "available_steps": len(self.steps), "all_consumed": self.position == len(self.steps)}

    def search(self, query: str, k: int) -> list[Document]:
        event = {"operation": "search", "backend": self.backend,
                 "query": query, "requested_k": k, "replay_step": self.position + 1}
        try:
            if self.position >= len(self.steps):
                raise EvidenceMismatchError("No further captured evidence step is available.")
            step = self.steps[self.position]
            if query != step["query"] or k != step["top_k"]:
                event.update(expected_query=step["query"], expected_k=step["top_k"])
                raise EvidenceMismatchError("Query or top-k diverged from the captured evidence sequence.")
            documents = [_document(payload) for payload in step["documents"]]
            self.position += 1
            event.update(status="ok", evidence_sha256=step["evidence_sha256"])
            return documents
        except EvidenceMismatchError as exc:
            event.update(status="evidence_mismatch", error=str(exc))
            raise
        finally:
            if self.log_path is not None:
                append_jsonl(self.log_path, event)

    def search_snippets(self, query: str, k: int) -> list[Document]:
        raise EvidenceMismatchError("Refiner-ablation replay supports only full-document search().")

    def fetch(self, url: str) -> Document:
        raise EvidenceMismatchError("Refiner-ablation replay does not substitute URL fetches.")


def _metadata(method_dir: Path) -> dict:
    path = method_dir / "ablation.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def compare_evidence(left_dir: str | Path, right_dir: str | Path) -> dict[str, Any]:
    left_dir, right_dir = Path(left_dir), Path(right_dir)
    left, right = load_evidence(left_dir), load_evidence(right_dir)
    left_meta, right_meta = _metadata(left_dir), _metadata(right_dir)
    settings_known = bool(left_meta.get("control_settings") and right_meta.get("control_settings"))
    settings_identical = settings_known and left_meta["control_settings"] == right_meta["control_settings"]
    identity_known = bool(left_meta.get("question_identity") and right_meta.get("question_identity"))
    same_identity = identity_known and left_meta["question_identity"] == right_meta["question_identity"]
    same_initial_prompt = bool(left_meta.get("initial_prompt_sha256")) and (
        left_meta["initial_prompt_sha256"] == right_meta.get("initial_prompt_sha256"))
    intervention_verified = left_meta.get("refiner_enabled") is True and right_meta.get("refiner_enabled") is False
    comparisons = []
    for index in range(max(len(left), len(right))):
        a = left[index] if index < len(left) else None
        b = right[index] if index < len(right) else None
        comparisons.append({"query_index": index + 1,
                            "left_query": a["query"] if a else None,
                            "right_query": b["query"] if b else None,
                            "same_query": a is not None and b is not None and a["query"] == b["query"],
                            "same_top_k": a is not None and b is not None and a["top_k"] == b["top_k"],
                            "same_documents": a is not None and b is not None and a["documents"] == b["documents"],
                            "same_evidence": a is not None and b is not None and a["evidence_sha256"] == b["evidence_sha256"],
                            "left_evidence_sha256": a["evidence_sha256"] if a else None,
                            "right_evidence_sha256": b["evidence_sha256"] if b else None})
    evidence_identical = (len(left) == len(right) and all(row["same_evidence"] for row in comparisons)
                          if comparisons else None)
    completed = left_meta.get("status") == right_meta.get("status") == "finished"
    eligible = bool(comparisons) and evidence_identical and settings_identical and same_identity and same_initial_prompt and completed and intervention_verified
    return {"schema_version": 1, "left_method": left_dir.name, "right_method": right_dir.name,
            "left_steps": len(left), "right_steps": len(right), "steps": comparisons,
            "evidence_identical": evidence_identical, "control_settings_known": settings_known,
            "control_settings_identical": settings_identical, "question_identity_identical": same_identity,
            "initial_prompt_identical": same_initial_prompt, "both_finished": completed,
            "refiner_intervention_verified": intervention_verified,
            "assessment": ("verified_pair" if eligible else "no_search_steps_to_compare" if not comparisons
                           else "diverged_evidence" if not evidence_identical else "incomplete_or_different_controls"),
            "eligible_controlled_pair": eligible,
            "interpretation": ("Same initial prompt, controls and captured evidence; the refiner intervention also changes token expenditure."
                               if eligible else "Not an established controlled refiner pair; inspect missing steps, query/document divergence, controls and completion status."),
            "limitations": ["Independent model generations can diverge after the intervention.",
                            "Equal retrieval caches alone do not establish equal evidence.",
                            "No causal answer-quality improvement is established by document matching alone."]}


def write_ablation_comparison(run_dir: str | Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    report = compare_evidence(run_dir / "search_o1", run_dir / "search_o1_raw")
    write_json(run_dir / "ablation_comparison.json", report)
    lines = ["# Refiner ablation comparison", "", report["interpretation"], "",
             f"- Controlled pair established: **{report['eligible_controlled_pair']}**",
             f"- Exact ordered evidence identical: **{report['evidence_identical'] if report['evidence_identical'] is not None else 'not applicable'}**",
             f"- Captured search steps: {report['left_steps']} refined / {report['right_steps']} raw", "",
             "| Step | Same query | Same top-k | Same ordered documents |",
             "| --- | --- | --- | --- |"]
    for row in report["steps"]:
        lines.append(f"| {row['query_index']} | {row['same_query']} | {row['same_top_k']} | {row['same_documents']} |")
    lines += ["", "See [ablation_comparison.json](ablation_comparison.json) for exact queries and fingerprints.", ""]
    lines += [f"- {note}" for note in report["limitations"]]
    write_text(run_dir / "ablation_comparison.md", "\n".join(lines) + "\n")
    return report


def raw_query_markdown(q: BenchmarkQuestion, *, query: str, index: int,
                       evidence: dict, information: str, main_turn: int) -> str:
    return "\n".join([
        f"# Raw document injection {index} — {q.dataset}/{q.split}/{q.qid}", "",
        "Search-o1 controller with Reason-in-Documents disabled. No refiner call was made.", "",
        f"**Query:** {query}", "", f"**Evidence SHA256:** `{evidence['evidence_sha256']}`", "",
        "## Unrefined information injected into the main continuation", "",
        code_block(information, "text"), "",
        f"[Return to main turn {main_turn}](main_reasoner.md#turn-{main_turn})", "",
    ])


def build_paired_inputs(source_method_dir: str | Path) -> dict[str, Any]:
    """Reconstruct two alternative inputs at each recorded intervention.

    Both inputs have the same *saved* main prefix, query and document evidence.
    Only the refined branch may have a historical continuation. The raw branch
    is explicitly unexecuted; this function never invokes a model or retriever.
    """
    source = Path(source_method_dir)
    chain = json.loads((source / "main_reasoner.json").read_text(encoding="utf-8"))
    calls_path = source / "calls.jsonl"
    calls = ([json.loads(line) for line in calls_path.read_text(encoding="utf-8").splitlines() if line.strip()]
             if calls_path.is_file() else [])
    main_calls = {row["turn"]: row for row in calls if row.get("role") == "main" and "response" in row}
    refiner_calls = {row["turn"]: row for row in calls if row.get("role") == "refiner" and "response" in row}
    evidence = {row["query_index"]: row for row in load_evidence(source)}
    pairs = []
    for path in sorted(source.glob("q*.json")):
        saved = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(saved.get("refiner_extraction"), dict):
            continue
        step = evidence.get(saved["query_index"])
        if step is None or saved["query"] != step["query"] or saved["retrieval"]["documents"] != step["documents"]:
            raise ValueError("Saved refinement and captured evidence do not match.")
        documents = [_document(payload) for payload in step["documents"]]
        prefix = chain["initial_prompt"] + saved["prev_reasoning_full"]
        refined_info = saved["refiner_extraction"]["info"]
        raw_info = format_documents_for_refiner(documents)
        raw_documents_match = isinstance(saved.get("refiner_prompt"), str) and raw_info in saved["refiner_prompt"]
        refined_prompt = prefix + search_result_block(refined_info)
        raw_prompt = prefix + search_result_block(raw_info)
        next_call = main_calls.get(saved["turn"] + 1)
        refiner_call = refiner_calls.get(saved["query_index"])
        actual_match = next_call["prompt"] == refined_prompt if next_call else None
        refiner_match = (refiner_call["prompt"] == saved.get("refiner_prompt")
                         and refiner_call["response"].get("text") == saved.get("refiner_raw")
                         and refiner_call["response"].get("usage", {}) == saved.get("usage", {})) if refiner_call else None
        refiner_model = refiner_call["response"].get("model") if refiner_call else None
        next_model = next_call["response"].get("model") if next_call else None
        pairs.append({"query_index": saved["query_index"], "query": saved["query"],
                      "source_file": path.name, "evidence_sha256": step["evidence_sha256"],
                      "source_file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "documents_sha256": step["documents_sha256"],
                      "shared_prefix_sha256": sha256_text(prefix), "shared_prefix": prefix,
                      "refined_information": refined_info, "raw_information": raw_info,
                      "refined_prompt": refined_prompt, "raw_prompt": raw_prompt,
                      "refined_prompt_sha256": sha256_text(refined_prompt), "raw_prompt_sha256": sha256_text(raw_prompt),
                      "refined_matches_saved_next_main_call": actual_match,
                      "raw_documents_match_refiner_input": raw_documents_match,
                      "refiner_matches_saved_call": refiner_match,
                      "refiner_model": refiner_model, "next_main_model": next_model,
                      "refiner_prompt": saved.get("refiner_prompt"),
                      "refiner_usage": saved.get("usage", {}),
                      "saved_next_main_usage": next_call["response"].get("usage", {}) if next_call else None,
                      "refined_information_chars": len(refined_info), "raw_information_chars": len(raw_info),
                      "raw_status": "counterfactual_raw_not_executed"})
    return {"schema_version": 1, "source_method_dir": str(source), "pair_count": len(pairs),
            "status": "offline_input_comparison_only", "pairs": pairs,
            "limitations": ["No new raw-branch answers or accuracy measurements were generated.",
                            "Each pair fixes its historical prefix; this is not a freely evolving raw-document run.",
                            "Character lengths are not tokenizer counts or inference costs."]}

"""Extend one saved length-limited first main call through the normal method controller."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import fields, replace
from pathlib import Path

from .client import usage_numbers
from .config import RunConfig
from .data import Document
from .records import append_jsonl, atomic_write_text, sha256_text, utc_now, write_json


class CapturedStandardRetrieval:
    """Rebuild the exact Std RAG input without issuing the original web search again."""

    def __init__(self, path, output_dir):
        self.path = path
        self.output_dir = output_dir
        self.capture = json.loads(path.read_text())

    def search(self, query, k):
        capture = self.capture
        if capture["status"] != "ok" or query != capture["query"] or k != capture["top_k"]:
            raise ValueError("Std RAG query or retrieval settings differ from the captured search.")
        docs = [
            Document(doc_id=str(row["id"]), rank=row["id"], title=row["title"], url=row["url"],
                     snippet=row["snippet"], context=row["context"], text=row["context"], score=score)
            for row, score in zip(capture["documents"], capture["scores"], strict=True)
        ]
        append_jsonl(self.output_dir / "retrieval_calls.jsonl", {
            "at": utc_now(), "operation": "captured_standard_retrieval", "source": str(self.path),
            "search_performed": False, "document_count": len(docs),
        })
        return docs


class Continuation:
    """Client/recorder adapter for one method. Each instance belongs to a single worker.

    The controller and its output budgets see the joined logical completion. The
    regular calls.jsonl always records the actual request and returned suffix.
    finalize() makes manifest totals reflect newly incurred provider usage.
    """

    def __init__(self, source_calls: Path, *, cfg, qid, method, builder, client, recorder,
                 record_sha256, sample_plan_sha256=None, source_sha256=None):
        if client is None:
            raise ValueError("A continuation requires a model client.")
        source = Path(source_calls).resolve()
        if source.name != "calls.jsonl" or source.parent.name != method or source == recorder.path.resolve():
            raise ValueError("A distinct source method call log is required.")
        data = source.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if source_sha256 is not None and digest != source_sha256:
            raise ValueError("The registered source call log changed.")
        lines = data.splitlines()
        if len(lines) != 1:
            raise ValueError("Only a cutoff on the first main call can be continued.")
        row = json.loads(lines[0])
        manifest = json.loads((source.parent.parent / "manifest.json").read_text())
        benchmark = manifest["benchmark"]
        src_result = manifest["methods"][method]
        if (row["method"] != method or row["qid"] != qid or row["role"] != "main" or row["turn"] != 1
                or benchmark["dataset"] != cfg.dataset or benchmark["id"] != qid
                or (cfg.split is not None and cfg.split != benchmark["split"])
                or benchmark["record_sha256"] != record_sha256
                or src_result["status"] != "length" or str(src_result.get("answer") or "").strip()
                or (sample_plan_sha256 is not None and manifest["sample_plan"]["sha256"] != sample_plan_sha256)):
            raise ValueError("The source does not match the unfinished question, method and sample.")

        # Source manifests store global settings; the controller receives per-method settings.
        original = RunConfig(**{f.name: manifest["config"][f.name] for f in fields(RunConfig)
                                if f.name in manifest["config"]}).for_method(method)
        controls = ("model", "base_url", "tokenizer_path", "temperature", "top_p", "top_k",
                    "repetition_penalty", "seed", "thinking", "prompt_family", "paper_defaults",
                    "retrieval_backend", "web_provider", "top_k_docs", "max_doc_chars",
                    "max_search_limit", "max_fetch_limit", "max_turns")
        for key in controls:
            if getattr(original, key) != getattr(cfg, key):
                raise ValueError(f"Continuation setting differs from the original: {key}")
        old = row["response"]
        prompt = row["prompt"]
        prefix = old["text"]
        if (old.get("finish_reason") != "length" or not prefix or old.get("model") != cfg.model
                or old.get("dropped_params") or sha256_text(prompt) != row["prompt_sha256"]
                or sha256_text(prefix) != row["text_sha256"] or old.get("usage", {}).get("estimated")):
            raise ValueError("The source lacks a hash-verified, length-limited completion from the same model.")
        p, c, t = usage_numbers(old.get("usage"))
        if (p <= 0 or c <= 0 or t != p + c or (p, c, t) != tuple(row["tokens"][k] for k in ("prompt", "completion", "total"))
                or c != row["extra"]["effective_max_tokens"]):
            raise ValueError("The source does not have a measured completion at its recorded limit.")
        if prefix.endswith("\ufffd") or any(prefix.endswith(stop[:i]) for stop in row["stop"] for i in range(1, len(stop))):
            raise ValueError("The prefix ends inside a possible character or stop delimiter.")
        self.source = source
        self.row = row
        self.builder = builder
        self.client = client
        self.recorder = recorder
        self.path = recorder.path
        self.request_prompt = prompt + prefix
        self.saved_output = c
        self.saved_input = p
        self.available = min(cfg.max_context_tokens - builder.count_tokens(self.request_prompt),
                             cfg.max_total_output_tokens - c, cfg.max_tokens_per_call - c,
                             cfg.max_context_tokens - builder.count_tokens(prompt) - c)
        if self.available <= 0:
            raise ValueError("The joined prompt has no room to extend the source under the new budgets.")
        self.phase = "ready"
        self.suffix = None
        self.audit_path = self.path.parent / "continuation.json"
        self.audit = {
            "kind": "raw_text_prefix_continuation", "source_calls": str(source), "source_calls_sha256": digest,
            "source_prompt_sha256": row["prompt_sha256"], "source_text_sha256": row["text_sha256"],
            "source_run_id": manifest["run_id"], "dataset": benchmark["dataset"], "split": benchmark["split"],
            "qid": qid, "method": method, "source_input_tokens": p, "source_output_tokens": c,
            "continuation_prompt_sha256": sha256_text(self.request_prompt), "phase": self.phase,
            "provider_state_restored": False, "manifest_token_basis": "new_requests_only",
        }
        write_json(self.audit_path, self.audit)

    def retriever(self, default):
        if self.row["method"] == "std_rag":
            return CapturedStandardRetrieval(self.source.parent / "retrieval.json", self.path.parent)
        return default

    @property
    def last_transport_diagnostics(self):
        return getattr(self.client, "last_transport_diagnostics", None)

    def generate(self, prompt, *, role, stop, max_tokens, **options):
        if self.phase == "extended":
            return self.client.generate(prompt, role=role, stop=stop, max_tokens=max_tokens, **options)
        if (self.phase != "ready" or role != "main" or prompt != self.row["prompt"] or stop != self.row["stop"]):
            raise ValueError("The generated first call differs from its registered prefix. No suffix was requested.")
        allowance = min(self.available, max_tokens - self.saved_output)
        if allowance <= 0:
            raise ValueError("The source already exhausts the effective output allowance.")
        self.phase = "dispatching"
        self.audit.update(phase=self.phase, suffix_max_tokens=allowance)
        write_json(self.audit_path, self.audit)
        self.suffix = self.client.generate(self.request_prompt, stop=stop, max_tokens=allowance, role=role, **options)
        if not self.suffix.usage:
            p = self.builder.count_tokens(self.request_prompt)
            c = self.builder.count_tokens(self.suffix.text)
            self.suffix.usage = {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c, "estimated": True}
        _, c_new, _ = usage_numbers(self.suffix.usage)
        logical_completion = self.saved_output + c_new
        return replace(self.suffix, text=self.row["response"]["text"] + self.suffix.text,
                       usage={"prompt_tokens": self.saved_input, "completion_tokens": logical_completion,
                              "total_tokens": self.saved_input + logical_completion,
                              "estimated": bool(self.suffix.usage.get("estimated"))})

    def record(self, **kwargs):
        if self.phase == "dispatching" and self.suffix is not None:
            kwargs["prompt"] = self.request_prompt
            kwargs["generation"] = self.suffix
            kwargs["extra"] = {**kwargs["extra"], "effective_max_tokens": self.audit["suffix_max_tokens"],
                               "prefix_source_calls_sha256": self.audit["source_calls_sha256"]}
            self.recorder.record(**kwargs)
            self.phase = "extended"
            self.audit.update(phase=self.phase, suffix_sha256=sha256_text(self.suffix.text),
                              suffix_usage=self.suffix.usage)
            write_json(self.audit_path, self.audit)
            return
        self.recorder.record(**kwargs)

    def record_error(self, **kwargs):
        if self.phase == "ready":
            self.audit.update(phase="rejected_before_dispatch", error_type=kwargs["error_type"])
        elif self.phase == "dispatching":
            kwargs["prompt"] = self.request_prompt
            self.recorder.record_error(**kwargs)
            self.audit.update(phase="suffix_failed", error_type=kwargs["error_type"])
        else:
            self.recorder.record_error(**kwargs)
            return
        self.phase = self.audit["phase"]
        write_json(self.audit_path, self.audit)

    def finalize(self, result):
        """Store logical trajectory usage and reconcile public totals to physical calls."""
        # A controller can fail while formatting the accumulated text, after a
        # paid call was already journaled. Physical log rows survive that failure.
        n = p = c = 0
        measured = True
        if self.path.is_file():
            with self.path.open(encoding="utf-8") as log:
                for line in log:
                    response = json.loads(line)["response"]
                    if "text" in response:
                        n += 1
                        i, o, _ = usage_numbers(response.get("usage"))
                        p += i
                        c += o
                    if "error_type" in response or not response.get("usage") or response["usage"].get("estimated"):
                        measured = False
        result.calls = n
        result.prompt_tokens, result.completion_tokens, result.total_tokens = p, c, p + c
        if self.phase == "extended":
            suffix_input, _, _ = usage_numbers(self.suffix.usage)
            self.audit.update(logical_input_tokens=p - suffix_input + self.saved_input,
                              logical_output_tokens=c + self.saved_output)
            transcript = self.path.parent / "main_reasoner.md"
            if transcript.is_file():
                title, newline, body = transcript.read_text(encoding="utf-8").partition("\n")
                source_link = os.path.relpath(self.source, self.path.parent)
                note = (f"\nThis transcript joins the [saved output prefix](<{source_link}>) to its new suffix. "
                        f"The usage table includes the prefix once. New requests total {p:,} input and {c:,} output tokens. "
                        "See the [continuation record](continuation.json).\n")
                atomic_write_text(transcript, title + newline + note + body)
        self.audit.update(result_status=result.status, new_input_tokens=result.prompt_tokens,
                          new_output_tokens=result.completion_tokens,
                          new_provider_usage_complete=bool(n and measured),
                          known_source_plus_new_input_tokens=self.saved_input + result.prompt_tokens,
                          known_source_plus_new_output_tokens=self.saved_output + result.completion_tokens)
        write_json(self.audit_path, self.audit)
        result.files.append(str(self.audit_path.relative_to(self.path.parent.parent)))

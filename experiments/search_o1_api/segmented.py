"""Continue a new logical main turn when the provider stops at its observed 16K cap."""

from dataclasses import replace
import json

from .client import usage_numbers
from .prompting import BEGIN_SEARCH_QUERY, BEGIN_URL, parse_search_request, parse_tool_request
from .records import sha256_text, write_json


class SegmentedMain:
    """One fresh task. calls.jsonl stores physical requests and main_reasoner.md joins their text."""

    def __init__(self, *, cap, cfg, qid, method, builder, client, recorder):
        if client is None or cfg.dataset != "livecodebench" or cap != 16384:
            raise ValueError("Expected a fresh LiveCodeBench task with the registered 16K provider cap.")
        self.cap, self.cfg, self.qid, self.method = cap, cfg, qid, method
        self.builder, self.client, self.recorder = builder, client, recorder
        self.path = recorder.path
        self.audit_path = self.path.parent / "segmented.json"
        self.extensions = []
        self.logical_turn = 0
        self.extra_turns = 0
        self.pending = None
        self.suffix = None

    @property
    def last_transport_diagnostics(self):
        return getattr(self.client, "last_transport_diagnostics", None)

    def allowance(self, generation, prompt, stop, requested):
        p, c, total = usage_numbers(generation.usage)
        if (generation.finish_reason != "length" or c != self.cap or requested <= c or not generation.text
                or p <= 0 or p + c != total or generation.usage.get("estimated")
                or generation.dropped_params or generation.model != self.cfg.model):
            return 0
        text = generation.text
        delimiters = list(stop or [])
        if self.method in {"search_o1", "search_o1_raw"}:
            if parse_search_request(text) is not None:
                return 0
            delimiters.append(BEGIN_SEARCH_QUERY)
        if self.method == "agentic_rag":
            if parse_tool_request(text) is not None:
                return 0
            delimiters.extend((BEGIN_SEARCH_QUERY, BEGIN_URL))
        if (text.endswith("\ufffd") or any(marker in text or any(text.endswith(marker[:k])
                for k in range(1, len(marker))) for marker in delimiters if marker)):
            return 0
        # requested already incorporates the method's remaining total output budget.
        # Both server usage and retokenizing the concatenation bound the context room.
        return min(requested - c, self.cfg.max_context_tokens - p - c,
                   self.cfg.max_context_tokens - self.builder.count_tokens(prompt + text))

    def generate(self, prompt, *, role, stop, max_tokens, **options):
        self.pending = self.suffix = None
        if role == "main":
            self.logical_turn += 1
        first = self.client.generate(prompt, role=role, stop=stop, max_tokens=max_tokens, **options)
        if role != "main":
            return first
        extra = self.allowance(first, prompt, stop, max_tokens)
        if extra <= 0:
            return first
        # The 32K condition requires at most one extra transport segment per turn.
        c = usage_numbers(first.usage)[1]
        physical_turn = self.logical_turn + self.extra_turns
        self.recorder.record(qid=self.qid, method=self.method, role=role, turn=physical_turn,
                             prompt=prompt, stop=stop, generation=first,
                             extra=self.metadata(max_tokens, 1))
        self.extra_turns += 1
        joined_prompt = prompt + first.text
        self.pending = {"prompt": joined_prompt, "max_tokens": extra}
        extension = {"logical_turn": self.logical_turn, "original_max_tokens": max_tokens,
                     "prefix_sha256": sha256_text(first.text), "prefix_tokens": c,
                     "suffix_prompt_sha256": sha256_text(joined_prompt), "suffix_max_tokens": extra,
                     "status": "dispatching"}
        self.extensions.append(extension)
        write_json(self.audit_path, {"status": "in_progress", "extensions": self.extensions})
        self.suffix = self.client.generate(joined_prompt, role=role, stop=stop, max_tokens=extra, **options)
        if not self.suffix.usage:
            p, n = self.builder.count_tokens(joined_prompt), self.builder.count_tokens(self.suffix.text)
            self.suffix.usage = {"prompt_tokens": p, "completion_tokens": n, "total_tokens": p+n, "estimated": True}
        p = usage_numbers(first.usage)[0]
        n = c + usage_numbers(self.suffix.usage)[1]
        return replace(self.suffix, text=first.text + self.suffix.text,
                       usage={"prompt_tokens": p, "completion_tokens": n, "total_tokens": p+n,
                              "estimated": bool(self.suffix.usage.get("estimated"))})

    def metadata(self, effective_limit, segment):
        return {"effective_max_tokens": effective_limit, "retrieval_backend": self.cfg.retrieval_backend,
                "logical_turn": self.logical_turn, "segment_index": segment}

    def record(self, **args):
        logical_turn = args["turn"]
        args["turn"] = logical_turn + self.extra_turns
        if self.pending is None:
            args["extra"] = {**args["extra"], "logical_turn": logical_turn, "segment_index": 1}
        else:
            args.update(prompt=self.pending["prompt"], generation=self.suffix, extra=self.metadata(self.pending["max_tokens"], 2))
            self.extensions[-1].update(status="extended", suffix_finish_reason=self.suffix.finish_reason)
        self.recorder.record(**args)

    def record_error(self, **args):
        logical_turn = args["turn"]
        args["turn"] = logical_turn + self.extra_turns
        args["extra"] = {"logical_turn": logical_turn, "segment_index": 1}
        if self.pending is not None:
            args.update(prompt=self.pending["prompt"], extra=self.metadata(self.pending["max_tokens"], 2))
            self.extensions[-1].update(status="suffix_failed", error_type=args["error_type"])
        self.recorder.record_error(**args)

    def finalize(self, result):
        calls = [json.loads(line) for line in self.path.read_text().splitlines()] if self.path.is_file() else []
        successful = [r for r in calls if r["response"].get("finish_reason") is not None]
        first = [r for r in successful if r["extra"]["segment_index"] == 1]
        inputs = sum(r["tokens"]["prompt"] for r in successful)
        outputs = sum(r["tokens"]["completion"] for r in successful)
        write_json(self.audit_path, {
            "status": "finished", "method_status": result.status, "provider_cap": self.cap,
            "extensions": self.extensions,
            "logical_calls": sum(r["extra"]["segment_index"] == 1 for r in calls),
            "logical_input_tokens": sum(r["tokens"]["prompt"] for r in first),
            "logical_output_tokens": outputs, "new_input_tokens": inputs, "new_output_tokens": outputs,
            "physical_calls": len(calls), "usage_complete": len(calls) == len(successful)
            and all(not r["response"]["usage"].get("estimated") for r in successful),
        })
        result.calls = len(calls)
        result.prompt_tokens, result.completion_tokens, result.total_tokens = inputs, outputs, inputs + outputs
        result.files.append(str(self.audit_path.relative_to(self.path.parent.parent)))

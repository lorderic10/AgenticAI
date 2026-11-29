"""A single small API probe for stop-string and usage behaviour."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from benchmarks import get_question

from .client import DeepInfraClient
from .config import RunConfig
from .data import build_question
from .markdown import details, usage_table
from .prompting import (
    BEGIN_SEARCH_QUERY,
    END_SEARCH_QUERY,
    PromptBuilder,
    split_thinking,
)
from .records import write_json, write_text


def run_probe(args: argparse.Namespace) -> int:
    from .runner import BENCHMARKS_ROOT, _load_tokenizer

    cfg = RunConfig(
        model=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        tokenizer_path=args.tokenizer_path,
        dataset=args.dataset,
        split=args.split,
        thinking=args.thinking,
        timeout_s=args.timeout,
        max_retries=args.max_retries,
        max_tokens_per_call=args.max_tokens,
    )
    bench_root = (
        Path(args.benchmarks_root).expanduser().resolve()
        if args.benchmarks_root
        else BENCHMARKS_ROOT
    )
    records = get_question(
        args.dataset,
        args.id if args.id is not None else 0,
        split=args.split,
        root=bench_root,
    )
    q = build_question(records, cfg)
    if not q.has_documents:
        raise SystemExit(
            f"{q.dataset}/{q.split}/{q.qid} has no retrieval pool; the Search-o1 "
            "probe needs documents. Choose hotpotqa, 2wiki, or musique."
        )
    tokenizer = _load_tokenizer(cfg)
    builder = PromptBuilder(tokenizer, thinking=cfg.thinking)
    user = builder.search_o1_user(q, 4)
    prompt = builder.render_user(user)
    eos = str(getattr(tokenizer, "eos_token", "") or "<|im_end|>")

    try:
        client = DeepInfraClient(cfg)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    gen = client.generate(
        prompt,
        stop=[END_SEARCH_QUERY, eos],
        max_tokens=args.max_tokens,
        role="probe",
    )
    thinking, answer = split_thinking(gen.text)
    payload = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "dataset": q.dataset,
        "split": q.split,
        "qid": q.qid,
        "question": q.question,
        "model": gen.model,
        "finish_reason": gen.finish_reason,
        "usage": gen.usage,
        "latency_s": gen.latency_s,
        "attempts": gen.attempts,
        "prompt": prompt,
        "text": gen.text,
        "has_begin_marker": BEGIN_SEARCH_QUERY in gen.text,
        "has_end_marker": END_SEARCH_QUERY in gen.text,
        "has_think_block": bool(thinking),
        "thinking_open_at_stop": (
            "<think>" in gen.text and "</think>" not in gen.text
        ),
        "answer_part": answer,
        "dropped_params": gen.dropped_params,
        "raw": gen.raw,
    }
    out_dir = (
        Path(args.out_root).expanduser().resolve()
        / "_probe"
        / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "probe.json", payload)

    lines = [
        f"# API probe — {q.dataset}/{q.split}/{q.qid}",
        "",
        f"- **Model:** `{gen.model}`",
        f"- **Finish reason:** `{gen.finish_reason}`",
        f"- **Begin marker present:** `{payload['has_begin_marker']}`",
        f"- **End marker present:** `{payload['has_end_marker']}`",
        f"- **Thinking block present:** `{payload['has_think_block']}`",
        f"- **Thinking still open at stop:** `{payload['thinking_open_at_stop']}`",
        f"- **Dropped params:** `{gen.dropped_params}`",
        "",
        "## Usage",
        "",
        usage_table(gen.usage),
        "",
        "## Raw output",
        "",
        details("Probe response", gen.text),
        "",
        "## Rendered prompt",
        "",
        details("Exact raw prompt sent to the completion endpoint", prompt),
        "",
        "## Interpretation notes",
        "",
        "- A `stop` finish without the end marker is expected: OpenAI-compatible APIs "
        "usually strip the stop string. The harness appends it when the text still "
        "contains a begin marker.",
        "- If the response ends inside `<think>` with `finish_reason=length`, the "
        "per-call cap is too small for this prompt.",
        "- Compare the reported `usage` fields with the local tokenizer count.",
        "",
    ]
    write_text(out_dir / "probe.md", "\n".join(lines))
    print(f"probe written: {out_dir / 'probe.md'}")
    print(
        f"finish_reason={gen.finish_reason!r} "
        f"begin={payload['has_begin_marker']} end={payload['has_end_marker']}"
    )
    return 0

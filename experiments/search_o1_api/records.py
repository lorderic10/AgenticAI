"""Run paths, JSONL call records, and small file helpers."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .client import Generation, usage_numbers
from .archive_paths import path_from_question_key


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class RunPaths:
    out_root: Path
    question_key: str
    run_id: str

    @property
    def run_dir(self) -> Path:
        return self.out_root / path_from_question_key(self.question_key) / self.run_id

    def method_dir(self, method: str) -> Path:
        return self.run_dir / method

    def ensure(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def rel(self, target: Path, start: Path) -> str:
        return os.path.relpath(target, start=start).replace(os.sep, "/")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def atomic_write_text(path: Path, text: str) -> None:
    """Commit a file with a single rename so concurrent readers see complete data."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with temporary:
            temporary.write(text)
        os.replace(temporary.name, path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=False) + "\n")


def append_jsonl(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(value, ensure_ascii=False, sort_keys=False) + "\n")


class CallRecorder:
    """One JSONL record per model call, including the exact raw prompt."""

    def __init__(self, path: Path):
        self.path = path

    def record(
        self,
        *,
        qid: str,
        method: str,
        role: str,
        turn: int,
        prompt: str,
        stop: list[str] | None,
        generation: Generation,
        extra: dict[str, Any] | None = None,
    ) -> None:
        prompt_tokens, completion_tokens, total_tokens = usage_numbers(generation.usage)
        record = {
            "ts": utc_now(),
            "qid": qid,
            "method": method,
            "role": role,
            "turn": turn,
            "prompt": prompt,
            "prompt_sha256": sha256_text(prompt),
            "stop": stop,
            "response": {
                "text": generation.text,
                "finish_reason": generation.finish_reason,
                "model": generation.model,
                "id": generation.response_id,
                "usage": generation.usage,
                "latency_s": round(generation.latency_s, 3),
                "attempts": generation.attempts,
                "dropped_params": generation.dropped_params,
            },
            "text_sha256": sha256_text(generation.text),
            "tokens": {
                "prompt": prompt_tokens,
                "completion": completion_tokens,
                "total": total_tokens,
            },
        }
        if extra:
            record["extra"] = extra
        if getattr(generation, "transport_events", None):
            record["response"]["transport_events"] = generation.transport_events
        if getattr(generation, "transport_elapsed_s", None) is not None:
            record["response"]["transport_elapsed_s"] = generation.transport_elapsed_s
        append_jsonl(self.path, record)

    def record_error(
        self,
        *,
        qid: str,
        method: str,
        role: str,
        turn: int,
        prompt: str,
        stop: list[str] | None,
        error: str,
        error_type: str,
        transport: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        record = {
            "ts": utc_now(),
            "qid": qid,
            "method": method,
            "role": role,
            "turn": turn,
            "prompt": prompt,
            "prompt_sha256": sha256_text(prompt),
            "stop": stop,
            "response": {"error": error, "error_type": error_type},
            "tokens": {"prompt": 0, "completion": 0, "total": 0},
        }
        if extra:
            record["extra"] = extra
        if transport:
            record["response"].update(attempts=transport["attempts"], transport_events=transport["events"],
                                       transport_elapsed_s=transport["elapsed_s"])
            record["tokens"] = {"prompt": None, "completion": None, "total": None}
        append_jsonl(self.path, record)


def sum_usage(records: Iterable[dict[str, Any]]) -> dict[str, int]:
    prompt = completion = total = 0
    calls = 0
    for r in records:
        tokens = r.get("tokens") or {}
        prompt += int(tokens.get("prompt", 0) or 0)
        completion += int(tokens.get("completion", 0) or 0)
        total += int(tokens.get("total", 0) or 0)
        calls += 1
    return {"calls": calls, "prompt": prompt, "completion": completion, "total": total}

"""Model client abstraction and the DeepInfra raw-completion backend."""

from __future__ import annotations

import os
import random
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Protocol

from openai import OpenAI

from .config import RunConfig

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
except Exception:
    pass


@dataclass
class Generation:
    text: str
    finish_reason: str | None
    usage: dict[str, Any] = field(default_factory=dict)
    model: str = ""
    response_id: str = ""
    latency_s: float = 0.0
    attempts: int = 1
    raw: dict[str, Any] | None = None
    dropped_params: list[str] = field(default_factory=list)


class ModelClient(Protocol):
    def generate(
        self,
        prompt: str,
        *,
        stop: list[str] | None,
        max_tokens: int,
        role: str,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        repetition_penalty: float | None = None,
        seed: int | None = None,
    ) -> Generation: ...


def usage_numbers(usage: dict[str, Any] | None) -> tuple[int, int, int]:
    usage = usage or {}
    prompt = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
    completion = int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)
    total = int(usage.get("total_tokens", prompt + completion) or (prompt + completion))
    return prompt, completion, total


class DeepInfraClient:
    """OpenAI-compatible raw-text completion client for DeepInfra.

    ``client.completions.create`` is used deliberately: the harness needs a
    continuation of a partially generated assistant string, not a chat turn
    with a hidden reasoning channel.
    """

    def __init__(self, cfg: RunConfig, *, api_key: str | None = None):
        key = api_key or os.environ.get(cfg.api_key_env)
        if not key:
            raise RuntimeError(
                f"{cfg.api_key_env} is not set. Export it or use --dry-run. "
                "The key is never written to the run directory."
            )
        self.cfg = cfg
        self._client = OpenAI(
            api_key=key,
            base_url=cfg.base_url,
            timeout=cfg.timeout_s,
            max_retries=0,
        )

    def generate(
        self,
        prompt: str,
        *,
        stop: list[str] | None,
        max_tokens: int,
        role: str,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        repetition_penalty: float | None = None,
        seed: int | None = None,
    ) -> Generation:
        temperature = self.cfg.temperature if temperature is None else temperature
        top_p = self.cfg.top_p if top_p is None else top_p
        top_k = self.cfg.top_k if top_k is None else top_k
        repetition_penalty = (
            self.cfg.repetition_penalty if repetition_penalty is None else repetition_penalty
        )
        if seed is None:
            seed = self.cfg.seed

        extra_body: dict[str, Any] = {
            "top_k": top_k,
            "repetition_penalty": repetition_penalty,
        }
        dropped: list[str] = []
        use_seed = seed is not None
        last_error: Exception | None = None

        for attempt in range(1, self.cfg.max_retries + 2):
            try:
                t0 = time.monotonic()
                kwargs: dict[str, Any] = {
                    "model": self.cfg.model,
                    "prompt": prompt,
                    "max_tokens": max(1, int(max_tokens)),
                    "temperature": temperature,
                    "top_p": top_p,
                    "stop": stop or None,
                }
                if use_seed:
                    kwargs["seed"] = seed
                if extra_body:
                    kwargs["extra_body"] = dict(extra_body)

                response = self._client.completions.create(**kwargs)
                latency = time.monotonic() - t0
                choice = response.choices[0] if response.choices else None
                text = (choice.text if choice is not None else "") or ""
                finish = choice.finish_reason if choice is not None else None
                raw = response.model_dump() if hasattr(response, "model_dump") else None
                usage = raw.get("usage", {}) if isinstance(raw, dict) else {}
                return Generation(
                    text=text,
                    finish_reason=finish,
                    usage=usage or {},
                    model=str(getattr(response, "model", self.cfg.model) or self.cfg.model),
                    response_id=str(getattr(response, "id", "") or ""),
                    latency_s=latency,
                    attempts=attempt,
                    raw=raw,
                    dropped_params=dropped,
                )
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                status = getattr(exc, "status_code", None)
                message = str(exc).lower()

                # Some OpenAI-compatible gateways reject provider-specific
                # sampling fields.  Retry once without them and record that.
                if status == 400 and (
                    "top_k" in message or "repetition_penalty" in message or "seed" in message
                ):
                    changed = False
                    if "top_k" in message and "top_k" not in dropped:
                        extra_body.pop("top_k", None)
                        dropped.append("top_k")
                        changed = True
                    if "repetition_penalty" in message and "repetition_penalty" not in dropped:
                        extra_body.pop("repetition_penalty", None)
                        dropped.append("repetition_penalty")
                        changed = True
                    if "seed" in message and use_seed:
                        use_seed = False
                        dropped.append("seed")
                        changed = True
                    if changed:
                        continue

                retryable = status in (408, 409, 429, 500, 502, 503, 504)
                retryable = retryable or (status is None and ("timeout" in message or "connection" in message))
                if retryable and attempt <= self.cfg.max_retries:
                    time.sleep(min(2 ** (attempt - 1), 20) + random.random())
                    continue
                raise

        assert last_error is not None
        raise last_error


class FakeClient:
    """Scripted client for the offline self-test; never used for results."""

    def __init__(self, responses: list[Generation]):
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate(self, prompt: str, **kwargs: Any) -> Generation:
        self.calls.append({"prompt": prompt, **kwargs})
        if not self.responses:
            raise RuntimeError("FakeClient has no scripted response left")
        return self.responses.pop(0)

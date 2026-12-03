"""Model client abstraction and the DeepInfra raw-completion backend."""

from __future__ import annotations

import os
import random
import time
import math
from contextlib import nullcontext
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Protocol

from openai import APIConnectionError, OpenAI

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
    transport_events: list[dict[str, Any]] = field(default_factory=list)
    transport_elapsed_s: float | None = None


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


def _retry_delay(exc: Exception, attempt: int) -> float:
    """Honor provider backoff on HTTP errors, with jitter for simultaneous workers."""
    delay = min(2 ** (attempt - 1), 20)
    headers = getattr(getattr(exc, "response", None), "headers", {})
    retry_after = headers.get("Retry-After")
    if retry_after:
        try:
            seconds = float(retry_after)
        except ValueError:
            try:
                date = parsedate_to_datetime(retry_after)
                seconds = (date - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                seconds = 0.0
        if math.isfinite(seconds):
            delay = max(delay, seconds)
    return delay + random.random()


def _transport_event(attempt, outcome, elapsed, *, exc=None, backoff=0.0):
    """Only fixed diagnostics; never exception messages, requests or headers."""
    names, visited = [], set()
    cause = exc
    while isinstance(cause, BaseException) and id(cause) not in visited and len(visited) < 8:
        visited.add(id(cause))
        name = type(cause).__name__
        if name not in names:
            names.append(name)
        cause = cause.__cause__ if cause.__cause__ is not None else cause.__context__
    status = getattr(exc, "status_code", None)
    return {"attempt": attempt, "outcome": outcome, "exception_types": names,
            "http_status": status if type(status) is int else None,
            "elapsed_s": round(max(0.0, elapsed), 6), "backoff_s": backoff}


class DeepInfraClient:
    """OpenAI-compatible raw-text completion client for DeepInfra.

    ``client.completions.create`` is used deliberately: the harness needs a
    continuation of a partially generated assistant string, not a chat turn
    with a hidden reasoning channel.
    """

    def __init__(self, cfg: RunConfig, *, api_key: str | None = None, on_rate_limit=None, sdk_client=None,
                 request_gate=None):
        key = api_key or os.environ.get(cfg.api_key_env)
        if not key:
            raise RuntimeError(
                f"{cfg.api_key_env} is not set. Export it or use --dry-run. "
                "The key is never written to the run directory."
            )
        self.cfg = cfg
        self.on_rate_limit = on_rate_limit
        self.request_gate = request_gate
        self.last_transport_diagnostics: dict[str, Any] | None = None
        self._client = sdk_client if sdk_client is not None else OpenAI(
            api_key=key,
            base_url=cfg.base_url,
            timeout=cfg.timeout_s,
            max_retries=0,
        )

    def _transport_snapshot(self, events, started, *, exc=None):
        diagnostics = {"attempts": len(events), "events": [dict(event) for event in events],
                       "elapsed_s": round(max(0.0, time.monotonic() - started), 6)}
        self.last_transport_diagnostics = diagnostics
        if exc is not None:
            try:
                # Preserve the SDK exception class/str and all existing callers.
                exc.search_o1_transport = diagnostics
            except Exception:
                pass  # _call can read the same snapshot from this client.
        return diagnostics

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
        self.last_transport_diagnostics = None
        started = time.monotonic()
        events: list[dict[str, Any]] = []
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

                with getattr(self, "request_gate", None) or nullcontext():
                    t0 = time.monotonic()
                    try:
                        response = self._client.completions.create(**kwargs)
                    except Exception as exc:
                        if getattr(exc, "status_code", None) == 429 and getattr(self, "on_rate_limit", None):
                            self.on_rate_limit(_retry_delay(exc, attempt))
                        raise
                latency = time.monotonic() - t0
                choice = response.choices[0] if response.choices else None
                text = (choice.text if choice is not None else "") or ""
                finish = choice.finish_reason if choice is not None else None
                raw = response.model_dump() if hasattr(response, "model_dump") else None
                usage = raw.get("usage", {}) if isinstance(raw, dict) else {}
                events.append(_transport_event(attempt, "success", latency))
                diagnostics = self._transport_snapshot(events, started)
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
                    transport_events=diagnostics["events"],
                    transport_elapsed_s=diagnostics["elapsed_s"],
                )
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                elapsed = time.monotonic() - t0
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
                        outcome = "parameter_fallback" if attempt <= self.cfg.max_retries else "final_error"
                        events.append(_transport_event(attempt, outcome, elapsed, exc=exc))
                        self._transport_snapshot(events, started, exc=exc)
                        continue

                retryable = status in (408, 409, 429, 500, 502, 503, 504)
                # The SDK wraps transport timeouts as APITimeoutError, a subclass
                # of APIConnectionError whose message is "Request timed out.".
                retryable = retryable or isinstance(exc, (APIConnectionError, TimeoutError, ConnectionError))
                retryable = retryable or (status is None and ("timeout" in message or "connection" in message))
                if retryable and attempt <= self.cfg.max_retries:
                    delay = _retry_delay(exc, attempt)
                    events.append(_transport_event(attempt, "retry", elapsed, exc=exc, backoff=delay))
                    self._transport_snapshot(events, started, exc=exc)
                    time.sleep(delay)
                    continue
                events.append(_transport_event(attempt, "final_error", elapsed, exc=exc))
                self._transport_snapshot(events, started, exc=exc)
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

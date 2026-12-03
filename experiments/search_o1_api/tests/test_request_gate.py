"""Offline checks for independent worker and per-account request concurrency."""

import json
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import openai

from experiments.search_o1_api import high_limit_scheduler as scheduler
from experiments.search_o1_api.client import DeepInfraClient
from experiments.search_o1_api.config import RunConfig


def completion():
    return httpx.Response(200, json={
        "id": "offline", "object": "text_completion", "created": 1, "model": "offline",
        "choices": [{"index": 0, "text": "OK", "finish_reason": "stop"}],
    })


class ModelRequestGateTests(unittest.TestCase):
    def exercise_independent_caps(self, workers, limit):
        """Fill all worker slots, block the SDK requests in flight, then release them together."""
        ready = threading.Barrier(workers, timeout=20)
        saturated = threading.Event()
        release = threading.Event()
        lock = threading.Lock()
        calls = in_flight = peak = 0

        def handler(request):
            nonlocal calls, in_flight, peak
            with lock:
                calls += 1
                in_flight += 1
                peak = max(peak, in_flight)
                if in_flight == limit:
                    saturated.set()
            try:
                if not release.wait(25):
                    raise AssertionError("Reader did not release simulated requests.")
                return completion()
            finally:
                with lock:
                    in_flight -= 1

        tasks = [dict(id=str(n), dataset="math") for n in range(workers)]
        gate = scheduler.ModelRequestGate(limit)
        transport = httpx.Client(transport=httpx.MockTransport(handler))
        with tempfile.TemporaryDirectory() as temp, openai.OpenAI(
                api_key="offline", base_url="https://unused.invalid/v1", http_client=transport, max_retries=0) as api:
            path = Path(temp)
            cfg = RunConfig(max_retries=0)

            def run_one(task, folder):
                ready.wait()
                client = DeepInfraClient(cfg, api_key="offline", sdk_client=api, request_gate=gate)
                result = client.generate("question", role="main", stop=None, max_tokens=8)
                return "complete" if result.text == "OK" else "failed"

            with ThreadPoolExecutor(max_workers=1) as observer:
                work = observer.submit(scheduler.run_schedule, path, tasks, run_one, lambda *_: "pending",
                                       start_workers=workers, max_workers=workers, poll_s=.015,
                                       ramp_s=60, cooldown_s=1, request_gate=gate)
                try:
                    self.assertTrue(saturated.wait(20))
                    deadline = time.monotonic() + 10
                    while time.monotonic() < deadline:
                        report_file = path / "progress.json"
                        report = json.loads(report_file.read_bytes()) if report_file.exists() else {}
                        if report.get("model_requests", {}).get("active") == limit:
                            break
                        time.sleep(.015)
                    self.assertEqual(len(report["active"]), workers)
                    self.assertEqual(report["model_requests"]["active"], limit)
                    self.assertEqual(calls, limit)
                finally:
                    release.set()
                self.assertEqual(work.result(timeout=30), 0)
            report = json.loads((path / "progress.json").read_text())
            self.assertEqual(report["model_requests"], dict(active=0, peak=limit, target=limit, limit=limit))
            self.assertEqual((peak, calls, in_flight), (limit, workers, 0))

    def test_worker_count_can_exceed_actual_provider_calls(self):
        self.exercise_independent_caps(workers=12, limit=6)

    def test_cooldown_shared_by_concurrent_callers_and_recovers(self):
        now = [100.]
        clock = SimpleNamespace(monotonic=lambda: now[0])
        later = threading.Event()
        with patch.object(scheduler, "time", clock):
            gate = scheduler.ModelRequestGate(8)
            gate.on_rate_limit(30)
            gate.on_rate_limit(5)
            self.assertEqual((gate.target, gate.resume_at), (4, 130.))

            def waiting():
                with gate:
                    later.set()

            with ThreadPoolExecutor(max_workers=1) as pool:
                waiter = pool.submit(waiting)
                try:
                    self.assertFalse(later.wait(.05))
                    self.assertEqual(gate.snapshot()["active"], 0)
                finally:
                    with gate.condition:
                        now[0] = 131.
                        gate.condition.notify_all()
                waiter.result(timeout=2)
            self.assertEqual(gate.snapshot()["target"], 4)
            now[0] = 151.
            with self.assertRaises(ValueError), gate:
                self.assertEqual(gate.snapshot()["target"], 8)
                raise ValueError("A request failed.")
            self.assertEqual(gate.snapshot()["active"], 0)

    def test_fallback_and_retries_reacquire_the_provider_slot(self):
        gate = scheduler.ModelRequestGate(2)
        calls = []
        now = [100.]

        def handler(request):
            self.assertEqual(gate.snapshot()["active"], 1)
            calls.append(json.loads(request.content))
            if len(calls) == 1:
                return httpx.Response(400, json={"error": {"message": "top_k unsupported"}})
            if len(calls) == 2:
                return httpx.Response(429, headers={"Retry-After": "30"}, json={"error": {"message": "busy"}})
            return completion()

        def advance(_):
            self.assertEqual(gate.snapshot()["active"], 0)
            now[0] = gate.resume_at + 1.

        def pressure(delay):
            self.assertEqual(gate.snapshot()["active"], 1)
            gate.on_rate_limit(delay)

        transport = httpx.Client(transport=httpx.MockTransport(handler))
        with openai.OpenAI(api_key="offline", base_url="https://unused.invalid/v1",
                           max_retries=0, http_client=transport) as api:
            client = DeepInfraClient(RunConfig(max_retries=2), api_key="offline", sdk_client=api,
                                     request_gate=gate, on_rate_limit=pressure)
            with patch.object(scheduler, "time", SimpleNamespace(monotonic=lambda: now[0])), \
                 patch("experiments.search_o1_api.client.time.sleep", side_effect=advance):
                result = client.generate("question", stop=None, max_tokens=8, role="refiner")
        self.assertEqual((result.attempts, result.text), (3, "OK"))
        self.assertIn("top_k", calls[0])
        self.assertNotIn("top_k", calls[1])
        self.assertEqual(gate.snapshot(), dict(active=0, peak=1, target=1, limit=2))


if __name__ == "__main__":
    unittest.main()

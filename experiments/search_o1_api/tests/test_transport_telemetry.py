"""Mocked SDK transport diagnostics never duplicate sensitive call contents."""

import json
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import httpx
import openai

from experiments.search_o1_api.client import DeepInfraClient, Generation
from experiments.search_o1_api.config import RunConfig
from experiments.search_o1_api.database import _usage
from experiments.search_o1_api.methods import TokenTracker, _call
from experiments.search_o1_api.records import CallRecorder


class TransportTelemetryTests(TestCase):
    @contextmanager
    def client(self, handler, *, retries=2):
        cfg = RunConfig(max_retries=retries, base_url="https://example.test/v1")
        http = httpx.Client(transport=httpx.MockTransport(handler))
        with openai.OpenAI(api_key="fixture-secret-key", base_url=cfg.base_url, max_retries=0, http_client=http) as api:
            with patch("experiments.search_o1_api.client.OpenAI", return_value=api):
                client = DeepInfraClient(cfg, api_key="fixture-secret-key")
            yield client

    def success(self):
        return httpx.Response(200, json={"id": "fixture", "object": "text_completion", "created": 1,
            "model": "offline", "choices": [{"index": 0, "text": "OK", "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}})

    def generate(self, client):
        return client.generate("fixture-private-prompt", role="main", stop=None, max_tokens=8)

    def assert_safe(self, events):
        for event in events:
            self.assertEqual(set(event), {"attempt", "outcome", "exception_types", "http_status", "elapsed_s", "backoff_s"})
            self.assertGreaterEqual(event["elapsed_s"], 0)
        serialized = json.dumps(events)
        for forbidden in ("fixture-secret-key", "private-error-body", "private-header-value", "fixture-private-prompt", "example.test"):
            self.assertNotIn(forbidden, serialized)

    @patch("experiments.search_o1_api.client.time.sleep")
    @patch("experiments.search_o1_api.client.random.random", return_value=0.25)
    def test_timeout_then_http_retry_then_success_is_logged_without_changing_request(self, random, sleep):
        requests = []
        def handler(request):
            requests.append(request)
            if len(requests) == 1:
                raise httpx.ReadTimeout("private-error-body fixture-secret-key", request=request)
            if len(requests) == 2:
                return httpx.Response(429, headers={"Retry-After": "9", "X-Private": "private-header-value"},
                                      json={"error": {"message": "private-error-body"}})
            return self.success()
        with self.client(handler) as client:
            result = self.generate(client)
        self.assertEqual(result.attempts, 3)
        events = result.transport_events
        self.assertEqual([event["outcome"] for event in events], ["retry", "retry", "success"])
        self.assertIn("APITimeoutError", events[0]["exception_types"])
        self.assertIn("ReadTimeout", events[0]["exception_types"])
        self.assertEqual(events[1]["http_status"], 429)
        self.assertEqual([event["backoff_s"] for event in events], [1.25, 9.25, 0.0])
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [1.25, 9.25])
        self.assertEqual(len({request.content for request in requests}), 1)
        self.assertEqual({name: result.usage[name] for name in ("prompt_tokens", "completion_tokens", "total_tokens")},
                         {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7})
        self.assert_safe(events)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "calls.jsonl"
            CallRecorder(path).record(qid="fixture", method="direct", role="main", turn=1,
                                      prompt="fixture-private-prompt", stop=None, generation=result)
            saved = json.loads(path.read_text())
        self.assertEqual(saved["response"]["transport_events"], events)
        self.assertEqual(saved["response"]["attempts"], 3)
        self.assertIsNotNone(saved["response"]["transport_elapsed_s"])

    @patch("experiments.search_o1_api.client.time.sleep")
    def test_final_read_timeout_preserves_sdk_exception_and_records_actual_attempt_count(self, sleep):
        def handler(request):
            raise httpx.ReadTimeout("private-error-body", request=request)
        with self.client(handler) as client:
            with self.assertRaises(openai.APITimeoutError) as caught:
                self.generate(client)
            diagnostics = caught.exception.search_o1_transport
            self.assertEqual(diagnostics, client.last_transport_diagnostics)
        self.assertEqual(diagnostics["attempts"], 3)
        self.assertEqual([event["outcome"] for event in diagnostics["events"]], ["retry", "retry", "final_error"])
        self.assertEqual(diagnostics["events"][-1]["backoff_s"], 0.0)
        self.assertEqual(sleep.call_count, 2)
        self.assert_safe(diagnostics["events"])

    @patch("experiments.search_o1_api.client.time.sleep")
    def test_final_error_call_log_has_transport_attempts_but_no_invented_usage(self, sleep):
        def handler(request):
            raise httpx.ConnectError("private-error-body", request=request)
        with tempfile.TemporaryDirectory() as root, self.client(handler, retries=1) as client:
            path = Path(root) / "calls.jsonl"
            tracker = TokenTracker(client.cfg)
            with self.assertRaises(openai.APIConnectionError):
                _call(client, SimpleNamespace(count_tokens=lambda text: 5), client.cfg,
                      prompt="fixture-private-prompt", stop=None, max_tokens=8, role="main", turn=1,
                      qid="fixture", method="direct", recorder=CallRecorder(path), tracker=tracker)
            saved = json.loads(path.read_text())
        self.assertEqual(saved["response"]["error_type"], "APIConnectionError")
        self.assertEqual(saved["response"]["attempts"], 2)
        self.assertIn("ConnectError", saved["response"]["transport_events"][-1]["exception_types"])
        self.assertNotIn("usage", saved["response"])
        self.assertEqual(saved["tokens"], {"prompt": None, "completion": None, "total": None})
        self.assertEqual(_usage(saved), (None, None, None))
        self.assertEqual(tracker.completion, 0)
        self.assert_safe(saved["response"]["transport_events"])

    @patch("experiments.search_o1_api.client.time.sleep")
    def test_authentication_error_still_fails_once_and_keeps_compatible_message(self, sleep):
        with self.client(lambda request: httpx.Response(401, json={"error": {"message": "private-error-body"}}), retries=4) as client:
            with self.assertRaises(openai.AuthenticationError) as caught:
                self.generate(client)
        sleep.assert_not_called()
        self.assertIn("private-error-body", str(caught.exception))
        diagnostics = caught.exception.search_o1_transport
        self.assertEqual(diagnostics["attempts"], 1)
        self.assertEqual(diagnostics["events"][0]["http_status"], 401)
        self.assert_safe(diagnostics["events"])

    @patch("experiments.search_o1_api.client.time.sleep")
    def test_existing_parameter_fallback_is_distinct_from_transient_backoff(self, sleep):
        bodies = []
        def handler(request):
            bodies.append(json.loads(request.content))
            if len(bodies) == 1:
                return httpx.Response(400, json={"error": {"message": "top_k not supported"}})
            return self.success()
        with self.client(handler, retries=1) as client:
            result = self.generate(client)
        self.assertEqual(result.dropped_params, ["top_k"])
        self.assertEqual([event["outcome"] for event in result.transport_events], ["parameter_fallback", "success"])
        self.assertEqual(result.transport_events[0]["backoff_s"], 0.0)
        self.assertIn("top_k", bodies[0])
        self.assertNotIn("top_k", bodies[1])
        sleep.assert_not_called()
        with self.client(lambda request: httpx.Response(400, json={"error": {"message": "top_k not supported"}}), retries=0) as client:
            with self.assertRaises(openai.BadRequestError) as caught:
                self.generate(client)
        self.assertEqual(caught.exception.search_o1_transport["attempts"], 1)
        self.assertEqual(caught.exception.search_o1_transport["events"][0]["outcome"], "final_error")

    def test_legacy_generation_and_error_recorders_keep_optional_metadata_absent(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "calls.jsonl"
            recorder = CallRecorder(path)
            recorder.record(qid="fixture", method="direct", role="main", turn=1, prompt="question", stop=None,
                            generation=Generation(text="OK", finish_reason="stop"))
            recorder.record_error(qid="fixture", method="direct", role="main", turn=2, prompt="question", stop=None,
                                  error="legacy diagnostic", error_type="RuntimeError")
            rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertTrue(all("transport_events" not in row["response"] for row in rows))
        self.assertTrue(all("transport_elapsed_s" not in row["response"] for row in rows))
        self.assertNotIn("attempts", rows[1]["response"])

    def test_exception_without_custom_attributes_uses_client_snapshot_without_type_change(self):
        class FixedError(RuntimeError):
            def __setattr__(self, name, value):
                if name == "search_o1_transport":
                    raise ValueError("Custom attributes are unavailable")
                super().__setattr__(name, value)
        client = DeepInfraClient.__new__(DeepInfraClient)
        client.cfg = RunConfig(max_retries=0)
        client._client = SimpleNamespace(completions=SimpleNamespace(create=Mock(side_effect=FixedError("connection failed"))))
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "calls.jsonl"
            with self.assertRaises(FixedError):
                _call(client, SimpleNamespace(count_tokens=lambda text: 5), client.cfg,
                      prompt="question", stop=None, max_tokens=8, role="main", turn=1,
                      qid="fixture", method="direct", recorder=CallRecorder(path), tracker=TokenTracker(client.cfg))
            saved = json.loads(path.read_text())
        self.assertEqual(saved["response"]["error_type"], "FixedError")
        self.assertEqual(saved["response"]["attempts"], 1)
        self.assertEqual(saved["response"]["transport_events"][0]["outcome"], "final_error")

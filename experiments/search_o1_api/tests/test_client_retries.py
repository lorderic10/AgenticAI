import unittest
from unittest.mock import patch

import httpx
import openai

from experiments.search_o1_api.client import DeepInfraClient
from experiments.search_o1_api.config import RunConfig
from experiments.search_o1_api.database import profile_fingerprint, settings_profile


class ClientRetryTests(unittest.TestCase):
    def generate(self, key, handler, max_retries):
        cfg = RunConfig(max_retries=max_retries, base_url="https://example.test/v1")
        http = httpx.Client(transport=httpx.MockTransport(handler))
        with openai.OpenAI(api_key=key, base_url=cfg.base_url, max_retries=0, http_client=http) as api:
            with patch("experiments.search_o1_api.client.OpenAI", return_value=api):
                client = DeepInfraClient(cfg, api_key=key)
            return client.generate("question", role="main", stop=None, max_tokens=8)

    @patch("experiments.search_o1_api.client.time.sleep")
    def test_timeout_and_busy_provider_are_retried(self, sleep):
        calls = []
        def handler(request):
            calls.append(request)
            if len(calls) == 1:
                raise httpx.ReadTimeout("upstream timeout", request=request)
            if len(calls) == 2:
                return httpx.Response(429, headers={"Retry-After": "9"},
                                      json={"error": {"message": "Model busy, retry later"}})
            return httpx.Response(200, json={"id": "test", "object": "text_completion", "created": 1,
                                             "model": "offline", "choices": [{"index": 0, "text": "OK",
                                             "finish_reason": "stop"}]})
        result = self.generate("offline", handler, 2)
        self.assertEqual((result.attempts, result.text), (3, "OK"))
        self.assertEqual(sleep.call_count, 2)
        self.assertGreaterEqual(sleep.call_args.args[0], 9)

    @patch("experiments.search_o1_api.client.time.sleep")
    def test_timeouts_stop_at_configured_limit(self, sleep):
        def handler(request):
            raise httpx.ReadTimeout("disconnected", request=request)
        with self.assertRaises(openai.APITimeoutError):
            self.generate("offline", handler, 1)
        self.assertEqual(sleep.call_count, 1)

    @patch("experiments.search_o1_api.client.time.sleep")
    def test_authentication_failures_return_immediately(self, sleep):
        with self.assertRaises(openai.AuthenticationError):
            self.generate("offline", lambda request: httpx.Response(401, json={"error": "invalid"}), 3)
        sleep.assert_not_called()

    def test_historical_settings_keep_their_own_profile(self):
        cfg = RunConfig()
        historical = cfg.to_dict()
        self.assertNotIn("protocol_revision", settings_profile(historical))
        self.assertEqual(profile_fingerprint(cfg), profile_fingerprint(cfg.public_dict()))
        self.assertNotEqual(profile_fingerprint(historical), profile_fingerprint(cfg))

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from experiments.search_o1_api.client import FakeClient, Generation
from experiments.search_o1_api.config import RunConfig
from experiments.search_o1_api.continuation import Continuation
from experiments.search_o1_api.methods import MethodResult, TokenTracker, _call
from experiments.search_o1_api.records import CallRecorder, write_json


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.cfg = RunConfig(dataset="math500", split="test", max_tokens_per_call=16,
                             max_context_tokens=200, max_total_output_tokens=20)
        self.source = root / "old" / "direct" / "calls.jsonl"
        self.log = root / "new" / "direct" / "calls.jsonl"
        self.prefix = "  old\n"
        self.builder = SimpleNamespace(count_tokens=len)
        old = Generation(self.prefix, "length", {"prompt_tokens": 2, "completion_tokens": 8, "total_tokens": 10},
                         model=self.cfg.model)
        self.fields = dict(qid="test_7", method="direct", role="main", turn=1, prompt="hi", stop=["EOS"])
        CallRecorder(self.source).record(**self.fields, generation=old, extra={"effective_max_tokens": 8})
        write_json(self.source.parent.parent / "manifest.json", {
            "run_id": "original", "config": self.cfg.public_dict(), "methods": {"direct": {"status": "length"}},
            "benchmark": {"id": "test_7", "dataset": "math500", "split": "test", "record_sha256": "question"},
            "sample_plan": {"sha256": "sample"},
        })
        self.client = FakeClient([Generation("suffix", "stop", {"prompt_tokens": 9, "completion_tokens": 2,
                                                                "total_tokens": 11})])

    def setup_session(self, **kw):
        return Continuation(self.source, cfg=self.cfg, qid="test_7", method="direct", builder=self.builder,
                            client=self.client, recorder=CallRecorder(self.log), record_sha256="question",
                            sample_plan_sha256="sample", **kw)

    def call(self, session, tracker, **kw):
        fields = {**self.fields, **kw}
        return _call(session, self.builder, self.cfg, max_tokens=self.cfg.max_tokens_per_call,
                     recorder=session, tracker=tracker, **fields)

    def test_exact_suffix_and_budget_on_following_turns(self):
        saved = self.source.read_bytes()
        session = self.setup_session(source_sha256=hashlib.sha256(saved).hexdigest())
        tracker = TokenTracker(self.cfg)
        result = self.call(session, tracker)
        self.assertEqual(self.client.calls[0]["prompt"], "hi" + self.prefix)
        self.assertEqual(self.client.calls[0]["max_tokens"], 8)
        self.assertEqual(result.text, self.prefix + "suffix")
        self.assertEqual(tracker.completion, 10)
        self.client.responses.append(Generation("later", "stop", {"prompt_tokens": 13, "completion_tokens": 1,
                                                                  "total_tokens": 14}))
        self.call(session, tracker, prompt="next", turn=2)
        self.assertEqual(self.client.calls[1]["max_tokens"], 10)
        records = [json.loads(row) for row in self.log.read_text().splitlines()]
        self.assertEqual(records[0]["response"]["text"], "suffix")
        self.assertEqual(records[0]["prompt"], "hi" + self.prefix)
        measured = MethodResult("direct", "finished", prompt_tokens=tracker.prompt, completion_tokens=tracker.completion,
                                total_tokens=tracker.total)
        session.finalize(measured)
        self.assertEqual((measured.prompt_tokens, measured.completion_tokens, measured.total_tokens), (22, 3, 25))
        self.assertEqual(session.audit["logical_output_tokens"], 11)
        self.assertEqual(self.source.read_bytes(), saved)

    def test_changed_source_context_and_prompt_reject_without_dispatch(self):
        with self.assertRaisesRegex(ValueError, "changed"):
            self.setup_session(source_sha256="stale")
        self.cfg.max_tokens_per_call = 8
        with self.assertRaisesRegex(ValueError, "no room"):
            self.setup_session()
        self.cfg.max_tokens_per_call = 16
        session = self.setup_session()
        with self.assertRaisesRegex(ValueError, "differs"):
            self.call(session, TokenTracker(self.cfg), prompt="changed evidence")
        self.assertFalse(self.client.calls)
        self.assertFalse(self.log.exists())
        self.assertEqual(session.audit["phase"], "rejected_before_dispatch")

    def test_failed_suffix_logs_actual_request(self):
        session = self.setup_session()
        self.client.responses.clear()
        with self.assertRaisesRegex(RuntimeError, "FakeClient"):
            self.call(session, TokenTracker(self.cfg))
        record = json.loads(self.log.read_text())
        self.assertEqual(record["prompt"], "hi" + self.prefix)
        self.assertEqual(record["response"]["error_type"], "RuntimeError")
        self.assertEqual(session.audit["phase"], "suffix_failed")


if __name__ == "__main__":
    unittest.main()

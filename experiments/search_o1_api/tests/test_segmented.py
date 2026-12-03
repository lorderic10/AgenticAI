"""Provider-limited raw completions must preserve tool turns, billing and database attempts."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from experiments.search_o1_api.client import FakeClient, Generation
from experiments.search_o1_api.config import RunConfig
from experiments.search_o1_api.database import _groups
from experiments.search_o1_api.methods import MethodResult, TokenTracker, _call
from experiments.search_o1_api.prompting import BEGIN_URL, END_URL
from experiments.search_o1_api.records import CallRecorder
from experiments.search_o1_api.segmented import SegmentedMain


class SegmentedTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.cfg = RunConfig(dataset="livecodebench", max_context_tokens=40960, max_total_output_tokens=60000,
                             max_tokens_per_call=32768, retrieval_backend="web")
        self.builder = SimpleNamespace(count_tokens=len)
        self.client = FakeClient([])
        self.path = Path(self.temp.name) / "method" / "calls.jsonl"
        self.tracker = TokenTracker(self.cfg)
        self.session = SegmentedMain(cap=16384, cfg=self.cfg, qid="test_1", method="agentic_rag",
                                     builder=self.builder, client=self.client, recorder=CallRecorder(self.path))

    def gen(self, text, n, p=2, finish="stop"):
        return Generation(text, finish, {"prompt_tokens":p,"completion_tokens":n,"total_tokens":p+n},
                          model=self.cfg.model)

    def call(self, turn=1, prompt="hi", role="main"):
        return _call(self.session, self.builder, self.cfg, prompt=prompt, role=role, stop=[END_URL],
                     turn=turn, max_tokens=self.cfg.max_tokens_per_call, qid="test_1", method="agentic_rag",
                     tracker=self.tracker, recorder=self.session)

    def end(self):
        result = MethodResult("agentic_rag", "finished")
        self.session.finalize(result)
        rows = [json.loads(line) for line in self.path.read_text().splitlines()]
        self.assertEqual(len(_groups(list(enumerate(rows, 1)))), 1)
        return result, rows, json.loads((self.path.parent/"segmented.json").read_text())

    def test_multiple_tool_turns_and_measured_billing(self):
        self.client.responses += [self.gen("tool", 20), self.gen("prefix", 16384, finish="length"),
                                  self.gen("suffix", 5, p=16390), self.gen("answer", 3)]
        self.call()
        self.assertEqual(self.call(turn=2,prompt="after tool:").text,"prefixsuffix")
        self.assertEqual(self.client.calls[2]["prompt"], "after tool:prefix")
        self.assertEqual(self.client.calls[2]["max_tokens"], 16384)
        self.call(turn=3)
        result, rows, audit = self.end()
        self.assertEqual([r["turn"] for r in rows],[1,2,3,4])
        self.assertEqual([r["extra"]["logical_turn"] for r in rows],[1,2,2,3])
        self.assertEqual([r["extra"]["segment_index"] for r in rows],[1,1,2,1])
        self.assertEqual(result.prompt_tokens,16396)
        self.assertEqual(self.tracker.prompt,6)
        self.assertEqual(audit["logical_input_tokens"],6)
        self.assertEqual(audit["logical_output_tokens"],16412)
        self.assertEqual(self.tracker.completion,result.completion_tokens)
        self.assertEqual(audit["physical_calls"],4)

    def test_declines_tools_unfinished_marker_and_refiner(self):
        self.client.responses += [self.gen(t,16384,finish="length") for t in (BEGIN_URL + "abc", "end<|end_", "text")]
        self.assertEqual(self.call().finish_reason,"length")
        self.assertEqual(self.call(turn=2).finish_reason,"length")
        self.assertEqual(self.call(turn=2,role="refiner").finish_reason,"length")
        self.assertEqual(len(self.client.calls),3)
        self.assertEqual(self.end()[2]["extensions"],[])

    def test_effective_context_and_total_budget(self):
        self.cfg.max_total_output_tokens=17000
        self.client.responses += [self.gen("p",16384,p=24520,finish="length"), self.gen("ok",2)]
        self.call()
        self.assertEqual(self.client.calls[0]["max_tokens"],17000)
        self.assertEqual(self.client.calls[1]["max_tokens"],56)
        self.assertEqual(self.tracker.completion,16386)

    def test_error_after_cutoff_preserves_paid_first_segment(self):
        self.client.responses += [self.gen("unfinished", 16384, finish="length")]
        with self.assertRaises(RuntimeError):
            self.call()
        result, rows, audit=self.end()
        self.assertEqual(result.completion_tokens,16384)
        self.assertEqual(audit["logical_output_tokens"],16384)
        self.assertFalse(audit["usage_complete"])
        self.assertEqual(rows[1]["prompt"],"hiunfinished")
        self.assertEqual(rows[1]["extra"]["segment_index"],2)
        self.assertEqual(audit["extensions"][0]["status"],"suffix_failed")


if __name__ == "__main__":
    unittest.main()

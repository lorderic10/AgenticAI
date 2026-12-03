"""Checkpoint grading persists once per candidate; all graders are mocked."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.search_o1_api import runner
from experiments.search_o1_api.client import FakeClient, Generation
from experiments.search_o1_api.evaluation import evaluate_methods


class Tokenizer:
    eos_token = "<|im_end|>"

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"] + "\nAssistant: "

    def encode(self, text, **kwargs):
        return text.split()


def grade(value=1.0):
    return {"public_pass_at_1":value,"status":"passed" if value else "failed",
            "infrastructure_status":"ok","scope":"public_tests","tests_total":1,"tests_passed":int(value),"details":[]}


class CodeCheckpointTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.record = {"task_type":"code_generation","test_cases":[{"type":"stdin","input":"","output":"1"}],
                       "metadata":{},"gold_answers":[],"choices":{}}

    def run_code(self, *, interrupt=False):
        client = FakeClient([Generation(text="```python\nprint(1)\n```",finish_reason="stop",
                                       usage={"prompt_tokens":8,"completion_tokens":6})])
        snapshots = []
        publish = runner._publish_manifest
        def capture(paths, header, results, started, *, partial):
            publish(paths, header, results, started, partial=partial)
            snapshots.append(json.loads((paths.run_dir/"manifest.json").read_text()))
            if interrupt and partial:
                raise KeyboardInterrupt
        args = ["run","--dataset","livecodebench","--ids","test_9","--methods","direct",
                "--retrieval-backend","pool","--defer-index","--out-root",str(self.root),"--run-id","checkpoint"]
        with patch.object(runner,"DeepInfraClient",return_value=client), patch.object(runner,"_load_tokenizer",return_value=Tokenizer()), \
                patch.object(runner,"_publish_manifest",side_effect=capture), \
                patch("experiments.search_o1_api.code_eval.grade_code",return_value=grade()) as grader, \
                contextlib.redirect_stdout(io.StringIO()):
            if interrupt:
                with self.assertRaises(KeyboardInterrupt):
                    runner.main(args)
            else:
                self.assertEqual(runner.main(args),0)
        return snapshots, grader.call_count

    def test_partial_to_final_preserves_grade_without_executing_candidate_twice(self):
        snapshots, calls = self.run_code()
        self.assertEqual(calls,1)
        self.assertEqual([row["partial"] for row in snapshots],[True,False])
        for manifest in snapshots:
            result = manifest["methods"]["direct"]
            self.assertEqual(result["public_pass_at_1"],1.0)
            self.assertEqual(result["evaluation"]["code_tests"]["infrastructure_status"],"ok")
            self.assertEqual(len(result["evaluation"]["code_grading_input_sha256"]),64)
        self.assertEqual(snapshots[0]["methods"]["direct"]["evaluation"],snapshots[-1]["methods"]["direct"]["evaluation"])

    def test_interruption_after_checkpoint_retains_code_grade(self):
        snapshots, calls = self.run_code(interrupt=True)
        self.assertEqual(calls,1)
        self.assertEqual(len(snapshots),1)
        saved = json.loads((self.root/"livecodebench/test_9/checkpoint/manifest.json").read_text())
        self.assertTrue(saved["partial"])
        self.assertEqual(saved["methods"]["direct"]["evaluation"]["raw"]["public_pass_at_1"],1.0)

    def test_later_direct_recomputes_backoff_while_reusing_its_candidate_grade(self):
        methods = {"search_o1":{"status":"missing_boxed","answer":""}}
        initial = evaluate_methods(self.record,methods)
        methods["search_o1"]["evaluation"] = initial["search_o1"]
        self.assertIsNone(initial["search_o1"]["backoff"]["public_pass_at_1"])
        methods["direct"] = {"status":"finished","answer":"print(1)"}
        with patch("experiments.search_o1_api.code_eval.grade_code",return_value=grade()) as grader:
            checkpoint = evaluate_methods(self.record,methods)
            for method, result in checkpoint.items():
                methods[method]["evaluation"] = result
            final = evaluate_methods(self.record,methods)
        self.assertEqual(grader.call_count,1)
        self.assertEqual(final["search_o1"]["raw"]["public_pass_at_1"],0.0)
        self.assertEqual(final["search_o1"]["backoff"]["public_pass_at_1"],1.0)
        self.assertEqual(final["search_o1"]["backoff_source"],"direct")

    def test_changed_candidate_cannot_reuse_old_grade(self):
        methods = {"direct":{"status":"finished","answer":"print(1)"}}
        with patch("experiments.search_o1_api.code_eval.grade_code",side_effect=[grade(),grade(0.0)]) as grader:
            first = evaluate_methods(self.record,methods)
            methods["direct"]["evaluation"] = first["direct"]
            methods["direct"]["answer"] = "print(0)"
            changed = evaluate_methods(self.record,methods)
        self.assertEqual(grader.call_count,2)
        self.assertEqual(changed["direct"]["raw"]["public_pass_at_1"],0.0)


if __name__ == "__main__":
    unittest.main()

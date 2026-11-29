import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.search_o1_api.client import FakeClient, Generation
from experiments.search_o1_api.evaluation import evaluate_archive
from experiments.search_o1_api.runner import main
from experiments.search_o1_api.sample import build_sample_plan, write_sample_plan


class Tokenizer:
    eos_token = "<|im_end|>"

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"] + "\nAssistant: "

    def encode(self, text, **kwargs):
        return text.split()


def generated(text):
    return Generation(text=text, finish_reason="stop", usage={"prompt_tokens":5, "completion_tokens":4})


class ValidityRunnerTests(unittest.TestCase):
    def test_frozen_plan_uses_exact_ids_and_counts_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = build_sample_plan(datasets=["hotpotqa"], quota=2, exclude_seen=False)
            plan_path = root / "plan.json"
            write_sample_plan(plan, plan_path)
            common = ["run", "--dataset", "hotpotqa", "--sample-plan", str(plan_path),
                      "--out-root", str(root / "runs"), "--run-id", "series"]
            empty = evaluate_archive(root / "runs", "series", plan)
            self.assertEqual([r["recorded"] for r in empty["coverage"]], [0]*4)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                main(common + ["--list-ids"])
            self.assertEqual(out.getvalue().splitlines(), plan["benchmarks"][0]["ids"])
            with self.assertRaises(SystemExit):
                main(common + ["--limit","1"])
            with patch("experiments.search_o1_api.runner._load_tokenizer", return_value=Tokenizer()), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(common + ["--dry-run"]), 0)
            report = evaluate_archive(root / "runs", "series", plan)
            self.assertEqual({r["outcome"] for r in report["attempts"]}, {"dry_run"})
            self.assertEqual(len(report["attempts"]), 8)
            self.assertEqual({r["backend"] for r in report["attempts"]}, {"web"})
            self.assertTrue(all(r["recorded"] == 0 for r in report["coverage"]))
            saved = next((root / "runs").glob("*/*/record.json"))
            record = json.loads(saved.read_text())
            record["gold_answers"] = ["changed"]
            saved.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                evaluate_archive(root / "runs", "series")

    def test_paired_ablation_run_and_strict_replay(self):
        query = "<|begin_search_query|>topic<|end_search_query|>"
        refined = "**Final Information** Evidence."
        done = r"\boxed{yes}"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = ["run", "--dataset","hotpotqa", "--ids","dev_3", "--out-root",tmp,
                    "--methods","search_o1,search_o1_raw", "--top-k-docs","2"]
            outputs = [query,refined,done,query,done]
            def launch(series, extra, text):
                client = FakeClient([generated(s) for s in text])
                with patch("experiments.search_o1_api.runner.DeepInfraClient", return_value=client), patch(
                    "experiments.search_o1_api.runner._load_tokenizer", return_value=Tokenizer()
                ), contextlib.redirect_stdout(io.StringIO()):
                    return main(args + ["--run-id", series, *extra])
            self.assertEqual(launch("capture", [], outputs), 0)
            capture = root / "hotpotqa__dev__dev_3" / "capture"
            comparison = json.loads((capture/"ablation_comparison.json").read_text())
            self.assertTrue(comparison["eligible_controlled_pair"])
            with patch("experiments.search_o1_api.runner.BM25Retriever", side_effect=AssertionError("live retrieval")):
                self.assertEqual(launch("replay", ["--ablation-replay-from", str(capture/"search_o1")], outputs), 0)
            manifest = json.loads((capture.parent/"replay"/"manifest.json").read_text())
            self.assertEqual(manifest["methods"]["search_o1_raw"]["calls"], 2)
            self.assertEqual(manifest["methods"]["search_o1"]["calls"], 3)
            self.assertTrue(manifest["refiner_ablation"]["eligible_controlled_pair"])

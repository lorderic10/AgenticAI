"""Integration of per-question artifacts, the SQLite index and batch workers."""

import contextlib
import io
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.search_o1_api.client import FakeClient, Generation
from experiments.search_o1_api.archive_paths import iter_manifests
from experiments.search_o1_api.runner import build_parser, main
from experiments.search_o1_api.sample import build_sample_plan, write_sample_plan


class Tokenizer:
    eos_token = "<|im_end|>"

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"] + "\n"

    def encode(self, value, **kwargs):
        return value.split()


class ArchiveRunnerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.archive = self.root / "_runs"
        self.db = self.root / "_db" / "benchmark_results.db"

    def run_direct(self, extra, qid="dev_3"):
        args = ["run", "--dataset", "hotpotqa", "--ids", qid, "--methods", "direct",
                "--out-root", str(self.archive), "--run-id", "series", *extra]
        response = Generation(text=r"\boxed{No}", finish_reason="stop", usage={"prompt_tokens":40,"completion_tokens":7})
        with patch("experiments.search_o1_api.runner._load_tokenizer", return_value=Tokenizer()), patch(
            "experiments.search_o1_api.runner.DeepInfraClient", return_value=FakeClient([response])
        ), contextlib.redirect_stdout(io.StringIO()):
            return main(args)

    def test_runs_use_private_layout_and_store_a_separate_attempt_on_force(self):
        parser = build_parser()
        self.assertEqual(parser.parse_args(["run"]).out_root, "tests/_runs")
        self.assertEqual(parser.parse_args(["probe"]).out_root, "tests")
        self.assertEqual(self.run_direct(["--db", str(self.db)]), 0)
        first = next(iter_manifests(self.archive))
        first_hash = first.read_bytes()
        self.assertEqual(self.run_direct(["--db", str(self.db), "--force"]), 0)
        self.assertEqual(first.read_bytes(), first_hash)
        with contextlib.closing(sqlite3.connect(self.db)) as conn:
            values = conn.execute("SELECT method, input_tokens, output_tokens, answer FROM benchmark_results").fetchall()
        self.assertEqual(values, [("direct",40,7,"No")]*2)
        rows = [json.loads(line) for line in (self.archive / "runs.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertFalse(Path(row["manifest"]).is_absolute())
            self.assertTrue((self.archive / row["manifest"]).is_file())

    def test_single_plan_member_in_worker(self):
        plan = build_sample_plan(datasets=["hotpotqa"], quota=2, exclude_seen=False)
        path = self.root / "plan.json"
        write_sample_plan(plan, path)
        qid = plan["benchmarks"][0]["ids"][0]
        args = ["--sample-plan", str(path), "--batch-plan-member", "--defer-index", "--retrieval-backend", "pool"]
        self.assertEqual(self.run_direct(args, qid), 0)
        manifests = list(iter_manifests(self.archive))
        self.assertEqual(len(manifests), 1)
        self.assertEqual(json.loads(manifests[0].read_text())["sample_plan"]["sha256"], plan["sha256"])
        self.assertFalse((self.archive / "runs.jsonl").exists())
        self.assertFalse(self.db.exists())
        with self.assertRaisesRegex(SystemExit, "outside the frozen sample"):
            self.run_direct(args, "not-in-plan")

    def test_single_repair_keeps_plan_hash_and_indexes_without_batch(self):
        plan = build_sample_plan(datasets=["hotpotqa"], quota=1, exclude_seen=False)
        path = self.root / "plan.json"
        write_sample_plan(plan, path)
        qid = plan["benchmarks"][0]["ids"][0]
        flags = ["--plan-member", "--sample-plan", str(path), "--db", str(self.db), "--retrieval-backend", "pool"]
        self.assertEqual(self.run_direct(flags, qid), 0)
        with sqlite3.connect(self.db) as db:
            row = db.execute("SELECT qid, sample_plan_sha256, method FROM benchmark_results").fetchone()
        self.assertEqual(row, (qid, plan["sha256"], "direct"))
        with self.assertRaisesRegex(SystemExit, "outside the frozen sample"):
            self.run_direct(flags, "outside")

    def test_retired_run_name_cannot_shadow_its_historical_reference(self):
        self.assertEqual(self.run_direct([]), 0)
        first = next(iter_manifests(self.archive)).parent
        retired = self.archive / "_trash" / first.relative_to(self.archive)
        retired.parent.mkdir(parents=True)
        first.rename(retired)
        with self.assertRaisesRegex(SystemExit, "already exists"):
            self.run_direct([])
        self.assertEqual(self.run_direct(["--force"]), 0)
        self.assertTrue((first.with_name(first.name + "__retry_2") / "manifest.json").is_file())
        self.assertTrue((retired / "manifest.json").is_file())

    def test_completed_method_survives_interrupted_worker(self):
        with patch("experiments.search_o1_api.runner.run_std_rag", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_direct(["--defer-index", "--methods", "direct,std_rag"])
        manifest = json.loads(next(iter_manifests(self.archive)).read_text())
        self.assertTrue(manifest["partial"])
        self.assertEqual(list(manifest["methods"]), ["direct"])
        self.assertEqual(manifest["methods"]["direct"]["answer"], "No")
        self.assertEqual(main(["import-db", "--runs-root", str(self.archive), "--db", str(self.db)]), 0)
        with contextlib.closing(sqlite3.connect(self.db)) as conn:
            self.assertEqual(conn.execute("SELECT method, valid_final FROM benchmark_results").fetchall(), [("direct", 1)])

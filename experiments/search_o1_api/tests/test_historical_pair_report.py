"""Historical evidence checks retain URL differences and require actual raw runs."""

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from experiments.search_o1_api.ablation import load_evidence
from experiments.search_o1_api.database import connect_database, import_runs
from experiments.search_o1_api.historical_pair_report import evidence_details, make_report, write_report
from experiments.search_o1_api.tests.test_database import make_run


class HistoricalPairReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def evidence(self, name, url):
        directory = self.root / name
        directory.mkdir()
        (directory / "ablation.json").write_text(json.dumps({
            "control_settings":{"model":"test"},"question_identity":{"dataset":"toy","split":"test","qid":"test_0"},
            "initial_prompt_sha256":"same","status":"finished","refiner_enabled":name == "search_o1"}))
        (directory / "evidence.jsonl").write_text(json.dumps({"query_index":1,"query":"a fact","top_k":3,
            "documents":[{"id":1,"title":"Fact","url":url,"site_name":"benchmark","snippet":"A fact.","context":"The same fact."}]})+"\n")
        return directory

    def test_equal_text_with_different_urls_is_not_exact_or_controlled_evidence(self):
        left, right = self.evidence("search_o1", "pool://old/1"), self.evidence("search_o1_raw", "pool://new/1")
        result = evidence_details(left, right)
        self.assertTrue(result["document_text_identical"])
        self.assertTrue(result["url_only_divergence"])
        self.assertFalse(result["evidence_identical"])
        self.assertFalse(result["eligible_controlled_pair"])

    def test_pending_raw_has_no_invented_answer_score_or_usage(self):
        runs, db = self.root / "_runs", self.root / "index.db"
        source, _ = make_run(runs, methods={"search_o1":{"status":"finished","answer":"yes"}})
        with connect_database(db) as connection:
            import_runs(connection,runs)
            uid = connection.execute("SELECT attempt_uid FROM benchmark_results").fetchone()[0]
        plan = self.root / "plan.json"
        plan.write_text(json.dumps({"scope":"test","sources":[{"dataset":"hotpotqa","split":"dev","qid":"dev_0",
            "source_path":str(source.relative_to(runs)),"attempt_uid":uid,"run_id":"raw-replicate"}]}))
        journal = self.root / "status.json"
        journal.write_text(json.dumps({uid:{"source":str(source.parent.relative_to(runs)),"raw":"hotpotqa/dev_0/raw-replicate","status":"running"}}))
        result = make_report(plan,journal,runs_root=runs,database=db)
        self.assertEqual((result["actual_pairs"],result["planned_pairs"]),(0,1))
        self.assertIsNone(result["pairs"][0]["raw"])
        output = self.root / "report.json"
        write_report(result,output)
        with output.with_suffix(".csv").open() as handle:
            row = next(csv.DictReader(handle))
        self.assertEqual(row["raw_input"], "")
        self.assertEqual(row["raw_status"], "running")

    def test_legacy_backend_and_split_require_sha_verified_source_and_native_id(self):
        method = self.root / "legacy/search_o1"
        method.mkdir(parents=True)
        source = self.root / "raw.jsonl"
        source.write_text(json.dumps({"id":"dev_0","question":"A question?",
            "metadata":{"context":{"title":["Fact"],"sentences":[["A fact."]]}}})+"\n")
        manifest = {"config":{"dataset":"hotpotqa"},"question":{"qid":"dev_0","question":"A question?","pool_size":1},
            "data":{"path":str(source),"sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
                    "question_id":"dev_0","pool_fingerprint":"recorded-pool-fingerprint"}}
        (method.parent / "manifest.json").write_text(json.dumps(manifest))
        (method / "q01.json").write_text(json.dumps({"query_index":1,"turn":1,"query":"a fact",
            "retrieval":{"top_k":3,"documents":[{"title":"Fact","context":"A fact.","url":"pool://old/1"}]}}))
        step = load_evidence(method)[0]
        self.assertEqual((step["split"],step["backend"]),("dev","pool"))
        source.write_text("Changed source")
        with self.assertRaisesRegex(ValueError,"checksum"):
            load_evidence(method)


if __name__ == "__main__":
    unittest.main()

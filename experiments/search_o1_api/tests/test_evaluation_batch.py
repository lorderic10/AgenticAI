"""Offline batch scoring: first attempts, full frames and historical provenance."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from experiments.search_o1_api.config import RunConfig
from experiments.search_o1_api.data import record_fingerprint
from experiments.search_o1_api.database import connect_database, import_runs, profile_fingerprint
from experiments.search_o1_api.evaluation import (
    _json_hash, add_parser, evaluate_archive, evaluate_batch, render_report, run_evaluation,
)
from experiments.search_o1_api.sample import build_sample_plan, write_sample_plan


class BatchEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.runs = self.root / "_runs"
        self.runs.mkdir()
        self.batches = self.root / "_batches"
        self.directory = self.batches / "series-001"
        (self.directory / "workers").mkdir(parents=True)
        self.bench = self.root / "benchmarks"
        (self.bench / "toyqa").mkdir(parents=True)
        self.records = [{
            "schema_version":1, "dataset":"toyqa", "split":"test", "id":f"test_{i}",
            "task_type":"short_answer", "question":f"A sufficiently long test question number {i}?",
            "gold_answers":["Paris"], "choices":{}, "documents":[], "metadata":{},
            "source":{"id":str(i),"row":i},
        } for i in range(3)]
        file = self.bench / "toyqa" / "test.json"
        file.write_text(json.dumps(self.records))
        self.file_sha = hashlib.sha256(file.read_bytes()).hexdigest()
        catalog = {"schema_version":1,"datasets":{"toyqa":{
            "default_split":"test", "splits":{"test":{"file":"toyqa/test.json", "count":3,"sha256":self.file_sha}},
        }}}
        (self.bench / "catalog.json").write_text(json.dumps(catalog))
        self.cfg = RunConfig(dataset="toyqa", split="test", retrieval_backend="web",
                             benchmarks_root=str(self.bench),out_root=str(self.runs)).public_dict()
        self.profile = profile_fingerprint(self.cfg)
        self.sample = None
        self.jobs = []
        self.freeze()

    def freeze(self):
        source = ({"file":str(self.sample[0]),"plan_id":self.sample[1]["plan_id"],
                   "sha256":self.sample[1]["sha256"]} if self.sample else None)
        selection = {"kind":"sample_plan" if source else "catalog", "sample_plan":source,
            "catalog_sha256":hashlib.sha256((self.bench/"catalog.json").read_bytes()).hexdigest(),
            "groups":[{"dataset":"toyqa", "split":"test", "ids":["test_0","test_1","test_2"],
                       "file_sha256":self.file_sha,"available_count":3}]}
        self.frozen = {"schema_version":1,"series":"series-001", "created_at":"2026-11-27T12:00:00Z",
            "run_settings":self.cfg, "profile_sha256":self.profile, "selection":selection,
            "target_per_split":1,"max_attempts_per_method":2}
        self.frozen["sha256"] = _json_hash({key:self.frozen[key] for key in (
            "profile_sha256","selection","target_per_split","max_attempts_per_method")})
        (self.directory/"plan.json").write_text(json.dumps(self.frozen))

    def manifest(self, qid, run_id, answers, *, start="2026-11-27T12:01:00Z", config=None, sample=True):
        record = self.records[int(qid.rsplit("_",1)[1])]
        path = self.runs / f"toyqa__test__{qid}" / run_id / "manifest.json"
        path.parent.mkdir(parents=True)
        path.with_name("record.json").write_text(json.dumps(record))
        methods = {method:({"status":"finished","answer":value} if isinstance(value,str) else value)
                   for method,value in answers.items()}
        manifest = {"run_id":run_id,"started_at":start,"finished_at":start,
            "config":config or self.cfg,"benchmark":{"dataset":"toyqa","split":"test","id":qid,
            "task_type":"short_answer","record_sha256":record_fingerprint(record)},"methods":methods,
            "sample_plan":({"sha256":self.sample[1]["sha256"]} if sample and self.sample else None)}
        path.write_text(json.dumps(manifest))
        for method,result in methods.items():
            log = path.parent / method / "calls.jsonl"
            log.parent.mkdir()
            response = {"text":"\\boxed{"+result.get("answer","")+"}","usage":{"prompt_tokens":2,"completion_tokens":1},"finish_reason":"stop"}
            if result["status"] == "error":response = {"error":"failure","error_type":"RuntimeError"}
            log.write_text(json.dumps({"ts":start,"role":"main","turn":1,"response":response})+"\n")
        return path

    def journal(self, qid, run_id, methods, *, status="finished", start="2026-11-27T12:01:00Z", manifest=None):
        self.jobs.append({"qid":qid,"run_id":run_id,"methods":methods,"status":status,"started_at":start,
            "manifest":str(manifest or self.runs/f"toyqa__test__{qid}"/run_id/"manifest.json")})
        (self.directory/"workers"/"toyqa__test.json").write_text(json.dumps({
            "dataset":"toyqa","split":"test","plan_sha256":self.frozen["sha256"],"attempts":self.jobs}))

    def evaluate(self, **kwargs):
        return evaluate_batch(self.runs,"series-001",batch_root=self.batches,
                              database=kwargs.pop("database",None),benchmarks_root=self.bench,**kwargs)

    @staticmethod
    def primary(report, method, qid="test_0"):
        return next(r for r in report["first_attempts"] if r["method"]==method and r["qid"]==qid)

    def test_first_missing_and_infrastructure_attempts_not_replaced_by_retry_success(self):
        path = self.manifest("test_0","series-001-a1",{
            "direct":"Paris", "std_rag":{"status":"missing_boxed","answer":""}})
        self.journal("test_0","series-001-a1",["direct","std_rag"],manifest=path)
        path = self.manifest("test_0","series-001-a2",{"std_rag":"Paris"},start="2026-11-27T12:02:00Z")
        self.journal("test_0","series-001-a2",["std_rag"],manifest=path,start="2026-11-27T12:02:00Z")
        path = self.manifest("test_1","series-001-a3",{"search_o1":{"status":"error","error":"RuntimeError: server","answer":""}})
        self.journal("test_1","series-001-a3",["search_o1"],manifest=path)
        path = self.manifest("test_1","series-001-a4",{"search_o1":"Paris"},start="2026-11-27T12:03:00Z")
        self.journal("test_1","series-001-a4",["search_o1"],manifest=path,start="2026-11-27T12:03:00Z")
        (self.directory/"status.json").write_text(json.dumps({"profile_sha256":self.profile,"groups":[{
            "dataset":"toyqa","split":"test","complete":[{"qid":"test_0","methods":{"std_rag":{"id":"quota-chose-the-retry"}}}]}]}))
        report = self.evaluate()
        self.assertEqual(len(report["attempts"]),5)
        self.assertEqual(len(report["first_attempts"]),12)
        self.assertEqual(self.primary(report,"std_rag")["raw"]["em"],0)
        self.assertIsNone(self.primary(report,"search_o1","test_1")["raw"]["em"])
        group = next(g for g in report["groups"] if g["method"]=="std_rag")
        self.assertEqual(group["raw"]["em"],{"n":1,"mean":0})
        self.assertEqual(group["registered"],3)
        self.assertEqual(self.primary(report,"direct","test_2")["outcome"],"not_run")
        self.assertIn("Retry successes",render_report(report))
        self.assertEqual(report["quota_selection_not_used_for_accuracy"][0]["id"],"quota-chose-the-retry")

    def test_prior_matching_attempts_separate_and_later_unrelated_runs_excluded(self):
        self.manifest("test_0","prior-first",{"direct":{"status":"missing_boxed","answer":""}},start="2026-11-27T10:00:00Z")
        self.manifest("test_0","prior-retry",{"direct":"Paris"},start="2026-11-27T11:00:00Z")
        self.manifest("test_1","future-other-series",{"direct":"Paris"},start="2026-11-27T14:00:00Z")
        changed = dict(self.cfg,temperature=.2)
        self.manifest("test_1","prior-other-profile",{"direct":"Paris"},start="2026-11-27T10:00:00Z",config=changed)
        report = self.evaluate()
        self.assertEqual(report["source_counts"],{"historical":2})
        self.assertEqual(self.primary(report,"direct")["raw"]["em"],0)
        self.assertEqual(self.primary(report,"direct")["source_kind"],"historical")
        self.assertEqual(self.primary(report,"direct","test_1")["outcome"],"not_run")

    def test_missing_artifact_failure_counts_as_attempt_running_job_remains_outstanding(self):
        self.journal("test_0","series-001-dead",["direct"],status="failed")
        self.journal("test_1","series-001-running",["direct"],status="running")
        report = self.evaluate()
        self.assertEqual(self.primary(report,"direct")["outcome"],"execution_error")
        self.assertIsNone(self.primary(report,"direct")["raw"]["em"])
        self.assertEqual(self.primary(report,"direct","test_1")["outcome"],"not_run")
        self.assertEqual(len(report["attempts"]),2)

    def test_unverified_log_retry_visible_but_not_used_as_first_profile_matched_answer(self):
        manifest = self.manifest("test_0","prior-original",{
            "direct":{"status":"missing_boxed","answer":""}},start="2026-11-27T10:00:00Z")
        log = manifest.parent/"direct"/"calls.jsonl"
        with log.open("a") as handle:
            handle.write(json.dumps({"ts":"2026-11-27T11:00:00Z","role":"main","turn":1,
                "response":{"text":r"\boxed{Paris}","usage":{"prompt_tokens":1,"completion_tokens":1}}})+"\n")
        report = self.evaluate()
        self.assertEqual(len(report["attempts"]),2)
        retry = next(row for row in report["attempts"] if row["origin"]=="log_retry")
        self.assertFalse(retry["config_verified"])
        self.assertEqual(self.primary(report,"direct")["raw"]["em"],0)

    def test_frozen_sample_all_slots_and_persisted_database_unchanged(self):
        empty = self.root/"empty-history"
        empty.mkdir()
        sample = build_sample_plan(quota=3,root=self.bench,exclude_roots=[empty])
        path = self.root/"sample.json"
        write_sample_plan(sample,path)
        self.sample = path,sample
        self.freeze()
        manifest = self.manifest("test_0","series-001-a1",{"direct":"Paris"})
        self.journal("test_0","series-001-a1",["direct"],manifest=manifest)
        db = self.root/"index.db"
        connection = connect_database(db)
        import_runs(connection,self.runs)
        connection.close()
        before = db.read_bytes()
        report = self.evaluate(database=db)
        self.assertEqual(db.read_bytes(),before)
        self.assertEqual(report["plan_id"],sample["plan_id"])
        self.assertEqual(sum(c["planned"] for c in report["coverage"]),12)
        self.assertEqual(self.primary(report,"direct")["raw"]["em"],1)

    def test_batch_plan_and_question_integrity_fail_closed(self):
        original = (self.directory/"plan.json").read_text()
        changed = json.loads(original)
        changed["target_per_split"] = 2
        (self.directory/"plan.json").write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError,"hash"):
            self.evaluate()
        (self.directory/"plan.json").write_text(original)
        path = self.manifest("test_0","series-001-a1",{"direct":"Paris"},config=dict(self.cfg,temperature=.2))
        self.journal("test_0","series-001-a1",["direct"],manifest=path)
        with self.assertRaisesRegex(ValueError,"profile/frame"):
            self.evaluate()

    def test_legacy_database_upgrade_happens_only_in_memory(self):
        manifest = self.manifest("test_0","series-001-a1",{"direct":"Paris"})
        self.journal("test_0","series-001-a1",["direct"],manifest=manifest)
        db = self.root/"legacy.db"
        connection = connect_database(db)
        import_runs(connection,self.runs)
        connection.execute("PRAGMA user_version=1")
        connection.close()
        before = db.read_bytes()
        report = self.evaluate(database=db)
        self.assertEqual(self.primary(report,"direct")["raw"]["em"],1)
        self.assertEqual(db.read_bytes(),before)
        with sqlite3.connect(db) as source:
            self.assertEqual(source.execute("PRAGMA user_version").fetchone()[0],1)

    def test_cli_batch_selection_and_legacy_exact_run_id(self):
        parser = argparse.ArgumentParser()
        add_parser(parser.add_subparsers())
        output = self.root/"report.json"
        args = parser.parse_args(["evaluate","--batch-series","series-001","--batch-root",str(self.batches),
            "--runs-root",str(self.runs),"--benchmarks-root",str(self.bench),"--database",str(self.root/"absent.db"),"--output",str(output)])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run_evaluation(args),0)
        self.assertEqual(json.loads(output.read_text())["mode"],"batch_first_attempts")
        args.batch_series,args.run_id = None,"series-001"
        with self.assertRaisesRegex(SystemExit,"--batch-series"):
            run_evaluation(args)
        self.manifest("test_0","ordinary-run",{"direct":"Paris"})
        regular = evaluate_archive(self.runs,"ordinary-run")
        self.assertEqual(len(regular["attempts"]),1)
        self.assertEqual(regular["groups"][0]["raw"]["em"]["mean"],1)


if __name__ == "__main__":
    unittest.main()

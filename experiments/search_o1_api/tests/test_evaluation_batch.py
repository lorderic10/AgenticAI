"""Offline batch scoring: first attempts, full frames and historical provenance."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path

from experiments.search_o1_api.batch import _attempt_counts, _attempted_methods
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

    def journal(self, qid, run_id, methods, *, status="finished", start="2026-11-27T12:01:00Z", manifest=None, **extra):
        self.jobs.append({"qid":qid,"run_id":run_id,"methods":methods,"status":status,"started_at":start,
            "manifest":str(manifest or self.runs/f"toyqa__test__{qid}"/run_id/"manifest.json"), **extra})
        (self.directory/"workers"/"toyqa__test.json").write_text(json.dumps({
            "dataset":"toyqa","split":"test","plan_sha256":self.frozen["sha256"],"attempts":self.jobs}))

    def evaluate(self, **kwargs):
        return evaluate_batch(self.runs,"series-001",batch_root=self.batches,
                              database=kwargs.pop("database",None),benchmarks_root=self.bench,**kwargs)

    @staticmethod
    def primary(report, method, qid="test_0"):
        return next(r for r in report["first_attempts"] if r["method"]==method and r["qid"]==qid)

    def interrupted(self, completed):
        requested = ["direct", "std_rag", "agentic_rag", "search_o1"]
        run_id = "series-001-a1"
        path = self.manifest("test_0", run_id, dict.fromkeys(completed, "Paris"),
                             config=dict(self.cfg, methods=requested))
        folder = self.runs / "toyqa" / "test_0" / run_id
        folder.parent.mkdir(parents=True)
        path.parent.rename(folder)
        (folder / "question.md").write_text(self.records[0]["question"])
        path = folder / "manifest.json"
        if completed:
            path.write_text(json.dumps(dict(json.loads(path.read_text()), partial=True)))
        else:
            path.unlink()
        (folder / requested[len(completed)]).mkdir()
        command = ["python", "-m", "experiments.search_o1_api", "run", "--dataset", "toyqa",
                   "--split", "test", "--ids", "test_0", "--methods", ",".join(requested),
                   "--run-id", run_id, "--out-root", str(self.runs), "--defer-index"]
        self.journal("test_0", run_id, requested, status="interrupted", manifest=path, command=command)
        return self.jobs[-1], folder

    def test_interrupted_checkpoint_releases_unstarted_methods_and_preserves_first_scores(self):
        job, _ = self.interrupted(["direct"])
        later = self.manifest("test_0", "series-001-a2", {"std_rag": "Paris", "agentic_rag": "Paris"},
                              start="2026-11-27T12:03:00Z")
        self.journal("test_0", "series-001-a2", ["std_rag", "agentic_rag"], manifest=later,
                     start="2026-11-27T12:03:00Z")
        counts = _attempt_counts({"attempts": self.jobs}, self.runs)
        self.assertEqual([counts["test_0", m] for m in job["methods"]], [1, 2, 1, 0])
        journal_path = self.directory / "workers/toyqa__test.json"
        original = journal_path.read_bytes()
        report = self.evaluate()
        self.assertEqual(self.primary(report, "direct")["raw"]["em"], 1)
        self.assertEqual(self.primary(report, "std_rag")["outcome"], "execution_error")
        self.assertEqual(self.primary(report, "agentic_rag")["run_id"], "series-001-a2")
        self.assertEqual(self.primary(report, "search_o1")["outcome"], "not_run")
        self.assertEqual(report["interrupted_selections"][0]["unstarted"], ["agentic_rag", "search_o1"])
        self.assertEqual(journal_path.read_bytes(), original)

    def test_returned_call_from_interruption_only_counts_as_partial_cost(self):
        _, folder = self.interrupted(["direct", "std_rag"])
        self.frozen["storage"] = {"runs_root": str(self.runs)}
        (self.directory / "plan.json").write_text(json.dumps(self.frozen))
        arm = folder / "agentic_rag"
        prompt = self.records[0]["question"]
        output = "<|begin_search_query|>city<|end_search_query|>"
        response = {"id":"observed", "model":self.cfg["model"], "text":output, "finish_reason":"stop",
                    "dropped_params":[], "usage":{"prompt_tokens":374,"completion_tokens":143,"total_tokens":517},
                    "attempts":1}
        call = {"role":"main","turn":1,"ts":"2026-11-27T12:01:02Z","qid":"test_0","method":"agentic_rag",
                "prompt":prompt,"prompt_sha256":hashlib.sha256(prompt.encode()).hexdigest(),
                "text_sha256":hashlib.sha256(output.encode()).hexdigest(),"response":response}
        log = arm / "calls.jsonl"
        log.write_text(json.dumps(call)+"\n")
        (arm / "tool_events.jsonl").write_text(json.dumps({"turn":1,"tool":"search","request":"city","status":"ok"})+"\n")
        report = self.evaluate()
        row = self.primary(report, "agentic_rag")
        self.assertEqual((row["usage_status"],row["outcome"]), ("partial_observed_provider_usage","execution_error"))
        self.assertIsNone(row["answer"])
        self.assertIsNone(row["raw"]["em"])
        self.assertFalse(row["provider_usage_complete"])
        self.assertEqual([row[k] for k in ("input_tokens","output_tokens","total_tokens")], [None]*3)
        self.assertEqual(row["interrupted_call_proof"]["calls_sha256"], hashlib.sha256(log.read_bytes()).hexdigest())
        self.assertEqual(row["interrupted_call_proof_sha256"], _json_hash(row["interrupted_call_proof"]))
        self.assertEqual(row["role_usage"]["main"]["provider_input_tokens"], 374)
        totals = report["token_summaries"]
        group = lambda series: next(r for r in totals[series] if r["method"] == "agentic_rag")
        self.assertEqual(group("all_new_attempts")["logged_calls"], 1)
        self.assertEqual([group("all_new_attempts")["totals"][k]["sum"] for k in
                          ("input_tokens","output_tokens","total_tokens")], [374,143,517])
        for series in ("primary_first_attempts","selected_first_valid","new_first_attempts"):
            self.assertIsNone(group(series)["totals"]["input_tokens"]["sum"])
            self.assertIsNone(group(series)["roles"]["main"]["input_tokens"]["sum"])
        self.assertEqual(group("all_new_attempts")["transport_replays_reported"], 0)
        self.assertIn("includes 374 input and 143 output tokens from verified responses", render_report(report))
        # A truncated/unverifiable line cannot contribute the counts in its predecessor.
        with log.open("a") as out:
            out.write("{")
        unresolved = self.primary(self.evaluate(), "agentic_rag")
        self.assertEqual(unresolved["usage_status"], "unavailable")

    def test_first_arm_interruption_without_checkpoint_requires_consistent_evidence(self):
        job, folder = self.interrupted([])
        self.assertEqual(_attempted_methods(job, self.runs), ["direct"])
        self.assertEqual(_attempted_methods(dict(job, command=job["command"][:-1]), self.runs), job["methods"])
        self.assertEqual(_attempted_methods(dict(job, status="timeout"), self.runs), job["methods"])
        (folder / "direct").rmdir()
        self.assertEqual(_attempted_methods(job, self.runs), job["methods"])
        (folder / "direct").mkdir()
        (folder / "agentic_rag").mkdir()
        self.assertEqual(_attempted_methods(job, self.runs), job["methods"])
        (folder / "agentic_rag").rmdir()
        (folder / "record.json").write_text(json.dumps(self.records[1]))
        self.assertEqual(_attempted_methods(job, self.runs), job["methods"])

    def test_inconsistent_partial_checkpoint_preserves_full_charge(self):
        job, folder = self.interrupted(["direct", "std_rag"])
        path = folder / "manifest.json"
        saved = json.loads(path.read_text())
        (folder / "agentic_rag").rmdir()
        self.assertEqual(_attempted_methods(job, self.runs), ["direct", "std_rag", "agentic_rag"])
        for change in (dict(partial=False), dict(methods={"std_rag": saved["methods"]["std_rag"]}),
                       dict(methods=dict(reversed(saved["methods"].items()))), dict(run_id="unrelated")):
            with self.subTest(change=tuple(change)):
                path.write_text(json.dumps(dict(saved, **change)))
                self.assertEqual(_attempted_methods(job, self.runs), job["methods"])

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

    def test_archived_first_failure_retained_in_historical_journal_evaluation(self):
        path = self.manifest("test_0", "series-001-a1", {
            "direct": {"status": "error", "answer": "", "error": "RuntimeError: server"}})
        self.journal("test_0", "series-001-a1", ["direct"], manifest=path)
        retry = self.manifest("test_0", "series-001-a2", {"direct": "Paris"}, start="2026-11-27T12:02:00Z")
        self.journal("test_0", "series-001-a2", ["direct"], manifest=retry, start="2026-11-27T12:02:00Z")
        before = self.evaluate()
        journal = self.directory / "workers/toyqa__test.json"
        journal_bytes = journal.read_bytes()
        target = self.runs / "_trash" / path.parent.relative_to(self.runs)
        target.parent.mkdir(parents=True)
        shutil.move(path.parent, target)
        after = self.evaluate()
        self.assertEqual(after["groups"], before["groups"])
        self.assertEqual(self.primary(after, "direct")["outcome"], "execution_error")
        self.assertEqual(sum(row["archived"] for row in after["attempts"]), 1)
        self.assertEqual(journal.read_bytes(), journal_bytes)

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

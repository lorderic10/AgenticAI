"""Five-method grids, role usage, lineage and explicitly selected historical evidence."""

import csv
import copy
import io
import json
import unittest

from experiments.search_o1_api.data import record_fingerprint
from experiments.search_o1_api.database import connect_database, import_runs, profile_fingerprint
from experiments.search_o1_api.evaluation import _json_hash, render_report
from experiments.search_o1_api.evaluation_report import extended_markdown, grid_csv, matched_first_attempts, score_token_coverage
from experiments.search_o1_api.sample import build_sample_plan, build_extended_sample_plan, write_sample_plan
from experiments.search_o1_api.tests import test_evaluation_batch as fixtures


class ScoreTokenCoverageTests(unittest.TestCase):
    def test_code_zero_is_scored_none_is_missing_and_all_five_arms_are_required(self):
        methods = ["direct","std_rag","agentic_rag","search_o1","search_o1_raw"]
        frame = {("code","test",str(index)):{"task_type":"code_generation"} for index in range(4)}
        rows = [dict(dataset=dataset,split=split,qid=qid,method=method,final_available=qid != "3",
                     raw={"public_pass_at_1":0.0},usage_status="recorded",provider_usage_complete=True,
                     estimated_usage_calls=0,input_tokens=0,output_tokens=0)
                for dataset,split,qid in frame for method in methods]
        rows[9]["raw"] = {"public_pass_at_1":None,"em":1.0}
        rows[10]["input_tokens"] = None
        rows[11]["raw"] = {"public_pass_at_1":None}
        rows[11]["provider_usage_complete"] = False
        rows[12]["estimated_usage_calls"] = 1
        before = copy.deepcopy(rows)
        coverage = score_token_coverage(rows,frame,methods)
        self.assertEqual(coverage,{
            "valid_answers_with_primary_score":13,
            "valid_answers_with_complete_provider_tokens":12,
            "valid_answers_with_score_and_provider_tokens":11,
            "valid_answers_missing_score":2,
            "valid_answers_missing_provider_tokens":3,
            "valid_answers_missing_both":1,
            "valid_answers_with_reported_transport_retries":0,
            "valid_answers_with_unknown_transport_metadata":15,
            "all_methods_score_and_provider_tokens_questions":1})
        self.assertEqual(rows,before)
        report = {"methods":methods,"result_grid":rows,"result_grid_coverage":{
            "slots":20,"valid_answers":15,"explicit_carry_in":0,"retry_answers":0,"not_answered":5,**coverage},
            "secondary_selection_rule":"Descriptive selection.","token_rule":"Observed usage.",
            "first_valid_groups":[],"token_summaries":{"selected_first_valid":[],"all_new_attempts":[]},"search_o1_vs_raw":[]}
        markdown = "\n".join(extended_markdown(report))
        self.assertIn("Of 15 valid grid answers, 11 have both a numeric primary score",markdown)
        self.assertIn("missing score: 2, missing tokens: 3 (1 missing both)",markdown)
        self.assertIn("Questions meeting these requirements across all 5 methods: 1",markdown)

    def test_selected_transport_retries_and_unknown_history_do_not_reduce_measured_coverage(self):
        frame = {("qa","test",str(index)):{"task_type":"short_answer"} for index in range(7)}
        rows = [dict(dataset="qa",split="test",qid=str(index),method="direct",final_available=index < 6,
                     raw={"em":0.0},usage_status="recorded",provider_usage_complete=True,
                     estimated_usage_calls=0,input_tokens=10,output_tokens=20,
                     role_usage={"main":{"calls":1,"transport_replays_reported":0,
                                         "transport_attempt_metadata_calls":1}}) for index in range(7)]
        rows[0]["role_usage"]["main"]["transport_replays_reported"] = 1
        rows[2]["role_usage"]["main"].update(transport_replays_reported=None,transport_attempt_metadata_calls=0)
        rows[3]["role_usage"] = {}
        rows[4]["role_usage"]["refiner"] = {"calls":2,"transport_replays_reported":1,"transport_attempt_metadata_calls":2}
        rows[5]["role_usage"]["main"].update(calls=2,transport_replays_reported=1,transport_attempt_metadata_calls=1)
        rows[6]["role_usage"]["main"].update(transport_replays_reported=1,transport_attempt_metadata_calls=0)
        before = copy.deepcopy(rows)
        coverage = score_token_coverage(rows,frame,["direct"])
        self.assertEqual(coverage["valid_answers_with_reported_transport_retries"],3)
        self.assertEqual(coverage["valid_answers_with_unknown_transport_metadata"],3)
        self.assertEqual(coverage["valid_answers_with_score_and_provider_tokens"],6)
        self.assertEqual(coverage["all_methods_score_and_provider_tokens_questions"],6)
        self.assertEqual(rows,before)
        report = {"methods":["direct"],"result_grid":rows,"result_grid_coverage":{
            "slots":7,"valid_answers":6,"explicit_carry_in":0,"retry_answers":0,"not_answered":1,**coverage},
            "secondary_selection_rule":"Descriptive selection.","token_rule":"Observed usage.",
            "first_valid_groups":[],"token_summaries":{"selected_first_valid":[],"all_new_attempts":[]},"search_o1_vs_raw":[]}
        markdown = "\n".join(extended_markdown(report))
        self.assertIn("3 report a transport retry",markdown)
        self.assertIn("transport metadata are missing or incomplete for 3",markdown)
        self.assertIn("Provider input/output tokens measure the returned calls",markdown)
        self.assertIn("is undetermined and is not added retrospectively",markdown)


class EvaluationGridTests(unittest.TestCase):
    def setUp(self):
        self.fx = fixtures.BatchEvaluationTests(methodName="runTest")
        self.fx.setUp()
        self.addCleanup(self.fx.doCleanups)

    def commit(self):
        f = self.fx
        f.frozen["sha256"] = _json_hash({key:f.frozen[key] for key in (
            "profile_sha256", "selection", "target_per_split", "max_attempts_per_method")})
        (f.directory / "plan.json").write_text(json.dumps(f.frozen))

    def five_methods(self):
        self.fx.frozen["selection"]["methods"] = ["direct", "std_rag", "agentic_rag", "search_o1", "search_o1_raw"]
        self.commit()

    def test_matched_overview_keeps_zero_scores_and_requires_all_original_measured_arms(self):
        frame = {("qa", "test", str(i)): {"task_type": "short_answer"} for i in range(4)}
        rows = []
        for dataset, split, qid in frame:
            for method in ("direct", "search_o1_raw"):
                rows.append(dict(dataset=dataset, split=split, qid=qid, method=method,
                    source_kind="batch_job", raw={"em": float(method == "direct")},
                    usage_status="recorded", provider_usage_complete=True, input_tokens=100, output_tokens=200))
        rows[3]["provider_usage_complete"] = False
        rows[5]["source_kind"] = "explicit_carry_in"
        rows[7]["supplement_wave"] = 1
        group, = matched_first_attempts(rows, frame, ["direct", "search_o1_raw"])
        self.assertEqual((group["matched_ids"], group["planned"]), (["0"], 4))
        self.assertEqual(group["methods"]["direct"]["score"], 1.0)
        self.assertEqual(group["methods"]["search_o1_raw"], dict(score=0.0, input_tokens=100, output_tokens=200))

    def test_empty_five_method_grid_contains_every_question_reference_and_unknown_usage(self):
        self.five_methods()
        report = self.fx.evaluate()
        self.assertEqual(len(report["result_grid"]), 15)
        self.assertEqual(len(report["new_first_attempts"]), 15)
        self.assertEqual(report["result_grid_coverage"]["not_answered"], 15)
        self.assertTrue(all(row["reference"]["answers"] == ["Paris"] and row["question"] for row in report["result_grid"]))
        self.assertTrue(all(row["input_tokens"] is None and not row["final_available"] for row in report["result_grid"]))
        rows = list(csv.DictReader(io.StringIO(grid_csv(report))))
        self.assertEqual(len(rows), 15)
        self.assertEqual({row["method"] for row in rows}, set(report["methods"]))
        self.assertIn("15 planned slots", render_report(report))

    def test_large_grid_uses_temporary_disk_snapshot_even_without_a_large_saved_db(self):
        self.five_methods()
        f = self.fx
        records = [{**f.records[0],"id":f"test_{index}","question":f"Unique long question number {index}?"} for index in range(101)]
        file = f.bench / "toyqa/test.json"
        file.write_text(json.dumps(records))
        import hashlib
        sha = hashlib.sha256(file.read_bytes()).hexdigest()
        catalog_file = f.bench / "catalog.json"
        catalog = json.loads(catalog_file.read_text())
        catalog["datasets"]["toyqa"]["splits"]["test"].update(count=101,sha256=sha)
        catalog_file.write_text(json.dumps(catalog))
        selected = f.frozen["selection"]
        selected["catalog_sha256"] = hashlib.sha256(catalog_file.read_bytes()).hexdigest()
        selected["groups"][0].update(ids=[row["id"] for row in records],file_sha256=sha,available_count=101)
        self.commit()
        report = f.evaluate()
        self.assertEqual(len(report["result_grid"]), 505)
        self.assertEqual(report["database_snapshot"]["storage"], "disk")
        self.assertEqual(list(f.directory.glob(".quota-snapshot-*")), [])

    def test_slim_web_metadata_reaches_actual_attempt_grid_and_csv_without_query_payloads(self):
        self.five_methods()
        f = self.fx
        path = f.manifest("test_0","with-web-cache",{"std_rag":"Paris"})
        events = [{"operation":"search","provider":"yahoo","status":"ok","cache_hit":True,
                   "search_policy":"parser-v3","captured_search_policy":"parser-v1",
                   "page_selection_policy":"ranked-pages-or-labelled-snippets-v2", "results":[{"rank":1}],
                   "omitted_page_hits":[{"rank":2,"url":"https://not-return.example/"}],
                   "query":"DO_NOT_COPY_THIS_QUERY","url":"https://not-return.example/"},
                  {"operation":"fetch","provider":"yahoo","status":"snippet_fallback","cache_hit":False,
                   "search_policy":"parser-v3","retained_snippet":"DO_NOT_COPY_THIS_SNIPPET"}]
        (path.parent/"std_rag/retrieval_calls.jsonl").write_text("".join(json.dumps(row)+"\n" for row in events))
        f.journal("test_0","with-web-cache",["std_rag"],manifest=path)
        old = f.manifest("test_1","older-reader",{"std_rag":"Paris"})
        (old.parent/"std_rag/retrieval_calls.jsonl").write_text(json.dumps({"operation":"search","status":"ok"})+"\n")
        f.journal("test_1","older-reader",["std_rag"],manifest=old)
        report = f.evaluate()
        cell = next(row for row in report["result_grid"] if row["qid"] == "test_0" and row["method"] == "std_rag")
        self.assertEqual(cell["web_observations"]["captured_content_search_policies"],["parser-v1"])
        self.assertEqual(len(cell["attempt_web_observations"]),1)
        self.assertEqual(cell["attempt_web_observations"][0]["attempt_uid"],cell["attempt_uid"])
        csv_row = next(row for row in csv.DictReader(io.StringIO(grid_csv(report))) if row["qid"] == "test_0" and row["method"] == "std_rag")
        self.assertEqual(csv_row["web_search_cache_hits_observed"],"1")
        self.assertEqual(csv_row["web_provider_search_attempts_observed"],"0")
        self.assertEqual(csv_row["web_returned_batch_with_omitted_page_hits"], "True")
        self.assertTrue(cell["web_observations"]["returned_batch_with_omitted_page_hits"])
        self.assertEqual(report["result_grid_coverage"]["selected_web_page_answers_with_omissions"], 1)
        self.assertEqual(report["result_grid_coverage"]["selected_web_page_answers_with_unknown_selection"], 1)
        self.assertIn("1 with recorded page selection, 1 received a batch", render_report(report))
        self.assertIn("unknown page selection total 1", render_report(report))
        self.assertNotIn("DO_NOT_COPY",json.dumps(report))
        self.assertNotIn("https://not-return.example/",grid_csv(report))

    def test_missing_first_answer_wrong_retry_and_refiner_tokens_remain_distinct(self):
        self.five_methods()
        f = self.fx
        first = f.manifest("test_0", "series-001-first", {
            "search_o1": {"status":"missing_boxed", "answer":""}, "search_o1_raw":"Paris"})
        f.journal("test_0", "series-001-first", ["search_o1", "search_o1_raw"], manifest=first)
        retry = f.manifest("test_0", "series-001-retry", {"search_o1":"London"}, start="2026-11-27T12:02:00Z")
        log = retry.parent / "search_o1/calls.jsonl"
        main = log.read_text()
        refiner = {"ts":"2026-11-27T12:02:00Z", "role":"refiner", "turn":1,
                   "response":{"text":"Relevant source facts.", "usage":{"prompt_tokens":5,"completion_tokens":3},"finish_reason":"stop"}}
        log.write_text(json.dumps(refiner) + "\n" + main)
        f.journal("test_0", "series-001-retry", ["search_o1"], manifest=retry, start="2026-11-27T12:02:00Z")
        report = f.evaluate()
        original = next(row for row in report["first_attempts"] if row["qid"] == "test_0" and row["method"] == "search_o1")
        chosen = next(row for row in report["result_grid"] if row["qid"] == "test_0" and row["method"] == "search_o1")
        self.assertEqual(original["outcome"], "missing_answer")
        self.assertEqual(chosen["answer"], "London")
        self.assertEqual(chosen["raw"]["em"], 0.0)  # Valid does not mean correct.
        self.assertTrue(chosen["is_retry"])
        self.assertNotEqual(chosen["attempt_uid"], chosen["original_attempt_uid"])
        self.assertEqual((chosen["input_tokens"], chosen["output_tokens"]), (7, 4))
        self.assertEqual(chosen["role_usage"]["main"]["input_tokens"], 2)
        self.assertEqual(chosen["role_usage"]["refiner"]["input_tokens"], 5)
        self.assertEqual(chosen["completed_refiner_calls"], 1)
        primary = next(row for row in report["search_o1_vs_raw"] if row["view"] == "new_first_attempts")
        selected = next(row for row in report["search_o1_vs_raw"] if row["view"] == "selected_first_valid")
        self.assertEqual(primary["accuracy"]["em"], {"n":1,"mean_search_minus_raw":-1.0,"bootstrap_95":None})
        self.assertEqual(selected["tokens"]["input_tokens"]["mean_search_minus_raw"], 5)
        self.assertEqual(selected["completed_refiner_questions"], 1)

    def carry(self, method="search_o1"):
        f = self.fx
        source_cfg = dict(f.cfg, protocol_revision=1)
        f.manifest("test_0", "legacy-first", {method:{"status":"missing_boxed","answer":""}},
                   config=source_cfg, start="2026-11-27T10:00:00Z")
        source = f.manifest("test_0", "legacy-retry", {method:"London"},
                            config=source_cfg, start="2026-11-27T11:00:00Z")
        connection = connect_database(":memory:")
        try:
            import_runs(connection, f.runs)
            uid = connection.execute("SELECT attempt_uid FROM benchmark_results_all WHERE run_id='legacy-retry'").fetchone()[0]
        finally:
            connection.close()
        carry = {"schema_version":1, "sample_plan_sha256":None,"target_profile_sha256":f.profile,
            "slots":[{"dataset":"toyqa","split":"test","qid":"test_0","method":method,
                      "attempt_uid":uid,"source_profile_sha256":profile_fingerprint(source_cfg),
                      "record_sha256":record_fingerprint(f.records[0])}]}
        carry["sha256"] = _json_hash(carry)
        file = f.root / "carry.json"
        file.write_text(json.dumps(carry))
        f.frozen["selection"]["carry_in"] = {**carry,"file":str(file)}
        f.frozen["selection"]["groups"][0]["record_sha256"] = {
            row["id"]:record_fingerprint(row) for row in f.records}
        self.commit()
        return file, source

    def test_explicit_carry_is_not_new_primary_and_mixed_profile_pair_is_labelled(self):
        self.five_methods()
        f = self.fx
        self.carry()
        current = f.manifest("test_0", "series-001-raw", {"search_o1_raw":"Paris"})
        f.journal("test_0", "series-001-raw", ["search_o1_raw"], manifest=current)
        report = f.evaluate()
        original = next(row for row in report["first_attempts"] if row["qid"] == "test_0" and row["method"] == "search_o1")
        cell = next(row for row in report["result_grid"] if row["qid"] == "test_0" and row["method"] == "search_o1")
        self.assertEqual(original["outcome"], "not_run")
        self.assertEqual(cell["source_kind"], "explicit_carry_in")
        self.assertEqual(cell["source_attempt_ordinal"], 2)
        self.assertEqual(cell["answer"], "London")
        self.assertEqual(cell["raw"]["em"], 0.0)
        self.assertEqual(report["result_grid_coverage"]["explicit_carry_in"], 1)
        pair = next(row for row in report["search_o1_vs_raw"] if row["view"] == "selected_first_valid")
        self.assertEqual(pair["cohort"], "mixed_profiles")
        self.assertEqual(pair["explicit_carry_in_pairs"], 1)
        self.assertFalse(any(row["method"] == "search_o1" and row["outcome"] == "answered" for row in report["new_first_attempts"]))

    def test_carry_source_hash_tampering_is_rejected(self):
        self.five_methods()
        file, _ = self.carry()
        value = json.loads(file.read_text())
        value["slots"][0]["qid"] = "test_1"
        file.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "hash"):
            self.fx.evaluate()

    def test_all_new_usage_includes_missing_answers_but_excludes_estimates_and_unknown_replays(self):
        self.five_methods()
        f = self.fx
        cases = [("test_0","budget",{"status":"missing_boxed","answer":""},
                  {"text":"Reasoning without final answer", "usage":{"prompt_tokens":2,"completion_tokens":16384},"attempts":2}),
                 ("test_1","transport",{"status":"error","answer":"","error":"RuntimeError: server"},
                  {"error":"server","error_type":"RuntimeError"}),
                 ("test_2","estimated",{"status":"finished","answer":"Paris"},
                  {"text":r"\boxed{Paris}","usage":{"prompt_tokens":50,"completion_tokens":999,"estimated":True}}),
                 ("test_1","output-only",{"status":"finished","answer":"Paris"},
                  {"text":r"\boxed{Paris}","usage":{"completion_tokens":7}})]
        for index,(qid,run_id,result,response) in enumerate(cases):
            start = f"2026-11-27T12:0{index}:00Z"
            path = f.manifest(qid,run_id,{"agentic_rag":result},start=start)
            (path.parent/"agentic_rag/calls.jsonl").write_text(json.dumps({"ts":start,"role":"main","turn":1,"response":response})+"\n")
            f.journal(qid,run_id,["agentic_rag"],manifest=path,start=start)
        report = f.evaluate()
        usage = next(row for row in report["token_summaries"]["all_new_attempts"] if row["method"] == "agentic_rag")
        self.assertEqual(usage["entries"], 4)
        self.assertEqual(usage["totals"]["output_tokens"]["sum"], 16391)
        self.assertEqual(usage["totals"]["input_tokens"]["sum"], 2)
        self.assertEqual(usage["provider_input_known_calls"], 1)
        self.assertEqual(usage["provider_output_known_calls"], 2)
        self.assertEqual(usage["logged_calls"], 4)
        self.assertEqual(usage["transport_replays_reported"], 1)
        self.assertEqual(usage["totals"]["output_tokens"]["unknown"], 2)

    def test_registered_supplement_fills_secondary_without_replacing_primary_failure(self):
        self.five_methods()
        f = self.fx
        initial = f.manifest("test_0", "main-first", {"direct":{"status":"error","answer":"","error":"RuntimeError: server"}})
        f.journal("test_0", "main-first", ["direct"], manifest=initial)
        child_dir = f.batches / "series-001-fill-1"
        (child_dir / "workers").mkdir(parents=True)
        child = copy.deepcopy(f.frozen)
        child.update(series=child_dir.name,max_attempts_per_method=1,created_at="2026-11-27T13:00:00Z")
        child["sha256"] = _json_hash({key:child[key] for key in (
            "profile_sha256","selection","target_per_split","max_attempts_per_method")})
        (child_dir / "plan.json").write_text(json.dumps(child))
        retry = f.manifest("test_0", "fill-first", {"direct":"Paris"}, start="2026-11-27T13:02:00Z")
        (child_dir / "workers/toyqa__test.json").write_text(json.dumps({"dataset":"toyqa","split":"test", "plan_sha256":child["sha256"],
            "attempts":[{"qid":"test_0","run_id":"fill-first","methods":["direct"],"status":"finished",
                         "started_at":"2026-11-27T13:02:00Z","manifest":str(retry)}]}))
        campaign = {"schema_version":1,"main_series":"series-001","parent_plan_sha256":f.frozen["sha256"],"profile_sha256":f.profile,
            "created_at":"2026-11-27T12:50:00Z","supplement_series":[{"series":child_dir.name,"wave":1,
                "registered_at":"2026-11-27T13:01:00Z","plan_sha256":child["sha256"]}]}
        path = f.directory / "campaign.json"
        path.write_text(json.dumps(campaign))
        report = f.evaluate()
        first = next(row for row in report["first_attempts"] if row["qid"] == "test_0" and row["method"] == "direct")
        cell = next(row for row in report["result_grid"] if row["qid"] == "test_0" and row["method"] == "direct")
        self.assertEqual(first["outcome"], "execution_error")
        self.assertEqual(cell["answer"], "Paris")
        self.assertTrue(cell["is_retry"])
        self.assertEqual(cell["supplement_wave"], 1)
        self.assertEqual(cell["journal_series"], child_dir.name)
        slots = [{"dataset":"toyqa","split":"test","qid":"test_0","method":"direct",
                  "classification":"repaired_yahoo_parser","parser_repair_proof":{
                      "query":"DO_NOT_COPY_PROOF_QUERY","query_sha":"a"*64,"cache_url":"https://proof.example/"}}]
        slots_file = f.root / "registered-slots.json"
        slots_file.write_text(json.dumps(slots))
        campaign["supplement_series"][0].update(slots_file=str(slots_file),slots_sha256=_json_hash(slots))
        path.write_text(json.dumps(campaign))
        annotated = f.evaluate()
        cell = next(row for row in annotated["result_grid"] if row["qid"] == "test_0" and row["method"] == "direct")
        self.assertEqual(cell["supplement_classification"],"repaired_yahoo_parser")
        self.assertEqual(cell["supplement_proof"]["query_sha256"],"a"*64)
        self.assertNotIn("DO_NOT_COPY_PROOF_QUERY",json.dumps(annotated))
        self.assertNotIn("https://proof.example/",grid_csv(annotated))
        slots[0].update(classification="query_cache_now_available",query_cache_proof={
            "query":"DO_NOT_COPY_CACHE_QUERY","query_sha256":"b"*64,"key":{"url":"https://cache.example/"}})
        slots_file.write_text(json.dumps(slots))
        campaign["supplement_series"][0]["slots_sha256"] = _json_hash(slots)
        path.write_text(json.dumps(campaign))
        available = f.evaluate()
        cell = next(row for row in available["result_grid"] if row["qid"] == "test_0" and row["method"] == "direct")
        self.assertEqual(cell["supplement_classification"],"query_cache_now_available")
        self.assertEqual(cell["supplement_proof"]["kind"],"query_cache_now_available")
        self.assertEqual(cell["supplement_proof"]["query_sha256"],"b"*64)
        self.assertEqual(cell["supplement_proof"]["proof_sha256"],_json_hash(slots[0]["query_cache_proof"]))
        self.assertNotIn("DO_NOT_COPY_CACHE_QUERY",json.dumps(available))
        self.assertNotIn("https://cache.example/",grid_csv(available))
        slots[0].update(classification="iterative_query_cache_now_available",iterative_retrieval_proof={
            "query":"DO_NOT_COPY_ITERATIVE_QUERY","query_sha256":"c"*64,"raw_output":"DO_NOT_COPY_MODEL_OUTPUT"})
        slots_file.write_text(json.dumps(slots))
        campaign["supplement_series"][0]["slots_sha256"] = _json_hash(slots)
        path.write_text(json.dumps(campaign))
        iterative = f.evaluate()
        cell = next(row for row in iterative["result_grid"] if row["qid"] == "test_0" and row["method"] == "direct")
        self.assertEqual(cell["supplement_classification"],"iterative_query_cache_now_available")
        self.assertEqual(cell["supplement_proof"]["query_sha256"],"c"*64)
        self.assertEqual(cell["supplement_proof"]["proof_sha256"],_json_hash(slots[0]["iterative_retrieval_proof"]))
        self.assertNotIn("DO_NOT_COPY_ITERATIVE_QUERY",json.dumps(iterative))
        self.assertNotIn("DO_NOT_COPY_MODEL_OUTPUT",grid_csv(iterative))
        slots[0].update(classification="interrupted_after_model_call", interrupted_call_proof={
            "calls_sha256":"d"*64, "usage_scope":"recorded_returned_calls_only"})
        slots_file.write_text(json.dumps(slots))
        campaign["supplement_series"][0]["slots_sha256"] = _json_hash(slots)
        path.write_text(json.dumps(campaign))
        interrupted = f.evaluate()
        cell = next(row for row in interrupted["result_grid"] if row["qid"] == "test_0" and row["method"] == "direct")
        self.assertEqual(cell["supplement_proof"]["kind"], "interrupted_after_model_call")
        self.assertEqual(cell["supplement_proof"]["proof_sha256"], _json_hash(slots[0]["interrupted_call_proof"]))
        campaign["supplement_series"][0]["registered_at"] = "2026-11-27T13:03:00Z"
        path.write_text(json.dumps(campaign))
        with self.assertRaisesRegex(ValueError,"predates"):
            f.evaluate()

    def test_retained_record_lineage_reuses_same_profile_without_implicit_profile_equivalence(self):
        f = self.fx
        empty = f.root / "empty"
        empty.mkdir()
        old = build_sample_plan(quota=3, root=f.bench, exclude_roots=[empty])
        oldfile = f.root / "old-sample.json"
        write_sample_plan(old, oldfile)
        review = {"schema_version":1,"status":"approved","catalog_sha256":old["catalog_sha256"],
            "approved":[{"dataset":"toyqa","split":"test","id":row["id"],"record_sha256":record_fingerprint(row)} for row in f.records],"rejected":[]}
        reviewfile = f.root / "review.json"
        reviewfile.write_text(json.dumps(review))
        extended = build_extended_sample_plan(oldfile, quota=3, root=f.bench,
                                              exclude_roots=[empty], safety_review=reviewfile)
        newfile = f.root / "extended.json"
        write_sample_plan(extended, newfile)
        f.sample = oldfile, old
        f.manifest("test_0", "old-same-profile", {"direct":"London"}, start="2026-11-27T10:00:00Z")
        f.manifest("test_1", "old-other-profile", {"direct":"Paris"},
                   config=dict(f.cfg,protocol_revision=1),start="2026-11-27T10:00:00Z")
        f.sample = newfile, extended
        f.freeze()
        report = f.evaluate()
        self.assertEqual(len(report["result_grid"]), 15)
        reused = next(row for row in report["result_grid"] if row["qid"] == "test_0" and row["method"] == "direct")
        other = next(row for row in report["result_grid"] if row["qid"] == "test_1" and row["method"] == "direct")
        self.assertEqual(reused["sample_provenance"], "plan_lineage")
        self.assertTrue(reused["final_available"])
        self.assertFalse(other["final_available"])


if __name__ == "__main__":
    unittest.main()

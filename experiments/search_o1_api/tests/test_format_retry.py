"""Offline format eligibility; no model, retrieval or candidate-code execution."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from experiments.search_o1_api.database import connect_database, import_runs, profile_fingerprint
from experiments.search_o1_api.format_retry import missing_boxed_retry_proof
from experiments.search_o1_api.records import sha256_text
from experiments.search_o1_api.tests.test_database import call, make_run, write_calls, write_json


class FormatRetryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "runs"
        self.root.mkdir()
        self.conn = connect_database(":memory:")
        self.addCleanup(self.conn.close)
        self.cell = ("hotpotqa","dev","dev_0","search_o1_raw")
        self.config = {"model":"test-model","retrieval_backend":"web","web_provider":"yahoo","seed":0}
        self.frozen = {"series":"main","profile_sha256":profile_fingerprint(self.config),"run_settings":self.config,
            "storage":{"runs_root":str(self.root)},"selection":{"methods":["search_o1_raw"],
                "groups":[{"dataset":"hotpotqa","split":"dev","ids":["dev_0"]}]}}
        self.paths, self.journal = [], []
        for index in range(2):
            path, manifest = make_run(self.root, methods={"search_o1_raw":{"status":"missing_boxed","answer":""}})
            directory = path.parent.with_name(f"main-a{index}")
            path.parent.rename(directory)
            path = directory / "manifest.json"
            start,end = f"2026-12-01T12:{index*5:02}:00+00:00",f"2026-12-01T12:{index*5+2:02}:00+00:00"
            manifest.update(run_id=directory.name,config=self.config,started_at=start,finished_at=end)
            write_json(path,manifest)
            first = call(ts=start,turn=1,prompt="Identical original question and first prompt.")
            first["response"]["text"] = "<|begin_search_query|>a needed fact<|end_search_query|>"
            first["response"]["dropped_params"] = []
            first["stop"] = ["<|end_search_query|>","<|im_end|>"]
            first["prompt_sha256"] = sha256_text(first["prompt"])
            final = call(ts=end,turn=2,prompt=f"Continuation with actual evidence {index}.")
            final["response"]["text"] = f"</think>\nA complete unboxed prose conclusion, variant {index}."
            final["response"]["dropped_params"],final["stop"] = [],first["stop"]
            final["prompt_sha256"] = sha256_text(final["prompt"])
            method = directory / "search_o1_raw"
            write_calls(method/"calls.jsonl",[first,final])
            write_json(method/"main_reasoner.json",{"status":"missing_boxed","dry_run":False,"error":None,
                "initial_prompt":first["prompt"],"accumulated_output":first["response"]["text"]+final["response"]["text"],
                "turns":[{"turn":2,"raw_output":final["response"]["text"],"output":final["response"]["text"],"finish_reason":"stop"}]})
            write_calls(method/"retrieval_calls.jsonl",[
                {"operation":"search","status":"ok","at":f"2026-12-01T12:{index*5+1:02}:00+00:00","results":[{"id":1}]},
                {"operation":"fetch","status":"snippet_fallback","error":{"type":"HTTPFailure"}}])
            self.paths.append(path)
            self.journal.append({"dataset":"hotpotqa","split":"dev","qid":"dev_0","run_id":directory.name,
                "methods":["search_o1_raw"],"status":"finished","journal_series":"main",
                "finished_at":end,"manifest":str(path)})
        self.refresh()

    def refresh(self):
        import_runs(self.conn,self.root)
        self.rows = [dict(row) for row in self.conn.execute(
            "SELECT attempt_uid,dataset,split,qid,method,run_id,started_at FROM benchmark_results_all")]

    def proof(self, *, allocated=False):
        return missing_boxed_retry_proof(self.conn,self.cell,self.rows,self.journal,self.frozen,already_allocated=allocated)

    def change_final(self,text):
        method = self.paths[1].parent / "search_o1_raw"
        calls = [json.loads(line) for line in (method/"calls.jsonl").read_text().splitlines()]
        calls[-1]["response"]["text"] = text
        write_calls(method/"calls.jsonl",calls)
        trace = json.loads((method/"main_reasoner.json").read_text())
        trace["turns"][-1].update(raw_output=text,output=text)
        trace["accumulated_output"] = calls[0]["response"]["text"]+text
        write_json(method/"main_reasoner.json",trace)
        self.refresh()

    def test_two_terminal_prose_outputs_are_hash_bound_and_allow_labelled_fallbacks(self):
        proof = self.proof()
        self.assertIsNotNone(proof)
        self.assertEqual(len(proof["attempt_uids"]),2)
        self.assertEqual(proof["successful_search_events"],[1,1])
        self.assertEqual(proof["snippet_fallback_events"],[1,1])
        self.assertNotEqual(*proof["last_output_sha256"])
        self.assertNotIn("unboxed prose conclusion",json.dumps(proof))

    def test_reserved_or_unknown_allocation_never_qualifies_again(self):
        self.assertIsNone(self.proof(allocated=True))
        self.assertIsNone(self.proof(allocated=None))

    def test_failed_or_recovered_job_requires_same_complete_terminal_manifest(self):
        for index,status in enumerate(("failed","recovered")):
            self.journal[index]["status"] = status
            manifest = json.loads(self.paths[index].read_text())
            manifest["methods"]["direct"] = {"status":"error","answer":"","error":"An unrelated method failed"}
            self.journal[index]["methods"].append("direct")
            write_json(self.paths[index],manifest)
        self.refresh()
        self.assertEqual(self.proof()["journal_statuses"],["failed","recovered"])
        self.journal[0]["manifest"] = str(self.paths[1])
        self.assertIsNone(self.proof())
        self.journal[0]["manifest"] = str(self.paths[0])
        self.journal[1]["finished_at"] = None
        self.assertIsNone(self.proof())
        self.journal[1]["finished_at"] = "2026-12-01T12:07:00+00:00"
        self.assertIsNotNone(self.proof())
        manifest = json.loads(self.paths[0].read_text())
        manifest["methods"]["direct"]["status"] = "running"
        write_json(self.paths[0],manifest)
        self.assertIsNone(self.proof())

    def test_supplemental_or_third_main_job_is_not_a_two_main_attempt_proof(self):
        self.journal[0]["journal_series"] = "supplement"
        self.assertIsNone(self.proof())
        self.journal[0]["journal_series"] = "main"
        self.journal.append({**self.journal[0],"run_id":"main-a3"})
        self.assertIsNone(self.proof())

    def test_numerical_scores_and_gold_answers_do_not_influence_eligibility(self):
        before = self.proof()
        self.conn.execute("UPDATE method_attempts SET scores_json=?",(json.dumps({"raw":{"em":987.0}}),))
        self.conn.execute("UPDATE runs SET record_json=?",(json.dumps({"gold_answers":["Different reference"]}),))
        self.assertEqual(self.proof(),before)

    def test_identical_last_outputs_or_actual_box_are_not_this_stochastic_case(self):
        original = json.loads((self.paths[0].parent/"search_o1_raw/main_reasoner.json").read_text())["turns"][-1]["raw_output"]
        self.change_final(original)
        self.assertIsNone(self.proof())
        self.change_final("</think>\\boxed{A recorded answer}")
        self.assertIsNone(self.proof())

    def test_tool_marker_ending_and_extractor_detectable_earlier_box_are_excluded(self):
        self.change_final("<|begin_search_query|>another request")
        self.assertIsNone(self.proof())
        self.change_final("Regular unboxed conclusion.")
        trace_path = self.paths[1].parent/"search_o1_raw/main_reasoner.json"
        trace = json.loads(trace_path.read_text())
        trace["accumulated_output"] = "\\boxed{earlier answer}"
        write_json(trace_path,trace)
        self.assertIsNone(self.proof())

    def test_cutoff_model_error_dry_run_and_nonterminal_jobs_are_excluded(self):
        journal = copy.deepcopy(self.journal)
        self.journal[0]["status"] = "running"
        self.assertIsNone(self.proof())
        self.journal = journal
        self.conn.execute("UPDATE calls SET finish_reason='length' WHERE turn=2")
        self.assertIsNone(self.proof())
        self.conn.execute("UPDATE calls SET finish_reason='stop',error_type='APITimeoutError' WHERE turn=2")
        self.assertIsNone(self.proof())
        self.conn.execute("UPDATE calls SET error_type=NULL")
        self.assertIsNotNone(self.proof())
        trace_path = self.paths[1].parent/"search_o1_raw/main_reasoner.json"
        trace = json.loads(trace_path.read_text())
        trace["dry_run"] = True
        write_json(trace_path,trace)
        self.assertIsNone(self.proof())

    def test_changed_first_prompt_profile_or_partial_manifest_is_not_eligible(self):
        self.conn.execute("UPDATE runs SET profile_sha256='different' WHERE run_id='main-a0'")
        self.assertIsNone(self.proof())
        self.conn.execute("UPDATE runs SET profile_sha256=?",(self.frozen["profile_sha256"],))
        self.conn.execute("UPDATE calls SET prompt='Different first prompt' WHERE turn=1 AND attempt_id=?",(self.rows[0]["attempt_uid"],))
        self.assertIsNone(self.proof())
        self.conn.execute("UPDATE calls SET prompt='Identical original question and first prompt.' WHERE turn=1")
        self.assertIsNotNone(self.proof())
        manifest = json.loads(self.paths[1].read_text())
        manifest["partial"] = True
        write_json(self.paths[1],manifest)
        self.assertIsNone(self.proof())


if __name__ == "__main__":
    unittest.main()

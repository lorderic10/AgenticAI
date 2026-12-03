import csv
import json
import tempfile
import unittest
from pathlib import Path

from experiments.search_o1_api.batch import _hash
from experiments.search_o1_api.high_limit_report import publish
from experiments.search_o1_api.records import write_json


class HighLimitReportTests(unittest.TestCase):
    def test_unknown_first_request_retry_score_and_suffix_costs(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            task = dict(id="test_primary", qid="test_1", dataset="livecodebench", method="direct",
                        split="test", record_sha256="hash", action="continue",
                        source=dict(run_id="base", call_sha256="prefix", input_tokens=7, output_tokens=16))
            fresh = {**task, "id":"fresh", "method":"std_rag", "action":"fresh", "source":None}
            plan = dict(slots=[task, fresh], methods=["direct", "std_rag"], additional_continuations=[], main_limit=32)
            plan["sha256"] = _hash(plan)
            write_json(directory / "plan.json", plan)
            for number in (1, 2):
                folder = directory / "jobs" / task["id"] / f"attempt-{number:02d}"
                target = directory / "runs" / f"run{number}"
                write_json(folder / "scheduler_attempt.json", {"id": task["id"], "attempt":number, "status":"retry" if number == 1 else "complete"})
                write_json(folder / "location.json", {"manifest":str(target / "manifest.json")})
                result = {"answer": "example" if number == 2 else "", "evaluation":{
                    "outcome": "answered" if number == 2 else "execution_error",
                    "raw":{"public_pass_at_1": 1 if number == 2 else None}}}
                write_json(target / "manifest.json", {"high_limit_trial":dict(task, cohort="primary", plan_sha256=plan["sha256"]),
                           "methods":{"direct":result},"config":{"max_total_output_tokens":60}})
                response = {"error_type":"APITimeoutError"} if number == 1 else {
                    "usage":{"prompt_tokens":23,"completion_tokens":12},"finish_reason":"stop"}
                method = target / "direct"
                method.mkdir()
                call = dict(method="direct", qid="test_1", role="main", response=response, tokens={"completion":12},
                            extra={"effective_max_tokens":14,"prefix_source_calls_sha256":"prefix"})
                (method / "calls.jsonl").write_text(json.dumps(call)+"\n")
                if number == 2:
                    write_json(method / "continuation.json", {"phase":"extended","source_calls_sha256":"prefix",
                               "new_input_tokens":23,"new_output_tokens":12,"logical_input_tokens":7,"logical_output_tokens":28})
            retry, missing = publish(directory)
            self.assertIsNone(retry["first_raw_score"])
            self.assertEqual((retry["valid_raw_score"],retry["first_valid_attempt"]), (1,2))
            self.assertEqual((retry["all_attempts_known_input"],retry["all_attempts_known_output"],
                              retry["all_attempts_logged_calls"],retry["all_attempts_measured_calls"]), (23,12,2,1))
            self.assertIsNone(retry["first_logical_input_tokens"])
            self.assertIsNone(missing["first_raw_score"])
            with (directory/"results.csv").open() as handle:
                self.assertEqual(list(csv.DictReader(handle))[0]["first_raw_score"], "")

            # A first-attempt continuation reports the actual reread input separately from the logical trajectory.
            second = directory / "jobs" / task["id"] / "attempt-02"
            first = second.with_name("attempt-01")
            write_json(first/"location.json",json.loads((second/"location.json").read_text()))
            (second / "scheduler_attempt.json").unlink()
            measured, _ = publish(directory)
            self.assertEqual((measured["first_logical_input_tokens"], measured["first_logical_output_tokens"]), (7,28))
            self.assertEqual(measured["all_attempts_context_constrained"], 1)

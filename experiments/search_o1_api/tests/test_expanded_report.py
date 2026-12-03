import json
from pathlib import Path
import tempfile
import unittest

from experiments.search_o1_api.batch import _hash
from experiments.search_o1_api.expanded_report import _aggregate, _old, _trial
from experiments.search_o1_api.high_limit_report import publish
from experiments.search_o1_api.records import write_json


class ExpandedReportTests(unittest.TestCase):
    def test_available_retry_does_not_replace_first_error_or_create_a_paired_question(self):
        error = dict(outcome="execution_error", raw={"em": None}, valid_final=False, manifest="first",
                     provider_usage_complete=False, estimated_usage_calls=0)
        final = dict(final_available=True, selection_kind="retry")
        row = _old(error, final, "em")
        self.assertIsNone(row["first_raw_score"])
        self.assertEqual((row["first_status"], row["first_valid"], row["any_valid"], row["valid_source"]),
                         ("ungraded_or_technical", False, True, "retry"))
        first = dict(first_raw_score=1, first_status="answered", valid_final_available=True,
                     first_valid_attempt=1, latest_attempt_state="complete", first_manifest="new")
        for basis in ("new", "logical"):
            for side in ("input", "output"):
                first[f"first_{basis}_{side}_tokens"] = 10
        rows = [dict(_trial(first), dataset="qa", split="test", qid="test_1", method="d"),
                dict(row, dataset="qa", split="test", qid="test_1", method="s")]
        _aggregate(rows, ["d", "s"])
        self.assertFalse(any(r["matched_question"] for r in rows))

    def test_delta_scoring_and_logical_tokens_of_two_transport_segments(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            tasks = [dict(dataset=dataset, task_type=kind, id=dataset, split="test", qid="test_1", method="direct",
                          action="fresh", source=None) for dataset, kind in
                     [("nq", "short_answer"), ("gpqa", "multiple_choice"), ("livecodebench", "code_generation")]]
            tasks[-1]["continue_at_provider_cap"] = 16
            plan = dict(slots=tasks, additional_continuations=[], methods=["direct"], main_limit=16,
                        dataset_settings={"livecodebench": {"max_tokens_per_call": 32}})
            plan["sha256"] = _hash(plan)
            write_json(path/"plan.json", plan)
            for task, metric in zip(tasks, ["em", "choice_accuracy", "public_pass_at_1"]):
                task_id = task["id"]
                folder = path/"jobs"/task_id/"attempt-01"
                target = path/"runs"/task_id
                write_json(folder/"scheduler_attempt.json", {"id": task_id, "attempt":1, "status":"complete"})
                write_json(folder/"location.json", {"manifest":str(target/"manifest.json")})
                write_json(target/"manifest.json", {"high_limit_trial":dict(task, cohort="primary", plan_sha256=plan["sha256"]),
                           "methods":{"direct":{"answer":"A","evaluation":{"outcome":"answered","raw":{metric:1}}}},
                           "config":{"max_total_output_tokens":60}})
                calls = []
                for i,(prompt, output, stop, cap) in enumerate([(7,16,"length",32),(23,3,"stop",16)] if task_id=="livecodebench"
                                                              else [(7,6,"stop",16)], 1):
                    calls.append(dict(qid="test_1",method="direct",role="main",turn=i,tokens=dict(prompt=prompt,completion=output),
                                      response=dict(usage={"prompt_tokens":prompt,"completion_tokens":output},finish_reason=stop),
                                      extra=dict(segment_index=i,logical_turn=1,effective_max_tokens=cap)))
                method = target/"direct"
                method.mkdir()
                (method/"calls.jsonl").write_text("".join(json.dumps(c)+"\n" for c in calls))
                if task_id=="livecodebench":
                    write_json(method/"segmented.json", dict(usage_complete=True, new_input_tokens=30, new_output_tokens=19,
                               logical_input_tokens=7, logical_output_tokens=19))
            rows = publish(path)
            self.assertEqual([r["first_raw_score"] for r in rows], [1,1,1])
            lcb = rows[-1]
            self.assertEqual((lcb["first_new_input_tokens"],lcb["first_logical_input_tokens"],lcb["first_logical_output_tokens"]),
                             (30,7,19))
            self.assertEqual((lcb["all_attempts_main_length"],lcb["all_attempts_logical_main_length"],lcb["all_attempts_context_constrained"]),
                             (1,0,0))

import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from experiments.search_o1_api import high_limit_plan as plan


class HighLimitPlanTests(unittest.TestCase):
    def test_only_main_rows_select_math_and_question_ids_are_deduplicated(self):
        body = (
            "| aime2024 | test_1 | Direct | a01 | main | 1 | 16.384 | 16.384 | missing_answer |\n"
            "| aime2024 | test_1 | Direct | a02 | main | 1 | 16.384 | 16.384 | missing_answer |\n"
            "| aime2024 | test_9 | Search-o1 | a15 | refiner | 2 | 4.096 | 4.096 | execution_error |\n"
        ).encode()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cutoffs.md"
            path.write_bytes(body)
            with patch.object(plan, "CUTOFF_REPORT_SHA256", sha256(body).hexdigest()), patch.object(
                    plan, "MATH_COUNTS", {"aime2024": 2}):
                self.assertEqual(plan._math_selection(path), {"aime2024": {"test_1"}})
                path.write_bytes(body + b"\n")
                with self.assertRaisesRegex(ValueError, "snapshot"):
                    plan._math_selection(path)

    def test_one_primary_per_slot_and_unique_prefixes_for_supplement(self):
        math = {name: {"test_0"} for name in plan.MATH_COUNTS}
        groups, benchmarks = [], []
        for dataset, count in [("livecodebench", 40), *((name, 1) for name in math)]:
            ids = [f"test_{i}" for i in range(count)]
            groups.append({"dataset": dataset, "split": "test", "ids": ids, "record_sha256": dict.fromkeys(ids, "r")})
            benchmarks.append({"dataset": dataset, "split": "test",
                               "questions": [{"id": qid, "record_sha256": "r"} for qid in ids]})
        selection = {"sample_plan": {"file": "sample.json", "sha256": "s"},
                     "methods": list(plan.ALL_METHODS), "groups": groups}
        frozen = {"run_settings": {"max_tokens_per_call": 16384}, "sha256": "f", "profile_sha256": "p",
                  "storage": {"runs_root": "/tmp"}, "selection": selection}
        sample = {"sha256": "s", "safety_review": {"status": "approved"},
                  "scope": {"methods": list(plan.ALL_METHODS)}, "benchmarks": benchmarks}

        def fake_sources(group, questions, *args):
            rows = {(qid, method): [] for qid in questions for method in plan.ALL_METHODS}
            if group["dataset"] == "livecodebench":
                for run, text in [("03", "different"), ("02", "same"), ("01", "same")]:
                    rows["test_0", "direct"].append({"run_id": run, "started_at": run, "prompt_sha256": "p",
                                                     "text_sha256": text})
            return rows

        with (patch.object(plan, "_main_plan", return_value=frozen),
              patch.object(plan, "load_sample_plan", return_value=sample),
              patch.object(plan, "_math_selection", return_value=math),
              patch.object(plan, "_sources", side_effect=fake_sources)):
            result = plan.build_plan(Path("/tmp"))
        self.assertEqual(len(result["slots"]), 43 * 5)
        main, = [s for s in result["slots"] if s["action"] == "continue"]
        extra, = result["additional_continuations"]
        self.assertEqual(main["source"]["run_id"], "01")
        self.assertEqual([s["run_id"] for s in main["identical_sources"]], ["02"])
        self.assertEqual((extra["primary_id"], extra["source"]["run_id"]), (main["id"], "03"))
        digest = result.pop("sha256")
        self.assertEqual(digest, plan._hash(json.loads(json.dumps(result))))

"""Regression checks against the committed benchmark data and catalog."""

import contextlib
import io
import unittest
from pathlib import Path

from benchmarks import get_question, list_benchmarks, load_questions
from benchmarks.__main__ import main


DATASETS = {
    "gpqa", "math500", "amc2023", "aime2024", "livecodebench", "nq",
    "triviaqa", "hotpotqa", "2wiki", "musique", "bamboogle",
}
RECORD_KEYS = {
    "schema_version", "id", "dataset", "split", "category", "task_type",
    "subject", "difficulty", "question", "choices", "gold_answers",
    "reference_solution", "documents", "supporting_facts", "test_cases", "metadata", "source",
}


class BenchmarkLoaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = {entry["id"]: entry for entry in list_benchmarks()}
        cls.records = {
            (dataset, split): load_questions(dataset, split=split)
            for dataset, entry in cls.catalog.items()
            for split in entry["splits"]
        }

    def test_all_datasets_and_splits_have_the_common_format(self):
        self.assertEqual(set(self.catalog), DATASETS)
        self.assertEqual(len(self.records), 12)
        for (dataset, split), records in self.records.items():
            with self.subTest(dataset=dataset, split=split):
                self.assertEqual(len(records), self.catalog[dataset]["splits"][split]["count"])
                self.assertEqual(len({record["id"] for record in records}), len(records))
                for record in records:
                    self.assertEqual(set(record), RECORD_KEYS)
                    self.assertEqual(record["schema_version"], 1)
                    self.assertEqual((record["dataset"], record["split"]), (dataset, split))
                    self.assertIsInstance(record["question"], str)
                    self.assertTrue(record["question"])
                    self.assertIsInstance(record["choices"], dict)
                    self.assertTrue(all(isinstance(answer, str) for answer in record["gold_answers"]))
                    self.assertIsInstance(record["source"]["id"], str)
                    self.assertIsInstance(record["source"]["row"], int)

    def test_hotpot_documents_and_missing_context_are_preserved(self):
        question = get_question("hotpotqa", "dev_0")
        self.assertEqual(len(question["documents"]), 10)
        self.assertTrue(question["supporting_facts"])
        self.assertEqual(question["metadata"]["retrieval_pool"], "provided_context")
        for document in question["documents"]:
            self.assertTrue(document["sentences"])
            self.assertEqual(document["text"], "".join(document["sentences"]))
        self.assertEqual(get_question("hotpotqa", "dev_466")["documents"], [])
        missing = load_questions("hotpotqa", with_documents=False)
        self.assertEqual([record["id"] for record in missing], ["dev_466"])
        self.assertEqual(len(load_questions("hotpotqa", with_documents=True)), 499)

    def test_2wiki_keeps_sentence_content_and_duplicate_titles(self):
        records = self.records[("2wiki", "dev")]
        self.assertEqual(sum(len(record["documents"]) for record in records), 5000)
        duplicates = [record for record in records if len({doc["title"] for doc in record["documents"]}) < 10]
        self.assertEqual(len(duplicates), 13)
        for record in records:
            self.assertEqual(len({doc["id"] for doc in record["documents"]}), 10)
            for document in record["documents"]:
                self.assertTrue(document["text"])
                self.assertTrue(document["sentences"])
                self.assertEqual(document["text"], " ".join(sentence.strip() for sentence in document["sentences"]))

    def test_musique_support_only_is_explicit(self):
        for record in self.records[("musique", "dev")]:
            self.assertEqual(record["metadata"]["retrieval_pool"], "gold_support_only")
            self.assertEqual(len(record["documents"]), 2)
            self.assertEqual(len(record["supporting_facts"]), 2)

    def test_questions_without_source_documents_have_none(self):
        for dataset in ("nq", "triviaqa", "bamboogle", "gpqa", "math500", "amc2023", "aime2024"):
            for record in load_questions(dataset):
                self.assertEqual(record["documents"], [])
                self.assertEqual(record["supporting_facts"], [])
                self.assertEqual(record["metadata"]["retrieval_pool"], "none")

    def test_gpqa_gold_is_a_label_for_the_original_correct_choice(self):
        for split in ("diamond", "extended"):
            for record in self.records[("gpqa", split)]:
                self.assertEqual(set(record["choices"]), {"A", "B", "C", "D"})
                self.assertEqual(len(record["gold_answers"]), 1)
                correct = record["gold_answers"][0]
                self.assertIn(correct, record["choices"])
                self.assertEqual(record["choices"][correct], record["metadata"]["correct_answer_text"])
        question = get_question("gpqa", "diamond_188")
        self.assertEqual(question["choices"][question["gold_answers"][0]], "Skyrmion")

    def test_livecodebench_preserves_calling_convention(self):
        functional = load_questions("livecodebench", test_type="FUNCTIONAL")
        standard_input = load_questions("livecodebench", test_type="stdin")
        self.assertTrue(functional)
        self.assertTrue(standard_input)
        self.assertEqual(len(functional) + len(standard_input), 112)
        for record in functional:
            self.assertTrue(record["metadata"]["fn_name"])
            self.assertTrue(record["test_cases"])
            self.assertTrue(all(case["type"] == "functional" for case in record["test_cases"]))
            self.assertIsNone(record["reference_solution"])
        for record in standard_input:
            self.assertIsNone(record["metadata"]["fn_name"])
            self.assertTrue(all(case["type"] == "stdin" for case in record["test_cases"]))

    def test_native_source_and_numeric_ids_preserve_requested_order(self):
        selected = load_questions("hotpotqa", ids=["dev_2", 0, "1", "dev_2"])
        self.assertEqual([record["id"] for record in selected], ["dev_2", "dev_0", "dev_1", "dev_2"])
        self.assertEqual(get_question("hotpotqa", "0")["id"], "dev_0")
        for dataset in DATASETS:
            question = load_questions(dataset, limit=1)[0]
            self.assertEqual(get_question(dataset, question["source"]["id"])["id"], question["id"])
        self.assertEqual(get_question("aime2024", "60")["id"], "test_0")
        self.assertEqual(load_questions("hotpotqa", ids=[]), [])

    def test_filters_are_case_insensitive_and_combine(self):
        physics = load_questions("gpqa", subject="Physics")
        self.assertEqual(len(physics), 86)
        self.assertEqual(load_questions("GPQA", subject="pHySiCs"), physics)
        self.assertEqual(len(load_questions("gpqa", subject="Physics", task_type="MULTIPLE_CHOICE", limit=3)), 3)
        self.assertTrue(load_questions("math500", difficulty="5"))
        leetcode = load_questions("livecodebench", platform="LEETCODE", test_type="functional")
        self.assertTrue(leetcode)
        self.assertTrue(all(record["metadata"]["platform"] == "leetcode" for record in leetcode))
        self.assertEqual(load_questions("gpqa", subject="nonexistent"), [])
        self.assertEqual(load_questions("gpqa", limit=0), [])

    def test_bad_selection_arguments_fail_explicitly(self):
        with self.assertRaisesRegex(KeyError, "Unknown benchmark"):
            load_questions("unknown")
        with self.assertRaisesRegex(KeyError, "Unknown split"):
            load_questions("hotpotqa", split="test")
        for unknown in ("missing", -1, 9999):
            with self.subTest(id=unknown), self.assertRaisesRegex(KeyError, "Unknown question id"):
                load_questions("hotpotqa", ids=["dev_0", unknown], limit=0)
        for invalid in (True, False, 1.5, "3"):
            with self.subTest(limit=invalid), self.assertRaises(TypeError):
                load_questions("hotpotqa", limit=invalid)
        with self.assertRaises(ValueError):
            load_questions("hotpotqa", limit=-1)
        for kwargs in ({"ids": True}, {"ids": [0, None]}, {"with_documents": 1}, {"difficulty": 5}):
            with self.subTest(arguments=kwargs), self.assertRaises(TypeError):
                load_questions("hotpotqa", **kwargs)

    def test_loading_returns_fresh_data_and_accepts_explicit_root(self):
        root = Path(__file__).resolve().parents[1]
        first = get_question("hotpotqa", "dev_0", root=root)
        first["documents"][0]["text"] = "changed by caller"
        self.assertNotEqual(get_question("hotpotqa", "dev_0")["documents"][0]["text"], "changed by caller")

    def test_cli_lists_selects_and_shows_json(self):
        import json
        for arguments, expected in (
            (["list", "--json"], "list"),
            (["select", "gpqa", "--subject", "Physics", "--limit", "3"], "select"),
            (["show", "hotpotqa", "--id", "dev_0"], "show"),
        ):
            output = io.StringIO()
            with self.subTest(command=arguments), contextlib.redirect_stdout(output):
                self.assertEqual(main(arguments), 0)
                result = json.loads(output.getvalue())
                if expected == "list":
                    self.assertEqual({entry["id"] for entry in result}, DATASETS)
                elif expected == "select":
                    self.assertEqual(len(result), 3)
                else:
                    self.assertEqual(result["id"], "dev_0")


if __name__ == "__main__":
    unittest.main()

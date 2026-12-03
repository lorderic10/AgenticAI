"""Function-call interfaces are shared by all methods; stdin prompts stay exact."""

from __future__ import annotations

import copy
import unittest

from benchmarks import get_question, load_questions
from experiments.search_o1_api import code_eval
from experiments.search_o1_api.config import RunConfig
from experiments.search_o1_api.data import build_question
from experiments.search_o1_api.prompting import PromptBuilder, original_prompts
from experiments.search_o1_api.tests.test_core import FakeTokenizer


class CodePromptTests(unittest.TestCase):
    @staticmethod
    def prompts(builder, question):
        return {
            "direct":builder.direct_user(question),
            "std_rag":builder.std_rag_user(question,"Retrieved context."),
            "agentic_rag":builder.agentic_rag_user(question,5,5),
            "search_o1":builder.search_o1_user(question,10),
        }

    def test_all_functional_interfaces_present_for_each_method_and_prompt_family(self):
        count = 0
        for record in load_questions("livecodebench"):
            if record["metadata"].get("test_type") != "functional":continue
            count += 1
            q = build_question(record,RunConfig())
            for family in ("generic","qwq"):
                for method,prompt in self.prompts(PromptBuilder(FakeTokenizer(),prompt_family=family),q).items():
                    with self.subTest(id=q.qid,family=family,method=method):
                        self.assertIn(f"`{q.metadata['fn_name']}`",prompt)
                        self.assertIn(q.metadata["starter_code"].rstrip(),prompt)
                        self.assertIn("returned value",prompt)
                        self.assertNotIn("Read the inputs from stdin solve the problem",prompt)
        self.assertEqual(count,42)

    def test_all_stdin_task_prompts_remain_byte_identical_to_upstream(self):
        count = 0
        for record in load_questions("livecodebench"):
            if record["metadata"].get("test_type") != "stdin":continue
            count += 1
            q = build_question(record,RunConfig())
            for family in ("generic","qwq"):
                builder = PromptBuilder(FakeTokenizer(),prompt_family=family)
                expected = original_prompts.get_task_instruction_code(q.question,
                    question_title=q.metadata.get("question_title") or "",model_name="qwq" if family=="qwq" else None)
                self.assertEqual(builder.task_instruction(q),expected)
                self.assertEqual(builder.std_rag_user(q,"Context"),
                    original_prompts.get_naive_rag_instruction(q.question,"Context")+"\n\n"+expected)
                self.assertEqual(builder.search_o1_user(q,10),original_prompts.get_code_search_o1_instruction(10)+expected)
                self.assertEqual(builder.agentic_rag_user(q,5,5),original_prompts.get_code_rag_agent_instruction(5,5)+expected)
        self.assertEqual(count,70)

    def test_function_name_fallback_without_starter_and_no_reference_or_tests_in_prompt(self):
        record = copy.deepcopy(get_question("livecodebench","test_9"))
        record["metadata"].pop("starter_code")
        record["metadata"].pop("test_type")
        record["reference_solution"] = "SECRET_REFERENCE_SOLUTION"
        record["test_cases"] = [{"type":"functional","input":"SECRET_TEST_INPUT","output":"SECRET_TEST_OUTPUT"}]
        q = build_question(record,RunConfig())
        prompt = PromptBuilder(FakeTokenizer()).task_instruction(q)
        self.assertIn("Define a function named `winningPlayerCount`",prompt)
        for hidden in [record["reference_solution"],"SECRET_TEST_INPUT","SECRET_TEST_OUTPUT"]:
            self.assertNotIn(hidden,prompt)
        record["metadata"].pop("fn_name")
        with self.assertRaisesRegex(ValueError,"fn_name"):
            PromptBuilder(FakeTokenizer()).task_instruction(build_question(record,RunConfig()))

    def test_paired_legacy_code_prompt_is_exact_and_opt_in(self):
        question = build_question(get_question("livecodebench", "test_9"), RunConfig())
        builder = PromptBuilder(FakeTokenizer())
        legacy = original_prompts.get_task_instruction_code(
            question.question, question_title=question.metadata["question_title"], model_name=None)
        expected = original_prompts.get_code_search_o1_instruction(10) + legacy
        self.assertEqual(builder.search_o1_user(question, 10, legacy_code_stdio=True), expected)
        self.assertIn("returned value", builder.search_o1_user(question, 10))

    def test_named_function_contract_passes_public_cases_and_wrong_interface_fails(self):
        status = code_eval.sandbox_status()
        if not status["available"]:
            self.skipTest("Execution sandbox unavailable: "+status.get("reason","unknown"))
        record = get_question("livecodebench","test_9")
        source = """from collections import Counter
class Solution:
    def winningPlayerCount(self, n: int, pick: List[List[int]]) -> int:
        counts = [Counter() for _ in range(n)]
        for player, color in pick:
            counts[player][color] += 1
        return sum(any(number > player for number in values.values())
                   for player, values in enumerate(counts))
"""
        correct = code_eval.grade_code(source,record["test_cases"],fn_name=record["metadata"]["fn_name"])
        wrong_name = code_eval.grade_code(source.replace("winningPlayerCount","main"),
                                         record["test_cases"],fn_name=record["metadata"]["fn_name"])
        self.assertEqual(correct["public_pass_at_1"],1.0,correct)
        self.assertEqual(wrong_name["public_pass_at_1"],0.0,wrong_name)


if __name__ == "__main__":
    unittest.main()

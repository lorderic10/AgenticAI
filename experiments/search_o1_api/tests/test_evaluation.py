import unittest
from unittest.mock import patch

from experiments.search_o1_api.evaluation import aggregate, evaluate_methods
from experiments.search_o1_api.prompting import score_answer


def record(task="short_answer"):
    return {"task_type": task, "choices": {}, "gold_answers": ["Paris", "the city of Paris"]}


def attempt(answer="", status="finished", **extra):
    return dict(answer=answer, status=status, **extra)


class EvaluationTests(unittest.TestCase):
    def test_math_sign_decimal_and_fraction(self):
        def grade(pred, gold):
            return score_answer(pred, [gold], task_type="math")
        self.assertEqual(grade("-1", "1")["em"], 0)
        self.assertEqual(grade("-1", "1")["math_equiv"], 0)
        self.assertEqual(grade("1.2", "12")["em"], 0)
        self.assertEqual(grade("1/2", r"\frac{1}{2}")["math_equiv"], 1)
        self.assertNotIn("f1", grade("-1", "1"))

    def test_backoff_only_for_no_valid_reply(self):
        rows = evaluate_methods(record(), {
            "direct": attempt("Paris"), "std_rag": attempt("London"),
            "agentic_rag": attempt(status="max_turns"),
            "search_o1": attempt(status="error", error="openai.APITimeoutError: timed out"),
        })
        self.assertEqual(rows["std_rag"]["backoff"]["em"], 0)
        self.assertEqual(rows["agentic_rag"]["raw"]["em"], 0)
        self.assertEqual(rows["agentic_rag"]["backoff"]["em"], 1)
        self.assertEqual(rows["search_o1"]["error_type"], "APITimeoutError")
        self.assertIsNone(rows["search_o1"]["backoff"]["em"])

    def test_direct_absent_and_budget_exhausted(self):
        graded = evaluate_methods(record(), {"search_o1": attempt(status="error", error="x.BudgetExceeded: limit")})
        self.assertEqual(graded["search_o1"]["outcome"], "budget_exhausted")
        self.assertIsNone(graded["search_o1"]["backoff"]["em"])
        self.assertEqual(graded["search_o1"]["backoff_source"], "direct_unavailable")

    def test_multiple_choice_only_uses_offered_labels(self):
        r = dict(record("multiple_choice"), gold_answers=["A"], choices={"A":"one", "B":"two"})
        graded = evaluate_methods(r, {"std_rag":attempt("option Q"), "direct":attempt("A")})
        self.assertEqual(graded["std_rag"]["outcome"], "invalid_choice")
        self.assertEqual(graded["std_rag"]["backoff"], {"choice_accuracy":1.0})

    def test_paired_denominators_and_direction(self):
        rows = []
        for qid, agent in enumerate([attempt("London"), attempt(status="error"), attempt(status="missing_boxed")]):
            for method, value in evaluate_methods(record(), {"direct":attempt("Paris"), "agentic_rag":agent}).items():
                rows.append(dict(value, series="test", dataset="qa", split="dev", backend="pool",
                                 settings="a", model="q", qid=str(qid), method=method))
        groups, paired = aggregate(rows)
        agent = next(r for r in groups if r["method"]=="agentic_rag")
        self.assertEqual(agent["raw"]["em"], {"n":2,"mean":0})
        self.assertEqual(agent["backoff"]["em"]["mean"], .5)
        self.assertEqual(paired[0]["matched"], 2)
        self.assertEqual(paired[0]["mean_second_minus_first"], 1)
        self.assertEqual(paired[0]["bootstrap_95"], [1, 1])

    def test_unavailable_grader_is_unscored(self):
        r = dict(record("code_generation"), metadata={"fn_name":"solve"}, test_cases=[])
        with patch("experiments.search_o1_api.code_eval.grade_code", return_value={"status":"unavailable","public_pass_at_1":None}):
            row = evaluate_methods(r, {"direct":attempt("pass")})["direct"]
        self.assertEqual(row["outcome"], "answered")
        self.assertIsNone(row["raw"]["public_pass_at_1"])

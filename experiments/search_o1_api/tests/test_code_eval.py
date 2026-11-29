"""Public code grading checks; execution cases require working namespaces."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from benchmarks import get_question, load_questions
from experiments.search_o1_api import code_eval


class CodeEvaluationValidationTests(unittest.TestCase):
    def test_missing_sandbox_never_executes_candidate_on_host(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "must-not-exist"
            source = f"open({str(marker)!r}, 'w').write('unsafe fallback')"
            with mock.patch.object(code_eval, "sandbox_status", return_value={
                "available": False, "reason": "Namespaces unavailable.",
            }), mock.patch.object(code_eval, "_run_case") as execute:
                result = code_eval.grade_code(source, [{"input": "", "output": "", "type": "stdin"}])
            execute.assert_not_called()
            self.assertFalse(marker.exists())
            self.assertIsNone(result["public_pass_at_1"])
            self.assertEqual(result["infrastructure_status"], "unavailable")

    def test_invalid_functional_tests_are_not_model_failures(self):
        result = code_eval.grade_code("print(0)", [{"input": "1", "output": "2", "type": "functional"}])
        self.assertEqual(result["status"], "invalid_tests")
        self.assertIsNone(result["public_pass_at_1"])

    def test_missing_tests_are_not_zero_accuracy(self):
        result = code_eval.grade_code("print(0)", [])
        self.assertEqual(result["infrastructure_status"], "invalid_tests")
        self.assertIsNone(result["public_pass_at_1"])

    def test_case_input_is_data_and_never_evaluated_as_python(self):
        with mock.patch.object(code_eval, "sandbox_status") as probe:
            result = code_eval.grade_code("print(0)", [{
                "input": "__import__('os').system('false')", "output": "0", "type": "functional",
            }], fn_name="f")
        self.assertEqual(result["status"], "invalid_tests")
        probe.assert_not_called()

    def test_all_archived_livecodebench_cases_validate_without_execution(self):
        questions = load_questions("livecodebench")
        self.assertEqual(len(questions), 112)
        self.assertEqual(sum(len(question["test_cases"]) for question in questions), 295)
        with mock.patch.object(code_eval, "sandbox_status") as probe:
            for question in questions:
                with self.subTest(question=question["id"]):
                    result = code_eval.grade_code(
                        "", question["test_cases"], fn_name=question["metadata"].get("fn_name"),
                    )
                    self.assertEqual(result["status"], "failed", result)
                    self.assertEqual(result["reason"], "Missing Python source.")
                    self.assertEqual(result["public_pass_at_1"], 0.0)
                    self.assertEqual(result["limits"]["wall_time_s_per_case"], 10.0)
        probe.assert_not_called()

    def test_execution_infrastructure_failure_is_not_zero_accuracy(self):
        with mock.patch.object(code_eval, "sandbox_status", return_value={
            "available": True, "version": "test-runtime",
        }), mock.patch.object(code_eval, "_run_case", return_value={
            "status": "infrastructure_error", "returncode": 1, "stdout": "", "stderr": "Namespace setup failed.",
        }):
            result = code_eval.grade_code("print(0)", [{"input": "", "output": "0", "type": "stdin"}])
        self.assertEqual(result["status"], "infrastructure_error")
        self.assertIsNone(result["public_pass_at_1"])


class SandboxedCodeEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        status = code_eval.sandbox_status()
        if not status["available"]:
            raise unittest.SkipTest("Execution sandbox unavailable: " + status.get("reason", "unknown reason"))
        cls.stdin_question = get_question("livecodebench", "test_0")
        cls.functional_question = get_question("livecodebench", "test_5")

    def test_real_stdin_problem_correct_and_wrong_programs(self):
        cases = self.stdin_question["test_cases"]
        source = """n = int(input())
a = list(map(int, input().split()))
print(a.index(sorted(a)[-2]) + 1)
"""
        correct = code_eval.grade_code(source, cases)
        wrong = code_eval.grade_code("print(0)", cases)
        self.assertEqual(correct["status"], "passed", correct)
        self.assertEqual(correct["public_pass_at_1"], 1.0)
        self.assertEqual(correct["tests_passed"], len(cases))
        self.assertEqual(wrong["status"], "failed", wrong)
        self.assertEqual(wrong["public_pass_at_1"], 0.0)
        self.assertEqual(wrong["infrastructure_status"], "ok")

    def test_real_functional_problem_correct_and_wrong_programs(self):
        question = self.functional_question
        source = """from collections import deque
class Solution:
    def shortestDistanceAfterQueries(self, n: int, queries: List[List[int]]) -> List[int]:
        edges = [[i + 1] if i + 1 < n else [] for i in range(n)]
        answers = []
        for u, v in queries:
            edges[u].append(v)
            distances = [-1] * n
            distances[0] = 0
            pending = deque([0])
            while pending:
                current = pending.popleft()
                for neighbor in edges[current]:
                    if distances[neighbor] == -1:
                        distances[neighbor] = distances[current] + 1
                        pending.append(neighbor)
            answers.append(distances[-1])
        return answers
"""
        wrong = """class Solution:
    def shortestDistanceAfterQueries(self, n, queries):
        return [0] * len(queries)
"""
        correct_result = code_eval.grade_code(source, question["test_cases"], fn_name=question["metadata"]["fn_name"])
        wrong_result = code_eval.grade_code(wrong, question["test_cases"], fn_name=question["metadata"]["fn_name"])
        self.assertEqual(correct_result["public_pass_at_1"], 1.0, correct_result)
        self.assertEqual(wrong_result["public_pass_at_1"], 0.0, wrong_result)

    def test_partial_test_success_is_binary_pass_at_one(self):
        result = code_eval.grade_code("print(3)", self.stdin_question["test_cases"])
        self.assertEqual(result["tests_passed"], 1)
        self.assertEqual(result["public_pass_at_1"], 0.0)

    def test_candidate_cannot_see_project_environment_or_host_namespaces(self):
        root = Path(__file__).resolve().parents[3]
        namespaces = {name: os.stat(f"/proc/self/ns/{name}").st_ino for name in ("net", "pid", "mnt", "user")}
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "host-only"
            marker.write_text("public test sentinel", encoding="utf-8")
            source = f"""import json, os
host_namespaces = {namespaces!r}
assert all(os.stat('/proc/self/ns/' + name).st_ino != inode for name, inode in host_namespaces.items())
assert not os.path.exists({str(root)!r})
assert not os.path.exists({str(marker)!r})
assert os.environ.get('CODE_EVAL_TEST_SENTINEL') is None
assert os.getuid() == 65534
fds = []
for fd in os.listdir('/proc/self/fd'):
    try:
        os.readlink('/proc/self/fd/' + fd)
    except OSError:
        continue
    fds.append(int(fd))
assert max(fds) <= 2
print('isolated')
"""
            with mock.patch.dict(os.environ, {"CODE_EVAL_TEST_SENTINEL": "must-not-be-forwarded"}):
                result = code_eval.grade_code(source, [{"input": "", "output": "isolated", "type": "stdin"}])
        self.assertEqual(result["status"], "passed", result)

    def test_each_case_uses_a_new_process(self):
        source = """import os
try:
    open('/tmp/previous-case').read()
except FileNotFoundError:
    open('/tmp/previous-case', 'w').write('state')
    print('fresh')
else:
    print('reused')
"""
        result = code_eval.grade_code(source, [{"input": "", "output": "fresh", "type": "stdin"}] * 2)
        self.assertEqual(result["public_pass_at_1"], 1.0, result)

    def test_infinite_loop_is_stopped(self):
        result = code_eval.grade_code("while True: pass", [{"input": "", "output": "", "type": "stdin"}], timeout_s=0.25)
        self.assertEqual(result["public_pass_at_1"], 0.0, result)
        self.assertEqual(result["details"][0]["status"], "timeout")

    def test_output_is_bounded(self):
        result = code_eval.grade_code("print('x' * 100000)", [{"input": "", "output": "0", "type": "stdin"}], max_output_bytes=1024)
        self.assertEqual(result["public_pass_at_1"], 0.0, result)
        self.assertEqual(result["details"][0]["status"], "output_limit")

    def test_memory_is_bounded(self):
        result = code_eval.grade_code("x = bytearray(1024 * 1024 * 1024)", [{"input": "", "output": "", "type": "stdin"}], memory_mb=64)
        self.assertEqual(result["public_pass_at_1"], 0.0, result)
        self.assertEqual(result["details"][0]["status"], "memory_limit")

    def test_subprocess_creation_is_blocked(self):
        source = """import os
try:
    pid = os.fork()
except OSError:
    print('blocked')
else:
    if pid == 0:
        os._exit(0)
    print('forked')
"""
        result = code_eval.grade_code(source, [{"input": "", "output": "blocked", "type": "stdin"}])
        self.assertEqual(result["public_pass_at_1"], 1.0, result)

    def test_large_distinct_integers_do_not_match_by_float_rounding(self):
        result = code_eval.grade_code("print(1234567891234567891234567891)", [{
            "input": "", "output": "1234567891234567891234567890", "type": "stdin",
        }])
        self.assertEqual(result["public_pass_at_1"], 0.0, result)


if __name__ == "__main__":
    unittest.main()

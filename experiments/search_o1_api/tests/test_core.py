"""Offline tests across all benchmark task types."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks import get_question, list_benchmarks, load_questions
from experiments.search_o1_api.client import DeepInfraClient, FakeClient, Generation
from experiments.search_o1_api.config import RunConfig
from experiments.search_o1_api.data import (
    benchmark_catalog,
    build_question,
    load_benchmark_questions,
    slugify,
)
from experiments.search_o1_api.markdown import fence_for
from experiments.search_o1_api.methods import (
    run_direct,
    run_search_o1,
    run_std_rag,
)
from experiments.search_o1_api.prompting import (
    PromptBuilder,
    extract_answer,
    extract_final_information,
    parse_search_request,
    score_answer,
    split_thinking,
)
from experiments.search_o1_api.records import CallRecorder, RunPaths
from experiments.search_o1_api.retrieval import BM25Retriever, retrieval_recall
from experiments.search_o1_api.runner import (
    BENCHMARKS_ROOT,
    build_parser,
    run as run_cli,
)


class FakeTokenizer:
    eos_token = "<|im_end|>"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        body = "\n".join(m["content"] for m in messages)
        return f"<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n"

    def encode(self, text, add_special_tokens=False):
        return text.split()


def load_q(dataset: str = "hotpotqa", qid: str = "dev_3", split: str | None = None):
    cfg = RunConfig()
    record = get_question(dataset, qid, split=split, root=BENCHMARKS_ROOT)
    return cfg, build_question(record, cfg)


def gen(text: str, finish: str = "stop") -> Generation:
    return Generation(
        text=text,
        finish_reason=finish,
        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        model="fake",
        response_id="fake-1",
    )


class TestCatalog(unittest.TestCase):
    def test_all_datasets_are_visible(self):
        catalog = benchmark_catalog(BENCHMARKS_ROOT)
        self.assertEqual(
            set(catalog),
            {
                "math500", "amc2023", "aime2024", "gpqa", "nq", "triviaqa",
                "hotpotqa", "2wiki", "musique", "bamboogle", "livecodebench",
            },
        )
        self.assertEqual(len(list_benchmarks(root=BENCHMARKS_ROOT)), 11)

    def test_every_default_split_loads(self):
        for dataset, entry in benchmark_catalog(BENCHMARKS_ROOT).items():
            with self.subTest(dataset=dataset):
                questions = load_benchmark_questions(
                    dataset,
                    split=entry["default_split"],
                    limit=1,
                    root=BENCHMARKS_ROOT,
                )
                self.assertEqual(len(questions), 1)
                self.assertEqual(questions[0].dataset, dataset)
                self.assertTrue(questions[0].task_type)

    def test_all_split_records_load_without_documents(self):
        for dataset, entry in benchmark_catalog(BENCHMARKS_ROOT).items():
            for split in entry["splits"]:
                with self.subTest(dataset=dataset, split=split):
                    records = load_questions(dataset, split=split, limit=1, root=BENCHMARKS_ROOT)
                    self.assertEqual(len(records), 1)


class TestParsing(unittest.TestCase):
    def test_parse_complete_query(self):
        req = parse_search_request(
            "reason <|begin_search_query|>Scott Derrickson<|end_search_query|>"
        )
        self.assertIsNotNone(req)
        self.assertEqual(req.query, "Scott Derrickson")
        self.assertTrue(req.complete)

    def test_parse_stripped_stop(self):
        req = parse_search_request("reason <|begin_search_query|>Scott Derrickson")
        self.assertIsNotNone(req)
        self.assertEqual(req.query, "Scott Derrickson")
        self.assertFalse(req.complete)

    def test_no_query(self):
        self.assertIsNone(parse_search_request("just an answer"))

    def test_split_thinking(self):
        thinking, answer = split_thinking("<think>a</think>\n\\boxed{yes}")
        self.assertIn("<think>a</think>", thinking)
        self.assertIn("\\boxed{yes}", answer)

    def test_final_information_ignores_thinking(self):
        raw = (
            "<think>I could write **Final Information** wrongly here.</think>\n"
            "**Final Information**\n\nThe correct fact."
        )
        out = extract_final_information(raw)
        self.assertEqual(out.info, "The correct fact.")
        self.assertEqual(out.status, "ok")

    def test_final_information_missing(self):
        out = extract_final_information("<think>only thinking</think>")
        self.assertEqual(out.info, "No helpful information found.")
        self.assertIn(out.status, {"missing_marker", "thinking_only"})

    def test_boxed_last(self):
        self.assertEqual(extract_answer("\\boxed{10} then \\boxed{11}", "short_answer"), "11")

    def test_boxed_after_thinking(self):
        self.assertEqual(
            extract_answer("<think>\\boxed{10}</think>\n\\boxed{11}", "short_answer"),
            "11",
        )

    def test_multiple_choice(self):
        choices = {"A": "one", "B": "two", "C": "three", "D": "four"}
        self.assertEqual(
            extract_answer("\\boxed{\\text{B}}", "multiple_choice", choices), "B"
        )
        self.assertEqual(
            extract_answer("\\boxed{two}", "multiple_choice", choices), "B"
        )

    def test_code_fence(self):
        raw = "Here:\n```python\nprint(1)\n```\n"
        self.assertEqual(extract_answer(raw, "code_generation"), "print(1)")

    def test_code_score_is_unevaluated(self):
        score = score_answer("print(1)", [], task_type="code_generation")
        self.assertFalse(score["evaluated"])
        self.assertTrue(score["valid"])

    def test_math_score(self):
        score = score_answer(
            "\\left( 3, \\frac{\\pi}{2} \\right)",
            ["\\left( 3, \\frac{\\pi}{2} \\right)"],
            task_type="math",
        )
        self.assertTrue(score["evaluated"])
        self.assertEqual(score["em"], 1.0)

    def test_fence(self):
        self.assertEqual(fence_for("```"), "````")

    def test_slug(self):
        self.assertEqual(slugify("Scott Derrickson / Ed Wood?"), "scott-derrickson-ed-wood")


class TestPromptFamilies(unittest.TestCase):
    def setUp(self):
        self.builder = PromptBuilder(FakeTokenizer())

    def test_gpqa_prompt_has_choices(self):
        _, q = load_q("gpqa", "diamond_0")
        text = self.builder.direct_user(q)
        self.assertIn("multiple-choice", text)
        self.assertIn("A. ", text)
        self.assertEqual(q.gold_answers, ["B"])

    def test_math_prompt(self):
        _, q = load_q("math500", "test_0")
        self.assertIn("math question", self.builder.direct_user(q))

    def test_code_prompt(self):
        _, q = load_q("livecodebench", "test_0")
        text = self.builder.direct_user(q)
        self.assertIn("```python", text)
        self.assertTrue(q.is_code)

    def test_single_and_multi_search_instructions(self):
        _, nq = load_q("nq", "test_0")
        _, hotpot = load_q("hotpotqa", "dev_3")
        nq_prompt = self.builder.search_o1_user(nq, 4)
        hotpot_prompt = self.builder.search_o1_user(hotpot, 4)
        self.assertIn("first Nobel Prize", nq_prompt)
        self.assertIn("Alice David", hotpot_prompt)


class TestRetrieval(unittest.TestCase):
    def test_bm25_finds_relevant_film(self):
        _, q = load_q("hotpotqa", "dev_3")
        retriever = BM25Retriever(q.documents)
        docs = retriever.search("Laleli Mosque neighborhood", 3)
        self.assertTrue(any("Laleli Mosque" in d.title for d in docs))
        self.assertGreater(docs[0].score, 0.0)

    def test_recall_with_gold_in_pool(self):
        _, q = load_q("hotpotqa", "dev_3")
        retriever = BM25Retriever(q.documents)
        docs = retriever.search(q.question, 10)
        self.assertGreater(retrieval_recall(docs, q.supporting_titles), 0.5)

    def test_2wiki_pool(self):
        _, q = load_q("2wiki", "dev_0")
        self.assertEqual(len(q.documents), 10)
        self.assertTrue(q.has_documents)
        retriever = BM25Retriever(q.documents)
        docs = retriever.search(q.question, 3)
        self.assertEqual(len(docs), 3)

    def test_musique_support_only(self):
        _, q = load_q("musique", "dev_0")
        self.assertEqual(q.retrieval_pool, "gold_support_only")
        self.assertEqual(len(q.documents), 2)


class TestClientParams(unittest.TestCase):
    def test_completion_parameters(self):
        cfg = RunConfig(max_retries=0)
        client = DeepInfraClient(cfg, api_key="test-key")
        response = SimpleNamespace(
            choices=[SimpleNamespace(text="hello", finish_reason="stop")],
            model="fake-model",
            id="resp-1",
            model_dump=lambda: {
                "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}
            },
        )
        with patch.object(client._client.completions, "create", return_value=response) as create:
            gen = client.generate(
                "PROMPT",
                stop=["<|end_search_query|>"],
                max_tokens=123,
                role="main",
            )
        kwargs = create.call_args.kwargs
        self.assertEqual(kwargs["prompt"], "PROMPT")
        self.assertEqual(kwargs["max_tokens"], 123)
        self.assertEqual(kwargs["stop"], ["<|end_search_query|>"])
        self.assertEqual(kwargs["extra_body"]["top_k"], 20)
        self.assertEqual(kwargs["extra_body"]["repetition_penalty"], 1.05)
        self.assertEqual(kwargs["seed"], 0)
        self.assertEqual(gen.text, "hello")
        self.assertEqual(gen.usage["total_tokens"], 6)


class TestMethods(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg = RunConfig(
            dry_run=False,
            max_turns=3,
            max_search_limit=2,
            top_k_docs=2,
            max_tokens_per_call=200,
            max_refiner_tokens=200,
            max_total_output_tokens=10000,
        )
        self.builder = PromptBuilder(FakeTokenizer())

    def tearDown(self):
        self.tmp.cleanup()

    def _paths(self, q):
        paths = RunPaths(self.root, q.question_key, "test")
        paths.ensure()
        return paths

    def test_direct(self):
        _, q = load_q("hotpotqa", "dev_3")
        paths = self._paths(q)
        client = FakeClient([gen("<think>short</think>\n\\boxed{no}")])
        recorder = CallRecorder(paths.method_dir("direct") / "calls.jsonl")
        result = run_direct(client, self.builder, self.cfg, q, paths, recorder)
        self.assertEqual(result.status, "finished")
        self.assertEqual(result.answer, "no")
        self.assertEqual(result.em, 1.0)

    def test_direct_multiple_choice(self):
        _, q = load_q("gpqa", "diamond_0")
        paths = self._paths(q)
        client = FakeClient([gen("<think>short</think>\n\\boxed{B}")])
        recorder = CallRecorder(paths.method_dir("direct") / "calls.jsonl")
        result = run_direct(client, self.builder, self.cfg, q, paths, recorder)
        self.assertEqual(result.status, "finished")
        self.assertEqual(result.answer, "B")
        self.assertEqual(result.em, 1.0)

    def test_direct_code(self):
        _, q = load_q("livecodebench", "test_0")
        paths = self._paths(q)
        client = FakeClient([gen("```python\nprint(1)\n```")])
        recorder = CallRecorder(paths.method_dir("direct") / "calls.jsonl")
        result = run_direct(client, self.builder, self.cfg, q, paths, recorder)
        self.assertEqual(result.status, "finished")
        self.assertEqual(result.answer, "print(1)")
        self.assertFalse(result.evaluated)

    def test_std_rag(self):
        _, q = load_q("hotpotqa", "dev_3")
        paths = self._paths(q)
        retriever = BM25Retriever(q.documents)
        client = FakeClient([gen("<think>short</think>\n\\boxed{no}")])
        recorder = CallRecorder(paths.method_dir("std_rag") / "calls.jsonl")
        result = run_std_rag(
            client, self.builder, self.cfg, q, retriever, paths, recorder
        )
        self.assertEqual(result.status, "finished")
        self.assertEqual(result.answer, "no")
        method_dir = paths.method_dir("std_rag")
        self.assertTrue((method_dir / "retrieval.md").exists())
        self.assertTrue((method_dir / "retrieval.json").exists())

    def test_no_documents_is_not_applicable(self):
        _, q = load_q("gpqa", "diamond_0")
        paths = self._paths(q)
        recorder = CallRecorder(paths.method_dir("std_rag") / "calls.jsonl")
        result = run_std_rag(
            None, self.builder, self.cfg, q, None, paths, recorder
        )
        self.assertEqual(result.status, "not_applicable")
        self.assertFalse(result.evaluated)
        self.assertTrue((paths.method_dir("std_rag") / "main_reasoner.md").exists())

    def test_search_o1_loop_and_links(self):
        _, q = load_q("hotpotqa", "dev_3")
        paths = self._paths(q)
        retriever = BM25Retriever(q.documents)
        client = FakeClient(
            [
                gen(
                    "<think>I need a fact.</think>\n"
                    "<|begin_search_query|>Laleli Mosque neighborhood"
                ),
                gen(
                    "<think>analyze</think>\n"
                    "**Final Information**\nLaleli Mosque is in Fatih."
                ),
                gen("<think>done</think>\n\\boxed{no}"),
            ]
        )
        recorder = CallRecorder(paths.method_dir("search_o1") / "calls.jsonl")
        result = run_search_o1(
            client, self.builder, self.cfg, q, retriever, paths, recorder
        )
        self.assertEqual(result.status, "finished")
        self.assertEqual(result.answer, "no")
        method_dir = paths.method_dir("search_o1")
        main = (method_dir / "main_reasoner.md").read_text(encoding="utf-8")
        self.assertIn("q01_", main)
        self.assertIn("Turn 2", main)
        qfiles = sorted(method_dir.glob("q*.md"))
        self.assertEqual(len(qfiles), 1)
        qmd = qfiles[0].read_text(encoding="utf-8")
        self.assertIn("Back to the main reasoner, turn 1", qmd)
        self.assertIn("Laleli Mosque is in Fatih.", qmd)
        calls = [
            json.loads(line)
            for line in (method_dir / "calls.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual([c["role"] for c in calls], ["main", "refiner", "main"])

    def test_search_o1_repeat_query_is_not_re_executed(self):
        _, q = load_q("hotpotqa", "dev_3")
        paths = self._paths(q)
        retriever = BM25Retriever(q.documents)
        client = FakeClient(
            [
                gen("<think>one</think>\n<|begin_search_query|>same query"),
                gen("<think>a</think>\n**Final Information**\nA fact."),
                gen("<think>again</think>\n<|begin_search_query|>same query"),
                gen("<think>done</think>\n\\boxed{no}"),
            ]
        )
        recorder = CallRecorder(paths.method_dir("search_o1") / "calls.jsonl")
        result = run_search_o1(
            client, self.builder, self.cfg, q, retriever, paths, recorder
        )
        self.assertEqual(result.status, "finished")
        method_dir = paths.method_dir("search_o1")
        self.assertEqual(len(list(method_dir.glob("q*.md"))), 1)
        main = (method_dir / "main_reasoner.md").read_text(encoding="utf-8")
        self.assertIn("Repeated query", main)


class TestRunner(unittest.TestCase):
    def test_full_fake_run_hotpotqa(self):
        with tempfile.TemporaryDirectory() as tmp:
            responses = [
                gen("<think>d</think>\\n\\\\boxed{no}"),
                gen("<think>s</think>\\n\\\\boxed{no}"),
                gen("<think>agent</think>\\n\\\\boxed{no}"),
                gen("<think>need</think>\\n<|begin_search_query|>Laleli Mosque neighborhood"),
                gen("<think>a</think>\\n**Final Information**\\nLaleli Mosque is in Fatih."),
                gen("<think>done</think>\\n\\\\boxed{no}"),
                gen(r"\boxed{no}"),
            ]
            args = build_parser().parse_args(
                [
                    "run",
                    "--dataset", "hotpotqa",
                    "--ids", "dev_3",
                    "--out-root", tmp,
                    "--run-id", "itest",
                    "--max-turns", "3",
                    "--max-search-limit", "2",
                    "--top-k-docs", "2",
                    "--max-tokens-per-call", "200",
                    "--max-refiner-tokens", "200",
                    "--max-total-output-tokens", "10000",
                ]
            )
            with patch(
                "experiments.search_o1_api.runner.DeepInfraClient",
                lambda cfg: FakeClient(responses),
            ), patch(
                "experiments.search_o1_api.runner._load_tokenizer",
                lambda cfg: FakeTokenizer(),
            ), contextlib.redirect_stdout(io.StringIO()):
                rc = run_cli(args)
            self.assertEqual(rc, 0)
            root = Path(tmp) / "hotpotqa" / "dev_3" / "itest"
            self.assertTrue((root / "summary.md").exists())
            self.assertTrue((root / "question.md").exists())
            self.assertTrue((root / "pool.md").exists())
            self.assertTrue((root / "manifest.json").exists())
            self.assertTrue((root / "search_o1" / "main_reasoner.md").exists())
            self.assertTrue(list((root / "search_o1").glob("q*.md")))
            self.assertTrue((Path(tmp) / "index.md").exists())
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["methods"]["direct"]["status"], "finished")
            self.assertEqual(manifest["methods"]["agentic_rag"]["status"], "finished")
            self.assertEqual(manifest["methods"]["search_o1"]["status"], "finished")
            self.assertEqual(manifest["benchmark"]["dataset"], "hotpotqa")

    def test_full_fake_run_gpqa_auto_methods(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = build_parser().parse_args(
                [
                    "run",
                    "--dataset", "gpqa",
                    "--ids", "diamond_0",
                    "--out-root", tmp,
                    "--run-id", "itest",
                    "--max-tokens-per-call", "200",
                    "--max-total-output-tokens", "10000",
                ]
            )
            with patch(
                "experiments.search_o1_api.runner.DeepInfraClient",
                lambda cfg: FakeClient([gen("<think>d</think>\\n\\\\boxed{B}")]),
            ), patch(
                "experiments.search_o1_api.runner._load_tokenizer",
                lambda cfg: FakeTokenizer(),
            ), contextlib.redirect_stdout(io.StringIO()):
                rc = run_cli(args)
            self.assertEqual(rc, 0)
            root = Path(tmp) / "gpqa" / "diamond_0" / "itest"
            self.assertTrue((root / "direct" / "main_reasoner.md").exists())
            self.assertFalse((root / "std_rag").exists())
            self.assertFalse((root / "pool.md").exists())
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(list(manifest["methods"]), ["direct"])
            self.assertEqual(manifest["methods"]["direct"]["answer"], "B")


if __name__ == "__main__":
    unittest.main()

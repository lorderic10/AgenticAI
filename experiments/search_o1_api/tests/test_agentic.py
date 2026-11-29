"""Offline controller tests: scripted generations and observable tool calls."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from benchmarks import get_question
from experiments.search_o1_api.client import FakeClient, Generation
from experiments.search_o1_api.config import RunConfig
from experiments.search_o1_api.data import Document, build_question
from experiments.search_o1_api.methods import run_agentic_rag, run_search_o1, run_std_rag
from experiments.search_o1_api.prompting import (
    BEGIN_SEARCH_QUERY, END_SEARCH_QUERY, BEGIN_URL, END_URL,
    BEGIN_FULL_PAGE, PromptBuilder, parse_tool_request,
)
from experiments.search_o1_api.records import CallRecorder, RunPaths


class FakeTokenizer:
    eos_token = "<|im_end|>"

    def apply_chat_template(self, messages, **kwargs):
        return "USER\n" + "\n".join(message["content"] for message in messages) + "\nASSISTANT\n"

    def encode(self, text, **kwargs):
        return text.split()


def generation(text, finish="stop", completion=5):
    return Generation(text=text, finish_reason=finish, usage={
        "prompt_tokens": 10, "completion_tokens": completion, "total_tokens": 10 + completion,
    })


def search(query="a needed fact", *, complete=False, finish="stop", completion=5):
    return generation(BEGIN_SEARCH_QUERY + query + (END_SEARCH_QUERY if complete else ""), finish, completion)


def fetch(url="https://example.org/fact", *, finish="stop"):
    return generation(BEGIN_URL + url, finish)


class FakeRetriever:
    def __init__(self):
        self.calls = []
        self.document = Document(
            doc_id="web-1", title="Fact page", url="https://example.org/fact",
            snippet="A short search snippet.", text="BODY_ONLY_SECRET",
            context="BODY_ONLY_SECRET", rank=1,
        )

    def search(self, query, k):
        self.calls.append(("search", query, k))
        return [self.document]

    def search_snippets(self, query, k):
        self.calls.append(("search_snippets", query, k))
        # Deliberately leave full context here: the controller must not expose it.
        return [self.document]

    def fetch(self, url):
        self.calls.append(("fetch", url))
        return self.document


class TestAgenticRAG(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.cfg = RunConfig(
            retrieval_backend="web", max_turns=8, max_search_limit=3,
            max_fetch_limit=3, max_tokens_per_call=200, max_refiner_tokens=200,
            max_total_output_tokens=1000,
        )
        self.q = build_question(get_question("gpqa", "diamond_0"), self.cfg)
        self.builder = PromptBuilder(FakeTokenizer())
        self.paths = RunPaths(Path(self.temp.name), self.q.question_key, "offline")
        self.paths.ensure()

    def run_method(self, method, client, retriever=None):
        name = {run_agentic_rag: "agentic_rag", run_search_o1: "search_o1", run_std_rag: "std_rag"}[method]
        recorder = CallRecorder(self.paths.method_dir(name) / "calls.jsonl")
        return method(client, self.builder, self.cfg, self.q, retriever, self.paths, recorder)

    def read_json(self, method, filename):
        return json.loads((self.paths.method_dir(method) / filename).read_text())

    def events(self):
        path = self.paths.method_dir("agentic_rag") / "tool_events.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_search_snippets_then_explicit_fetch_without_refiner(self):
        retriever = FakeRetriever()
        client = FakeClient([search(), fetch(), generation("\\boxed{B}")])
        result = self.run_method(run_agentic_rag, client, retriever)
        self.assertFalse(self.q.has_documents)
        self.assertEqual((result.status, result.answer, result.em), ("finished", "B", 1.0))
        self.assertEqual([call["role"] for call in client.calls], ["main", "main", "main"])
        self.assertEqual([call[0] for call in retriever.calls], ["search_snippets", "fetch"])
        self.assertIn("A short search snippet.", client.calls[1]["prompt"])
        self.assertNotIn("BODY_ONLY_SECRET", client.calls[1]["prompt"])
        self.assertIn("BODY_ONLY_SECRET", client.calls[2]["prompt"])
        self.assertIn(BEGIN_FULL_PAGE, client.calls[2]["prompt"])
        self.assertIn(END_URL, client.calls[0]["stop"])
        events = self.events()
        self.assertEqual([event["tool"] for event in events], ["search", "fetch"])
        self.assertIsNone(events[0]["recall"])
        self.assertNotIn("context", events[0]["payload"][0])
        chain = self.read_json("agentic_rag", "main_reasoner.json")
        self.assertEqual(chain["backend"], "web")
        self.assertEqual(chain["turns"][1]["input_delta"], events[0]["injected"])
        method_dir = self.paths.method_dir("agentic_rag")
        self.assertEqual(len(list(method_dir.glob("t*.md"))), 2)
        main = (method_dir / "main_reasoner.md").read_text()
        self.assertIn("Agentic RAG (RAG Agent)", main)
        self.assertIn("tool_events.jsonl", main)
        self.assertIn("retrieval_calls.jsonl", main)
        calls = [json.loads(line) for line in (method_dir / "calls.jsonl").read_text().splitlines()]
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[1]["prompt"], client.calls[1]["prompt"])

    def test_upstream_agent_prompts_cover_every_task_family(self):
        for dataset, qid in (("nq", "test_0"), ("hotpotqa", "dev_3"),
                             ("gpqa", "diamond_0"), ("math500", "test_0"),
                             ("livecodebench", "test_0")):
            with self.subTest(dataset=dataset):
                question = build_question(get_question(dataset, qid), self.cfg)
                prompt = self.builder.agentic_rag_user(question, 7, 2)
                self.assertIn(BEGIN_URL, prompt)
                self.assertIn("limited to 7", prompt)
                self.assertIn("up to 2 URLs", prompt)
                if question.is_choice:
                    self.assertIn("A. ", prompt)

    def test_parser_distinguishes_url_and_search(self):
        request = parse_tool_request(BEGIN_URL + "https://a.example, https://b.example" + END_URL)
        self.assertEqual(request.tool, "fetch")
        self.assertTrue(request.complete)
        self.assertIn("https://b.example", request.content)
        self.assertFalse(parse_tool_request(BEGIN_SEARCH_QUERY + "unfinished").complete)

    def test_web_dry_runs_never_call_retriever_or_model(self):
        self.cfg.dry_run = True
        for method in (run_std_rag, run_agentic_rag, run_search_o1):
            with self.subTest(method=method.__name__):
                retriever, client = FakeRetriever(), FakeClient([])
                result = self.run_method(method, client, retriever)
                self.assertEqual(result.status, "dry_run")
                self.assertEqual(retriever.calls, [])
                self.assertEqual(client.calls, [])
        retrieval = self.read_json("std_rag", "retrieval.json")
        self.assertEqual(retrieval["status"], "planned")
        self.assertEqual(retrieval["query"], self.q.question)
        self.assertEqual(retrieval["documents"], [])

    def test_pool_std_dry_run_still_renders_local_documents(self):
        self.cfg.retrieval_backend = "pool"
        self.cfg.dry_run = True
        retriever = FakeRetriever()
        result = self.run_method(run_std_rag, None, retriever)
        self.assertEqual(result.status, "dry_run")
        self.assertEqual(len(retriever.calls), 1)
        retrieval = self.read_json("std_rag", "retrieval.json")
        self.assertEqual(retrieval["status"], "ok")
        self.assertIsNone(retrieval["recall"])
        self.assertIn("BODY_ONLY_SECRET", (self.paths.method_dir("std_rag") / "main_reasoner.md").read_text())

    def test_incomplete_or_length_limited_requests_are_not_executed(self):
        for method in (run_agentic_rag, run_search_o1):
            for finish, complete in (("length", False), ("content_filter", False), ("length", True)):
                with self.subTest(method=method.__name__, finish=finish, complete=complete):
                    retriever = FakeRetriever()
                    result = self.run_method(method, FakeClient([search(complete=complete, finish=finish)]), retriever)
                    self.assertIn(result.status, {"length", "incomplete_tool_request"})
                    self.assertEqual(retriever.calls, [])

    def test_incomplete_fetch_is_not_executed_on_nonstop_finish(self):
        retriever = FakeRetriever()
        result = self.run_method(run_agentic_rag, FakeClient([fetch(finish="content_filter")]), retriever)
        self.assertEqual(result.status, "incomplete_tool_request")
        self.assertEqual(retriever.calls, [])
        self.assertEqual(self.events()[0]["status"], "not_executed_incomplete_tool_request")

    def test_search_duplicates_and_limit_do_not_spend_extra_requests(self):
        self.cfg.max_search_limit = 1
        retriever = FakeRetriever()
        result = self.run_method(run_agentic_rag, FakeClient([
            search("first"), search("first"), search("second"), generation("\\boxed{B}"),
        ]), retriever)
        self.assertEqual(result.status, "finished")
        self.assertEqual(retriever.calls, [("search_snippets", "first", self.cfg.top_k_docs)])
        self.assertEqual([event["status"] for event in self.events()], ["ok", "search_limit", "search_limit"])

    def test_duplicate_queries_are_identified_before_budget_exhaustion(self):
        retriever = FakeRetriever()
        self.run_method(run_agentic_rag, FakeClient([search("same"), search("same"), generation("\\boxed{B}")]), retriever)
        self.assertEqual(len(retriever.calls), 1)
        self.assertEqual(self.events()[1]["status"], "repeated_query")

    def test_url_deduplication_and_fetch_limit_are_separate_from_search_limit(self):
        self.cfg.max_fetch_limit = 1
        retriever = FakeRetriever()
        self.run_method(run_agentic_rag, FakeClient([
            fetch("https://example.org/fact, https://example.org/fact, https://example.org/other"),
            fetch("https://example.org/other"), generation("\\boxed{B}"),
        ]), retriever)
        self.assertEqual(retriever.calls, [("fetch", "https://example.org/fact")])
        self.assertEqual(self.events()[1]["status"], "fetch_limit")
        self.assertEqual(self.events()[0]["skipped_urls"], ["https://example.org/other"])

    def test_remaining_output_budget_caps_the_next_call(self):
        self.cfg.max_total_output_tokens = 7
        client = FakeClient([search(completion=5), generation("\\boxed{B}", completion=2)])
        result = self.run_method(run_agentic_rag, client, FakeRetriever())
        self.assertEqual(result.status, "finished")
        self.assertEqual(result.completion_tokens, 7)
        self.assertEqual([call["max_tokens"] for call in client.calls], [7, 2])

    def test_retrieval_failures_remain_visible_and_agent_can_continue(self):
        class BrokenRetriever(FakeRetriever):
            def fetch(self, url):
                self.calls.append(("fetch", url))
                raise RuntimeError("offline test fetch failure")
        retriever = BrokenRetriever()
        client = FakeClient([fetch(), generation("\\boxed{B}")])
        result = self.run_method(run_agentic_rag, client, retriever)
        self.assertEqual(result.status, "finished")
        self.assertIn("offline test fetch failure", client.calls[1]["prompt"])
        self.assertEqual(self.events()[0]["status"], "error")
        self.assertEqual(self.events()[0]["failures"][0]["error_type"], "RuntimeError")

    def test_std_retrieval_failure_is_logged_without_a_model_call(self):
        class BrokenRetriever(FakeRetriever):
            def search(self, query, k):
                raise RuntimeError("offline test search failure")
        client = FakeClient([])
        result = self.run_method(run_std_rag, client, BrokenRetriever())
        self.assertEqual(result.status, "error")
        self.assertEqual(client.calls, [])
        self.assertEqual(self.read_json("std_rag", "retrieval.json")["status"], "error")

    def test_search_o1_web_has_refiner_and_no_title_recall(self):
        retriever = FakeRetriever()
        client = FakeClient([
            search(), generation("**Final Information**\nRelevant fact."), generation("\\boxed{B}"),
        ])
        result = self.run_method(run_search_o1, client, retriever)
        self.assertEqual(result.status, "finished")
        self.assertEqual([call["role"] for call in client.calls], ["main", "refiner", "main"])
        self.assertEqual([call[0] for call in retriever.calls], ["search"])
        query_file = next(self.paths.method_dir("search_o1").glob("q*.json"))
        self.assertIsNone(json.loads(query_file.read_text())["retrieval"]["recall"])


if __name__ == "__main__":
    unittest.main()

"""Malformed tool boundaries cannot turn simulated evidence into real context."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from benchmarks import get_question
from experiments.search_o1_api.client import FakeClient
from experiments.search_o1_api.config import RunConfig
from experiments.search_o1_api.data import build_question
from experiments.search_o1_api.methods import run_agentic_rag
from experiments.search_o1_api.prompting import (
    BEGIN_SEARCH_QUERY, END_SEARCH_QUERY, BEGIN_SEARCH_RESULT, END_SEARCH_RESULT,
    BEGIN_URL, BEGIN_FULL_PAGE, END_FULL_PAGE, PromptBuilder,
)
from experiments.search_o1_api.records import CallRecorder, RunPaths
from experiments.search_o1_api.tests.test_agentic import FakeRetriever, FakeTokenizer, generation, search


class AgenticProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.cfg = RunConfig(retrieval_backend="web",max_turns=3,max_search_limit=1,max_fetch_limit=1,
                             max_tokens_per_call=200,max_total_output_tokens=1000)
        self.q = build_question(get_question("gpqa","diamond_0"),self.cfg)
        self.paths = RunPaths(Path(self.temporary.name),self.q.question_key,"offline")
        self.paths.ensure()

    def run_agent(self, outputs):
        client,retriever = FakeClient(outputs),FakeRetriever()
        result = run_agentic_rag(client,PromptBuilder(FakeTokenizer()),self.cfg,self.q,retriever,self.paths,
            CallRecorder(self.paths.method_dir("agentic_rag")/"calls.jsonl"))
        events = [json.loads(s) for s in (self.paths.method_dir("agentic_rag")/"tool_events.jsonl").read_text().splitlines()]
        chain = json.loads((self.paths.method_dir("agentic_rag")/"main_reasoner.json").read_text())
        return result,client,retriever,events,chain

    def test_defective_search_end_bounds_query_and_discards_simulated_evidence_and_answer(self):
        raw = (BEGIN_SEARCH_QUERY+"a real query<|end_search_query|\n</think>\n"+
               BEGIN_SEARCH_RESULT+"FAKE_EVIDENCE"+END_SEARCH_RESULT+r"\boxed{A}")
        result,client,retriever,events,chain = self.run_agent([generation(raw),generation(r"\boxed{B}")])
        self.assertEqual((result.status,result.answer),("finished","B"))
        self.assertEqual(retriever.calls,[("search_snippets","a real query",self.cfg.top_k_docs)])
        self.assertNotIn("FAKE_EVIDENCE",client.calls[1]["prompt"])
        self.assertNotIn(r"\boxed{A}",client.calls[1]["prompt"])
        self.assertIn("A short search snippet.",client.calls[1]["prompt"])
        self.assertEqual(chain["turns"][0]["raw_output"],raw)
        self.assertIn("malformed",chain["turns"][0]["notes"][0])

    def test_defective_url_end_executes_first_url_only_and_waits_for_real_page(self):
        raw = (BEGIN_URL+"https://example.org/fact<|end_url>\n"+BEGIN_FULL_PAGE+"FAKE_PAGE"+END_FULL_PAGE+
               BEGIN_URL+"https://example.org/simulated-second<|end_url>"+r"\boxed{A}")
        result,client,retriever,events,chain = self.run_agent([generation(raw),generation(r"\boxed{B}")])
        self.assertEqual(result.answer,"B")
        self.assertEqual(retriever.calls,[("fetch","https://example.org/fact")])
        self.assertNotIn("FAKE_PAGE",client.calls[1]["prompt"])
        self.assertNotIn("simulated-second",client.calls[1]["prompt"])
        self.assertNotIn(r"\boxed{A}",client.calls[1]["prompt"])
        self.assertIn("BODY_ONLY_SECRET",client.calls[1]["prompt"])

    def test_ambiguous_request_requests_correction_without_spending_search_budget(self):
        raw = BEGIN_SEARCH_QUERY+"unbounded query\n"+BEGIN_SEARCH_RESULT+"FAKE_RESULT"+r"\boxed{A}"
        result,client,retriever,events,chain = self.run_agent([
            generation(raw),search("corrected query"),generation(r"\boxed{B}")])
        self.assertEqual((result.status,result.answer),("finished","B"))
        self.assertEqual([e["status"] for e in events],["malformed_request","ok"])
        self.assertEqual(retriever.calls,[("search_snippets","corrected query",self.cfg.top_k_docs)])
        self.assertIn("Tool protocol error",client.calls[1]["prompt"])
        self.assertNotIn("FAKE_RESULT",client.calls[1]["prompt"])
        self.assertNotIn(r"\boxed{A}",client.calls[1]["prompt"])
        self.assertIn("A short search snippet.",client.calls[2]["prompt"])

    def test_complete_delimiter_also_discards_provider_tail_after_request(self):
        raw = BEGIN_SEARCH_QUERY+"needed query"+END_SEARCH_QUERY+BEGIN_SEARCH_RESULT+"FAKE_RESULT"+r"\boxed{A}"
        result,client,retriever,events,chain = self.run_agent([generation(raw),generation(r"\boxed{B}")])
        self.assertEqual(result.answer,"B")
        self.assertEqual(retriever.calls[0][1],"needed query")
        self.assertNotIn("FAKE_RESULT",client.calls[1]["prompt"])
        self.assertNotIn(r"\boxed{A}",client.calls[1]["prompt"])

    def test_defective_opening_marker_cannot_make_fake_results_a_final_answer(self):
        raw = "<|begin_url>https://example.org/fact<|end_url>"+BEGIN_FULL_PAGE+"FAKE_PAGE"+r"\boxed{A}"
        result,client,retriever,events,chain = self.run_agent([
            generation(raw),search("corrected query"),generation(r"\boxed{B}")])
        self.assertEqual(result.answer,"B")
        self.assertEqual(events[0]["status"],"malformed_request")
        self.assertEqual(retriever.calls,[("search_snippets","corrected query",self.cfg.top_k_docs)])
        self.assertNotIn("FAKE_PAGE",client.calls[1]["prompt"])
        self.assertNotIn(r"\boxed{A}",client.calls[1]["prompt"])

    def test_last_turn_tool_request_never_counts_a_simulated_answer(self):
        self.cfg.max_turns = 1
        raw = BEGIN_SEARCH_QUERY+"needed query<|end_search_query|\n"+BEGIN_SEARCH_RESULT+"FAKE"+r"\boxed{B}"
        result,client,retriever,events,chain = self.run_agent([generation(raw)])
        self.assertEqual((result.status,result.answer),("max_turns",""))
        self.assertEqual(len(retriever.calls),1)
        self.assertNotIn(r"\boxed{B}",chain["turns"][0]["output"])

    def test_defective_opening_does_not_override_length_termination(self):
        raw = "<|begin_url>https://example.org/fact<|end_url>"+BEGIN_FULL_PAGE+"FAKE"+r"\boxed{A}"
        result,client,retriever,events,chain = self.run_agent([generation(raw,finish="length")])
        self.assertEqual((result.status,result.answer),("length",""))
        self.assertEqual(retriever.calls,[])
        self.assertEqual(len(client.calls),1)


if __name__ == "__main__":
    unittest.main()

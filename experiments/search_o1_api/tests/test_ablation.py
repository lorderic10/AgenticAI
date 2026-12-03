"""Offline checks for an actual refiner intervention and exact evidence pairing."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from benchmarks import get_question
from experiments.search_o1_api.ablation import (
    EvidenceMismatchError, EvidenceReplayRetriever, build_paired_inputs,
    compare_evidence, evidence_step, historical_raw_prompt, load_evidence, write_ablation_comparison,
)
from experiments.search_o1_api.ablation_analysis import measure_paired_inputs
from experiments.search_o1_api.client import FakeClient, Generation
from experiments.search_o1_api.config import RunConfig
from experiments.search_o1_api.data import Document, build_question
from experiments.search_o1_api.methods import run_search_o1, run_search_o1_raw
from experiments.search_o1_api.prompting import BEGIN_SEARCH_QUERY, END_SEARCH_QUERY, PromptBuilder
from experiments.search_o1_api.records import CallRecorder, sha256_text, write_json
from experiments.search_o1_api.tests.test_agentic import FakeTokenizer
from experiments.search_o1_api.records import RunPaths


def generation(text: str, *, finish="stop") -> Generation:
    return Generation(text=text, finish_reason=finish,
                      usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})


def query(text="needed fact", *, finish="stop", complete=False):
    return generation(BEGIN_SEARCH_QUERY + text + (END_SEARCH_QUERY if complete else ""), finish=finish)


class Retriever:
    def __init__(self):
        self.calls = []
        self.documents = [Document(doc_id="page-1", title="Fact page", url="https://example.org/fact",
                                   text="RAW_BODY_ONLY fact.", context="RAW_BODY_ONLY fact.",
                                   snippet="The source snippet.", rank=1)]

    def search(self, text, k):
        self.calls.append((text, k))
        return self.documents


class TestRefinerAblation(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cfg = RunConfig(retrieval_backend="web", max_tokens_per_call=200,
                             max_refiner_tokens=200, max_total_output_tokens=1000)
        self.q = build_question(get_question("gpqa", "diamond_0"), self.cfg)
        self.builder = PromptBuilder(FakeTokenizer())
        self.paths = RunPaths(self.root, self.q.question_key, "offline")
        self.paths.ensure()

    def run_method(self, method, responses, retriever=None):
        name = "search_o1" if method is run_search_o1 else "search_o1_raw"
        client = FakeClient(responses)
        recorder = CallRecorder(self.paths.method_dir(name) / "calls.jsonl")
        result = method(client, self.builder, self.cfg, self.q,
                        retriever if retriever is not None else Retriever(), self.paths, recorder)
        return result, client

    def run_pair(self):
        left, refined_client = self.run_method(run_search_o1, [
            query(), generation("**Final Information**\nREFINED_ONLY fact."), generation("\\boxed{B}"),
        ])
        right, raw_client = self.run_method(run_search_o1_raw, [query(), generation("\\boxed{B}")])
        return left, right, refined_client, raw_client

    def compare(self):
        return compare_evidence(self.paths.method_dir("search_o1"), self.paths.method_dir("search_o1_raw"))

    def test_shared_controller_changes_only_refinement_injection(self):
        left, right, refined, raw = self.run_pair()
        self.assertEqual((left.status, right.status), ("finished", "finished"))
        self.assertEqual((left.method, right.method), ("search_o1", "search_o1_raw"))
        self.assertEqual(refined.calls[0], raw.calls[0])
        self.assertEqual([row["role"] for row in refined.calls], ["main", "refiner", "main"])
        self.assertEqual([row["role"] for row in raw.calls], ["main", "main"])
        self.assertNotIn("RAW_BODY_ONLY", refined.calls[-1]["prompt"])
        self.assertIn("REFINED_ONLY", refined.calls[-1]["prompt"])
        self.assertIn("RAW_BODY_ONLY", raw.calls[-1]["prompt"])
        self.assertNotIn("REFINED_ONLY", raw.calls[-1]["prompt"])
        self.assertNotIn('"gold"', raw.calls[-1]["prompt"])
        self.assertTrue(self.compare()["eligible_controlled_pair"])
        raw_metadata = json.loads((self.paths.method_dir("search_o1_raw") / "ablation.json").read_text())
        self.assertEqual(raw_metadata["refiner_calls"], 0)
        query_file = next(self.paths.method_dir("search_o1_raw").glob("q*.json"))
        self.assertIsNone(json.loads(query_file.read_text())["refiner_raw"])

    def test_paper_limits_remain_identical_for_both_variants(self):
        for dataset in ("nq", "hotpotqa", "gpqa", "math500"):
            cfg = RunConfig(dataset=dataset)
            cfg.apply_paper_defaults()
            self.assertEqual(cfg.for_method("search_o1"), cfg.for_method("search_o1_raw"))

    def test_historical_pair_uses_exact_legacy_pool_prompt(self):
        cfg = replace(self.cfg, dataset="hotpotqa", split="dev", retrieval_backend="pool")
        question = build_question(get_question("hotpotqa", "dev_0"), cfg)
        source = self.root / "baseline"
        method = source / "search_o1"
        method.mkdir(parents=True)
        manifest = {"config": cfg.public_dict(), "methods": {"search_o1": {
            "status": "finished", "answer": "yes"}}}
        write_json(source / "manifest.json", manifest)
        write_json(source / "record.json", question.record)
        historical_user = self.builder.search_o1_user(question, cfg.max_search_limit, local_pool=False)
        current_user = self.builder.search_o1_user(question, cfg.max_search_limit, local_pool=True)
        self.assertNotEqual(historical_user, current_user)
        prompt = self.builder.render_user(historical_user)
        call = {"role": "main", "prompt": prompt, "prompt_sha256": sha256_text(prompt)}
        (method / "calls.jsonl").write_text(json.dumps(call) + "\n")
        self.assertEqual(historical_raw_prompt(source, question, self.builder, cfg), historical_user)
        with self.assertRaisesRegex(ValueError, "different inference"):
            historical_raw_prompt(source, question, self.builder, replace(cfg, top_k=9))
        (method / "calls.jsonl").write_text(json.dumps({**call, "prompt": prompt + "extra"}))
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            historical_raw_prompt(source, question, self.builder, cfg)

    def test_query_divergence_is_not_treated_as_an_identical_evidence_pair(self):
        self.run_method(run_search_o1, [query(), generation("**Final Information**\nfact"), generation("\\boxed{B}")])
        self.run_method(run_search_o1_raw, [query("different query"), generation("\\boxed{B}")])
        report = self.compare()
        self.assertFalse(report["evidence_identical"])
        self.assertFalse(report["eligible_controlled_pair"])
        self.assertTrue(report["steps"][0]["same_documents"])
        self.assertFalse(report["steps"][0]["same_query"])

    def test_different_context_or_control_settings_invalidates_pair(self):
        self.run_method(run_search_o1, [query(), generation("**Final Information**\nfact"), generation("\\boxed{B}")])
        different = Retriever()
        different.documents = [replace(different.documents[0], context="Different excerpt.")]
        self.run_method(run_search_o1_raw, [query(), generation("\\boxed{B}")], different)
        self.assertFalse(self.compare()["steps"][0]["same_documents"])
        self.cfg.seed = 88
        self.run_method(run_search_o1_raw, [query(), generation("\\boxed{B}")])
        self.assertTrue(self.compare()["evidence_identical"])
        self.assertFalse(self.compare()["control_settings_identical"])
        self.assertFalse(self.compare()["eligible_controlled_pair"])

    def test_strict_replay_preserves_documents_and_rejects_query_k_and_extra_steps(self):
        self.run_pair()
        replay = EvidenceReplayRetriever.from_method_dir(self.paths.method_dir("search_o1"), question=self.q,
                                                        log_path=self.root / "replay.jsonl")
        for text, k in (("different", 3), ("needed fact", 1)):
            with self.assertRaises(EvidenceMismatchError):
                replay.search(text, k)
            self.assertEqual(replay.position, 0)
        docs = replay.search("needed fact", 3)
        self.assertEqual(docs[0].to_prompt_dict(), Retriever().documents[0].to_prompt_dict())
        self.assertTrue(replay.replay_status["all_consumed"])
        with self.assertRaises(EvidenceMismatchError):
            replay.search("needed fact", 3)
        events = [json.loads(line) for line in (self.root / "replay.jsonl").read_text().splitlines()]
        self.assertEqual([row["status"] for row in events], ["evidence_mismatch", "evidence_mismatch", "ok", "evidence_mismatch"])

    def test_replay_raw_controller_cannot_silently_answer_with_different_evidence(self):
        self.run_method(run_search_o1, [query(), generation("**Final Information**\nfact"), generation("\\boxed{B}")])
        source = self.paths.method_dir("search_o1")
        replay = EvidenceReplayRetriever.from_method_dir(source, question=self.q)
        result, client = self.run_method(run_search_o1_raw, [query("different")], replay)
        self.assertEqual(result.status, "error")
        self.assertIn("EvidenceMismatchError", result.error)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(load_evidence(self.paths.method_dir("search_o1_raw")), [])
        self.assertFalse(self.compare()["eligible_controlled_pair"])

    def test_wrong_question_or_tampered_capture_is_rejected(self):
        self.run_pair()
        source = self.paths.method_dir("search_o1")
        with self.assertRaises(EvidenceMismatchError):
            EvidenceReplayRetriever.from_method_dir(source, question=replace(self.q, question="Other question?"))
        path = source / "evidence.jsonl"
        record = json.loads(path.read_text())
        record["documents"][0]["context"] = "tampered"
        path.write_text(json.dumps(record) + "\n")
        with self.assertRaisesRegex(ValueError, "invalid documents_sha256"):
            load_evidence(source)

    def test_refiner_failure_still_preserves_its_retrieved_evidence(self):
        result, client = self.run_method(run_search_o1, [query()])
        self.assertEqual(result.status, "error")
        self.assertEqual(len(load_evidence(self.paths.method_dir("search_o1"))), 1)
        self.assertEqual([row["role"] for row in client.calls], ["main", "refiner"])
        self.assertFalse(list(self.paths.method_dir("search_o1").glob("q*.json")))

    def test_dry_and_no_search_runs_do_not_claim_a_verified_intervention(self):
        self.cfg.dry_run = True
        self.run_method(run_search_o1, [])
        self.run_method(run_search_o1_raw, [])
        report = write_ablation_comparison(self.paths.run_dir)
        self.assertFalse(report["eligible_controlled_pair"])
        self.assertEqual(report["steps"], [])
        self.assertIsNone(report["evidence_identical"])
        self.assertTrue((self.paths.run_dir / "ablation_comparison.md").is_file())
        self.cfg.dry_run = False
        self.run_method(run_search_o1, [generation("\\boxed{B}")])
        self.run_method(run_search_o1_raw, [generation("\\boxed{B}")])
        self.assertFalse(self.compare()["eligible_controlled_pair"])

    def test_incomplete_tool_request_never_collects_evidence(self):
        retriever = Retriever()
        result, _ = self.run_method(run_search_o1_raw, [query(finish="length")], retriever)
        self.assertEqual(result.status, "length")
        self.assertEqual(retriever.calls, [])
        self.assertEqual(load_evidence(self.paths.method_dir("search_o1_raw")), [])

    def test_raw_variant_keeps_search_and_turn_limits_without_refiner_calls(self):
        self.cfg.max_search_limit = 1
        retriever = Retriever()
        result, client = self.run_method(run_search_o1_raw, [
            query(), query("another query"), generation("\\boxed{B}"),
        ], retriever)
        self.assertEqual(result.status, "finished")
        self.assertEqual(len(retriever.calls), 1)
        self.assertEqual([row["role"] for row in client.calls], ["main", "main", "main"])
        self.assertIn("maximum search limit", client.calls[-1]["prompt"])

    def test_historical_capture_and_paired_counterfactual_match_actual_next_prompt(self):
        self.run_pair()
        source = self.paths.method_dir("search_o1")
        (source / "evidence.jsonl").unlink()
        write_json(self.paths.run_dir / "manifest.json", {
            "benchmark": {"dataset": self.q.dataset, "split": self.q.split, "id": self.q.qid},
            "question": {"question": self.q.question, "choices": self.q.choices},
        })
        replay = EvidenceReplayRetriever.from_method_dir(source, question=self.q)
        self.assertEqual(len(replay.search("needed fact", 3)), 1)
        paired = build_paired_inputs(source)
        self.assertEqual(paired["pair_count"], 1)
        pair = paired["pairs"][0]
        self.assertTrue(pair["refined_matches_saved_next_main_call"])
        self.assertTrue(pair["raw_documents_match_refiner_input"])
        self.assertEqual(pair["raw_status"], "counterfactual_raw_not_executed")
        self.assertTrue(pair["refined_prompt"].startswith(pair["shared_prefix"]))
        self.assertTrue(pair["raw_prompt"].startswith(pair["shared_prefix"]))
        measurement = measure_paired_inputs(source, FakeTokenizer())["steps"][0]
        self.assertTrue(measurement["eligible_observed_next_input"])
        self.assertEqual(measurement["refiner_input_saved_tokens"], 10)
        self.assertEqual(measurement["refiner_output_saved_tokens"], 5)
        self.assertEqual(measurement["next_main_input_raw_local_tokens"], len(pair["raw_prompt"].split()))

    def test_explicit_historical_ablation_reference_resolves_after_retirement(self):
        runs = self.root / "_runs"
        self.paths = RunPaths(runs, self.q.question_key, "offline")
        self.paths.ensure()
        self.run_pair()
        source = self.paths.method_dir("search_o1")
        before = build_paired_inputs(source)
        target = runs / "_trash" / self.paths.run_dir.relative_to(runs)
        target.parent.mkdir(parents=True)
        shutil.move(self.paths.run_dir, target)
        after = build_paired_inputs(source)
        self.assertEqual(after["pairs"], before["pairs"])
        replay = EvidenceReplayRetriever.from_method_dir(source, question=self.q)
        self.assertEqual(len(replay.search("needed fact", 3)), 1)

    def test_evidence_order_is_part_of_exact_pairing(self):
        documents = Retriever().documents
        documents.append(replace(documents[0], doc_id="page-2", title="Second source", rank=2))
        first = evidence_step(self.q, method="search_o1", query="q", index=1, turn=1,
                              top_k=3, backend="pool", documents=documents)
        second = evidence_step(self.q, method="search_o1_raw", query="q", index=1, turn=1,
                               top_k=3, backend="pool", documents=list(reversed(documents)))
        self.assertNotEqual(first["documents_sha256"], second["documents_sha256"])

    def test_missing_refiner_call_is_not_counted_as_an_observed_paired_step(self):
        self.run_pair()
        source = self.paths.method_dir("search_o1")
        calls = source / "calls.jsonl"
        rows = [json.loads(line) for line in calls.read_text().splitlines()]
        calls.write_text("".join(json.dumps(row) + "\n" for row in rows if row["role"] != "refiner"))
        measurement = measure_paired_inputs(source, FakeTokenizer())["steps"][0]
        self.assertTrue(measurement["refined_matches_saved_next_main_call"])
        self.assertIsNone(measurement["refiner_matches_saved_call"])
        self.assertFalse(measurement["eligible_observed_next_input"])


if __name__ == "__main__":
    unittest.main()

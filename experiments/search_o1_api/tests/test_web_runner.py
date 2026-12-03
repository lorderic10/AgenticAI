"""Offline CLI integration for web retrieval on questions without a pool."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from experiments.search_o1_api.client import FakeClient, Generation
from experiments.search_o1_api.config import RunConfig
from experiments.search_o1_api.data import Document
from experiments.search_o1_api.runner import build_parser, run as run_cli


METHODS = ["direct", "std_rag", "agentic_rag", "search_o1", "search_o1_raw"]
URL = "https://example.org/offline-reference"
EVIDENCE = "The offline reference supplies the requested scientific evidence."


class FakeTokenizer:
    eos_token = "<|im_end|>"

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=True, **kwargs
    ):
        body = "\n".join(message["content"] for message in messages)
        return f"<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n"

    def encode(self, text, add_special_tokens=False):
        return text.split()


def generation(text):
    return Generation(
        text=text,
        finish_reason="stop",
        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        model="offline-model",
        response_id="offline-response",
    )


class MockWebRetriever:
    """Keep tool histories separate while returning a fixed public-shaped page."""

    backend = "web"
    is_web = True

    @staticmethod
    def validate_config(cfg):
        pass

    def __init__(self, cfg, *, log_path):
        self.cfg = cfg
        self.log_path = Path(log_path)
        self.search_calls = []
        self.snippet_calls = []
        self.fetch_calls = []
        self.document = Document(
            doc_id="offline-1",
            title="Offline reference",
            text=EVIDENCE,
            url=URL,
            snippet="A short reference snippet.",
            context=EVIDENCE,
            rank=1,
        )

    def search(self, query, k):
        self.search_calls.append((query, k))
        return [self.document][:k]

    def search_snippets(self, query, k):
        self.snippet_calls.append((query, k))
        return [replace(self.document, text="", context="")][:k]

    def fetch(self, url):
        self.fetch_calls.append(url)
        if url != URL:
            raise AssertionError(f"Unexpected offline fetch: {url}")
        return self.document


class TestWebRunner(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.out_root = self.root / "runs"
        self.cache = self.root / "cache"

    def _args(self, run_id, extra=(), *, dry_run=False):
        argv = [
            "run",
            "--dataset", "gpqa",
            "--ids", "diamond_0",
            "--out-root", str(self.out_root),
            "--run-id", run_id,
            "--web-cache-dir", str(self.cache),
            "--max-turns", "3",
            "--max-search-limit", "2",
            "--max-fetch-limit", "2",
            "--top-k-docs", "2",
            "--max-tokens-per-call", "200",
            "--max-refiner-tokens", "200",
            "--max-total-output-tokens", "10000",
        ]
        if dry_run:
            argv.append("--dry-run")
        return build_parser().parse_args([*argv, *extra])

    def _run_dir(self, run_id):
        return self.out_root / "gpqa" / "diamond_0" / run_id

    def _run(self, run_id, extra=(), responses=(), *, dry_run=False):
        client = FakeClient(list(responses))
        retrievers = []

        def make_retriever(cfg, *, log_path):
            retriever = MockWebRetriever(cfg, log_path=log_path)
            retrievers.append(retriever)
            return retriever

        args = self._args(run_id, extra, dry_run=dry_run)
        with patch.dict(os.environ, {}, clear=True), patch(
            "experiments.search_o1_api.runner.DeepInfraClient", return_value=client
        ) as client_factory, patch(
            "experiments.search_o1_api.runner._load_tokenizer",
            return_value=FakeTokenizer(),
        ), patch(
            "experiments.search_o1_api.runner.WebRetriever",
            side_effect=make_retriever,
        ) as retriever_factory, contextlib.redirect_stdout(io.StringIO()):
            retriever_factory.validate_config.side_effect = MockWebRetriever.validate_config
            self.assertEqual(run_cli(args), 0)
        manifest = json.loads(
            (self._run_dir(run_id) / "manifest.json").read_text(encoding="utf-8")
        )
        return manifest, client, client_factory, retriever_factory, retrievers

    def test_web_auto_runs_all_methods_without_a_document_pool(self):
        responses = [
            generation(r"\boxed{B}"),
            generation(r"\boxed{B}"),
            generation("<|begin_search_query|>scientific reference<|end_search_query|>"),
            generation(f"<|begin_url|>{URL}<|end_url|>"),
            generation(r"\boxed{B}"),
            generation("<|begin_search_query|>scientific reference<|end_search_query|>"),
            generation(f"**Final Information**\n{EVIDENCE}"),
            generation(r"\boxed{B}"),
            generation("<|begin_search_query|>scientific reference<|end_search_query|>"),
            generation(r"\boxed{B}"),
        ]
        manifest, client, factory, web_factory, retrievers = self._run(
            "web-full",
            [
                "--retrieval-backend", "web",
                "--web-provider", "brave",
                "--web-api-key-env", "OFFLINE_SEARCH_KEY",
                "--web-timeout", "7.5",
            ],
            responses,
        )
        self.assertEqual(list(manifest["methods"]), METHODS)
        for method in METHODS:
            result = manifest["methods"][method]
            with self.subTest(method=method):
                self.assertEqual(result["status"], "finished", result.get("error"))
                self.assertEqual(result["answer"], "B")
                self.assertTrue(result["evaluated"])
                self.assertEqual(result["em"], 1.0)
        self.assertEqual([manifest["methods"][m]["calls"] for m in METHODS], [1, 1, 3, 3, 2])
        self.assertEqual(len(client.calls), 10)
        self.assertFalse(client.responses)
        self.assertNotIn(EVIDENCE, client.calls[0]["prompt"])
        self.assertIn(EVIDENCE, client.calls[1]["prompt"])
        self.assertIn(URL, client.calls[3]["prompt"])
        self.assertNotIn(EVIDENCE, client.calls[3]["prompt"])
        self.assertIn(EVIDENCE, client.calls[4]["prompt"])
        factory.assert_called_once()
        web_factory.validate_config.assert_called_once()
        self.assertEqual(web_factory.call_count, 4)
        by_method = {retriever.log_path.parent.name: retriever for retriever in retrievers}
        self.assertEqual(set(by_method), set(METHODS) - {"direct"})
        self.assertEqual(len({id(retriever) for retriever in retrievers}), 4)
        self.assertEqual(len(by_method["std_rag"].search_calls), 1)
        self.assertEqual(len(by_method["agentic_rag"].snippet_calls), 1)
        self.assertEqual(by_method["agentic_rag"].fetch_calls, [URL])
        self.assertEqual(len(by_method["search_o1"].search_calls), 1)

        config = manifest["config"]
        self.assertEqual(config["retrieval_backend"], "web")
        self.assertEqual(config["web_provider"], "brave")
        self.assertEqual(config["web_api_key_env"], "OFFLINE_SEARCH_KEY")
        self.assertEqual(config["web_cache_dir"], str(self.cache))
        self.assertEqual(config["web_timeout_s"], 7.5)
        self.assertEqual(config["max_fetch_limit"], 2)
        self.assertEqual(manifest["retrieval"]["backend"], "web")
        self.assertEqual(manifest["retrieval"]["provider"], "brave")
        self.assertEqual(manifest["retrieval"]["cache_dir"], str(self.cache.resolve()))
        self.assertFalse(manifest["retrieval"]["frozen_pool"])
        self.assertFalse(manifest["retrieval"]["supporting_title_recall_applicable"])
        self.assertEqual(manifest["benchmark"]["document_count"], 0)
        self.assertEqual(manifest["benchmark"]["retrieval_pool"], "none")
        self.assertFalse((self._run_dir("web-full") / "pool.md").exists())

        for method in METHODS:
            calls_path = self._run_dir("web-full") / method / "calls.jsonl"
            calls = [json.loads(line) for line in calls_path.read_text().splitlines()]
            self.assertEqual(len(calls), manifest["methods"][method]["calls"])
        search_calls = [
            json.loads(line)
            for line in (self._run_dir("web-full") / "search_o1" / "calls.jsonl")
            .read_text().splitlines()
        ]
        self.assertEqual([call["role"] for call in search_calls], ["main", "refiner", "main"])
        self.assertIn(EVIDENCE, search_calls[1]["prompt"])

    def test_paper_profile_records_method_budgets_and_replay_mode(self):
        manifest, _, _, _, retrievers = self._run(
            "paper-replay", ["--retrieval-backend", "web", "--paper-defaults", "--web-cache-only"],
            dry_run=True,
        )
        self.assertTrue(manifest["retrieval"]["cache_only"])
        budgets = manifest["method_budgets"]
        self.assertEqual(budgets["std_rag"]["max_search_limit"], 1)
        self.assertEqual(budgets["agentic_rag"]["max_fetch_limit"], 5)
        self.assertEqual(budgets["agentic_rag"]["max_main_turns"], 10)
        self.assertEqual(budgets["search_o1"]["max_main_turns"], 15)
        self.assertEqual(budgets["search_o1"]["max_refiner_tokens"], 200)
        self.assertTrue(all(retriever.cfg.web_cache_only for retriever in retrievers))

    def test_paper_qa_budgets_differ_by_method_and_dataset(self):
        config = RunConfig(dataset="hotpotqa")
        config.apply_paper_defaults()
        agentic = config.for_method("agentic_rag")
        search = config.for_method("search_o1")
        self.assertEqual((agentic.top_k_docs, agentic.max_search_limit), (5, 5))
        self.assertEqual((search.top_k_docs, search.max_search_limit), (10, 10))
        single_hop = replace(config, dataset="nq").for_method("search_o1")
        self.assertEqual((single_hop.top_k_docs, single_hop.max_search_limit), (10, 5))

    def test_web_dry_run_builds_all_methods_without_model_or_tools(self):
        manifest, client, factory, web_factory, retrievers = self._run(
            "web-dry", ["--retrieval-backend", "web"], dry_run=True
        )
        self.assertEqual(list(manifest["methods"]), METHODS)
        factory.assert_not_called()
        web_factory.validate_config.assert_not_called()
        self.assertFalse(client.calls)
        self.assertEqual(web_factory.call_count, 4)
        for retriever in retrievers:
            self.assertFalse(retriever.search_calls)
            self.assertFalse(retriever.snippet_calls)
            self.assertFalse(retriever.fetch_calls)
        for method, result in manifest["methods"].items():
            with self.subTest(method=method):
                self.assertEqual(result["status"], "dry_run", result.get("error"))
                self.assertEqual(result["calls"], 0)
                self.assertFalse(result["evaluated"])
                method_dir = self._run_dir("web-dry") / method
                self.assertTrue((method_dir / "main_reasoner.md").exists())
                self.assertEqual((method_dir / "calls.jsonl").read_text(), "")
        self.assertEqual(manifest["config"]["web_provider"], "yahoo")
        self.assertEqual(manifest["config"]["web_api_key_env"], "BRAVE_SEARCH_API_KEY")
        retrieval = json.loads(
            (self._run_dir("web-dry") / "std_rag" / "retrieval.json")
            .read_text(encoding="utf-8")
        )
        self.assertEqual(retrieval["status"], "planned")
        self.assertEqual(retrieval["documents"], [])

    def test_explicit_pool_methods_without_documents_are_not_applicable(self):
        manifest, client, _, web_factory, retrievers = self._run(
            "pool-explicit",
            ["--retrieval-backend", "pool", "--methods", ",".join(METHODS)],
            [generation(r"\boxed{B}")],
        )
        self.assertEqual(list(manifest["methods"]), METHODS)
        self.assertEqual(manifest["methods"]["direct"]["status"], "finished")
        for method in METHODS[1:]:
            result = manifest["methods"][method]
            with self.subTest(method=method):
                self.assertEqual(result["status"], "not_applicable")
                self.assertFalse(result["evaluated"])
                self.assertEqual(result["calls"], 0)
        self.assertEqual(len(client.calls), 1)
        web_factory.assert_not_called()
        web_factory.validate_config.assert_not_called()
        self.assertFalse(retrievers)
        self.assertEqual(manifest["retrieval"]["backend"], "pool")
        self.assertEqual(manifest["retrieval"]["provider"], "bm25")

    def test_separate_run_ids_preserve_existing_runs_and_reject_reuse(self):
        self._run("first", ["--retrieval-backend", "web"], dry_run=True)
        first_dir = self._run_dir("first")
        snapshot = {
            str(path.relative_to(first_dir)): path.read_bytes()
            for path in first_dir.rglob("*") if path.is_file()
        }
        self._run("second", ["--retrieval-backend", "web"], dry_run=True)
        self.assertTrue((self._run_dir("second") / "manifest.json").exists())
        with self.assertRaisesRegex(SystemExit, "Run directory already exists"):
            self._run("first", ["--retrieval-backend", "web"], dry_run=True)
        self.assertEqual(
            {
                str(path.relative_to(first_dir)): path.read_bytes()
                for path in first_dir.rglob("*") if path.is_file()
            },
            snapshot,
        )
        index = [json.loads(line) for line in (self.out_root / "runs.jsonl").read_text().splitlines()]
        self.assertEqual([row["run_id"] for row in index], ["first", "second"])

    def test_invalid_method_selection_fails_before_client_or_tokenizer(self):
        for methods in ["auto,direct", "direct,direct", "unknown"]:
            with self.subTest(methods=methods), patch(
                "experiments.search_o1_api.runner.DeepInfraClient"
            ) as client_factory, patch(
                "experiments.search_o1_api.runner._load_tokenizer"
            ) as tokenizer_factory, self.assertRaises(SystemExit):
                run_cli(self._args("invalid", ["--methods", methods]))
            client_factory.assert_not_called()
            tokenizer_factory.assert_not_called()

    def test_web_preflight_failure_prevents_model_initialization(self):
        with patch(
            "experiments.search_o1_api.runner.WebRetriever.validate_config",
            side_effect=RuntimeError("Offline configuration unavailable"),
        ) as validate, patch(
            "experiments.search_o1_api.runner.DeepInfraClient"
        ) as client_factory, patch(
            "experiments.search_o1_api.runner._load_tokenizer"
        ) as tokenizer_factory, self.assertRaisesRegex(
            SystemExit, "Offline configuration unavailable"
        ):
            run_cli(self._args("preflight", ["--retrieval-backend", "web"]))
        validate.assert_called_once()
        client_factory.assert_not_called()
        tokenizer_factory.assert_not_called()
        self.assertFalse(self.out_root.exists())

    def test_invalid_budgets_fail_before_client_or_tokenizer(self):
        for flag, value in [
            ("--max-search-limit", "-1"),
            ("--max-fetch-limit", "-1"),
            ("--max-turns", "0"),
            ("--max-total-output-tokens", "-1"),
            ("--web-timeout", "-1"),
        ]:
            with self.subTest(flag=flag), patch(
                "experiments.search_o1_api.runner.DeepInfraClient"
            ) as client_factory, patch(
                "experiments.search_o1_api.runner._load_tokenizer"
            ) as tokenizer_factory, self.assertRaises(SystemExit):
                run_cli(self._args("invalid", [flag, value]))
            client_factory.assert_not_called()
            tokenizer_factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()

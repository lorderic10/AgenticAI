"""SQLite import contracts without model calls or network access."""

import argparse
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from experiments.search_o1_api.database import (
    add_parser, connect_database, ensure_schema, import_manifest, import_runs, profile_fingerprint,
)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def call(answer="yes", *, ts="2026-11-23T12:00:10+00:00", role="main", turn=1, prompt="question"):
    return {"ts": ts, "qid": "dev_0", "role": role, "turn": turn,
            "prompt": prompt, "response": {"text": "\\boxed{" + answer + "}",
                "model": "test-model", "finish_reason": "stop",
                "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}},
            "tokens": {"prompt": 3, "completion": 4, "total": 7}}


def write_calls(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def make_run(root, *, qid="dev_0", task="short_answer", methods=None, partial=False):
    directory = root / ("hotpotqa__dev__" + qid) / "series_001"
    record = {"id": qid, "dataset": "hotpotqa", "split": "dev", "category": "open_domain_qa",
              "task_type": task, "question": "Is this an original question?", "gold_answers": ["A" if task == "multiple_choice" else "yes"],
              "choices": {"A": "yes", "B": "no"} if task == "multiple_choice" else {},
              "metadata": {}, "test_cases": []}
    methods = methods or {"direct": {"status": "finished", "answer": "yes", "calls": 1}}
    manifest = {"run_id": "series_001", "started_at": "2026-11-23T12:00:00+00:00",
                "finished_at": "2026-11-23T12:01:00+00:00", "partial": partial,
                "config": {"model": "test-model", "retrieval_backend": "pool", "seed": 0},
                "benchmark": {"dataset": "hotpotqa", "split": "dev", "id": qid},
                "question": {"question": record["question"], "gold_answers": record["gold_answers"]},
                "methods": methods}
    write_json(directory / "record.json", record)
    write_json(directory / "manifest.json", manifest)
    for method, result in methods.items():
        write_calls(directory / method / "calls.jsonl", [call(result.get("answer") or "")])
    return directory / "manifest.json", manifest


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name) / "runs"
        self.root.mkdir()
        self.connection = connect_database(":memory:")

    def tearDown(self):
        self.connection.close()
        self.temporary.cleanup()

    def rows(self):
        return list(self.connection.execute("SELECT * FROM benchmark_results ORDER BY id"))

    def test_integer_id_stable_uid_and_embedded_call_data(self):
        path, _ = make_run(self.root)
        import_manifest(self.connection, path, self.root)
        row = self.rows()[0]
        self.assertIsInstance(row["id"], int)
        self.assertEqual(len(row["attempt_uid"]), 64)
        self.assertEqual((row["input_tokens"], row["output_tokens"], row["outputtokens"]), (3, 4, 4))
        self.assertIsNone(row["think"])
        self.assertEqual(json.loads(row["ext_calls"]), [])
        stored = self.connection.execute("SELECT prompt,output,source_path FROM calls").fetchone()
        self.assertEqual(stored["prompt"], "question")
        self.assertEqual(stored["output"], r"\boxed{yes}")
        self.assertFalse(Path(stored["source_path"]).is_absolute())

    def test_partial_provider_usage_retains_known_output_without_fabricated_input(self):
        path, _ = make_run(self.root)
        response = call()
        response["response"]["usage"] = {"completion_tokens":9}
        response["response"]["attempts"] = 3
        write_calls(path.parent / "direct/calls.jsonl", [response])
        import_manifest(self.connection, path, self.root)
        row = self.rows()[0]
        self.assertIsNone(row["input_tokens"])
        self.assertEqual(row["output_tokens"], 9)
        self.assertIsNone(row["total_tokens"])
        self.assertEqual(row["usage_status"], "partial")
        stored = self.connection.execute("SELECT usage_json,raw_json FROM calls").fetchone()
        self.assertEqual(json.loads(stored["usage_json"])["__transport_attempts"], 3)
        self.assertEqual(json.loads(stored["raw_json"]), response)

    def test_unchanged_import_skips_trace_reads_and_writes(self):
        path, _ = make_run(self.root)
        import_manifest(self.connection, path, self.root)
        before = [(row["id"], row["attempt_uid"]) for row in self.rows()]
        writes = self.connection.total_changes
        with mock.patch("experiments.search_o1_api.database._records", side_effect=AssertionError("unchanged trace was reread")):
            report = import_manifest(self.connection, path, self.root)
        self.assertTrue(report["unchanged"])
        self.assertEqual(self.connection.total_changes, writes)
        self.assertEqual(before, [(row["id"], row["attempt_uid"]) for row in self.rows()])
        signature = json.loads(self.connection.execute("SELECT signature FROM import_sources").fetchone()[0])
        self.assertTrue(signature["files"])

    def test_move_keeps_integer_ids_and_attempt_uids(self):
        path, _ = make_run(self.root)
        import_manifest(self.connection, path, self.root)
        before = [(row["id"], row["attempt_uid"], row["source_path"]) for row in self.rows()]
        moved = self.root.parent / "moved"
        shutil.move(self.root, moved)
        report = import_runs(self.connection, moved)
        self.assertEqual(report["unchanged"], 0)
        self.assertEqual(before, [(row["id"], row["attempt_uid"], row["source_path"]) for row in self.rows()])

    def test_post_manifest_retry_is_separate_from_recorded_timeout(self):
        path, _ = make_run(self.root, methods={"direct": {"status": "error", "answer": "", "calls": 0,
                                                      "error": "APITimeoutError: no response"}})
        write_calls(path.parent / "direct/calls.jsonl", [call("yes", ts="2026-11-23T12:02:00+00:00")])
        import_manifest(self.connection, path, self.root)
        original, retry = self.rows()
        self.assertEqual((original["status"], original["origin"], original["valid_final"]), ("error", "manifest", 0))
        self.assertIsNone(original["input_tokens"])
        self.assertEqual((retry["status"], retry["origin"], retry["valid_final"]), ("finished", "log_retry", 1))
        self.assertEqual((retry["input_tokens"], retry["output_tokens"]), (3, 4))
        self.assertEqual(retry["config_verified"], 0)
        self.assertIsNone(retry["profile_sha256"])

    def test_appended_retry_invalidates_only_source_signature(self):
        path, _ = make_run(self.root)
        import_manifest(self.connection, path, self.root)
        original = self.rows()[0]["attempt_uid"]
        write_calls(path.parent / "direct/calls.jsonl", [call(), call("no", ts="2026-11-23T12:03:00+00:00")])
        report = import_manifest(self.connection, path, self.root)
        self.assertFalse(report["unchanged"])
        self.assertEqual(len(self.rows()), 2)
        self.assertEqual(self.rows()[0]["attempt_uid"], original)

    def test_partial_manifest_does_not_import_unfinished_method_logs(self):
        path, manifest = make_run(self.root, partial=True)
        active = path.parent / "agentic_rag/calls.jsonl"
        write_calls(active, [call("unfinished")])
        import_manifest(self.connection, path, self.root)
        self.assertEqual([row["method"] for row in self.rows()], ["direct"])
        write_calls(active, [call("still unfinished")])
        self.assertTrue(import_manifest(self.connection, path, self.root)["unchanged"])
        manifest["partial"] = False
        manifest["methods"]["agentic_rag"] = {"status": "finished", "answer": "yes"}
        write_json(path, manifest)
        import_manifest(self.connection, path, self.root)
        self.assertEqual(len(self.rows()), 2)
        self.assertEqual(self.connection.execute("SELECT count(*) FROM runs").fetchone()[0], 1)

    def test_invalid_choice_is_not_valid_final_but_answered_length_is(self):
        path, _ = make_run(self.root, task="multiple_choice", methods={
            "direct": {"status": "finished", "answer": "Q"}, "std_rag": {"status": "length", "answer": "A"},
        })
        import_manifest(self.connection, path, self.root)
        rows = {row["method"]: row for row in self.rows()}
        self.assertEqual(rows["direct"]["valid_final"], 0)
        self.assertEqual(rows["std_rag"]["valid_final"], 1)

    def test_saved_evaluation_including_code_and_backoff_is_preserved(self):
        evaluation = {"status": "finished", "outcome": "answered", "raw": {"public_pass_at_1": 1.0},
                      "backoff": {"public_pass_at_1": 1.0}, "code_tests": {"scope": "public_tests", "status": "passed"}}
        path, _ = make_run(self.root, task="code_generation", methods={
            "direct": {"status": "finished", "answer": "print(1)", "evaluation": evaluation},
        })
        with mock.patch("experiments.search_o1_api.code_eval.grade_code", side_effect=AssertionError("DB import executed candidate")):
            import_manifest(self.connection, path, self.root)
        self.assertEqual(json.loads(self.rows()[0]["scores"]), evaluation)

    def test_historical_backoff_uses_only_original_direct_attempt(self):
        path, _ = make_run(self.root, methods={"direct": {"status": "finished", "answer": "yes"},
                                             "search_o1": {"status": "missing_boxed", "answer": ""}})
        import_manifest(self.connection, path, self.root)
        result = next(row for row in self.rows() if row["method"] == "search_o1")
        scores = json.loads(result["scores"])
        self.assertEqual(scores["raw"]["em"], 0.0)
        self.assertEqual(scores["backoff"]["em"], 1.0)
        self.assertEqual(scores["backoff_source"], "direct")

    def test_refiners_only_in_ext_calls_and_main_think_uses_prompt_evidence(self):
        path, _ = make_run(self.root, methods={"search_o1": {"status": "finished", "answer": "yes"}})
        first = call(role="main", turn=1, prompt="user question<think>")
        first["response"]["text"] = "Main reasoning before the search."
        refiner = call(role="refiner", turn=1)
        refiner["response"]["text"] = "<think>Private refiner reasoning</think>Final information"
        final = call(role="main", turn=2, prompt="question<think>continued")
        final["response"]["text"] = "Main conclusion</think>\\boxed{yes}"
        write_calls(path.parent / "search_o1/calls.jsonl", [first, refiner, final])
        import_manifest(self.connection, path, self.root)
        result = self.rows()[0]
        self.assertIn("Main reasoning", result["think"])
        self.assertIn("Main conclusion", result["think"])
        self.assertNotIn("Private refiner", result["think"])
        self.assertEqual(len(json.loads(result["ext_calls"])), 1)

    def test_indexes_without_artifacts_never_create_method_attempts(self):
        path, _ = make_run(self.root)
        archive = self.root.parent / "_plans/provenance/example/runs.jsonl"
        write_calls(archive, [{"run_id": "missing_retry", "qid": "dev_0", "methods": "direct"}])
        import_runs(self.connection, self.root)
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual(self.connection.execute("SELECT artifact_status FROM provenance_index_entries").fetchone()[0], "missing_artifacts")

    def test_partial_import_and_invalid_manifest_skip(self):
        path, _ = make_run(self.root)
        broken = self.root / "other/broken/manifest.json"
        broken.parent.mkdir(parents=True)
        broken.write_text('{"writing":', encoding="utf-8")
        report = import_runs(self.connection, self.root, manifest_paths=[path])
        self.assertEqual((report["manifests"], report["skipped"]), (1, 0))
        report = import_runs(self.connection, self.root)
        self.assertEqual((report["manifests"], report["skipped"]), (1, 1))

    def test_plans_and_batch_manifests_are_not_results(self):
        make_run(self.root)
        make_run(self.root / "_batches")
        make_run(self.root / "_plans")
        self.assertEqual(import_runs(self.connection, self.root)["manifests"], 1)

    def test_configuration_profiles_ignore_method_selection_but_track_evidence(self):
        base = {"model": "test-model", "retrieval_backend": "pool", "methods": ["direct"]}
        changed = {**base, "methods": ["std_rag", "search_o1"], "dataset": "math500", "run_id": "other",
                   "web_provider": "brave", "web_cache_dir": "/unrelated", "web_cache_only": True}
        self.assertEqual(profile_fingerprint(base), profile_fingerprint(changed))
        web = {**base, "retrieval_backend": "web", "web_cache_only": True, "web_cache_dir": "/cache/a"}
        self.assertNotEqual(profile_fingerprint(web), profile_fingerprint({**web, "web_cache_dir": "/cache/b"}))
        self.assertNotEqual(profile_fingerprint(base), profile_fingerprint({**base, "ablation_replay_from": "/source/a"}))
        self.assertNotEqual(profile_fingerprint({**base, "ablation_replay_from": "/source/a"}),
                            profile_fingerprint({**base, "ablation_replay_from": "/source/b"}))

    def test_cli_has_expected_defaults(self):
        parser = argparse.ArgumentParser()
        add_parser(parser.add_subparsers(dest="command"))
        args = parser.parse_args(["import-db"])
        self.assertEqual(args.runs_root, Path("tests/_runs"))
        self.assertEqual(args.db, Path("tests/_db/benchmark_results.db"))

    def test_version_one_upgrade_preserves_attempts_and_ids(self):
        path, _ = make_run(self.root)
        import_manifest(self.connection, path, self.root)
        before = (self.rows()[0]["id"], self.rows()[0]["attempt_uid"])
        database = self.root.parent / "old-index.db"
        old = connect_database(database)
        self.connection.backup(old)
        old.execute("DROP VIEW benchmark_results")
        old.execute("DROP VIEW benchmark_results_all")
        old.execute("ALTER TABLE method_attempts DROP COLUMN config_verified")
        old.execute("PRAGMA user_version=1")
        old.commit()
        old.close()
        upgraded = connect_database(database)
        try:
            row = upgraded.execute("SELECT id,attempt_uid FROM benchmark_results").fetchone()
            self.assertEqual((row["id"], row["attempt_uid"]), before)
            self.assertEqual(upgraded.execute("PRAGMA user_version").fetchone()[0], 3)
            self.assertFalse(import_manifest(upgraded, path, self.root)["unchanged"])
            traces = []
            upgraded.set_trace_callback(traces.append)
            ensure_schema(upgraded)
            self.assertFalse(any("DROP VIEW" in statement or "CREATE VIEW" in statement for statement in traces))
        finally:
            upgraded.close()


if __name__ == "__main__":
    unittest.main()

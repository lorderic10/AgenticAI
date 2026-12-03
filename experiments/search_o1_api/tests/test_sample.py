"""Offline tests for frozen cohorts, provenance and historical exclusions."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.search_o1_api.sample import (
    METHODS,
    audit_sample_provenance,
    build_sample_plan,
    load_sample_plan,
    main,
    plan_ids,
    resolve_provenance_path,
    write_sample_plan,
)


def seal(plan):
    payload = {k: v for k, v in plan.items() if k not in {"sha256", "plan_id"}}
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    plan["sha256"] = hashlib.sha256(raw.encode()).hexdigest()
    plan["plan_id"] = "sample_" + plan["sha256"][:16]


class TestSamplePlan(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.benchmarks = self.root / "benchmarks"
        self.history = self.root / "history"
        self.history.mkdir()
        self.catalog = {"schema_version": 1, "datasets": {}}
        self.rows = {}
        self.add_split("gpqa", "diamond", 20)
        self.add_split("gpqa", "extended", 3, shared=True)
        self.add_split("livecodebench", "test", 10)
        self.commit_catalog()

    def add_split(self, dataset, split, count, shared=False):
        records = []
        for row in range(count):
            question_split = "diamond" if shared else split
            record = {
                "schema_version": 1, "id": f"{split}_{row}", "dataset": dataset,
                "split": split, "question": f"A sufficiently long question about {dataset} {question_split} item {row}?",
                "source": {"id": f"source-{dataset}-{row}", "row": row},
                "subject": ("Physics" if row < 10 else "Chemistry" if row < 16 else "Biology") if dataset == "gpqa" else None,
                "difficulty": ("easy" if row < 2 else "medium" if row < 5 else "hard") if dataset == "livecodebench" else None,
                "gold_answers": ["SECRET_GOLD_VALUE"], "reference_solution": "SECRET_SOLUTION",
                "choices": {"A": "first", "B": "second", "C": "third", "D": "fourth"},
                "documents": [], "metadata": {"retrieval_pool": "none"},
            }
            records.append(record)
        self.rows[(dataset, split)] = records
        path = self.benchmarks / dataset / f"{split}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(records))
        entry = self.catalog["datasets"].setdefault(dataset, {
            "name": dataset, "default_split": split, "splits": {},
        })
        entry["splits"][split] = {"file": f"{dataset}/{split}.json", "count": count,
                                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    def commit_catalog(self):
        (self.benchmarks / "catalog.json").write_text(json.dumps(self.catalog))

    def plan(self, **kwargs):
        args = {"quota": 5, "seed": 123, "root": self.benchmarks,
                "exclude_roots": [self.history]}
        args.update(kwargs)
        return build_sample_plan(**args)

    def save(self, plan):
        path = self.root / "frozen.json"
        write_sample_plan(plan, path)
        return path

    def test_repeatable_ids_and_hash_without_gold_and_same_ids_per_method(self):
        first = self.plan()
        self.assertEqual(first, self.plan())
        self.assertNotEqual(plan_ids(first, "gpqa"), plan_ids(self.plan(seed=124), "gpqa"))
        self.assertEqual(first["scope"]["methods"], list(METHODS))
        frozen = plan_ids(first, "gpqa")
        for _method in METHODS:
            selected = plan_ids(first, "gpqa")
            self.assertEqual(selected, frozen)
            selected.clear()
        self.assertEqual(plan_ids(first, "gpqa"), frozen)
        serialized = json.dumps(first)
        self.assertNotIn("SECRET_GOLD_VALUE", serialized)
        self.assertNotIn("SECRET_SOLUTION", serialized)
        self.assertNotIn("gold_answers", serialized)
        self.assertNotIn("reference_solution", serialized)

    def test_proportional_subject_and_difficulty_strata(self):
        plan = self.plan(quota=10)
        gpqa = next(e for e in plan["benchmarks"] if e["dataset"] == "gpqa")
        self.assertEqual(gpqa["stratify_by"], ["subject"])
        self.assertEqual({s["values"][0]: s["quota"] for s in gpqa["strata"]},
                         {"Physics": 5, "Chemistry": 3, "Biology": 2})
        code = next(e for e in plan["benchmarks"] if e["dataset"] == "livecodebench")
        self.assertEqual(code["stratify_by"], ["difficulty"])
        self.assertEqual({s["values"][0]: s["quota"] for s in code["strata"]},
                         {"easy": 2, "medium": 3, "hard": 5})

    def test_legacy_and_current_logs_exclude_exposure_regardless_outcome(self):
        current = self.history / "gpqa__diamond__diamond_0" / "run" / "manifest.json"
        current.parent.mkdir(parents=True)
        current.write_text(json.dumps({"config": {"dry_run": True},
                                       "methods": {"direct": {"status": "error", "em": 0}}}))
        (self.history / "legacy.jsonl").write_text(json.dumps({
            "dataset_name": "gpqa", "split": "diamond", "id": 1,
            "status": "error", "answer": "incorrect", "em": 0,
        }) + "\n")
        question = self.rows[("gpqa", "diamond")][2]["question"]
        (self.history / "legacy-results.json").write_text(json.dumps({"results": [{
            "dataset": "gpqa", "Question": question + " Choices:\n(A) first\n(B) second\n(C) third\n(D) fourth\n",
        }]}))
        (self.history / "legacy.md").write_text("# Earlier example\n" + self.rows[("gpqa", "diamond")][3]["question"])
        first = self.plan(quota=16, datasets=["gpqa"])
        selected = set(plan_ids(first, "gpqa"))
        self.assertFalse(selected & {"diamond_0", "diamond_1", "diamond_2", "diamond_3"})
        self.assertEqual(len(selected), 16)
        self.assertIn(["gpqa", "extended", "extended_0"], first["history"]["seen"])
        (self.history / "legacy.jsonl").write_text(json.dumps({
            "dataset_name": "gpqa", "split": "diamond", "id": 1,
            "status": "finished", "answer": "correct", "em": 1,
        }) + "\n")
        self.assertEqual(plan_ids(first, "gpqa"), plan_ids(self.plan(quota=16, datasets=["gpqa"]), "gpqa"))

    def test_cache_snapshots_ignored_but_cache_replay_model_runs_seen(self):
        cache = self.history / "_web_cache" / "pages" / "page.json"
        cache.parent.mkdir(parents=True)
        cache.write_text(json.dumps({"dataset": "gpqa", "id": "diamond_4"}))
        (self.history / "arbitrary-cache-name.json").write_text(json.dumps({
            "kind": "queries", "key": {}, "sha256": "x", "data": {"id": 4},
        }))
        run = self.history / "gpqa__diamond__diamond_5" / "cache_replay_001" / "calls.jsonl"
        run.parent.mkdir(parents=True)
        run.write_text("interrupted-jsonl")
        plan = self.plan(quota=19, datasets=["gpqa"])
        self.assertIn("diamond_4", plan_ids(plan, "gpqa"))
        self.assertNotIn("diamond_5", plan_ids(plan, "gpqa"))

    def test_retired_run_remains_seen_when_generating_a_new_plan(self):
        path = self.history / "_trash/gpqa__diamond__diamond_0/run/manifest.json"
        path.parent.mkdir(parents=True)
        path.write_text('{"config":{"dry_run":true}}')
        plan = self.plan(quota=19, datasets=["gpqa"])
        self.assertNotIn("diamond_0", plan_ids(plan, "gpqa"))

    def test_default_history_covers_new_runs_old_logs_and_probes_but_not_batch_plans(self):
        logs = self.root / "tests"
        fixtures = {
            "_runs/gpqa__diamond__diamond_0/run/manifest.json": {"config":{"dry_run":True}},
            "_probe/old/probe.json": {"dataset":"gpqa", "split":"diamond", "qid":"diamond_1"},
            "legacy.jsonl": {"dataset":"gpqa", "id":"diamond_2"},
            "_batches/planned/plan.json": {"dataset":"gpqa", "ids":["diamond_3"]},
            "_plans/reserved.json": {"dataset":"gpqa", "id":"diamond_4"},
            "_web_cache/payload.json": {"dataset":"gpqa", "id":"diamond_5"},
        }
        for name, value in fixtures.items():
            p = logs / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(value)+"\n")
        with patch("experiments.search_o1_api.sample.REPO_ROOT", self.root):
            plan = self.plan(quota=17, datasets=["gpqa"], exclude_roots=None)
        self.assertEqual(set(plan_ids(plan, "gpqa")), {f"diamond_{i}" for i in range(3,20)})
        self.assertEqual(plan["history"]["roots"], ["tests"])
        self.assertEqual(len(plan["history"]["sources"]), 3)

    def test_curated_table_and_legacy_requested_ids_excluded_without_results(self):
        notes = self.root / "curated-candidates.md"
        notes.write_text(
            "| Nr. und CLI-ID | Originalfrage und Referenz | Pruefpunkte |\n"
            "|---|---|---|\n"
            "| 1. `gpqa diamond_6` | Earlier hand-picked example | Not yet run |\n"
            "| 2. `livecodebench test_7` | Other example | No results |\n"
            "\nAnother example: gpqa/diamond/diamond_8\n"
            + self.rows[("gpqa", "diamond")][9]["question"]
        )
        (self.history / "requested-only.json").write_text(json.dumps({
            "config": {"dataset": "gpqa", "split": "diamond", "ids": "diamond_10,diamond_11"},
            "results": [],
        }))
        plan = self.plan(quota=15, datasets=["gpqa"], exclude_roots=[self.history, notes])
        self.assertEqual(set(plan_ids(plan, "gpqa")),
                         {f"diamond_{i}" for i in range(20)} - {f"diamond_{i}" for i in [6, 8, 9, 10, 11]})
        self.assertIn(["livecodebench", "test", "test_7"], plan["history"]["seen"])

    def test_include_seen_is_explicit_and_exclude_id_still_applies(self):
        (self.history / "legacy.json").write_text(json.dumps({"dataset": "gpqa", "id": "diamond_0"}))
        plan = self.plan(quota=19, datasets=["gpqa"], exclude_seen=False,
                         exclude_ids=["gpqa:diamond:diamond_1"])
        self.assertFalse(plan["history"]["exclude_seen"])
        self.assertIn("diamond_0", plan_ids(plan, "gpqa"))
        self.assertNotIn("diamond_1", plan_ids(plan, "gpqa"))
        with self.assertRaisesRegex(ValueError, "Unknown explicit exclusion"):
            self.plan(exclude_ids=["gpqa:diamond:missing"])

    def test_shortfall_rejected_unless_requested_and_quotas_are_scoped(self):
        with self.assertRaisesRegex(ValueError, "exceeds"):
            self.plan(quota=11)
        plan = self.plan(quota=11, allow_shortfall=True,
                         quotas={"gpqa:diamond": 6})
        self.assertEqual(len(plan_ids(plan, "gpqa")), 6)
        code = next(e for e in plan["benchmarks"] if e["dataset"] == "livecodebench")
        self.assertEqual(code["shortfall"], 1)
        self.assertEqual(code["selected_count"], 10)
        for kwargs in ({"quota": -1}, {"seed": True}, {"quotas": {"unknown": 2}}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.plan(**kwargs)

    def test_unreadable_unidentified_legacy_file_rejected_or_warned(self):
        (self.history / "broken.json").write_text("{broken")
        with self.assertRaisesRegex(ValueError, "Cannot audit history"):
            self.plan()
        plan = self.plan(allow_invalid_history=True)
        self.assertEqual(len(plan["history"]["warnings"]), 1)

    def test_unknown_dataset_id_does_not_exclude_other_datasets(self):
        (self.history / "unrelated.json").write_text(json.dumps({"dataset": "unrelated", "id": 0}))
        plan = self.plan(quota=20, datasets=["gpqa"])
        self.assertEqual(len(plan_ids(plan, "gpqa")), 20)

    def test_load_validates_hash_catalog_and_records_without_rescanning_history(self):
        plan = self.plan()
        path = self.save(plan)
        self.assertEqual(load_sample_plan(path, root=self.benchmarks), plan)
        # Completing this plan later must not invalidate the frozen cohort.
        (self.history / "later.json").write_text(json.dumps({"dataset": "gpqa", "id": plan_ids(plan, "gpqa")[0]}))
        self.assertEqual(load_sample_plan(path, root=self.benchmarks), plan)
        changed = json.loads(path.read_text())
        changed["seed"] += 1
        path.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "hash/ID"):
            load_sample_plan(path, root=self.benchmarks)
        changed = json.loads(json.dumps(plan))
        changed["benchmarks"][0]["questions"][0]["record_sha256"] = "wrong"
        seal(changed)
        path.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "question hash"):
            load_sample_plan(path, root=self.benchmarks)
        path.write_text(json.dumps(plan))
        self.catalog["metadata"] = "new catalog revision"
        self.commit_catalog()
        with self.assertRaisesRegex(ValueError, "catalog hash"):
            load_sample_plan(path, root=self.benchmarks)

    def test_exclusive_write_preserves_existing_plan(self):
        plan = self.plan()
        path = self.save(plan)
        before = path.read_bytes()
        with self.assertRaises(FileExistsError):
            write_sample_plan(self.plan(seed=124), path)
        self.assertEqual(path.read_bytes(), before)

    def test_moved_history_aliases_preserve_frozen_paths_and_checksums(self):
        artifact = self.root / "tests" / "_runs" / "gpqa__diamond__diamond_0" / "run" / "manifest.json"
        artifact.parent.mkdir(parents=True)
        artifact.write_text('{"unchanged":true}')
        old = "tests/gpqa__diamond__diamond_0/run/manifest.json"
        digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
        self.assertEqual(resolve_provenance_path(old, expected_sha256=digest, repo_root=self.root), artifact)
        plan = {"plan_id": "frozen-id", "history": {"sources": [{"path":old, "sha256":digest}]}}
        before = json.dumps(plan, sort_keys=True)
        audit = audit_sample_provenance(plan, repo_root=self.root)
        self.assertEqual(audit["verified_count"], 1)
        self.assertFalse(audit["failures"])
        self.assertEqual(json.dumps(plan, sort_keys=True), before)
        artifact.write_text('{"changed":true}')
        with self.assertRaisesRegex(ValueError, "checksum"):
            resolve_provenance_path(old, expected_sha256=digest, repo_root=self.root)
        self.assertEqual(len(audit_sample_provenance(plan, repo_root=self.root)["failures"]), 1)

    def test_frozen_index_snapshot_beats_active_changed_index_by_hash(self):
        active = self.root / "tests" / "_runs" / "runs.jsonl"
        active.parent.mkdir(parents=True)
        active.write_text("new active index\n")
        snapshot = self.root / "tests" / "_plans" / "provenance" / "seminar_001" / "runs.jsonl"
        snapshot.parent.mkdir(parents=True)
        snapshot.write_text("old frozen index\n")
        digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
        self.assertEqual(resolve_provenance_path("tests/runs.jsonl", expected_sha256=digest,
                                                repo_root=self.root), snapshot)
        with self.assertRaises(FileNotFoundError):
            resolve_provenance_path("tests/missing/file.json", repo_root=self.root)

    def test_cli_create_validate_and_runner_ready_ids(self):
        out = self.root / "new-plan.json"
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["create", "--root", str(self.benchmarks), "--exclude-root", str(self.history),
                                   "--out", str(out), "--quota", "4", "--seed", "9"]), 0)
        summary = json.loads(output.getvalue())
        self.assertEqual(summary["questions"], 8)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["validate", str(out), "--root", str(self.benchmarks)]), 0)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["ids", str(out), "--root", str(self.benchmarks), "--dataset", "gpqa"]), 0)
        self.assertEqual(output.getvalue().split(), plan_ids(load_sample_plan(out, root=self.benchmarks), "gpqa"))


if __name__ == "__main__":
    unittest.main()

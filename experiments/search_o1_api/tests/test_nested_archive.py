"""Nested archive migration keeps immutable source bytes and database identities."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from experiments.search_o1_api.archive_migration import apply_migration, plan_migration
from experiments.search_o1_api.archive_paths import path_from_question_key, question_relative_path, resolve_artifact
from experiments.search_o1_api.database import connect_database, import_runs
from experiments.search_o1_api.records import RunPaths
from experiments.search_o1_api.run_index import audit_archive, rebuild_index
from experiments.search_o1_api.sample import resolve_provenance_path
from experiments.search_o1_api.tests.test_database import make_run


class NestedArchiveTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.repo = Path(temporary.name)
        self.root = self.repo / "tests/_runs"
        self.root.mkdir(parents=True)

    def test_writer_and_alternative_ids_include_dataset_and_unambiguous_split(self):
        self.assertEqual(question_relative_path("hotpotqa", "dev", "dev_176"), Path("hotpotqa/dev_176"))
        self.assertEqual(question_relative_path("toy", "test", "alternative-id"), Path("toy/test_alternative-id"))
        self.assertEqual(question_relative_path("toy", "extended", "dev_2"), Path("toy/extended_dev_2"))
        self.assertEqual(path_from_question_key("hotpotqa__dev__dev_176"), Path("hotpotqa/dev_176"))
        self.assertEqual(RunPaths(self.root, "hotpotqa__dev__dev_176", "run").run_dir,
                         self.root / "hotpotqa/dev_176/run")

    def test_migration_preserves_bytes_ids_links_and_historical_aliases(self):
        old, _ = make_run(self.root)
        older = old.parent.parent.with_name("hotpotqa__dev_0")
        old.parent.parent.rename(older)
        old = older / old.parent.name / "manifest.json"
        archived, _ = make_run(self.root / "_trash", qid="alternate-id")
        user_file = old.parent / "user-file.txt"
        user_file.write_text("Keep my custom content.\n")
        outside = old.parent.parent / "parent-user-file.txt"
        outside.write_text("Keep this too.\n")
        digest = hashlib.sha256(old.read_bytes()).hexdigest()
        conn = connect_database(":memory:")
        self.addCleanup(conn.close)
        import_runs(conn, self.root)
        before = [tuple(row) for row in conn.execute("SELECT id,attempt_uid,run_uid FROM benchmark_results_all ORDER BY id")]
        plan = plan_migration(self.root)
        self.assertFalse(plan["conflicts"])
        self.assertEqual(apply_migration(plan)["moved"], 2)
        self.assertEqual(apply_migration(plan)["moved"], 0)
        self.assertEqual(plan_migration(self.root)["moves"], [])
        current = self.root / "hotpotqa/dev_0/series_001/manifest.json"
        retired = self.root / "_trash/hotpotqa/dev_alternate-id/series_001/manifest.json"
        self.assertEqual(resolve_artifact(old, self.root), current)
        self.assertEqual(resolve_artifact(archived, self.root), retired)
        self.assertEqual(resolve_provenance_path(old.relative_to(self.repo), repo_root=self.repo,
                                                expected_sha256=digest), current)
        self.assertEqual((current.parent / user_file.name).read_text(), "Keep my custom content.\n")
        self.assertEqual(outside.read_text(), "Keep this too.\n")
        import_runs(conn, self.root)
        self.assertEqual([tuple(row) for row in conn.execute("SELECT id,attempt_uid,run_uid FROM benchmark_results_all ORDER BY id")], before)
        self.assertEqual(rebuild_index(self.root), 1)
        self.assertEqual(conn.execute("SELECT count(*) FROM benchmark_results").fetchone()[0], 1)

    def test_conflict_prevents_all_moves(self):
        old, _ = make_run(self.root)
        target = self.root / "hotpotqa/dev_0/series_001"
        target.mkdir(parents=True)
        plan = plan_migration(self.root)
        self.assertTrue(plan["conflicts"])
        with self.assertRaisesRegex(ValueError, "conflicting"):
            apply_migration(plan)
        self.assertTrue(old.is_file())

    def test_changed_preinventory_prevents_move(self):
        old, _ = make_run(self.root)
        plan = plan_migration(self.root)
        old.write_text("changed")
        with self.assertRaisesRegex(ValueError, "precondition"):
            apply_migration(plan)
        self.assertTrue(old.exists())


if __name__ == "__main__":
    unittest.main()

"""Retirement preserves historical evidence without contributing active results."""

import argparse
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from experiments.search_o1_api.archive_paths import iter_manifests, resolve_artifact
from experiments.search_o1_api.batch import _rows
from experiments.search_o1_api.database import connect_database, import_manifest, import_runs, profile_fingerprint
from experiments.search_o1_api.evaluation import evaluate_archive
from experiments.search_o1_api.run_index import add_parser, audit_archive, rebuild_index
from experiments.search_o1_api.sample import resolve_provenance_path
from experiments.search_o1_api.tests.test_database import make_run


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name)
        self.root = self.repo / "tests/_runs"
        self.root.mkdir(parents=True)
        self.conn = connect_database(":memory:")
        self.addCleanup(self.conn.close)

    def retire(self, manifest):
        target = self.root / "_trash" / manifest.parent.relative_to(self.root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(manifest.parent, target)
        return target / "manifest.json"

    def test_move_updates_links_preserves_ids_and_removes_active_quota(self):
        original, manifest = make_run(self.root)
        import_manifest(self.conn, original, self.root)
        before = dict(self.conn.execute("SELECT * FROM benchmark_results").fetchone())
        call_id = self.conn.execute("SELECT id FROM calls").fetchone()[0]
        retired = self.retire(original)
        import_runs(self.conn, self.root)
        self.assertEqual(self.conn.execute("SELECT count(*) FROM benchmark_results").fetchone()[0], 0)
        row = dict(self.conn.execute("SELECT * FROM benchmark_results_all").fetchone())
        self.assertEqual((row["id"], row["attempt_uid"], row["run_uid"]),
                         (before["id"], before["attempt_uid"], before["run_uid"]))
        self.assertEqual(row["archived"], 1)
        self.assertEqual(row["source_path"], retired.relative_to(self.root).as_posix())
        call = self.conn.execute("SELECT id,source_path FROM calls").fetchone()
        self.assertEqual(call["id"], call_id)
        self.assertTrue((self.root / call["source_path"]).is_file())
        self.assertEqual(_rows(self.conn, profile_fingerprint(manifest["config"]), None), [])
        self.assertEqual(import_runs(self.conn, self.root)["unchanged"], 1)
        # Explicit pre-move paths remain valid, and restoring a run reactivates
        # its existing records instead of introducing a duplicate attempt.
        self.assertTrue(import_manifest(self.conn, original, self.root)["unchanged"])
        original.parent.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(retired.parent, original.parent)
        import_runs(self.conn, self.root)
        restored = self.conn.execute("SELECT id,attempt_uid FROM benchmark_results").fetchone()
        self.assertEqual(tuple(restored), (before["id"], before["attempt_uid"]))

    def test_index_active_but_explicit_evaluation_historical(self):
        active, _ = make_run(self.root, qid="dev_1")
        old, _ = make_run(self.root)
        before = evaluate_archive(self.root, "series_001")
        retired = self.retire(old)
        self.assertEqual(list(iter_manifests(self.root)), [active])
        self.assertEqual(len(list(iter_manifests(self.root, include_archived=True))), 2)
        self.assertEqual(rebuild_index(self.root), 1)
        index = [json.loads(line) for line in (self.root / "runs.jsonl").read_text().splitlines()]
        self.assertEqual([row["qid"] for row in index], ["dev_1"])
        current = evaluate_archive(self.root)
        history = evaluate_archive(self.root, "series_001")
        self.assertEqual(len(current["attempts"]), 1)
        self.assertEqual(history["groups"], before["groups"])
        self.assertEqual(len(history["attempts"]), 2)
        self.assertEqual(sum(row["archived"] for row in history["attempts"]), 1)
        self.assertEqual(resolve_artifact(old, self.root), retired)

    def test_frozen_original_and_legacy_paths_verify_same_bytes(self):
        old, _ = make_run(self.root)
        digest = hashlib.sha256(old.read_bytes()).hexdigest()
        retired = self.retire(old)
        for saved in (old, old.relative_to(self.repo), Path("tests") / old.relative_to(self.root)):
            self.assertEqual(resolve_provenance_path(saved, expected_sha256=digest, repo_root=self.repo), retired)
        retired.write_text("changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            resolve_provenance_path(old, expected_sha256=digest, repo_root=self.repo)

    def test_readonly_audit_detects_unimported_move_then_clean_catalog(self):
        path, _ = make_run(self.root)
        db = self.repo / "index.db"
        with connect_database(db) as conn:
            import_runs(conn, self.root)
        retired = self.retire(path)
        before = db.read_bytes()
        report = audit_archive(self.root, db)
        self.assertEqual(db.read_bytes(), before)
        self.assertEqual(report["archived_manifests"], 1)
        self.assertEqual(report["database"]["archive_classification_mismatches"], [str(path.relative_to(self.root))])
        with connect_database(db) as conn:
            import_runs(conn, self.root)
        report = audit_archive(self.root, db)
        self.assertEqual(report["database"]["integrity"], ["ok"])
        for field in ("unindexed_manifests", "relocated_manifest_links", "archive_classification_mismatches", "missing_log_files", "relocated_log_links"):
            self.assertEqual(report["database"][field], [], field)
        self.assertEqual(report["database"]["archived_runs"], 1)
        parser = argparse.ArgumentParser()
        add_parser(parser.add_subparsers(dest="command"))
        self.assertEqual(parser.parse_args(["rebuild-index"]).runs_root, Path("tests/_runs"))
        self.assertEqual(parser.parse_args(["audit-archive"]).db, Path("tests/_db/benchmark_results.db"))

    def test_audit_shows_interrupted_artifacts_without_fabricated_attempts(self):
        interrupted = self.root / "_trash/example__test__test_1/interrupted"
        interrupted.mkdir(parents=True)
        (interrupted / "record.json").write_text('{}')
        log = interrupted / "direct/calls.jsonl"
        log.parent.mkdir()
        log.write_text('{}\n')
        report = audit_archive(self.root)
        self.assertEqual(report["manifests"], 0)
        self.assertEqual(report["archived_incomplete_runs"], 1)
        self.assertEqual(report["incomplete_run_dirs"], [str(interrupted.relative_to(self.root))])
        self.assertEqual(report["orphan_call_logs"], [str(log.relative_to(self.root))])


if __name__ == "__main__":
    unittest.main()

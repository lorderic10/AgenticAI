import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.search_o1_api.historical_ablation import run
from experiments.search_o1_api.records import write_json


class HistoricalBackfillTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "runs"
        self.state = Path(temporary.name) / "series"
        self.source = self.root / "hotpotqa/dev_0/old"
        write_json(self.source / "manifest.json", {"config": {}})
        self.plan = {"sources": [{"source_path": "hotpotqa/dev_0/old", "dataset": "hotpotqa",
                                  "split": "dev", "qid": "dev_0", "run_id": "raw", "attempt_uid": "uid"}]}

    def save_result(self, name, outcome, error=None):
        result = {"status": "error" if error else "finished", "evaluation": {"outcome": outcome},
                  "answer": "" if error else "incorrect but valid", "error": error}
        write_json(self.source.parent / name / "manifest.json", {
            "refined_baseline": str(self.source), "methods": {"search_o1_raw": result}})

    def backfill(self):
        return run(self.plan, self.root, self.state, execute=True, max_attempts=2)

    def test_completed_retry_skipped_on_resume(self):
        self.save_result("raw", "execution_error", "AuthenticationError")
        self.save_result("raw_r2", "answered")
        with patch("subprocess.run", side_effect=AssertionError("unexpected paid request")):
            self.assertEqual(self.backfill(), {"answered": 1})
        state = json.loads((self.state / "status.json").read_bytes())
        self.assertEqual(state["uid"]["raw"], "hotpotqa/dev_0/raw_r2")

    def test_different_baseline_cannot_fill_slot(self):
        self.save_result("raw", "answered")
        manifest = self.source.parent / "raw/manifest.json"
        data = json.loads(manifest.read_bytes())
        data["refined_baseline"] = str(self.root)
        write_json(manifest, data)
        with self.assertRaisesRegex(ValueError, "different baseline"):
            self.backfill()

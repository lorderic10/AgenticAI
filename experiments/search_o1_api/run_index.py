"""Build the browsable archive index from committed manifests."""

import fcntl
import json
from pathlib import Path

from .markdown import index_markdown
from .records import atomic_write_text


def rebuild_index(runs_root: Path) -> int:
    """Publish one row per existing manifest. Paths are relative to the index."""
    root = Path(runs_root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".index.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = []
        for path in root.glob("*/*/manifest.json"):
            manifest = json.loads(path.read_text(encoding="utf-8"))
            benchmark = manifest.get("benchmark") or {}
            qid = benchmark.get("id") or manifest["question"]["qid"]
            rows.append({
                "started": manifest["started_at"],
                "dataset": benchmark.get("dataset") or manifest["config"]["dataset"],
                "split": benchmark.get("split") or manifest["config"].get("split") or qid.split("_")[0],
                "qid": qid,
                "run_id": manifest["run_id"],
                "methods": ",".join(manifest["methods"]),
                "summary": str(path.with_name("summary.md").relative_to(root)),
                "manifest": str(path.relative_to(root)),
            })
        rows.sort(key=lambda row: (row["started"], row["manifest"]))
        atomic_write_text(root / "runs.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        atomic_write_text(root / "index.md", index_markdown(rows, root))
    return len(rows)

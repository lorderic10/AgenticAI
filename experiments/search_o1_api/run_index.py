"""Build the browsable archive index from committed manifests."""

import fcntl
import json
import sqlite3
from pathlib import Path

from .markdown import index_markdown
from .records import atomic_write_text
from .archive_paths import is_archived, iter_manifests, resolve_artifact


def rebuild_index(runs_root: Path) -> int:
    """Publish one row per existing manifest. Paths are relative to the index."""
    root = Path(runs_root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".index.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = []
        for path in iter_manifests(root):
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


def add_parser(sub):
    parser = sub.add_parser("rebuild-index", help="Rebuild the active run index; retired runs are excluded.")
    parser.add_argument("--runs-root", type=Path, default=Path("tests/_runs"))
    parser.set_defaults(func=lambda args: (print(f"{rebuild_index(args.runs_root)} active runs"), 0)[1])
    audit = sub.add_parser("audit-archive", help="Read-only inventory of active/retired artifacts and SQLite consistency.")
    audit.add_argument("--runs-root", type=Path, default=Path("tests/_runs"))
    audit.add_argument("--db", type=Path, default=Path("tests/_db/benchmark_results.db"))
    audit.set_defaults(func=_run_audit)
    return parser


def audit_archive(runs_root: Path, database: Path | None = None) -> dict:
    """Inspect the complete archive and an optional index without modifying either."""
    root = Path(runs_root).resolve()
    manifests = list(iter_manifests(root, include_archived=True))
    report = {"manifests": len(manifests),
              "active_manifests": sum(not is_archived(path) for path in manifests),
              "archived_manifests": sum(is_archived(path) for path in manifests)}
    # Interrupted children may write the question snapshot before publishing
    # any manifest. Keep these visible without inventing method attempts.
    incomplete = {path.parent for path in root.rglob("record.json")
                  if not path.with_name("manifest.json").is_file()}
    report["incomplete_run_dirs"] = [str(path.relative_to(root)) for path in sorted(incomplete)]
    report["archived_incomplete_runs"] = sum(is_archived(path) for path in incomplete)
    report["orphan_call_logs"] = [str(path.relative_to(root)) for path in sorted(root.rglob("calls.jsonl"))
                                  if not (path.parent.parent / "manifest.json").is_file()]
    if database is None or not Path(database).is_file():
        report["database"] = None
        return report
    connection = sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA query_only=ON")
        columns = {row[1] for row in connection.execute("PRAGMA table_info(runs)")}
        stored = list(connection.execute("SELECT id,source_path" + (",archived" if "archived" in columns else ",0 AS archived") + " FROM runs"))
        missing, moved, classifications, indexed = [], [], [], set()
        for row in stored:
            try:
                path = resolve_artifact(row["source_path"], root)
            except FileNotFoundError:
                missing.append(row["source_path"])
                continue
            indexed.add(path)
            if path != (root / row["source_path"]).resolve():
                moved.append(row["source_path"])
            if bool(row["archived"]) != is_archived(path):
                classifications.append(row["source_path"])
        missing_logs, moved_logs = [], []
        for table in ("calls", "tool_events"):
            for row in connection.execute(f"SELECT DISTINCT source_path FROM {table}"):
                try:
                    path = resolve_artifact(row[0], root)
                except FileNotFoundError:
                    missing_logs.append(row[0])
                    continue
                if path != (root / row[0]).resolve():
                    moved_logs.append(row[0])
        report["database"] = {
            "schema_version": connection.execute("PRAGMA user_version").fetchone()[0],
            "integrity": [row[0] for row in connection.execute("PRAGMA integrity_check")],
            "foreign_key_errors": [list(row) for row in connection.execute("PRAGMA foreign_key_check")],
            "runs": len(stored), "active_runs": sum(not row["archived"] for row in stored),
            "archived_runs": sum(bool(row["archived"]) for row in stored),
            "attempts": connection.execute("SELECT count(*) FROM method_attempts").fetchone()[0],
            "calls": connection.execute("SELECT count(*) FROM calls").fetchone()[0],
            "missing_manifests": missing, "relocated_manifest_links": moved,
            "archive_classification_mismatches": classifications,
            "missing_log_files": sorted(set(missing_logs)), "relocated_log_links": sorted(set(moved_logs)),
            "unindexed_manifests": [str(path.relative_to(root)) for path in manifests if path.resolve() not in indexed],
        }
    finally:
        connection.close()
    return report


def _run_audit(args) -> int:
    report = audit_archive(args.runs_root, args.db)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    db = report["database"]
    return int(bool(db and (db["integrity"] != ["ok"] or db["foreign_key_errors"] or
                           any(db[key] for key in ("missing_manifests", "relocated_manifest_links",
                               "archive_classification_mismatches", "missing_log_files",
                               "relocated_log_links", "unindexed_manifests")))))

"""Checksummed, reversible migration to dataset/question/run directories.

Only whole run directories are renamed. Existing artifacts and frozen path
fields remain byte-identical; unknown files outside those directories stay put.
"""

from __future__ import annotations

import hashlib
import json
import os
import argparse
from datetime import datetime, timezone
from pathlib import Path

from .archive_paths import TRASH, is_archived, iter_manifests, path_from_question_key, question_relative_path


def _inventory(directory: Path) -> list[dict]:
    files = []
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            target = os.readlink(path)
            files.append({"path": path.relative_to(directory).as_posix(), "symlink": target})
        elif path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1_048_576), b""):
                    digest.update(block)
            files.append({"path": path.relative_to(directory).as_posix(),
                          "bytes": path.stat().st_size, "sha256": digest.hexdigest()})
    return files


def plan_migration(runs_root: str | Path) -> dict:
    root = Path(runs_root).resolve()
    directories = {path.parent for path in iter_manifests(root, include_archived=True)}
    directories.update(path.parent for path in root.rglob("record.json"))
    moves, unchanged, conflicts = [], [], []
    destinations = {}
    for source in sorted(directories):
        record_path, manifest_path = source / "record.json", source / "manifest.json"
        record = json.loads(record_path.read_text()) if record_path.is_file() else {}
        manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
        benchmark, config = manifest.get("benchmark") or {}, manifest.get("config") or {}
        question = manifest.get("question") or {}
        dataset = record.get("dataset") or benchmark.get("dataset") or config.get("dataset")
        qid = record.get("id") or benchmark.get("id") or question.get("qid")
        split = record.get("split") or benchmark.get("split") or config.get("split") or str(qid).split("_", 1)[0]
        if not dataset or not qid or not split:
            raise ValueError(f"Cannot identify saved run: {source.relative_to(root)}")
        base = root / TRASH if is_archived(source) else root
        target = base / question_relative_path(dataset, split, qid) / source.name
        if source == target:
            unchanged.append(source.relative_to(root).as_posix())
            continue
        if target in destinations or target.exists():
            conflicts.append({"source": str(source.relative_to(root)), "target": str(target.relative_to(root))})
        destinations[target] = source
        moves.append({"source": source.relative_to(root).as_posix(),
                      "target": target.relative_to(root).as_posix(),
                      "files": _inventory(source)})
    return {"schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
            "runs_root": str(root), "moves": moves, "unchanged": unchanged, "conflicts": conflicts}


def apply_migration(plan: dict) -> dict:
    """Verify the complete preinventory before any rename, then verify every move."""
    root = Path(plan["runs_root"]).resolve()
    if plan["conflicts"]:
        raise ValueError("Migration has conflicting destinations; no run was moved.")
    pending = []
    for move in plan["moves"]:
        source, target = root / move["source"], root / move["target"]
        if (source.is_symlink() or source.resolve() == root or target.resolve() == root or
                not source.resolve().is_relative_to(root) or not target.resolve().is_relative_to(root)):
            raise ValueError("Migration paths must stay inside the declared run root.")
        if not source.exists() and target.is_dir():
            if _inventory(target) != move["files"]:
                raise ValueError(f"Previously migrated artifacts changed: {target}")
            continue
        if not source.is_dir() or target.exists() or _inventory(source) != move["files"]:
            raise ValueError(f"Migration precondition changed: {source}")
        pending.append((source, target, move["files"]))
    for source, target, files in pending:
        target.parent.mkdir(parents=True, exist_ok=True)
        source.rename(target)
        if _inventory(target) != files:
            raise ValueError(f"Post-move verification failed: {target}")
        # Remove only empty obsolete question directories, preserving every
        # unknown user file and every nonempty historical folder.
        try:
            source.parent.rmdir()
        except OSError:
            pass
    removed_empty = 0
    for base in (root, root / TRASH):
        if not base.is_dir():
            continue
        for directory in base.iterdir():
            if directory.is_dir() and "__" in directory.name and len(path_from_question_key(directory.name).parts) == 2:
                try:
                    directory.rmdir()
                    removed_empty += 1
                except OSError:
                    pass
    return {"moved": len(pending), "already_moved": len(plan["moves"]) - len(pending),
            "removed_empty_legacy_dirs": removed_empty,
            "files_verified": sum(len(move["files"]) for move in plan["moves"]),
            "bytes_verified": sum(file.get("bytes", 0) for move in plan["moves"] for file in move["files"])}


def add_parser(sub):
    parser = sub.add_parser("migrate-layout", help="Inventory or apply the checksummed dataset/question/run layout migration.")
    parser.add_argument("--runs-root", type=Path, default=Path("tests/_runs"))
    parser.add_argument("--inventory", type=Path, required=True, help="New immutable inventory, or the inventory to resume.")
    parser.add_argument("--apply", action="store_true", help="Rename verified run directories; otherwise write/check inventory only.")
    parser.set_defaults(func=run_migration)
    return parser


def run_migration(args) -> int:
    if args.inventory.exists():
        plan = json.loads(args.inventory.read_text(encoding="utf-8"))
        if Path(plan["runs_root"]).resolve() != args.runs_root.resolve():
            raise ValueError("Inventory belongs to another run root.")
    else:
        plan = plan_migration(args.runs_root)
        args.inventory.parent.mkdir(parents=True, exist_ok=True)
        with args.inventory.open("x", encoding="utf-8") as handle:
            json.dump(plan, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    report = {"moves": len(plan["moves"]), "unchanged": len(plan["unchanged"]), "conflicts": plan["conflicts"]}
    if args.apply:
        report["result"] = apply_migration(plan)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(bool(plan["conflicts"]))

"""Standard-library access to the catalog and normalized question files.

The public functions return ordinary dictionaries. They do not run models,
retrieve documents, grade answers, or execute benchmark programs.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def _root_path(root: str | Path | None) -> Path:
    return Path(root).resolve() if root is not None else Path(__file__).resolve().parent


def _read_catalog(root: Path) -> dict[str, Any]:
    path = root / "catalog.json"
    try:
        catalog = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid benchmark catalog {path}: {exc}") from exc
    if not isinstance(catalog, dict) or catalog.get("schema_version") != 1:
        raise ValueError(f"Unsupported benchmark catalog schema in {path}")
    if not isinstance(catalog.get("datasets"), dict):
        raise ValueError(f"Benchmark catalog {path} must contain a datasets object")
    return catalog


def _named_key(name: str, entries: dict[str, Any], kind: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"{kind} must be a string")
    if name in entries:
        return name
    matches = [key for key in entries if key.casefold() == name.casefold()]
    if len(matches) == 1:
        return matches[0]
    options = ", ".join(entries)
    raise KeyError(f"Unknown {kind} {name!r}; available: {options}")


def list_benchmarks(root: str | Path | None = None) -> list[dict[str, Any]]:
    """Return catalog entries in catalog order, each including its dataset ``id``.

    No question files are loaded. ``root`` may point to another directory with
    the same catalog layout.
    """
    datasets = _read_catalog(_root_path(root))["datasets"]
    return [dict(entry, id=dataset) for dataset, entry in datasets.items()]


def _read_questions(
    root: Path, dataset: str, split: str | None
) -> list[dict[str, Any]]:
    datasets = _read_catalog(root)["datasets"]
    dataset = _named_key(dataset, datasets, "benchmark")
    entry = datasets[dataset]
    splits = entry.get("splits", {})
    split = _named_key(split if split is not None else entry["default_split"], splits, "split")
    descriptor = splits[split]
    path = (root / descriptor["file"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Benchmark file must be inside its root: {descriptor['file']!r}")
    data = path.read_bytes()
    expected_hash = descriptor.get("sha256")
    if expected_hash is not None and hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"SHA-256 mismatch for {dataset}/{split}: {path}")
    try:
        records = json.loads(data)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"Invalid question JSON for {dataset}/{split}: {exc}") from exc
    if not isinstance(records, list):
        raise ValueError(f"Questions for {dataset}/{split} must be a JSON array")
    if descriptor.get("count", len(records)) != len(records):
        raise ValueError(f"Question count mismatch for {dataset}/{split}")
    seen = set()
    for row, record in enumerate(records):
        if not isinstance(record, dict) or not isinstance(record.get("id"), str):
            raise ValueError(f"Invalid question record at {dataset}/{split} row {row}")
        if record["id"] in seen:
            raise ValueError(f"Duplicate question id {record['id']!r} in {dataset}/{split}")
        seen.add(record["id"])
        if (record.get("schema_version"), record.get("dataset"), record.get("split")) != (
            1, dataset, split
        ):
            raise ValueError(f"Record identity/schema mismatch at {dataset}/{split} row {row}")
    return records


def _requested_ids(ids: str | int | Iterable[str | int]) -> list[str | int]:
    if isinstance(ids, (str, int)) and not isinstance(ids, bool):
        requested = [ids]
    elif isinstance(ids, Iterable) and not isinstance(ids, (str, bytes, dict)):
        requested = list(ids)
    else:
        raise TypeError("ids must be a question id, an integer, or an iterable of those")
    if any(isinstance(value, bool) or not isinstance(value, (str, int)) for value in requested):
        raise TypeError("Each question id must be a string or an integer")
    return requested


def _select_ids(
    records: list[dict[str, Any]], ids: str | int | Iterable[str | int]
) -> list[dict[str, Any]]:
    by_id = {record["id"]: record for record in records}
    by_source: dict[str, list[dict[str, Any]]] = {}
    by_row: dict[int, list[dict[str, Any]]] = {}
    for record in records:
        source = record.get("source", {})
        if source.get("id") is not None:
            by_source.setdefault(str(source["id"]), []).append(record)
        if isinstance(source.get("row"), int) and not isinstance(source["row"], bool):
            by_row.setdefault(source["row"], []).append(record)

    selected = []
    for requested in _requested_ids(ids):
        key = str(requested)
        if key in by_id:
            selected.append(by_id[key])
            continue
        matches = by_source.get(key, [])
        if not matches:
            try:
                number = int(key)
            except ValueError:
                number = None
            if number is not None:
                matches = by_row.get(number, [])
                if not matches and 0 <= number < len(records):
                    matches = [records[number]]
        if not matches:
            raise KeyError(f"Unknown question id {requested!r}")
        if len(matches) != 1:
            raise ValueError(f"Ambiguous question id {requested!r}; use its normalized id")
        selected.append(matches[0])
    return selected


def _matches(value: Any, expected: str | None) -> bool:
    if expected is None:
        return True
    if isinstance(value, (list, tuple, set)):
        return any(_matches(item, expected) for item in value)
    return value is not None and str(value).casefold() == expected.casefold()


def load_questions(
    dataset: str,
    split: str | None = None,
    ids: str | int | Iterable[str | int] | None = None,
    subject: str | None = None,
    difficulty: str | None = None,
    task_type: str | None = None,
    platform: str | None = None,
    test_type: str | None = None,
    with_documents: bool | None = None,
    limit: int | None = None,
    root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Load questions, then select IDs, filter, and apply ``limit``.

    IDs resolve in this order: normalized ``id``, original ``source.id``,
    numeric ``source.row``, zero-based position. Requested order and repeated
    IDs are preserved; unknown or ambiguous IDs raise instead of disappearing.
    Filters compare strings without regard to case; missing values do not match.
    ``platform`` and ``test_type`` read metadata, and ``test_type`` also checks
    public test cases. ``with_documents`` tests whether the document list is
    nonempty. ``limit=0`` returns an empty list after IDs have been validated.

    Files are checked against the catalog's SHA-256 and count. Every call loads
    fresh dictionaries, so caller changes do not affect subsequent calls.
    """
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError("limit must be a nonnegative integer or None")
        if limit < 0:
            raise ValueError("limit must be nonnegative")
    if with_documents is not None and not isinstance(with_documents, bool):
        raise TypeError("with_documents must be a boolean or None")
    filters = {
        "subject": subject, "difficulty": difficulty, "task_type": task_type,
        "platform": platform, "test_type": test_type,
    }
    for name, value in filters.items():
        if value is not None and not isinstance(value, str):
            raise TypeError(f"{name} must be a string or None")

    records = _read_questions(_root_path(root), dataset, split)
    if ids is not None:
        records = _select_ids(records, ids)
    selected = []
    for record in records:
        metadata = record.get("metadata", {})
        if not all(_matches(record.get(key), filters[key]) for key in ("subject", "difficulty", "task_type")):
            continue
        if not _matches(metadata.get("platform"), platform):
            continue
        types = [metadata.get("test_type")]
        types.extend(case.get("type") for case in record.get("test_cases", []))
        if not _matches(types, test_type):
            continue
        if with_documents is not None and bool(record.get("documents")) != with_documents:
            continue
        selected.append(record)
    return selected if limit is None else selected[:limit]


def get_question(
    dataset: str,
    id: str | int,
    split: str | None = None,
    root: str | Path | None = None,
) -> dict[str, Any]:
    """Return one question by normalized ID, original source ID, or row number."""
    return load_questions(dataset, split=split, ids=[id], root=root)[0]

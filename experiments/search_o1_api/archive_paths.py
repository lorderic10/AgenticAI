"""Locate immutable run artifacts while separating active and retired runs.

Retired directories keep their former path below ``_runs/_trash/``. Moving a
run changes its location, never its identity or the bytes of its artifacts.
"""

from __future__ import annotations

from pathlib import Path
import os
import re
from typing import Iterator


TRASH = "_trash"
_NON_RUNS = {"_plans", "_batches", "_db", "_web_cache", "provenance"}


def _component(value: str) -> str:
    return (re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._-") or "item")[:80]


def question_relative_path(dataset: str, split: str, qid: str) -> Path:
    """One dataset directory and a question name that always identifies its split."""
    dataset, split, qid = map(_component, (dataset, split, qid))
    name = qid if qid.startswith(split + "_") else split + "_" + qid
    return Path(dataset) / name


def path_from_question_key(question_key: str) -> Path:
    """Translate the stable dataset__split__id identity into the current layout."""
    parts = str(question_key).split("__", 2)
    if len(parts) == 3:
        return question_relative_path(*parts)
    if len(parts) == 2 and "_" in parts[1]:
        return question_relative_path(parts[0], parts[1].split("_", 1)[0], parts[1])
    # Keep ad-hoc RunPaths fixtures and older callers with an opaque key usable.
    return Path(_component(question_key))


def _layout_aliases(relative: Path) -> list[Path]:
    parts = relative.parts
    if not parts:
        return [relative]
    aliases = [relative]
    if "__" in parts[0]:
        question = path_from_question_key(parts[0])
        if len(question.parts) == 2:
            aliases.append(question.joinpath(*parts[1:]))
    elif len(parts) >= 2 and "_" in parts[1]:
        dataset, question = parts[:2]
        split, short_id = question.split("_", 1)
        suffix = parts[2:]
        for key in (f"{dataset}__{split}__{question}", f"{dataset}__{split}__{short_id}", f"{dataset}__{question}"):
            aliases.append(Path(key).joinpath(*suffix))
    return aliases


def is_archived(path: str | Path, runs_root: str | Path | None = None) -> bool:
    candidate = Path(path)
    if runs_root is not None:
        try:
            candidate = candidate.resolve().relative_to(Path(runs_root).resolve())
        except ValueError:
            pass
    return TRASH in candidate.parts


def iter_manifests(runs_root: str | Path, *, include_archived: bool = False) -> Iterator[Path]:
    """Scan run manifests; active callers never descend into retired results."""
    root = Path(runs_root)
    if not include_archived and is_archived(root):
        return
    manifests = []
    for directory, children, files in os.walk(root):
        children[:] = [name for name in children if name not in _NON_RUNS
                       and not name.endswith("_web_cache")
                       and (include_archived or name != TRASH)]
        if "manifest.json" in files:
            manifests.append(Path(directory) / "manifest.json")
    yield from sorted(manifests)


def artifact_candidates(path: str | Path, runs_root: str | Path) -> list[Path]:
    """Give current and retired locations for an explicit saved run reference."""
    root = Path(runs_root).expanduser().resolve()
    saved = Path(path).expanduser()
    original = (saved if saved.is_absolute() else root / saved).resolve()
    candidates = [original]
    try:
        relative = original.relative_to(root)
    except ValueError:
        return candidates
    archived = bool(relative.parts and relative.parts[0] == TRASH)
    plain = Path(*relative.parts[1:]) if archived else relative
    aliases = _layout_aliases(plain)
    for retired in (archived, not archived):
        base = root / TRASH if retired else root
        candidates.extend(base / alias for alias in aliases)
    return list(dict.fromkeys(candidates))


def resolve_artifact(path: str | Path, runs_root: str | Path) -> Path:
    """Resolve an explicit historical reference; do not broaden active scans."""
    for candidate in artifact_candidates(path, runs_root):
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"Saved run artifact was not found: {path}")

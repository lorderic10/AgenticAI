"""Freeze stratified benchmark IDs before inference, without model imports.

Create a plan with ``python -m experiments.search_o1_api.sample create --help``.
``load_sample_plan`` validates its content hash and benchmark inputs;
``plan_ids`` supplies the same selected IDs to every experimental method.
History exclusion includes errors and dry runs and never inspects outcomes.
``resolve_provenance_path`` locates unchanged historical artifacts after the
run archive moves from ``tests/<question>`` to ``tests/_runs/<question>``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from benchmarks import list_benchmarks, load_questions
from .archive_paths import artifact_candidates


REPO_ROOT = Path(__file__).resolve().parents[2]
METHODS = ("direct", "std_rag", "agentic_rag", "search_o1")
EXTENDED_METHODS = METHODS + ("search_o1_raw",)
SCHEMA_VERSION = 1
Key = tuple[str, str, str]


def _hash(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _display(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path.resolve())


def resolve_provenance_path(
    path: str | Path, *, expected_sha256: str | None = None,
    repo_root: str | Path | None = None,
) -> Path:
    """Resolve a saved artifact without changing its frozen path or checksum.

    Relative paths are repository-relative. The old and new run layouts are
    aliases, including retired runs below ``tests/_runs/_trash``; immutable index snapshots live under
    ``tests/_plans/provenance/<snapshot>/``. With ``expected_sha256``, only a
    byte-identical artifact is accepted, even when an active index now exists
    at a candidate path. No files or frozen plan fields are changed.
    """
    root = Path(repo_root).expanduser().resolve() if repo_root is not None else REPO_ROOT
    saved = Path(path).expanduser()
    original = saved if saved.is_absolute() else root / saved
    candidates = [original]
    if expected_sha256 is not None:
        candidates.append(root / "tests" / "_plans" / "provenance" / "sha256" / expected_sha256)
    # Also support explicitly supplied archives outside this checkout, such
    # as a copied historical cohort or a temporary offline verification root.
    if "_runs" in original.parts:
        index = original.parts.index("_runs")
        runs_root = Path(*original.parts[:index + 1])
        candidates.extend(artifact_candidates(original, runs_root))
    try:
        relative = original.relative_to(root)
    except ValueError:
        relative = None
    if relative is not None and relative.parts and relative.parts[0] == "tests":
        parts = relative.parts
        if len(parts) > 1 and parts[1] == "_runs":
            candidates.append(root / "tests" / Path(*parts[2:]))
        elif len(parts) > 1 and parts[1] not in {"_plans", "_evaluation", "_web_cache", "_paper_web_cache"}:
            candidates.append(root / "tests" / "_runs" / Path(*parts[1:]))
        if len(parts) == 2 and parts[1] in {"runs.jsonl", "index.md"}:
            candidates.extend(sorted((root / "tests" / "_plans" / "provenance").glob(f"*/{parts[1]}")))
        if expected_sha256 is not None and len(parts) == 3 and parts[1] == "_evaluation":
            candidates.extend(sorted((root / "tests" / "_plans" / "provenance").glob(f"*/{parts[2]}")))
        # Keep frozen plan and journal fields byte-identical after retirement.
        # Explicit historical references may resolve into _trash, while active
        # manifest scans deliberately exclude that directory.
        for candidate in list(candidates):
            candidates.extend(artifact_candidates(candidate, root / "tests" / "_runs"))
    existing = []
    for candidate in dict.fromkeys(candidates):
        if not candidate.exists():
            continue
        existing.append(candidate)
        if expected_sha256 is None:
            return candidate.resolve()
        if candidate.is_file() and _file_hash(candidate) == expected_sha256:
            return candidate.resolve()
    if existing:
        raise ValueError(f"No artifact matches the saved checksum for {path}")
    raise FileNotFoundError(f"Saved provenance artifact was not found: {path}")


def audit_sample_provenance(
    plan: dict, *, repo_root: str | Path | None = None,
) -> dict:
    """Check saved history bytes after relocation without rescanning exposure.

    Keep this audit separate from ``load_sample_plan``: run history may grow
    after selection, while the frozen IDs and original exposure set stay fixed.
    """
    artifacts, failures = [], []
    for source in plan["history"]["sources"]:
        try:
            resolved = resolve_provenance_path(source["path"], expected_sha256=source["sha256"],
                                               repo_root=repo_root)
            artifacts.append({"path": source["path"], "resolved_path": str(resolved),
                              "sha256": source["sha256"]})
        except (OSError, ValueError) as exc:
            failures.append({"path": source["path"], "error": str(exc)})
    return {"plan_id": plan["plan_id"], "verified_count": len(artifacts),
            "artifacts": artifacts, "failures": failures}


def snapshot_mutable_history(plan: dict, *, repo_root: str | Path | None = None) -> int:
    """Preserve mutable index/report/note bytes without changing a frozen plan."""
    root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
    copied = 0
    for source in plan["history"]["sources"]:
        saved = Path(source["path"])
        if not (saved.name in {"index.md", "runs.jsonl"} or "_evaluation" in saved.parts or ".notes" in saved.parts):
            continue
        original = resolve_provenance_path(saved,expected_sha256=source["sha256"],repo_root=root)
        target = root/"tests"/"_plans"/"provenance"/"sha256"/source["sha256"]
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if _file_hash(target) != source["sha256"]:
                raise ValueError("Immutable provenance snapshot checksum mismatch")
        else:
            data = original.read_bytes()
            if hashlib.sha256(data).hexdigest() != source["sha256"]:
                raise ValueError("History source changed while its snapshot was being frozen")
            with target.open("xb") as handle:
                handle.write(data)
            copied += 1
    return copied


def _stem(text: str) -> str:
    # Old GPQA exports appended this exact separator and shuffled options.
    before, separator, after = text.replace("\r\n", "\n").rpartition(" Choices:\n")
    if separator and all(f"({letter})" in after for letter in "ABCD"):
        text = before
    return " ".join(unicodedata.normalize("NFKC", text).split())


def _question_hash(text: str) -> str:
    return _hash(_stem(text))


def _nonnegative(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


class _Inventory:
    def __init__(self, root: str | Path | None):
        self.root = Path(root).resolve() if root is not None else REPO_ROOT / "benchmarks"
        self.catalog = {entry["id"]: entry for entry in list_benchmarks(self.root)}
        self.records: dict[Key, dict] = {}
        self.native: dict[str, set[Key]] = defaultdict(set)
        self.aliases: dict[str, set[Key]] = defaultdict(set)
        self.stems: dict[str, set[Key]] = defaultdict(set)
        self.sources: dict[tuple[str, str], set[Key]] = defaultdict(set)
        for dataset, entry in self.catalog.items():
            for split in entry["splits"]:
                for row, record in enumerate(load_questions(dataset, split=split, root=self.root)):
                    key = dataset, split, record["id"]
                    self.records[key] = record
                    self.native[record["id"]].add(key)
                    self.aliases[str(row)].add(key)
                    source = record.get("source") or {}
                    for value in (source.get("id"), source.get("row")):
                        if value is not None:
                            self.aliases[str(value)].add(key)
                    if source.get("id") is not None:
                        self.sources[(dataset, str(source["id"]))].add(key)
                    self.stems[_question_hash(record["question"])].add(key)

    def dataset(self, value: Any) -> str | None:
        if not isinstance(value, str):
            return None
        aliases = {"amc": "amc2023", "aime": "aime2024", "livecode": "livecodebench",
                   "2wikimultihopqa": "2wiki", "naturalquestions": "nq"}
        value = aliases.get(value.casefold(), value.casefold())
        return next((key for key in self.catalog if key.casefold() == value), None)

    def expand(self, keys: Iterable[Key]) -> set[Key]:
        result = set(keys)
        for key in tuple(result):
            record = self.records[key]
            result.update(self.stems[_question_hash(record["question"])])
            source_id = (record.get("source") or {}).get("id")
            if source_id is not None:
                result.update(self.sources[(key[0], str(source_id))])
        return result

    def resolve(self, dataset=None, split=None, qid=None, source_id=None, question=None) -> set[Key]:
        unknown_dataset = dataset is not None and self.dataset(dataset) is None
        dataset = self.dataset(dataset)
        if unknown_dataset:
            return self.expand(self.stems.get(_question_hash(question), set())) if isinstance(question, str) else set()

        def scope(keys):
            return {key for key in keys if (dataset is None or key[0] == dataset)
                    and (split is None or key[1] == str(split))}

        found: set[Key] = set()
        if qid is not None:
            found = scope(self.native.get(str(qid), set()))
            if not found:
                # Legacy numeric IDs can mean a source ID or an exported row.
                # Exclude every plausible match rather than silently guessing.
                found = scope(self.aliases.get(str(qid), set()))
        if source_id is not None:
            found.update(scope(self.aliases.get(str(source_id), set())))
        if isinstance(question, str):
            found.update(scope(self.stems.get(_question_hash(question), set())))
        return self.expand(found)

    def path_identity(self, path: Path) -> set[Key]:
        # Current layout is _runs/[ _trash/ ]/dataset/split_id/run/artifact.
        for dataset_name, question_name in zip(path.parts, path.parts[1:]):
            dataset = self.dataset(dataset_name)
            if not dataset:
                continue
            for split in self.catalog[dataset]["splits"]:
                if question_name.startswith(split + "_"):
                    found = self.resolve(dataset, split, question_name)
                    if not found:
                        found = self.resolve(dataset, split, question_name[len(split) + 1:])
                    if found:
                        return found
        for part in reversed(path.parts):
            pieces = part.split("__", 2)
            if len(pieces) == 3 and self.dataset(pieces[0]):
                return self.resolve(pieces[0], pieces[1], pieces[2])
            match = re.fullmatch(r"([A-Za-z0-9]+)[_-]((?:dev|test|diamond|extended|main)[_-])?(\d+)", part)
            if match and self.dataset(match[1]):
                dataset = self.dataset(match[1])
                split = match[2][:-1] if match[2] else self.catalog[dataset]["default_split"]
                return self.resolve(dataset, split, match[3])
        return set()


def _object_seen(value: Any, inventory: _Inventory, dataset=None, split=None) -> set[Key]:
    found: set[Key] = set()
    if isinstance(value, list):
        for item in value:
            found.update(_object_seen(item, inventory, dataset, split))
    elif isinstance(value, dict):
        if value.get("kind") in {"queries", "pages"} and {"key", "data", "sha256"} <= value.keys():
            return found  # Retrieval snapshots are not evidence of model exposure.
        benchmark = value.get("benchmark") or {}
        config = value.get("config") or {}
        if not isinstance(benchmark, dict):
            benchmark = {}
        if not isinstance(config, dict):
            config = {}
        dataset = value.get("dataset", value.get("dataset_name", benchmark.get("dataset", config.get("dataset", dataset))))
        split = value.get("split", benchmark.get("split", config.get("split", split)))
        qid = value.get("qid", value.get("question_id", benchmark.get("id", value.get("id"))))
        source = value.get("source") or {}
        source_id = source.get("id") if isinstance(source, dict) else None
        question = value.get("Question", value.get("question"))
        found.update(inventory.resolve(dataset, split, qid, source_id, question))
        # An old aggregate log may retain only its requested ID selection.
        # Treat that preselection as seen even if no successful result exists.
        requested = value.get("ids", config.get("ids"))
        if dataset is not None and requested is not None:
            if isinstance(requested, str):
                requested = re.split(r"[\s,]+", requested.strip())
            elif isinstance(requested, int):
                requested = [requested]
            if isinstance(requested, (list, tuple)):
                for requested_id in requested:
                    if isinstance(requested_id, (str, int)):
                        found.update(inventory.resolve(dataset, split, requested_id))
        for key, item in value.items():
            # Answers, scores and model responses cannot affect eligibility.
            if key in {"answer", "answers", "gold_answers", "golden_answers", "response",
                       "Output", "output", "metrics", "Metrics", "methods"}:
                continue
            if isinstance(item, (dict, list)):
                found.update(_object_seen(item, inventory, dataset, split))
        if not found and isinstance(value.get("prompt"), str):
            prompt = _stem(value["prompt"])
            for key, record in inventory.records.items():
                stem = _stem(record["question"])
                if len(stem) >= 24 and stem in prompt:
                    found.update(inventory.expand({key}))
    return found


def _markdown_seen(text: str, inventory: _Inventory) -> set[Key]:
    found: set[Key] = set()
    # Both canonical paths and the curated table's `dataset dev_123` form.
    for match in re.finditer(r"\b([A-Za-z0-9]+)/([A-Za-z0-9_-]+)/([A-Za-z0-9_-]+)", text):
        if inventory.dataset(match[1]):
            found.update(inventory.resolve(match[1], match[2], match[3]))
    for match in re.finditer(r"\b([A-Za-z0-9]+)\s+((?:dev|test|diamond|extended|main)_[A-Za-z0-9_-]+)\b", text):
        if inventory.dataset(match[1]):
            found.update(inventory.resolve(match[1], qid=match[2]))
    # A note can mix explicit IDs with examples lacking any ID. Match all
    # complete stems, rather than skipping these when one ID was found.
    normalized = _stem(text)
    for key, record in inventory.records.items():
        stem = _stem(record["question"])
        if len(stem) >= 24 and stem in normalized:
            found.update(inventory.expand({key}))
    return found


def _history(inventory: _Inventory, roots: Iterable[str | Path], allow_invalid: bool) -> tuple[set[Key], list, list]:
    seen: set[Key] = set()
    sources, warnings = [], []
    paths: set[Path] = set()
    for value in roots:
        try:
            root = resolve_provenance_path(value)
        except FileNotFoundError as exc:
            raise ValueError(f"History root does not exist: {value}") from exc
        paths.update([root] if root.is_file() else root.rglob("*"))
    for path in sorted(paths):
        if not path.is_file() or path.suffix not in {".json", ".jsonl", ".md"}:
            continue
        if any(part.casefold() in {"cache", "caches", "_plans", "_batches", "__pycache__", "_web_cache", "_paper_web_cache"}
               or part.casefold().endswith("_web_cache") for part in path.parts):
            continue
        found = inventory.path_identity(path)
        # A per-question run folder already establishes exposure, even if its
        # final JSONL line was interrupted or its outcome was a dry run/error.
        if not found:
            try:
                text = path.read_text(encoding="utf-8")
                if path.suffix == ".json":
                    found.update(_object_seen(json.loads(text), inventory))
                elif path.suffix == ".jsonl":
                    for line in text.splitlines():
                        if line.strip():
                            found.update(_object_seen(json.loads(line), inventory))
                else:
                    found.update(_markdown_seen(text, inventory))
            except (ValueError, UnicodeError, OSError) as exc:
                message = f"Cannot audit history artifact {path}: {type(exc).__name__}"
                if not allow_invalid:
                    raise ValueError(message) from exc
                warnings.append(message)
        if found:
            seen.update(found)
            sources.append({"path": _display(path), "sha256": _file_hash(path),
                            "questions": [list(key) for key in sorted(found)]})
    return seen, sources, warnings


def _stratum(record: dict, fields: list[str]) -> str:
    return json.dumps([record.get(field) for field in fields], ensure_ascii=False, separators=(",", ":"))


def _allocation(sizes: Mapping[str, int], quota: int) -> dict[str, int]:
    total = sum(sizes.values())
    if not total:
        return {key: 0 for key in sizes}
    result = {key: quota * size // total for key, size in sizes.items()}
    remainder = quota - sum(result.values())
    order = sorted(sizes, key=lambda key: (-(quota * sizes[key] % total), key))
    for key in order[:remainder]:
        result[key] += 1
    return result


def build_sample_plan(
    *, quota: int = 10, seed: int = 20261127,
    datasets: Iterable[str] | None = None, splits: Mapping[str, str] | None = None,
    quotas: Mapping[str, int] | None = None, stratify: str = "auto",
    exclude_roots: Iterable[str | Path] | None = None, exclude_seen: bool = True,
    exclude_ids: Iterable[str] = (), allow_shortfall: bool = False,
    allow_invalid_history: bool = False, root: str | Path | None = None,
) -> dict:
    """Select without replacement using proportional strata and hash ordering.

    ``quotas`` overrides the default for ``dataset`` or ``dataset:split``.
    Explicit exclusions use ``dataset:split:id``. Historical source IDs and
    normalized question stems exclude overlapping GPQA questions across splits.
    The plan records inputs/exclusions, never answers or correctness filters.
    """
    _nonnegative(quota, "quota")
    _nonnegative(seed, "seed")
    if stratify not in {"auto", "none", "subject", "difficulty"}:
        raise ValueError("stratify must be auto, none, subject or difficulty")
    inventory = _Inventory(root)
    chosen = list(datasets) if datasets is not None else list(inventory.catalog)
    canonical = [inventory.dataset(name) for name in chosen]
    if any(name is None for name in canonical) or len(set(canonical)) != len(canonical):
        raise ValueError("Datasets must be known and unique")
    split_map = dict(splits or {})
    quota_map = dict(quotas or {})
    for value in quota_map.values():
        _nonnegative(value, "quota override")
    allowed_overrides = set(canonical)
    for dataset in canonical:
        allowed_overrides.update(f"{dataset}:{split}" for split in inventory.catalog[dataset]["splits"])
    if set(quota_map) - allowed_overrides or set(split_map) - set(canonical):
        raise ValueError("Unknown dataset/split override")
    # Exposure is broader than the run archive: probes and pre-migration logs
    # also count. Plans, batch reservations and retrieval caches are skipped by
    # _history, so merely scheduling a question cannot make it "seen".
    roots = list(exclude_roots) if exclude_roots is not None else [REPO_ROOT / "tests"]
    seen, sources, warnings = _history(inventory, roots, allow_invalid_history) if exclude_seen else (set(), [], [])
    explicit: set[Key] = set()
    for spec in exclude_ids:
        parts = spec.split(":", 2)
        if len(parts) != 3 or tuple(parts) not in inventory.records:
            raise ValueError(f"Unknown explicit exclusion: {spec}")
        explicit.update(inventory.expand({tuple(parts)}))
    excluded = seen | explicit
    entries = []
    for dataset in canonical:
        catalog_entry = inventory.catalog[dataset]
        split = split_map.get(dataset, catalog_entry["default_split"])
        if split not in catalog_entry["splits"]:
            raise ValueError(f"Unknown split {dataset}:{split}")
        population = {key: record for key, record in inventory.records.items() if key[:2] == (dataset, split)}
        eligible = {key: record for key, record in population.items() if key not in excluded}
        requested = quota_map.get(f"{dataset}:{split}", quota_map.get(dataset, quota))
        if requested > len(eligible) and not allow_shortfall:
            raise ValueError(f"{dataset}/{split}: quota {requested} exceeds {len(eligible)} unseen eligible questions")
        count = min(requested, len(eligible))
        fields = (["subject"] if dataset in {"gpqa", "math500"} else
                  ["difficulty"] if dataset == "livecodebench" else []) if stratify == "auto" else ([] if stratify == "none" else [stratify])
        strata: dict[str, list[Key]] = defaultdict(list)
        for key, record in eligible.items():
            strata[_stratum(record, fields)].append(key)
        allocation = _allocation({key: len(value) for key, value in strata.items()}, count)
        selected, audit = [], []
        for label in sorted(strata):
            ordered = sorted(strata[label], key=lambda key: (_hash([seed, *key]), key))
            picked = ordered[:allocation[label]]
            selected.extend(picked)
            audit.append({"values": json.loads(label), "eligible_count": len(ordered),
                          "quota": allocation[label], "ids": [key[2] for key in picked]})
        selected.sort(key=lambda key: (_hash([seed, *key]), key))
        descriptor = catalog_entry["splits"][split]
        entries.append({
            "dataset": dataset, "split": split, "requested_quota": requested,
            "population_count": len(population), "eligible_count": len(eligible),
            "excluded_count": len(population) - len(eligible), "selected_count": len(selected),
            "shortfall": requested - len(selected), "file": descriptor["file"],
            "file_sha256": descriptor["sha256"], "stratify_by": fields, "strata": audit,
            "ids": [key[2] for key in selected],
            "questions": [{"id": key[2], "source_id": (inventory.records[key].get("source") or {}).get("id"),
                           "question_sha256": _question_hash(inventory.records[key]["question"]),
                           "record_sha256": _hash(inventory.records[key]),
                           "has_documents": bool(inventory.records[key].get("documents")),
                           "retrieval_pool": (inventory.records[key].get("metadata") or {}).get("retrieval_pool", "none")}
                          for key in selected],
        })
    plan = {
        "schema_version": SCHEMA_VERSION, "seed": seed, "default_quota": quota,
        "catalog_sha256": _file_hash(inventory.root / "catalog.json"),
        "selection": {"algorithm": "proportional-largest-remainder/hash-order-v1", "stratify": stratify,
                      "without_replacement": True, "outcome_filters": False},
        "scope": {"primary_retrieval_backend": "web", "methods": list(METHODS),
                  "same_ids_for_every_method": True,
                  "pool_analysis": "Separate analysis on selected questions with provided documents; keep gold_support_only distinct."},
        "history": {"exclude_seen": exclude_seen, "roots": [_display(Path(p)) for p in roots],
                    "policy": "All logged or explicitly curated questions, including failures and dry runs; no outcome selection. Numeric legacy ambiguities are excluded conservatively.",
                    "sources": sources, "warnings": warnings,
                    "seen": [list(key) for key in sorted(seen)],
                    "explicit_exclusions": [list(key) for key in sorted(explicit)]},
        "benchmarks": entries,
    }
    plan["sha256"] = _hash(plan)
    plan["plan_id"] = "sample_" + plan["sha256"][:16]
    return plan


def build_extended_sample_plan(
    parent_path: str | Path, *, quota: int = 40, seed: int = 20261201,
    quotas: Mapping[str, int] | None = None, safety_review: str | Path | None = None,
    rejected: Iterable[str] = (), exclude_roots: Iterable[str | Path] | None = None,
    root: str | Path | None = None,
) -> dict:
    """Extend a cohort before inference: parent, exposed IDs, stratified new IDs.

    Without a SHA-bound safety review this returns a non-runnable draft for
    local screening. An approved review must cover every finally selected
    record. Selection never inspects answers, scores or method outcomes.
    """
    _nonnegative(quota, "quota")
    _nonnegative(seed, "seed")
    parent = load_sample_plan(parent_path, root=root)
    inventory = _Inventory(root)
    catalog_sha = _file_hash(inventory.root / "catalog.json")
    roots = list(exclude_roots) if exclude_roots is not None else [REPO_ROOT / "tests"]
    seen, sources, warnings = _history(inventory, roots, False)
    # A frozen exposure audit remains evidence even when active indexes have
    # since been rebuilt or older ambiguous aliases no longer occur in logs.
    seen.update(tuple(key) for key in parent["history"]["seen"] if tuple(key) in inventory.records)
    rejected_keys = {tuple(value.split(":", 2)) for value in rejected}
    review, allowed = None, None
    if safety_review is not None:
        review = json.loads(Path(safety_review).read_text(encoding="utf-8"))
        if (review.get("schema_version") != 1 or review.get("status") != "approved"
                or review.get("catalog_sha256") != catalog_sha):
            raise ValueError("Safety review must approve this exact benchmark catalog")
        allowed = set()
        for item in review["approved"]:
            key = item["dataset"], item["split"], item["id"]
            if key in allowed or key not in inventory.records or item["record_sha256"] != _hash(inventory.records[key]):
                raise ValueError("Duplicate, unknown or changed safety-approved question")
            allowed.add(key)
        rejected_keys.update((item["dataset"], item["split"], item["id"]) for item in review.get("rejected", []))
        if allowed & rejected_keys:
            raise ValueError("Safety review both approves and rejects a question")
    if any(key not in inventory.records for key in rejected_keys):
        raise ValueError("Unknown content exclusion")
    quota_map = dict(quotas or {})
    for value in quota_map.values():
        _nonnegative(value, "quota override")
    if set(quota_map) - {entry["dataset"] for entry in parent["benchmarks"]}:
        raise ValueError("Unknown extended-cohort quota override")
    entries, retained = [], []
    for old in parent["benchmarks"]:
        dataset, split = old["dataset"], old["split"]
        if allowed is not None and any((dataset, split, qid) not in allowed | rejected_keys for qid in old["ids"]):
            raise ValueError("Every parent question needs an explicit content approval or exclusion")
        requested = quota_map.get(dataset, quota)
        population = {key: record for key, record in inventory.records.items() if key[:2] == (dataset, split)}
        permitted = {key: record for key, record in population.items()
                     if key not in rejected_keys and (allowed is None or key in allowed)}
        if requested > len(permitted):
            raise ValueError(f"{dataset}/{split}: quota {requested} exceeds {len(permitted)} approved candidates")
        fields = ["subject"] if dataset in {"gpqa", "math500"} else ["difficulty"] if dataset == "livecodebench" else []
        selected, tier = [], {}
        for qid in old["ids"]:
            key = dataset, split, qid
            if key in permitted:
                if len(selected) >= requested:
                    raise ValueError("Target quota would silently drop a permitted parent question")
                selected.append(key)
                tier[key] = "parent"
        parent_keys = set(selected)
        exposed = sorted((key for key in permitted if key in seen and key not in parent_keys),
                         key=lambda key: (_hash([seed, *key]), key))
        for key in exposed[:max(0, requested-len(selected))]:
            selected.append(key)
            tier[key] = "previously_exposed"
        population_strata = defaultdict(int)
        for key, record in population.items():
            population_strata[_stratum(record, fields)] += 1
        targets = _allocation(population_strata, requested)
        counts = defaultdict(int)
        for key in selected:
            counts[_stratum(population[key], fields)] += 1
        remaining = defaultdict(list)
        for key, record in permitted.items():
            if key not in tier:
                remaining[_stratum(record, fields)].append(key)
        for label in remaining:
            remaining[label].sort(key=lambda key: (_hash([seed, *key]), key))
        while len(selected) < requested:
            labels = [label for label, keys in remaining.items() if keys]
            label = min(labels, key=lambda value: (-(targets.get(value, 0)-counts[value]), value))
            key = remaining[label].pop(0)
            selected.append(key)
            tier[key] = "new_stratified"
            counts[label] += 1
        audit = []
        for label in sorted(population_strata):
            ids = [key[2] for key in selected if _stratum(population[key], fields) == label]
            audit.append({"values":json.loads(label), "population_count":population_strata[label],
                          "target_quota":targets[label], "quota":len(ids), "ids":ids})
        descriptor = inventory.catalog[dataset]["splits"][split]
        questions = [{"id":key[2], "source_id":(population[key].get("source") or {}).get("id"),
            "question_sha256":_question_hash(population[key]["question"]), "record_sha256":_hash(population[key]),
            "has_documents":bool(population[key].get("documents")),
            "retrieval_pool":(population[key].get("metadata") or {}).get("retrieval_pool", "none"),
            "selection_tier":tier[key]} for key in selected]
        retained.extend({"dataset":dataset,"split":split,"id":item["id"],"record_sha256":item["record_sha256"]}
                        for item in questions if item["selection_tier"] == "parent")
        entries.append({"dataset":dataset, "split":split, "requested_quota":requested,
            "population_count":len(population), "eligible_count":len(permitted),
            "excluded_count":sum(key in rejected_keys for key in population),
            "selected_count":len(selected), "shortfall":0, "file":descriptor["file"],
            "file_sha256":descriptor["sha256"], "stratify_by":fields, "strata":audit,
            "ids":[key[2] for key in selected], "questions":questions})
    plan = {"schema_version":2, "seed":seed, "default_quota":quota, "catalog_sha256":catalog_sha,
        "selection":{"algorithm":"parent-then-exposed-then-stratum-deficit-hash-v2", "stratify":"auto",
                     "without_replacement":True, "outcome_filters":False,
                     "representativeness":"Purposive retention of parent and earlier exposures, followed by deficit-balanced random supplementation; not a new simple random sample."},
        "scope":{**parent["scope"], "methods":list(EXTENDED_METHODS)},
        "history":{"exclude_seen":False, "roots":[_display(Path(p)) for p in roots],
                   "policy":"Parent IDs first, then prior exposure without outcome filters, then stratified supplementation; archived exposures remain seen.",
                   "sources":sources, "warnings":warnings, "seen":[list(key) for key in sorted(seen)],
                   "explicit_exclusions":[list(key) for key in sorted(rejected_keys)]},
        "lineage":{"source_plans":[{"file":_display(Path(parent_path)),"plan_id":parent["plan_id"],
                     "sha256":parent["sha256"],"retained":retained}],
                   "reuse_rule":"Same selected record SHA and source-plan SHA; reuse also requires exact method/settings profile compatibility and active artifacts."},
        "safety_review":{"status":"approved" if review else "pending",
                         "file":_display(Path(safety_review)) if safety_review is not None else None,
                         "file_sha256":_file_hash(Path(safety_review)) if safety_review is not None else None},
        "benchmarks":entries}
    plan["sha256"] = _hash(plan)
    plan["plan_id"] = "sample_"+plan["sha256"][:16]
    return plan


def compatible_source_plan_shas(plan: dict, dataset: str, split: str, qid: str,
                                record_sha256: str | None = None) -> list[str]:
    """Allowed sample identities for one immutable record; profiles remain separate."""
    items = [q for entry in plan["benchmarks"] if (entry["dataset"],entry["split"]) == (dataset,split)
             for q in entry["questions"] if q["id"] == qid]
    if len(items) != 1 or (record_sha256 is not None and items[0]["record_sha256"] != record_sha256):
        raise ValueError("Question/version is not part of this sample plan")
    digest = items[0]["record_sha256"]
    result = [plan["sha256"]]
    for source in plan.get("lineage",{}).get("source_plans",[]):
        if any((item["dataset"],item["split"],item["id"],item["record_sha256"]) ==
               (dataset,split,qid,digest) for item in source["retained"]):
            result.append(source["sha256"])
    return list(dict.fromkeys(result))


def load_sample_plan(path: str | Path, *, root: str | Path | None = None) -> dict:
    """Validate a frozen plan; do not rescan subsequently growing run history."""
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(plan, dict) or plan.get("schema_version") not in {SCHEMA_VERSION, 2}:
        raise ValueError("Unsupported sample plan schema")
    payload = {key: value for key, value in plan.items() if key not in {"sha256", "plan_id"}}
    digest = _hash(payload)
    if plan.get("sha256") != digest or plan.get("plan_id") != "sample_" + digest[:16]:
        raise ValueError("Sample plan hash/ID mismatch")
    version = plan["schema_version"]
    if plan.get("scope") != {"primary_retrieval_backend": "web", "methods": list(EXTENDED_METHODS if version == 2 else METHODS),
                             "same_ids_for_every_method": True,
                             "pool_analysis": "Separate analysis on selected questions with provided documents; keep gold_support_only distinct."}:
        raise ValueError("Unsupported sample plan method/backend scope")
    inventory = _Inventory(root)
    if plan.get("catalog_sha256") != _file_hash(inventory.root / "catalog.json"):
        raise ValueError("Sample plan benchmark catalog hash mismatch")
    forbidden = {tuple(key) for key in (plan["history"]["seen"] if version == 1 else []) + plan["history"]["explicit_exclusions"]}
    if version == 2:
        safety = plan["safety_review"]
        if safety.get("status") != "approved" or not safety.get("file"):
            raise ValueError("Extended sample is not content-approved for inference")
        reviewed = resolve_provenance_path(safety["file"], expected_sha256=safety["file_sha256"])
        review = json.loads(reviewed.read_text(encoding="utf-8"))
        if (review.get("schema_version") != 1 or review.get("status") != "approved"
                or review.get("catalog_sha256") != plan["catalog_sha256"]):
            raise ValueError("Safety review does not approve this benchmark catalog")
        approvals = {(q["dataset"],q["split"],q["id"]):q["record_sha256"] for q in review["approved"]}
        denied = {(q["dataset"],q["split"],q["id"]) for q in review.get("rejected", [])}
        if len(approvals) != len(review["approved"]) or approvals.keys() & denied:
            raise ValueError("Safety review has duplicate or contradictory approvals")
    groups = set()
    for entry in plan["benchmarks"]:
        group = entry["dataset"], entry["split"]
        if group in groups:
            raise ValueError("Duplicate sample plan benchmark/split")
        groups.add(group)
        descriptor = inventory.catalog[group[0]]["splits"][group[1]]
        ids = entry["ids"]
        if entry["file_sha256"] != descriptor["sha256"] or entry["file"] != descriptor["file"]:
            raise ValueError("Sample plan benchmark file mismatch")
        if len(ids) != len(set(ids)) or len(ids) != entry["selected_count"] or len(ids) != len(entry["questions"]):
            raise ValueError("Sample plan duplicate IDs/count mismatch")
        if entry["shortfall"] != entry["requested_quota"] - len(ids):
            raise ValueError("Sample plan quota mismatch")
        flattened = [qid for stratum in entry["strata"] for qid in stratum["ids"]]
        if sorted(flattened) != sorted(ids) or any(len(s["ids"]) != s["quota"] for s in entry["strata"]):
            raise ValueError("Sample plan stratum allocation mismatch")
        for qid, item in zip(ids, entry["questions"]):
            key = (*group, qid)
            record = inventory.records.get(key)
            if record is None or key in forbidden or item["id"] != qid:
                raise ValueError(f"Invalid or excluded sample plan question: {key}")
            if item["record_sha256"] != _hash(record) or item["question_sha256"] != _question_hash(record["question"]):
                raise ValueError(f"Sample plan question hash mismatch: {key}")
            if version == 2 and approvals.get(key) != item["record_sha256"]:
                raise ValueError(f"Selected question lacks an exact safety approval: {key}")
    if version == 2:
        current = {(e["dataset"],e["split"],q["id"]):q["record_sha256"] for e in plan["benchmarks"] for q in e["questions"]}
        for source in plan["lineage"]["source_plans"]:
            old = load_sample_plan(resolve_provenance_path(source["file"]), root=root)
            if (old["plan_id"],old["sha256"]) != (source["plan_id"],source["sha256"]):
                raise ValueError("Source sample lineage identity mismatch")
            old_records = {(e["dataset"],e["split"],q["id"]):q["record_sha256"] for e in old["benchmarks"] for q in e["questions"]}
            for item in source["retained"]:
                key = item["dataset"],item["split"],item["id"]
                if old_records.get(key) != item["record_sha256"] or current.get(key) != item["record_sha256"]:
                    raise ValueError("Lineage attempts to reuse a different question/version")
    return plan


def plan_ids(plan: dict, dataset: str, split: str | None = None) -> list[str]:
    """Return a copy of this group's frozen IDs after ``load_sample_plan``."""
    entries = [entry for entry in plan["benchmarks"] if entry["dataset"].casefold() == dataset.casefold()
               and (split is None or entry["split"].casefold() == split.casefold())]
    if len(entries) != 1:
        raise ValueError(f"Plan has no unique group for {dataset}/{split or '*'}")
    return list(entries[0]["ids"])


def write_sample_plan(plan: dict, path: str | Path) -> None:
    """Create a new plan file exclusively; never overwrite an existing plan."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(plan, ensure_ascii=False, indent=2) + "\n")


def _assignments(values: list[str], *, numeric: bool = False) -> dict:
    result = {}
    for value in values:
        key, separator, raw = value.partition("=")
        if not separator or not key or key in result:
            raise ValueError(f"Expected unique NAME=VALUE assignment: {value}")
        result[key] = int(raw) if numeric else raw
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create", help="Freeze a new stratified selection without inference")
    create.add_argument("--out", required=True, type=Path)
    create.add_argument("--quota", type=int, default=10, help="Target questions per benchmark/split")
    create.add_argument("--seed", type=int, default=20261127)
    create.add_argument("--dataset", action="append", dest="datasets", help="Repeat to limit the catalog")
    create.add_argument("--split", action="append", default=[], help="DATASET=SPLIT override")
    create.add_argument("--quota-for", action="append", default=[], help="DATASET[:SPLIT]=N override")
    create.add_argument("--stratify", choices=["auto", "none", "subject", "difficulty"], default="auto")
    create.add_argument("--exclude-root", action="append", type=Path,
                        help="Exposure history root; default: tests/ including _runs/ and _probe/, excluding plans/batches/caches")
    create.add_argument("--exclude-id", action="append", default=[], help="DATASET:SPLIT:ID exclusion")
    create.add_argument("--include-seen", action="store_true", help="Explicitly disable historical exclusion")
    create.add_argument("--allow-shortfall", action="store_true", help="Record deficits instead of rejecting an insufficient pool")
    create.add_argument("--allow-invalid-history", action="store_true", help="Record unreadable legacy artifacts as warnings")
    create.add_argument("--root", type=Path, help="Benchmark catalog root")
    extend = commands.add_parser("extend", help="Freeze a reviewed five-method extension of an existing cohort")
    extend.add_argument("--parent-plan", type=Path, required=True)
    extend.add_argument("--safety-review", type=Path, required=True)
    extend.add_argument("--out", type=Path, required=True)
    extend.add_argument("--quota", type=int, default=40)
    extend.add_argument("--seed", type=int, default=20261201)
    extend.add_argument("--quota-for", action="append", default=[], help="DATASET=N override")
    extend.add_argument("--exclude-root", action="append", type=Path)
    extend.add_argument("--root", type=Path)
    for command in ("validate", "ids", "audit-history"):
        sub = commands.add_parser(command)
        sub.add_argument("plan", type=Path)
        sub.add_argument("--root", type=Path)
        if command == "ids":
            sub.add_argument("--dataset", required=True)
            sub.add_argument("--split")
    args = parser.parse_args(argv)
    try:
        if args.command == "create":
            plan = build_sample_plan(quota=args.quota, seed=args.seed, datasets=args.datasets,
                                     splits=_assignments(args.split), quotas=_assignments(args.quota_for, numeric=True),
                                     stratify=args.stratify, exclude_roots=args.exclude_root,
                                     exclude_seen=not args.include_seen, exclude_ids=args.exclude_id,
                                     allow_shortfall=args.allow_shortfall, allow_invalid_history=args.allow_invalid_history,
                                     root=args.root)
            write_sample_plan(plan, args.out)
        elif args.command == "extend":
            plan = build_extended_sample_plan(args.parent_plan, quota=args.quota, seed=args.seed,
                quotas=_assignments(args.quota_for, numeric=True), safety_review=args.safety_review,
                exclude_roots=args.exclude_root, root=args.root)
            snapshot_mutable_history(plan)
            write_sample_plan(plan,args.out)
        else:
            plan = load_sample_plan(args.plan, root=args.root)
        if args.command == "ids":
            print(" ".join(plan_ids(plan, args.dataset, args.split)))
        elif args.command == "audit-history":
            audit = audit_sample_provenance(plan)
            print(json.dumps({key: audit[key] for key in ("plan_id", "verified_count", "failures")}, indent=2))
            return int(bool(audit["failures"]))
        else:
            print(json.dumps({"plan_id": plan["plan_id"], "sha256": plan["sha256"],
                              "questions": sum(e["selected_count"] for e in plan["benchmarks"]),
                              "groups": len(plan["benchmarks"])}, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

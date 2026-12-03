"""One separate, prospectively registered Std-RAG measurement with no documents."""

from __future__ import annotations

import json
import math
import os
import re
import sys
import threading
from collections import defaultdict
from contextlib import ExitStack, closing
from pathlib import Path

from . import batch
from .archive_paths import is_archived, question_relative_path, resolve_artifact
from .config import EMPTY_DOCUMENTS_CONDITION as CONDITION, RunConfig
from .database import profile_fingerprint, settings_profile
from .records import atomic_write_text, utc_now, write_json

TERMINAL_CAMPAIGN = {"complete", "main_quota_complete", "exhausted", "manual_review_required", "stopped_no_progress"}
TERMINAL_BATCH = {"complete", "targeted_complete", "incomplete", "complete_with_import_warnings", "complete_with_index_warning"}
FINISHED_JOBS = {"finished", "failed", "recovered"}


class OriginalCampaignUnavailable(ValueError):
    """Original retrieval workers have not safely completed."""


class EmptyDocumentsConfig(RunConfig):
    """Distinguish the changed input while preserving historical profile hashes."""

    def public_dict(self):
        return {**super().public_dict(), "sensitivity_condition": CONDITION}


def _signed(value):
    return {**value, "sha256": batch._hash(value)}


def _read_signed(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if value.get("sha256") != batch._hash({key: item for key, item in value.items() if key != "sha256"}):
        raise ValueError("Sensitivity registration checksum mismatch.")
    return value


def _diagnose(path, frozen):
    from .empty_docs_eligibility import diagnose_empty_docs_eligibility
    return diagnose_empty_docs_eligibility(
        path, runs_root=frozen["storage"]["runs_root"], cache_root=frozen["run_settings"]["web_cache_dir"],
        expected_profile_sha256=frozen["profile_sha256"],
        expected_sample_plan_sha256=frozen["selection"]["sample_plan"]["sha256"],
    )


def _terminal(directory, frozen):
    from .complete_series import _journals, _main_plan
    from .evaluation import _campaign_journals

    if _main_plan(directory)["sha256"] != frozen["sha256"]:
        raise ValueError("The parent plan changed.")
    if not (directory / "campaign.json").is_file():
        raise OriginalCampaignUnavailable("The registered completion campaign has not terminated.")
    state = json.loads((directory / "campaign.json").read_text())
    _campaign_journals(directory, frozen, frozen["profile_sha256"])
    if state.get("status") not in TERMINAL_CAMPAIGN:
        raise OriginalCampaignUnavailable("Wait for the main and registered completion campaign to terminate.")
    for name in [directory.name, *(wave["series"] for wave in state["supplement_series"])]:
        status = json.loads((directory.parent / name / "status.json").read_text())
        if status.get("status") not in TERMINAL_BATCH or status.get("model_access_failures"):
            raise OriginalCampaignUnavailable("The original-profile series is active, interrupted or access-blocked.")
    if any(wave.get("status") != "finished" for wave in state["supplement_series"]):
        raise OriginalCampaignUnavailable("A registered repair wave has not terminated.")
    jobs = _journals(directory, state)
    if any(job.get("status") in {"planned", "running"} or batch._still_running(job) for job in jobs):
        raise OriginalCampaignUnavailable("An original-profile question worker is still active or unconfirmed.")
    return jobs, state


def _rows(connection, frozen):
    return batch._rows(connection, frozen["profile_sha256"], frozen["selection"]["sample_plan"]["sha256"],
                       frozen["selection"], frozen["settings_profile"])


def _config(frozen, slot):
    fields = {key: value for key, value in frozen["run_settings"].items() if key in RunConfig.__dataclass_fields__}
    cfg = EmptyDocumentsConfig(**fields)
    cfg.dataset, cfg.split, cfg.run_id = slot["dataset"], slot["split"], slot["run_id"]
    cfg.methods, cfg.force, cfg.dry_run = ("std_rag",), False, False
    if settings_profile(cfg) != {**frozen["settings_profile"], "sensitivity_condition": CONDITION}:
        raise ValueError("Empty documents must be the only profile difference.")
    return cfg


def _directory(frozen):
    # Even a relocated batch journal addresses the same reservation in the run archive.
    return Path(frozen["storage"]["runs_root"]).resolve().parent / "_sensitivities" / frozen["series"] / CONDITION


def _select(frozen, jobs, rows):
    indexed = batch._index_rows(rows)
    by_cell = defaultdict(list)
    for job in jobs:
        if "std_rag" in job["methods"]:
            by_cell[job["dataset"], job["split"], job["qid"]].append(job)
    slots = []
    runs_root = Path(frozen["storage"]["runs_root"])
    for group in frozen["selection"]["groups"]:
        for qid in group["ids"]:
            key = group["dataset"], group["split"], qid
            history = by_cell[key]
            if not history or "std_rag" in indexed.get(key, {}):
                continue
            main_attempts = set()
            for job in history:
                if job["journal_series"] != frozen["series"] or job.get("status") not in FINISHED_JOBS:
                    continue
                try:
                    path = resolve_artifact(job["manifest"], runs_root)
                except FileNotFoundError:
                    continue
                data = json.loads(path.read_text())
                if (not is_archived(path) and not data.get("partial") and data.get("finished_at")
                        and data.get("run_id") == job["run_id"] and "std_rag" in data.get("methods", {})):
                    main_attempts.add(job["run_id"])
            if len(main_attempts) < frozen["max_attempts_per_method"]:
                continue
            latest = history[-1]
            if latest.get("status") not in FINISHED_JOBS:
                continue
            try:
                source = resolve_artifact(latest["manifest"], runs_root)
            except FileNotFoundError:
                continue
            proof = _diagnose(source, frozen)
            if not proof.get("eligible"):
                continue
            if ((proof["dataset"], proof["split"], proof["qid"], proof["run_id"], proof["method"])
                    != (*key, latest["run_id"], "std_rag") or proof["record_sha256"] != group["record_sha256"][qid]):
                raise ValueError("Diagnostic identity differs from its Std-RAG journal.")
            run_id = "std-empty-" + batch._hash([frozen["series"], frozen["sha256"], CONDITION, *key])[:32]
            slot = dict(dataset=key[0], split=key[1], qid=key[2], method="std_rag", run_id=run_id,
                        source_manifest=str(source), source_attempt_uid=proof["source_attempt_uid"],
                        eligibility_uid=proof["eligibility_uid"], eligibility=proof)
            slot["profile_sha256"] = profile_fingerprint(_config(frozen, slot))
            slots.append(slot)
    return slots


def validate_registration(args, cfg, record, sample):
    """Check a reserved cell before constructing the client or creating run artifacts."""
    from .complete_series import _main_plan
    from .data import record_fingerprint

    path = Path(args.sensitivity_registration).resolve()
    plan = _read_signed(path)
    if (plan.get("condition") != CONDITION or not args.plan_member or not args.sample_plan or not args.defer_index
            or cfg.methods != ("std_rag",) or cfg.force or cfg.dry_run):
        raise ValueError("Empty-document sensitivity requires its registered single plan member and deferred index.")
    parent = Path(plan["parent_plan_file"]).parent
    frozen = _main_plan(parent)
    if (path != _directory(frozen) / "plan.json" or Path(cfg.out_root).resolve() != Path(frozen["storage"]["runs_root"]).resolve()
            or frozen["sha256"] != plan["parent_plan_sha256"] or frozen["profile_sha256"] != plan["source_profile_sha256"]
            or frozen["selection"]["sample_plan"] != plan["sample_plan"] or sample["sha256"] != plan["sample_plan"]["sha256"]
            or Path(args.sample_plan).resolve() != Path(plan["sample_plan"]["file"]).resolve()):
        raise ValueError("Sensitivity parent, sample or storage mismatch.")
    matching = [slot for slot in plan["slots"] if (slot["dataset"], slot["split"], slot["qid"], slot["run_id"])
                == (record["dataset"], record["split"], record["id"], cfg.run_id)]
    if len(matching) != 1:
        raise ValueError("This run is outside the registered sensitivity selection.")
    slot = matching[0]
    state = json.loads((path.parent / "status.json").read_text())
    if (state["plan_sha256"] != plan["sha256"] or state["cells"][slot["run_id"]]["status"] != "dispatching"
            or profile_fingerprint(cfg) != slot["profile_sha256"] or record_fingerprint(record) != slot["eligibility"]["record_sha256"]):
        raise ValueError("Sensitivity reservation, profile or record mismatch.")
    proof = _diagnose(slot["source_manifest"], frozen)
    if not proof["eligible"] or proof["eligibility_uid"] != slot["eligibility_uid"]:
        raise ValueError("The frozen source evidence changed before dispatch.")
    return {"condition": CONDITION, "registration_file": str(path), "registration_sha256": plan["sha256"],
            "parent_series": plan["parent_series"], "parent_plan_sha256": plan["parent_plan_sha256"],
            "source_profile_sha256": plan["source_profile_sha256"], "source_attempt_uid": slot["source_attempt_uid"],
            "eligibility_uid": slot["eligibility_uid"], "documents": [], "search_performed": False,
            "counts_towards_main_quota": False, "counts_towards_primary_scores": False}


def _command(plan_path, frozen, slot):
    cfg = _config(frozen, slot)
    return [sys.executable, "-m", "experiments.search_o1_api", "run", "--sample-plan", frozen["selection"]["sample_plan"]["file"],
            "--plan-member", "--dataset", slot["dataset"], "--split", slot["split"], "--ids", slot["qid"],
            "--methods", "std_rag", "--run-id", slot["run_id"], "--out-root", frozen["storage"]["runs_root"],
            "--benchmarks-root", cfg.benchmarks_root, "--defer-index", "--std-rag-empty-documents",
            "--sensitivity-registration", str(plan_path), *batch._run_arguments(cfg)]


def _preflight(cfg):
    from .runner import _load_tokenizer
    if not os.environ.get(cfg.api_key_env):
        raise RuntimeError(f"{cfg.api_key_env} is not set.")
    _load_tokenizer(cfg)


def _publish(directory, plan, state, connection):
    from .evaluation import _role_usage
    rows = []
    for slot in plan["slots"]:
        status = state["cells"][slot["run_id"]]
        saved = connection.execute(
            "SELECT b.attempt_uid,b.status,b.outcome,b.answer,b.input_tokens,b.output_tokens,b.usage_status,b.scores "
            "FROM benchmark_results b JOIN runs r ON r.id=b.run_uid WHERE b.run_id=? AND b.dataset=? AND b.split=? "
            "AND b.qid=? AND b.method='std_rag' AND b.profile_sha256=? AND b.origin='manifest' "
            "AND json_extract(r.manifest_json,'$.sensitivity.registration_sha256')=? "
            "AND json_extract(r.manifest_json,'$.sensitivity.eligibility_uid')=? AND r.finished_at IS NOT NULL "
            "AND COALESCE(json_extract(r.manifest_json,'$.partial'),0)=0",
            (slot["run_id"], slot["dataset"], slot["split"], slot["qid"], slot["profile_sha256"],
             plan["sha256"], slot["eligibility_uid"])).fetchone()
        item = {key: slot[key] for key in ("dataset", "split", "qid", "run_id", "profile_sha256", "source_attempt_uid", "eligibility_uid")}
        item.update(dispatch_status=status["status"], condition=CONDITION, counts_towards_primary_scores=False,
                    result=dict(saved) if saved else None)
        if saved:
            roles = _role_usage(connection, attempt_id=saved["attempt_uid"]).get(saved["attempt_uid"], {})
            complete = bool(roles) and all(part["calls"] == part["provider_input_known_calls"] == part["provider_output_known_calls"]
                                           and part["estimated_calls"] == 0 for part in roles.values())
            item["result"]["provider_usage_complete"] = complete
            if not complete:
                item["result"].update(input_tokens=None, output_tokens=None)
            item["result"]["scores"] = json.loads(saved["scores"])
        rows.append(item)
    report = {"schema_version": 1, "kind": "separate_empty_document_sensitivity", "condition": CONDITION,
              "registration_sha256": plan["sha256"], "parent_series": plan["parent_series"], "status": state["status"], "rows": rows,
              "interpretation": "D=[] in the unchanged Std-RAG prompt builder. Separate from main-series accuracy, token averages and quota. "
                                "Selection requires missing valid answers after ordinary retrieval attempts. Missing provider usage is unknown."}
    write_json(directory / "results.json", report)
    lines = ["# Separate Std-RAG empty-document sensitivity", "", report["interpretation"], "",
             "| Benchmark / question | Dispatch | Outcome | Raw score | Provider input / output |", "|---|---|---|---|---:|"]
    for row in rows:
        result = row["result"] or {}
        usage = " / ".join(str(result[k]) if result.get(k) is not None else "—" for k in ("input_tokens", "output_tokens"))
        lines.append(f"| {row['dataset']} / {row['qid']} | {row['dispatch_status']} | {result.get('outcome', '—')} | "
                     f"{json.dumps((result.get('scores') or {}).get('raw'))} | {usage} |")
    atomic_write_text(directory / "results.md", "\n".join(lines) + "\n")


def _registered_manifest(path, slot, plan):
    saved = json.loads(path.read_text())
    provenance = saved.get("sensitivity") or {}
    return (not saved.get("partial") and bool(saved.get("finished_at")) and "std_rag" in saved.get("methods", {})
            and saved.get("run_id") == slot["run_id"] and profile_fingerprint(saved["config"]) == slot["profile_sha256"]
            and provenance.get("registration_sha256") == plan["sha256"]
            and provenance.get("eligibility_uid") == slot["eligibility_uid"])


def run_sensitivity(args):
    from .complete_series import _lock, _main_plan
    from .database import connect_database, import_manifest, import_runs

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.series):
        raise ValueError("Invalid parent series.")
    if not math.isfinite(args.job_timeout) or args.job_timeout <= 0:
        raise ValueError("Job timeout must be positive.")
    parent = Path(args.batch_root).resolve() / args.series
    frozen = _main_plan(parent)
    if not frozen["selection"].get("sample_plan"):
        raise ValueError("Sensitivity requires a frozen sample.")
    directory = _directory(frozen)
    runs_root = Path(frozen["storage"]["runs_root"])
    plan_path, state_path = directory / "plan.json", directory / "status.json"
    with ExitStack() as locks:
        locks.enter_context(_lock(parent / "campaign.lock"))
        locks.enter_context(_lock(parent / "series.lock"))
        jobs, campaign = _terminal(parent, frozen)
        for wave in campaign["supplement_series"]:
            locks.enter_context(_lock(parent.parent / wave["series"] / "series.lock"))
        locks.enter_context(_lock(directory / "series.lock"))
        snapshot = locks.enter_context(closing(batch._snapshot(Path(frozen["storage"]["database"]), runs_root, force_disk=True)))
        if snapshot.import_report["skipped"]:
            raise ValueError("Cannot select from an ambiguous source import.")
        if plan_path.is_file():
            plan = _read_signed(plan_path)
            if (plan["parent_plan_sha256"], plan["source_profile_sha256"], plan["condition"]) != (frozen["sha256"], frozen["profile_sha256"], CONDITION):
                raise ValueError("Sensitivity selection belongs to another parent/profile.")
        else:
            plan = _signed({"schema_version": 1, "created_at": utc_now(), "condition": CONDITION,
                            "parent_series": args.series, "parent_plan_file": str(parent / "plan.json"),
                            "parent_plan_sha256": frozen["sha256"], "source_profile_sha256": frozen["profile_sha256"],
                            "sample_plan": frozen["selection"]["sample_plan"], "slots": _select(frozen, jobs, _rows(snapshot, frozen))})
        if args.plan_only:
            print(json.dumps({"plan_only": True, "condition": CONDITION, "registered": plan_path.is_file(), "eligible_cells": len(plan["slots"]),
                              "run_ids": [slot["run_id"] for slot in plan["slots"]]}))
            return 0
        if not plan_path.is_file():
            batch._atomic_json(plan_path, plan)
        state = json.loads(state_path.read_text()) if state_path.is_file() else {
            "plan_sha256": plan["sha256"], "status": "registered",
            "cells": {slot["run_id"]: {"run_id": slot["run_id"], "status": "registered"} for slot in plan["slots"]}}
        if state["plan_sha256"] != plan["sha256"]:
            raise ValueError("Sensitivity state belongs to another registration.")
        batch._atomic_json(state_path, state)
        preflight_done = False
        for slot in plan["slots"]:
            key = slot["dataset"], slot["split"], slot["qid"]
            item = state["cells"][slot["run_id"]]
            question_path = question_relative_path(*key)
            rel_path = question_path / slot["run_id"] / "manifest.json"
            manifest = runs_root / rel_path
            archived = runs_root / "_trash" / rel_path
            if item["status"] == "registered" and not manifest.parent.exists() and not archived.parent.exists():
                # Main and repair workers are locked. Refresh this cell for completed manual runs too.
                imports = import_runs(snapshot.connection, runs_root, manifest_paths=(runs_root / question_path).glob("*/manifest.json"))
                if imports["skipped"]:
                    raise ValueError("Source import became ambiguous.")
                proof = _diagnose(slot["source_manifest"], frozen)
                if "std_rag" in batch._index_rows(_rows(snapshot, frozen)).get(key, {}):
                    item["status"] = "skipped_valid_original_profile_answer"
                elif not proof["eligible"] or proof["eligibility_uid"] != slot["eligibility_uid"]:
                    item["status"] = "skipped_source_evidence_changed"
                else:
                    if not preflight_done:
                        _preflight(_config(frozen, slot))
                        preflight_done = True
                    item.update(status="dispatching", reserved_at=utc_now())
                    state["status"] = "running"
                    batch._atomic_json(state_path, state)  # Durable reservation before Popen.
                    try:
                        code = batch.launch_attempt(_command(plan_path, frozen, slot), item, state_path, state,
                                                    directory / "logs" / (slot["run_id"] + ".log"), args.job_timeout, threading.Event())
                        item.update(returncode=code, finished_at=utc_now())
                    except BaseException:
                        item["status"] = "manual_review_no_redispatch"
                        state["status"] = "interrupted"
                        batch._atomic_json(state_path, state)
                        _publish(directory, plan, state, snapshot)
                        raise
            if item["status"] in {"dispatching", "manual_review_no_redispatch"} and batch._still_running(item):
                raise ValueError("A sensitivity child is still active.")
            if archived.parent.exists():
                item["status"] = "archived_no_redispatch"
            elif manifest.is_file() and _registered_manifest(manifest, slot, plan):
                with closing(connect_database(frozen["storage"]["database"])) as live:
                    import_manifest(live, manifest, runs_root)
                import_manifest(snapshot.connection, manifest, runs_root)
                saved = json.loads(manifest.read_text())
                outcome = (saved["methods"]["std_rag"].get("evaluation") or {}).get("outcome")
                item["status"] = "finished" if outcome == "answered" else "finished_without_answer"
            elif manifest.parent.exists() or item["status"] not in {"skipped_valid_original_profile_answer", "skipped_source_evidence_changed"}:
                item["status"] = "manual_review_no_redispatch"
            batch._atomic_json(state_path, state)
            _publish(directory, plan, state, snapshot)
            if batch._model_access_failure(manifest.parent, ["std_rag"]):
                state["status"] = "blocked_model_access"
                break
        else:
            closed = {"finished", "skipped_valid_original_profile_answer", "skipped_source_evidence_changed"}
            state["status"] = "complete" if all(item["status"] in closed for item in state["cells"].values()) else "incomplete"
        batch._atomic_json(state_path, state)
        _publish(directory, plan, state, snapshot)
        print(f"{state['status']}: {directory / 'results.md'}")
        return 0 if state["status"] == "complete" else 2


def add_parser(sub):
    parser = sub.add_parser("std-rag-empty-sensitivity", help="Separate empty-document Std-RAG measurements after the original campaign.")
    parser.add_argument("--series", required=True)
    parser.add_argument("--batch-root", type=Path, default=batch.DEFAULT_BATCH_ROOT)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--job-timeout", type=float, default=3600)
    parser.set_defaults(func=run_sensitivity)
    return parser

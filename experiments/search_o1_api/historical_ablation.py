"""Backfill a named set of historical refined trials with a matched raw arm."""

import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import subprocess
import sys

from .archive_paths import question_relative_path, resolve_artifact
from .batch import _run_arguments
from .config import RunConfig
from .records import write_json


def _historical_config(manifest, item):
    saved = manifest["config"]
    defaults = RunConfig()
    if (saved.get("model", defaults.model) != defaults.model
            or saved.get("base_url", defaults.base_url) != defaults.base_url):
        raise ValueError("Unexpected model or provider in historical plan.")
    cfg = RunConfig(**{k: v for k, v in saved.items() if k in RunConfig.__dataclass_fields__})
    cfg.api_key_env, cfg.base_url = defaults.api_key_env, defaults.base_url
    cfg.tokenizer_path = None
    cfg.web_cache_dir = defaults.web_cache_dir
    cfg.timeout_s, cfg.max_retries = 600.0, 2
    cfg.dry_run = cfg.force = False
    cfg.dataset, cfg.split = item["dataset"], item["split"]
    return cfg


def _backfill_one(item, root, directory, statuses, max_attempts):
    source = resolve_artifact(item["source_path"], root)
    source = source.parent if source.name == "manifest.json" else source
    source.relative_to(root)
    cfg = _historical_config(json.loads((source / "manifest.json").read_bytes()), item)
    question = root / question_relative_path(cfg.dataset, cfg.split, item["qid"])
    name = item["run_id"]
    if not name.replace("_", "").isalnum():
        raise ValueError("Invalid run ID.")
    state = {"source": str(source.relative_to(root)), "raw": None, "status": "pending"}
    statuses[item["attempt_uid"]] = state
    journal = directory / "status.json"
    for number in range(1, max_attempts + 1):
        run_id = name if number == 1 else f"{name}_r{number}"
        target = question / run_id
        state["raw"] = str(target.relative_to(root))
        launched = not target.exists()
        if launched:
            state["status"] = "running"
            write_json(journal, statuses)
            command = [sys.executable, "-B", "-m", "experiments.search_o1_api", "run",
                       "--dataset", cfg.dataset, "--split", cfg.split, "--ids", item["qid"],
                       "--methods", "search_o1_raw", "--pair-with", str(source), "--run-id", run_id,
                       "--out-root", str(root), *_run_arguments(cfg)]
            log_path = directory / f"{run_id}-{item['attempt_uid'][:12]}.log"
            with log_path.open("ab") as log:
                code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
            if code and not (target / "manifest.json").is_file():
                state.update(status="setup_error", returncode=code)
                break
        manifest = target / "manifest.json"
        if not manifest.is_file():
            state["status"] = "incomplete"
            continue
        captured = json.loads(manifest.read_bytes())
        if resolve_artifact(captured["refined_baseline"], root) != source:
            raise ValueError(f"Existing raw trial has a different baseline: {target}")
        result = captured["methods"].get("search_o1_raw")
        if result is None:
            state["status"] = "incomplete"
            continue
        state["status"] = result["status"]
        if result.get("evaluation", {}).get("outcome") == "answered":
            state["status"] = "answered"
            break
        error = (result.get("error") or "").lower()
        if launched and any(reason in error for reason in ("authenticationerror", "permissiondeniederror",
                                                           "insufficient balance", "payment required")):
            state["status"] = "provider_blocked"
            write_json(journal, statuses)
            raise RuntimeError("The model provider rejected the request. Stopped the series.")
    write_json(journal, statuses)


def run(plan, runs_root, state_dir, *, execute, max_attempts):
    if not execute:
        return {"sources": len(plan["sources"]), "mode": "preview"}
    root = Path(runs_root).resolve()
    directory = Path(state_dir)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "series.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal = directory / "status.json"
        statuses = json.loads(journal.read_bytes()) if journal.is_file() else {}
        for item in plan["sources"]:
            _backfill_one(item, root, directory, statuses, max_attempts)
        return dict(Counter(statuses[item["attempt_uid"]]["status"] for item in plan["sources"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, default=Path("tests/_runs"))
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--max-attempts", type=int, default=2)
    args = parser.parse_args()
    if args.max_attempts < 1:
        parser.error("--max-attempts must be positive")
    status = run(json.loads(args.plan.read_bytes()), args.runs_root, args.state_dir,
                 execute=args.execute, max_attempts=args.max_attempts)
    print(json.dumps(status))
    return int(args.execute and set(status) != {"answered"})


if __name__ == "__main__":
    raise SystemExit(main())

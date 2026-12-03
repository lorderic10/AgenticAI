"""Explicit, relational snapshots of the official evaluator's selected grid.

No selection or quota rules live here. The monitor never invokes this writer.
Only small slot metadata are copied; attempts/calls remain in their existing
tables, including archived carry-ins. This optional schema leaves the run
importer's schema/version and source signatures unchanged.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .database import connect_database, import_runs
from .records import utc_now


GRID_SCHEMA_VERSION = 3

_METRIC = {"short_answer":"em", "multiple_choice":"choice_accuracy",
           "math":"math_equiv", "code_generation":"public_pass_at_1"}
_SCHEMA = """
CREATE TABLE IF NOT EXISTS series_grid_exports (
    series TEXT PRIMARY KEY, schema_version INTEGER NOT NULL,
    batch_plan_sha256 TEXT NOT NULL, profile_sha256 TEXT NOT NULL,
    sample_plan_sha256 TEXT, grid_sha256 TEXT NOT NULL, exported_at TEXT NOT NULL,
    evaluated_at TEXT NOT NULL, source_plan TEXT NOT NULL, source_plan_sha256 TEXT NOT NULL,
    slots INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS series_grid_slots (
    series TEXT NOT NULL REFERENCES series_grid_exports(series) ON DELETE CASCADE,
    benchmark TEXT NOT NULL, split TEXT NOT NULL, qid TEXT NOT NULL, method TEXT NOT NULL,
    question TEXT NOT NULL, task_type TEXT NOT NULL, metric TEXT NOT NULL,
    selected_attempt_uid TEXT REFERENCES method_attempts(id),
    original_attempt_uid TEXT REFERENCES method_attempts(id),
    selection_kind TEXT NOT NULL, source_kind TEXT, source_profile_sha256 TEXT,
    is_retry INTEGER NOT NULL, score REAL, raw_scores_json TEXT,
    returned_input_tokens INTEGER, returned_output_tokens INTEGER, returned_total_tokens INTEGER,
    provider_usage_complete INTEGER NOT NULL, estimated_usage_calls INTEGER,
    PRIMARY KEY (series,benchmark,split,qid,method)
);
CREATE VIEW IF NOT EXISTS benchmark_series_results AS
SELECT s.series,e.batch_plan_sha256,e.profile_sha256,e.sample_plan_sha256,e.grid_sha256,
       s.benchmark,s.benchmark AS dataset,s.split,s.qid,s.method,s.question,s.task_type,
       COALESCE(chosen.category,original.category) AS category,
       s.metric,s.score,s.raw_scores_json AS raw_scores,s.selection_kind,s.source_kind,
       s.source_profile_sha256,s.is_retry,
       s.selected_attempt_uid,s.original_attempt_uid,
       chosen.id AS id,chosen.id AS selected_attempt_id,original.id AS original_attempt_id,
       chosen.answer,chosen.think,chosen.status,chosen.outcome,chosen.model,
       CASE WHEN s.provider_usage_complete=1 AND s.estimated_usage_calls=0
            THEN s.returned_input_tokens END AS input_tokens,
       CASE WHEN s.provider_usage_complete=1 AND s.estimated_usage_calls=0
            THEN s.returned_output_tokens END AS output_tokens,
       CASE WHEN s.provider_usage_complete=1 AND s.estimated_usage_calls=0
            THEN s.returned_total_tokens END AS total_tokens,
       s.returned_input_tokens,s.returned_output_tokens,s.returned_total_tokens,
       s.provider_usage_complete,s.estimated_usage_calls,chosen.usage_status,
       chosen.run_id,chosen.source_path,chosen.archived,chosen.run_config,
       original.status AS original_status,original.outcome AS original_outcome,
       original.answer AS original_answer,original.scores AS original_scores,
       json_extract(original.scores, '$.raw.' || s.metric) AS original_score,
       original.input_tokens AS original_logged_input_tokens,
       original.output_tokens AS original_logged_output_tokens,
       original.usage_status AS original_usage_status,
       original.source_path AS original_source_path,
       COALESCE(chosen.ext_calls,'[]') AS ext_calls
FROM series_grid_slots s JOIN series_grid_exports e ON e.series=s.series
LEFT JOIN benchmark_results_all chosen ON chosen.attempt_uid=s.selected_attempt_uid
LEFT JOIN benchmark_results_all original ON original.attempt_uid=s.original_attempt_uid;
"""


def _json(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"))


def _hash(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _number(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)


def _prepare_grid(connection, report):
    if report.get("mode") != "batch_first_attempts" or "result_grid" not in report:
        raise ValueError("An official batch evaluation with a result grid is required.")
    series,plan,profile = report["batch_series"],report["batch_plan_sha256"],report["profile_sha256"]
    sources = report["sources"]
    plan_bytes = Path(sources["plan"]).read_bytes()
    frozen = json.loads(plan_bytes)
    if (hashlib.sha256(plan_bytes).hexdigest() != sources["plan_file_sha256"]
            or frozen["sha256"] != plan or frozen["series"] != series or frozen["profile_sha256"] != profile
            or frozen["selection"] != report["selection"]
            or _hash({key:frozen[key] for key in ("profile_sha256","selection","target_per_split","max_attempts_per_method")}) != plan):
        raise ValueError("The grid no longer matches its frozen source plan.")
    methods = report["methods"]
    expected = {(group["dataset"],group["split"],qid,method)
                for group in frozen["selection"]["groups"] for qid in group["ids"] for method in methods}
    expected_methods = frozen["selection"].get("methods") or ["direct","std_rag","agentic_rag","search_o1"]
    if not methods or methods != expected_methods or len(set(methods)) != len(methods) or not expected:
        raise ValueError("The official series frame is empty or ambiguous.")
    actual = [(row["dataset"],row["split"],row["qid"],row["method"]) for row in report["result_grid"]]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("The grid has missing, duplicated or foreign slots.")
    rows = []
    for cell,key in sorted(zip(report["result_grid"],actual),key=lambda pair:pair[1]):
        task = report["references"][cell["reference_key"]]["task_type"]
        available = bool(cell["final_available"])
        selected = cell.get("attempt_uid") if available else None
        original = cell.get("original_attempt_uid")
        if available and not selected:
            raise ValueError("A selected final answer has no indexed attempt UID.")
        for uid,is_selected in ((selected,True),(original,False)):
            if uid is None:
                continue
            found = connection.execute(
                "SELECT dataset,split,qid,method,question,task_type,profile_sha256,valid_final,answer,"
                "input_tokens,output_tokens,total_tokens,scores FROM benchmark_results_all WHERE attempt_uid=?",(uid,)).fetchone()
            if found is None:
                raise ValueError("A grid attempt is missing from the persistent index.")
            found = dict(found)
            source_profile = cell.get("source_profile_sha256") if is_selected else profile
            if (tuple(found[name] for name in ("dataset","split","qid","method")) != key
                    or found["question"] != cell["question"] or found["task_type"] != task
                    or found["profile_sha256"] != source_profile):
                raise ValueError("A grid attempt belongs to another question, method or profile.")
            if is_selected and (not found["valid_final"] or found["answer"] != cell["answer"]
                    or json.loads(found["scores"])["raw"] != cell["raw"]
                    or any(found[name] != cell.get(name) for name in ("input_tokens","output_tokens","total_tokens"))):
                raise ValueError("The selected grid result differs from the indexed attempt.")
            if not is_selected and json.loads(found["scores"])["raw"] != cell["original_raw"]:
                raise ValueError("The original grid score differs from the indexed attempt.")
        metric = _METRIC[task]
        score = cell["raw"].get(metric) if available else None
        rows.append((series,*key,cell["question"],task,metric,selected,original,
            cell["selection_kind"],cell.get("source_kind") if available else None,
            cell.get("source_profile_sha256") if available else None,int(cell["is_retry"]),
            score if _number(score) else None,_json(cell["raw"]) if available else None,
            *(cell.get(name) if available else None for name in ("input_tokens","output_tokens","total_tokens")),
            int(cell.get("provider_usage_complete") is True) if available else 0,
            cell.get("estimated_usage_calls") if available else None))
    digest = _hash({"series":series,"plan":plan,"profile":profile,"slots":rows})
    return series,plan,profile,frozen,sources,rows,digest


def export_result_grid(connection, report):
    """Atomically store one complete official grid after its sources were indexed.

    Re-exporting the same grid is a no-op. A series name cannot be rebound to
    another plan/profile. Missing/foreign/stale attempt references fail closed;
    no success filtering or retry selection is performed by this function.
    """
    connection.execute("SAVEPOINT series_grid_export")
    try:
        for statement in _SCHEMA.split(";"):
            if not statement.strip():continue
            if statement.strip().startswith("CREATE VIEW"):
                columns = {row[1] for row in connection.execute("PRAGMA table_info(benchmark_series_results)")}
                if columns and not {"id","category","original_score","original_logged_output_tokens"} <= columns:
                    # The slots and their hashes stay byte-for-byte unchanged.
                    # DDL is transactional, so readers never see a missing view.
                    connection.execute("DROP VIEW benchmark_series_results")
            connection.execute(statement)
        connection.execute("UPDATE series_grid_exports SET schema_version=? WHERE schema_version IN (1,2)", (GRID_SCHEMA_VERSION,))
        # Acquire the write lock before validating UID/score/token references.
        connection.execute("UPDATE series_grid_exports SET schema_version=schema_version WHERE 0")
        series,plan,profile,frozen,sources,rows,digest = _prepare_grid(connection,report)
        old = connection.execute("SELECT batch_plan_sha256,profile_sha256,grid_sha256 FROM series_grid_exports WHERE series=?",(series,)).fetchone()
        if old and (old[0],old[1]) != (plan,profile):
            raise ValueError("A series grid is already bound to another plan/profile.")
        changed = not old or old[2] != digest
        if changed:
            connection.execute("INSERT INTO series_grid_exports VALUES (?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(series) DO UPDATE SET grid_sha256=excluded.grid_sha256,exported_at=excluded.exported_at,"
                "evaluated_at=excluded.evaluated_at,source_plan=excluded.source_plan,source_plan_sha256=excluded.source_plan_sha256,slots=excluded.slots",
                (series,GRID_SCHEMA_VERSION,plan,profile,(frozen["selection"].get("sample_plan") or {}).get("sha256"),digest,
                 utc_now(),report["evaluated_at"],sources["plan"],sources["plan_file_sha256"],len(rows)))
            connection.execute("DELETE FROM series_grid_slots WHERE series=?",(series,))
            connection.executemany("INSERT INTO series_grid_slots VALUES ("+",".join("?" for _ in range(21))+")",rows)
        connection.execute("RELEASE series_grid_export")
    except Exception:
        connection.execute("ROLLBACK TO series_grid_export")
        connection.execute("RELEASE series_grid_export")
        raise
    return {"series":series,"batch_plan_sha256":plan,"grid_sha256":digest,"slots":len(rows),"changed":changed,
            "view":"benchmark_series_results","view_schema_version":GRID_SCHEMA_VERSION}


def persist_result_grid(report, *, database, runs_root):
    """Explicit write boundary: import saved artifacts, then export their official grid."""
    connection = connect_database(database)
    try:
        imported = import_runs(connection,runs_root)
        if imported["skipped"]:
            raise ValueError("Cannot export a grid after an incomplete source import.")
        return {**export_result_grid(connection,report),"database":str(Path(database).resolve())}
    finally:
        connection.close()

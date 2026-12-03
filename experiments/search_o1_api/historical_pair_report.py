"""Offline, actual-only comparison of named historical refined/raw replicates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from .ablation import compare_evidence, load_evidence
from .archive_paths import resolve_artifact
from .batch import _snapshot
from .database import settings_profile
from .evaluation import _role_usage
from .records import write_json, write_text
from .sample import resolve_provenance_path


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1_048_576), b""):
            digest.update(block)
    return digest.hexdigest()


def _pool_text(documents):
    return [(doc.get("title", ""), " ".join(str(doc.get("text") or doc.get("context") or " ".join(doc.get("sentences", []))).split()))
            for doc in documents]


def _pool(manifest_path, manifest, qid, verified_files):
    record = manifest_path.with_name("record.json")
    if record.is_file():
        value = json.loads(record.read_text())
        return value.get("documents", []), "record_snapshot", _sha(record)
    data = manifest.get("data") or {}
    if data.get("path") and data.get("sha256"):
        path = resolve_provenance_path(data["path"], expected_sha256=data["sha256"])
        if str(path) not in verified_files:
            verified_files[str(path)] = _sha(path)
        if verified_files[str(path)] != data["sha256"]:
            raise ValueError("Legacy pool source checksum mismatch")
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if str(row.get("id")) != qid:
                    continue
                context = (row.get("metadata") or {}).get("context", {})
                if isinstance(context, dict) and isinstance(context.get("title"), list):
                    docs = [{"title": title, "sentences": sentences}
                            for title, sentences in zip(context["title"], context["sentences"])]
                    return docs, "sha_verified_legacy_raw", data["sha256"]
    return None, "unavailable", None


def evidence_details(left, right):
    comparison = compare_evidence(left, right)
    a, b = load_evidence(left), load_evidence(right)
    same_text = len(a) == len(b) and all(
        [(d.get("title"), d.get("snippet"), d.get("context")) for d in x["documents"]] ==
        [(d.get("title"), d.get("snippet"), d.get("context")) for d in y["documents"]]
        for x, y in zip(a, b))
    same_urls = len(a) == len(b) and all([d.get("url") for d in x["documents"]] ==
                                                        [d.get("url") for d in y["documents"]] for x, y in zip(a, b))
    without_urls = lambda docs: [{k:v for k,v in doc.items() if k not in {"url", "site_name"}} for doc in docs]
    url_only = bool(a) and not same_urls and len(a) == len(b) and all(
        x["query"] == y["query"] and x["top_k"] == y["top_k"] and
        without_urls(x["documents"]) == without_urls(y["documents"]) for x, y in zip(a, b))
    comparison.update(document_text_identical=same_text if a or b else None,
                      document_urls_identical=same_urls if a or b else None, url_only_divergence=url_only)
    return comparison


def make_report(plan_path, journal_path, *, runs_root=Path("tests/_runs"), database=Path("tests/_db/benchmark_results.db")):
    plan_path, journal_path, root = Path(plan_path), Path(journal_path), Path(runs_root).resolve()
    plan_bytes, journal_bytes = plan_path.read_bytes(), journal_path.read_bytes()
    plan, journal = json.loads(plan_bytes), json.loads(journal_bytes)
    # Even this small paired subset shares the growing live archive; a stale
    # small central index must not make its fresh import grow in process RAM.
    conn = _snapshot(Path(database), root, force_disk=True)
    rows, verified_files = [], {}
    projection = ("id,attempt_uid,run_uid,run_id,dataset,split,qid,method,status,outcome,valid_final,answer,"
                  "profile_sha256,input_tokens,output_tokens,total_tokens,usage_status,source_path,config,scores")
    try:
        roles = _role_usage(conn)
        for source in plan["sources"]:
            uid = source["attempt_uid"]
            saved = conn.execute(f"SELECT {projection} FROM benchmark_results_all WHERE attempt_uid=?", (uid,)).fetchone()
            if saved is None:
                raise ValueError("Named historical refined attempt is missing")
            refined = dict(saved)
            key = source["dataset"], source["split"], source["qid"]
            if (refined["dataset"], refined["split"], refined["qid"]) != key or refined["method"] != "search_o1":
                raise ValueError("Historical source identity differs from its plan")
            left = resolve_artifact(source["source_path"], root)
            if resolve_artifact(refined["source_path"], root) != left:
                raise ValueError("Historical source path differs from its named attempt")
            raw_saved = conn.execute(f"SELECT {projection} FROM benchmark_results_all WHERE dataset=? AND split=? AND qid=? "
                "AND run_id=? AND method='search_o1_raw' AND origin='manifest'", (*key, source["run_id"])).fetchall()
            if len(raw_saved) > 1:
                raise ValueError("Ambiguous raw replicate")
            raw = dict(raw_saved[0]) if raw_saved else None
            state = journal.get(uid, {})
            row = {**{k: source[k] for k in ("dataset", "split", "qid")}, "source_attempt_uid":uid,
                "journal_status":state.get("status", "not_started"), "raw_run_id":source["run_id"],
                "refined":{}, "raw":None, "evidence":None, "flags":[], "actual_pair":raw is not None}
            for name, result in (("refined", refined), ("raw", raw)):
                if result is None:
                    continue
                usage = roles.get(result["attempt_uid"], {})
                row[name] = {k:result[k] for k in ("attempt_uid", "status", "outcome", "valid_final", "answer",
                    "profile_sha256", "input_tokens", "output_tokens", "total_tokens", "usage_status", "source_path")}
                row[name].update(scores=json.loads(result["scores"])["raw"], role_usage=usage,
                    completed_refiner_calls=(usage.get("refiner") or {}).get("completed_calls", 0),
                    provider_usage_complete=bool(usage) and all(part["calls"] == part["provider_input_known_calls"] ==
                        part["provider_output_known_calls"] == part["provider_total_known_calls"] for part in usage.values()),
                    estimated_usage_calls=sum(part["estimated_calls"] for part in usage.values()))
            if raw is not None:
                right = resolve_artifact(raw["source_path"], root)
                if state.get("raw") and resolve_artifact(state["raw"], root) != right.parent:
                    raise ValueError("Raw journal points to a different run")
                lm, rm = json.loads(left.read_text()), json.loads(right.read_text())
                lc, rc = settings_profile(json.loads(refined["config"])), settings_profile(json.loads(raw["config"]))
                row.update(backend=lc.get("retrieval_backend", "pool"), same_profile=refined["profile_sha256"] == raw["profile_sha256"],
                    setting_differences={k:{"refined":lc.get(k),"raw":rc.get(k)} for k in lc.keys() | rc.keys() if lc.get(k) != rc.get(k)})
                try:
                    lp, lsource, lhash = _pool(left, lm, key[2], verified_files)
                    rp, rsource, rhash = _pool(right, rm, key[2], verified_files)
                    same_pool = _pool_text(lp) == _pool_text(rp) if lp is not None and rp is not None else None
                    row["pool"] = {"text_identical":same_pool, "comparison":"ordered title and whitespace-normalized document text",
                                   "refined_source":lsource,"raw_source":rsource,"refined_source_sha256":lhash,"raw_source_sha256":rhash}
                    if same_pool is False:row["flags"].append("P")
                    if same_pool is None:row["flags"].append("P?")
                    comparison = evidence_details(left.parent / "search_o1", right.parent / "search_o1_raw")
                    row["evidence"] = comparison
                    if comparison["evidence_identical"] is True:row["flags"].append("E")
                    if any(not step["same_query"] for step in comparison["steps"]):row["flags"].append("Q")
                    if any(not step["same_top_k"] for step in comparison["steps"]):row["flags"].append("K")
                    if comparison["document_text_identical"] is False:row["flags"].append("D")
                    if comparison["document_urls_identical"] is False:row["flags"].append("U")
                    if not comparison["control_settings_identical"]:row["flags"].append("C")
                    if not comparison["initial_prompt_identical"]:row["flags"].append("I")
                    if not comparison["question_identity_identical"]:row["flags"].append("S")
                    if not comparison["refiner_intervention_verified"]:row["flags"].append("R")
                    if comparison["evidence_identical"] is None:row["flags"].append("N")
                except (OSError, ValueError, KeyError) as exc:
                    row["flags"].append("?")
                    row["evidence_error"] = {"type":type(exc).__name__}
                row["score_differences"] = {metric: row["refined"]["scores"][metric] - row["raw"]["scores"][metric]
                    if row["refined"]["scores"].get(metric) is not None and row["raw"]["scores"].get(metric) is not None else None
                    for metric in row["refined"]["scores"]}
                row["token_differences"] = {metric: row["refined"][metric] - row["raw"][metric]
                    if all(result.get(metric) is not None and result["usage_status"] == "recorded" and result["provider_usage_complete"] and not result["estimated_usage_calls"]
                           for result in (row["refined"],row["raw"])) else None
                    for metric in ("input_tokens", "output_tokens", "total_tokens")}
            rows.append(row)
    finally:
        conn.close()
    grouped = defaultdict(list)
    for row in rows:
        if not row["actual_pair"]:continue
        evidence = row.get("evidence") or {}
        cohort = "exact_evidence" if evidence.get("evidence_identical") else "url_only" if evidence.get("url_only_divergence") else "diverged_or_unverified"
        grouped[row["dataset"],row.get("backend"),cohort].append(row)
    summaries = []
    for (dataset, backend, cohort), items in sorted(grouped.items()):
        def summarize(key):
            metrics = set().union(*(row.get(key,{}) for row in items))
            return {metric:{"n":len(values := [row[key][metric] for row in items if row.get(key,{}).get(metric) is not None]),
                            "mean_refined_minus_raw":mean(values) if values else None,"bootstrap_95":None} for metric in sorted(metrics)}
        summaries.append({"dataset":dataset,"backend":backend,"evidence_cohort":cohort,"pairs":len(items),
            "distinct_questions":len({(row["split"],row["qid"]) for row in items}),
            "scores":summarize("score_differences"),"tokens":summarize("token_differences"),
            "mixed_profile_pairs":sum(not row["same_profile"] for row in items),
            "completed_refiner_questions":sum(bool(row["refined"]["completed_refiner_calls"]) for row in items),
            "verified_controlled_pairs":sum(bool((row.get("evidence") or {}).get("eligible_controlled_pair")) for row in items)})
    return {"created_at":datetime.now(timezone.utc).isoformat(),"scope":plan["scope"],"pairs":rows,"cohorts":summaries,
        "planned_pairs":len(rows),"actual_pairs":sum(row["actual_pair"] for row in rows),
        "journal_statuses":dict(Counter(row["journal_status"] for row in rows)),
        "sources":{"plan":str(plan_path),"plan_sha256":hashlib.sha256(plan_bytes).hexdigest(),
                   "journal":str(journal_path),"journal_sha256":hashlib.sha256(journal_bytes).hexdigest()},
        "flag_legend":{"E":"Exact captured evidence sequence","Q":"Query/step divergence","K":"top-k/step divergence",
            "D":"Retrieved document text differs","U":"Retrieved URL payload differs","P":"Pool text differs","P?":"Pool not verified",
            "C":"Controls differ or unknown","I":"Initial prompt differs or unknown","S":"Question identity differs or unknown",
            "R":"Refiner intervention not verified","N":"No search steps","?":"Evidence/source check unavailable"},
        "limitations":["Scores, answers and tokens are taken only from actual recorded attempts; unfinished raw jobs are not assigned outcomes or zero usage.",
            "Means are descriptive replicate means; repeated question IDs are counted separately and no confidence intervals are reported for these retrospective small cohorts.",
            "The historical baselines were selected for having valid final answers; these are descriptive paired replications, not an unbiased benchmark or a causal estimate.",
            "Equal pool text or data provenance does not establish equal retrieved steps, URLs, prompts or reasoning branches.",
            "Token differences require complete non-estimated logged usage; all other observed totals remain labelled in the individual rows."]}


def write_report(report, output):
    output = Path(output)
    write_json(output, report)
    text = ["# Historical refined/raw pairs", "",f"{report['actual_pairs']} actual pairs / {report['planned_pairs']} planned.", "",
            " · ".join(f"{key}: {value}" for key,value in report["flag_legend"].items()), "",
            "| Question | Refined score | Raw score | Refined input/output | Raw input/output | Flags | Raw status |",
            "|---|---|---|---:|---:|---|---|"]
    buf = io.StringIO(newline="")
    fields = ["dataset","split","qid","source_attempt_uid","raw_run_id","refined_answer","raw_answer","refined_scores","raw_scores",
              "refined_input","refined_output","raw_input","raw_output","refined_usage_status","raw_usage_status",
              "refined_profile","raw_profile","flags","raw_status","pool_text_identical","evidence_identical","url_only_divergence"]
    csv_writer = csv.DictWriter(buf, fieldnames=fields)
    csv_writer.writeheader()
    for row in report["pairs"]:
        left, right = row["refined"], row.get("raw") or {}
        number = lambda value: str(value) if value is not None else "—"
        score = lambda value: ", ".join(f"{k}={v:g}" if v is not None else f"{k}=—" for k,v in value.items())
        flags = ",".join(row["flags"]) or "—"
        status = right.get("outcome") or row["journal_status"]
        text.append(f"| {row['dataset']}/{row['qid']} | {score(left['scores'])} | {score(right.get('scores',{})) or '—'} | "
                    f"{number(left['input_tokens'])}/{number(left['output_tokens'])} [{left['usage_status']}] | "
                    f"{number(right.get('input_tokens'))}/{number(right.get('output_tokens'))} [{right.get('usage_status', 'unavailable')}] | {flags} | {status} |")
        evidence = row.get("evidence") or {}
        csv_writer.writerow({**{key:row[key] for key in fields[:5]},"refined_answer":left["answer"],"raw_answer":right.get("answer"),
            "refined_scores":json.dumps(left["scores"]),"raw_scores":json.dumps(right.get("scores")),
            "refined_input":left["input_tokens"],"refined_output":left["output_tokens"],"raw_input":right.get("input_tokens"),"raw_output":right.get("output_tokens"),
            "refined_usage_status":left["usage_status"],"raw_usage_status":right.get("usage_status"),
            "refined_profile":left["profile_sha256"],"raw_profile":right.get("profile_sha256"),
            "flags":flags,"raw_status":status,"pool_text_identical":row.get("pool",{}).get("text_identical"),
            "evidence_identical":evidence.get("evidence_identical"),"url_only_divergence":evidence.get("url_only_divergence")})
    text += ["", "## Descriptive paired differences", "",
             "Refined minus Raw; score and token denominators are separate. Pool text equality is weaker than exact evidence equality.", "",
             "| Dataset / backend | Evidence cohort | Pairs / distinct questions | Score difference (n) | Input difference (n) | Output difference (n) | Verified controls + evidence |",
             "|---|---|---:|---|---:|---:|---:|"]
    def delta(value):
        return f"{value['mean_refined_minus_raw']:+.3f} ({value['n']})" if value["n"] else "— (0)"
    for row in report["cohorts"]:
        scores = ", ".join(f"{key} {delta(value)}" for key,value in row["scores"].items())
        text.append(f"| {row['dataset']} / {row['backend']} | {row['evidence_cohort']} | {row['pairs']} / {row['distinct_questions']} | {scores} | "
                    f"{delta(row['tokens']['input_tokens'])} | {delta(row['tokens']['output_tokens'])} | {row['verified_controlled_pairs']} |")
    text += ["", "## Limits", ""] + ["- " + value for value in report["limitations"]]
    write_text(output.with_suffix(".md"), "\n".join(text) + "\n")
    write_text(output.with_suffix(".csv"), buf.getvalue())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",type=Path,required=True)
    parser.add_argument("--journal",type=Path,required=True)
    parser.add_argument("--runs-root",type=Path,default=Path("tests/_runs"))
    parser.add_argument("--database",type=Path,default=Path("tests/_db/benchmark_results.db"))
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args(argv)
    report = make_report(args.plan,args.journal,runs_root=args.runs_root,database=args.database)
    write_report(report,args.out)
    print(f"{report['actual_pairs']}/{report['planned_pairs']} actual historical pairs: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Complete result grids and descriptive first-valid-answer comparisons.

Explicit historical carry-ins are selected evidence, not independent new
first attempts. Unknown token counts remain unknown throughout these reports.
"""

from __future__ import annotations

import csv
import io
import json
import math
from collections import Counter, defaultdict
from statistics import mean
from .retrieval_observations import unknown_web_observations


def _slot(row):
    return row["dataset"], row["split"], row["qid"], row["method"]


def _reference(record):
    if record["task_type"] == "code_generation":
        return {"type": "public_tests", "count": len(record.get("test_cases") or []),
                "fn_name": (record.get("metadata") or {}).get("fn_name")}
    return {"type": "gold_answers", "answers": record.get("gold_answers", []),
            "choices": record.get("choices", {})}


def _numbers(values):
    known = [value for value in values if value is not None]
    return {"n": len(known), "unknown": len(values) - len(known),
            "sum": sum(known) if known else None, "mean": mean(known) if known else None}


def score_token_coverage(rows, frame, methods):
    """Availability in selected grid answers; separate from first-attempt comparisons."""
    metric_for = {"code_generation":"public_pass_at_1", "math":"math_equiv",
                  "short_answer":"em", "multiple_choice":"choice_accuracy"}
    def numeric(value):
        return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)
    scored = measured = joint = missing_both = valid = 0
    with_transport_retry = unknown_transport = 0
    by_question = defaultdict(set)
    for row in rows:
        if not row.get("final_available"):
            continue
        valid += 1
        key = row["dataset"],row["split"],row["qid"]
        score = numeric(row["raw"].get(metric_for[frame[key]["task_type"]]))
        tokens = (row.get("usage_status") == "recorded" and row.get("provider_usage_complete") is True
                  and row.get("estimated_usage_calls") == 0
                  and all(numeric(row.get(name)) and row[name] >= 0 for name in ("input_tokens","output_tokens")))
        scored += score
        measured += tokens
        joint += score and tokens
        missing_both += not score and not tokens
        parts = [part for part in (row.get("role_usage") or {}).values()
                 if numeric(part.get("calls")) and part["calls"] > 0]
        with_transport_retry += any(numeric(part.get("transport_replays_reported")) and
                                    part["transport_replays_reported"] > 0 for part in parts)
        unknown_transport += not parts or any(
            not numeric(part.get("transport_attempt_metadata_calls")) or
            part["transport_attempt_metadata_calls"] < part["calls"] for part in parts)
        if score and tokens:
            by_question[key].add(row["method"])
    return {"valid_answers_with_primary_score":scored,
        "valid_answers_with_complete_provider_tokens":measured,
        "valid_answers_with_score_and_provider_tokens":joint,
        "valid_answers_missing_score":valid-scored,
        "valid_answers_missing_provider_tokens":valid-measured,
        "valid_answers_missing_both":missing_both,
        "valid_answers_with_reported_transport_retries":with_transport_retry,
        "valid_answers_with_unknown_transport_metadata":unknown_transport,
        "all_methods_score_and_provider_tokens_questions":sum(bool(methods) and set(methods) <= found for found in by_question.values())}


def matched_first_attempts(rows, frame, methods):
    """Compare every method on identical prospectively scored questions within each split."""
    metric_for = {"code_generation": "public_pass_at_1", "math": "math_equiv",
                  "short_answer": "em", "multiple_choice": "choice_accuracy"}
    by_id = defaultdict(dict)
    for row in rows:
        by_id[row["dataset"], row["split"], row["qid"]][row["method"]] = row
    result = {}
    for key, record in frame.items():
        dataset, split, qid = key
        metric = metric_for[record["task_type"]]
        group = result.setdefault((dataset, split), {
            "dataset": dataset, "split": split, "metric": metric, "planned": 0, "matched_ids": [],
            "methods": {method: {"score": 0.0, "input_tokens": 0, "output_tokens": 0} for method in methods}})
        group["planned"] += 1
        cells = by_id[key]
        if any(method not in cells for method in methods):
            continue
        if any(row.get("source_kind") != "batch_job" or row.get("supplement_wave")
               or row["raw"].get(metric) is None or row.get("usage_status") != "recorded"
               or not row.get("provider_usage_complete") or row.get("estimated_usage_calls")
               or row.get("input_tokens") is None or row.get("output_tokens") is None
               for row in (cells[method] for method in methods)):
            continue
        group["matched_ids"].append(qid)
        for method in methods:
            cell, totals = cells[method], group["methods"][method]
            totals["score"] += cell["raw"][metric]
            for name in ("input_tokens", "output_tokens"):
                totals[name] += cell[name]
    for group in result.values():
        n = len(group["matched_ids"])
        group["n"] = n
        for totals in group["methods"].values():
            for name, value in totals.items():
                totals[name] = value / n if n else None
    return list(result.values())


def matched_markdown(report):
    groups = report.get("matched_first_attempts", [])
    if not groups:
        return []
    methods = report["methods"]
    lines = ["", "## Accuracy and token use on matching questions", "",
             "Each cell shows the mean score (%) and mean input / output tokens per question. "
             "Within a split, every method uses the same question IDs and its original main-series attempt. "
             "A missing answer with measured usage contributes zero to accuracy. "
             "Questions with a missing grade or incomplete provider usage in any arm are excluded from this table.", "",
             "| Benchmark | Metric | Matched / planned | " + " | ".join(methods) + " |",
             "|---|---|---:|" + "---:|" * len(methods)]
    for group in groups:
        cells = []
        for method in methods:
            row = group["methods"][method]
            cells.append(f"{row['score']:.0%} · {row['input_tokens']:,.0f} / {row['output_tokens']:,.0f}" if group["n"] else "—")
        lines.append(f"| {group['dataset']} / {group['split']} | {group['metric']} | {group['n']} / {group['planned']} | "
                     + " | ".join(cells) + " |")
    return lines


def usage_summaries(rows, *, provider_only=False):
    groups = defaultdict(list)
    for row in rows:
        if provider_only:
            row = dict(row)
            usage = row.get("role_usage", {})
            for key in ("input_tokens", "output_tokens", "total_tokens"):
                known = [part["provider_" + key] for part in usage.values()
                         if part.get("provider_" + key.split("_")[0] + "_known_calls", 0) > 0
                         and part.get("provider_" + key) is not None]
                row[key] = sum(known) if known else None
            row["role_usage"] = {role:{**part, **{key:part.get("provider_" + key)
                                                  for key in ("input_tokens","output_tokens","total_tokens")}}
                                 for role, part in usage.items()}
        groups[row["dataset"], row["split"], row["method"]].append(row)
    result = []
    for (dataset, split, method), cells in sorted(groups.items()):
        parts = [part for row in cells for part in row.get("role_usage",{}).values()]
        replays = [part["transport_replays_reported"] for part in parts
                   if part["calls"] and part.get("transport_replays_reported") is not None]
        result.append({"dataset": dataset, "split": split, "method": method,
            "slots":len({row["qid"] for row in cells}), "entries":len(cells), "provider_only":provider_only,
            "answered": sum(row.get("final_available", row.get("valid_final", False)) for row in cells),
            "usage_sources": dict(Counter(row.get("usage_status", "unavailable") for row in cells)),
            "estimated_usage_attempts": sum(bool(row.get("estimated_usage_calls")) for row in cells),
            "completed_refiner_questions": sum(bool(row.get("completed_refiner_calls")) for row in cells),
            "attempted_refiner_questions": sum(bool(row.get("refiner_calls")) for row in cells),
            "logged_calls":sum(part["calls"] for row in cells for part in row.get("role_usage",{}).values()),
            "provider_input_known_calls":sum(part.get("provider_input_known_calls",0) for row in cells for part in row.get("role_usage",{}).values()),
            "provider_output_known_calls":sum(part.get("provider_output_known_calls",0) for row in cells for part in row.get("role_usage",{}).values()),
            "transport_replays_reported":sum(replays) if replays else None,
            "transport_metadata_unknown_calls":sum(part["calls"] - part.get("transport_attempt_metadata_calls",0) for part in parts),
            "totals": {key: _numbers([row.get(key) for row in cells])
                       for key in ("input_tokens", "output_tokens", "total_tokens")},
            "roles": {role: {key: _numbers([(row.get("role_usage", {}).get(role) or {}).get(key) for row in cells])
                             for key in ("input_tokens", "output_tokens", "total_tokens")}
                      for role in ("main", "refiner", "other")}})
    return result


def paired_search_raw(rows, *, view, profile, interval):
    """Search-o1 minus Raw, separated by actual source-profile provenance."""
    questions = defaultdict(dict)
    for row in rows:
        eligible = (row.get("final_available", False) if view == "selected_first_valid" else
                    row["outcome"] not in {"not_run", "dry_run", "not_applicable"})
        if row["method"] in {"search_o1", "search_o1_raw"} and eligible:
            questions[row["dataset"], row["split"], row["qid"]][row["method"]] = row
    grouped = defaultdict(list)
    for (dataset, split, qid), methods in questions.items():
        if len(methods) != 2:
            continue
        left, right = methods["search_o1"], methods["search_o1_raw"]
        lp, rp = left.get("source_profile_sha256"), right.get("source_profile_sha256")
        cohort = ("same_target_profile" if lp == rp == profile else
                  "same_historical_profile" if lp == rp else "mixed_profiles")
        grouped[dataset, split, cohort].append((qid, left, right))
    result = []
    for (dataset, split, cohort), pairs in sorted(grouped.items()):
        metrics = set().union(*(left["raw"] for _, left, _ in pairs))
        accuracy = {}
        for metric in sorted(metrics):
            deltas = [left["raw"][metric] - right["raw"][metric] for _, left, right in pairs
                      if left["raw"].get(metric) is not None and right["raw"].get(metric) is not None]
            accuracy[metric] = {"n": len(deltas), "mean_search_minus_raw": mean(deltas) if deltas else None,
                                "bootstrap_95": interval(deltas)}
        token_pairs = [(left, right) for _, left, right in pairs
                       if all(row.get("usage_status") == "recorded" and row.get("provider_usage_complete", True)
                              and not row.get("estimated_usage_calls") for row in (left, right))]
        tokens = {}
        for key in ("input_tokens", "output_tokens", "total_tokens"):
            deltas = [left[key] - right[key] for left, right in token_pairs
                      if left.get(key) is not None and right.get(key) is not None]
            tokens[key] = {"n": len(deltas), "mean_search_minus_raw": mean(deltas) if deltas else None,
                           "bootstrap_95": interval(deltas)}
        result.append({"view": view, "dataset": dataset, "split": split, "cohort": cohort,
            "pairs": len(pairs), "qids": [qid for qid, _, _ in pairs], "accuracy": accuracy, "tokens": tokens,
            "completed_refiner_questions": sum(bool(left.get("completed_refiner_calls")) for _, left, _ in pairs),
            "explicit_carry_in_pairs": sum(any(row.get("source_kind") == "explicit_carry_in" for row in (left, right))
                                            for _, left, right in pairs),
            "source_profile_pairs": [list(value) for value in sorted({
                (left.get("source_profile_sha256") or "unknown", right.get("source_profile_sha256") or "unknown")
                for _, left, right in pairs})]})
    return result


def build_result_views(*, frame, groups, methods, attempts, first_rows, profile, cfg,
                       empty_row, order_key, aggregate, interval):
    first = {_slot(row): row for row in first_rows}
    new_first, valid = {}, {}
    actual_web = defaultdict(list)
    counts, new_counts, source_counts, pending, source_first = Counter(), Counter(), Counter(), Counter(), {}
    for row in sorted(attempts, key=order_key):
        if row.get("attempt_uid"):
            actual_web[_slot(row)].append({"attempt_uid":row["attempt_uid"],"source_kind":row["source_kind"],
                "journal_series":row.get("journal_series"),"supplement_wave":row.get("supplement_wave"),
                "supplement_classification":row.get("supplement_classification"),
                "supplement_proof":row.get("supplement_proof"),
                "web_observations":row.get("web_observations",unknown_web_observations())})
        if not row.get("config_verified"):
            continue
        slot = _slot(row)
        counts[slot] += 1
        pending[slot] += row.get("journal_status") == "running" and row["outcome"] == "not_run"
        if row["source_kind"] != "explicit_carry_in":
            source_key = (*slot, row.get("source_profile_sha256"))
            source_counts[source_key] += 1
            source_first.setdefault(source_key, row.get("attempt_uid"))
            row["source_attempt_ordinal"] = source_counts[source_key]
            row["source_first_attempt_uid"] = source_first[source_key]
        if row["source_kind"] in {"batch_job", "batch_job_missing_artifact"} and row["outcome"] not in {"not_run", "dry_run", "not_applicable"}:
            new_counts[slot] += 1
            new_first.setdefault(slot, row)
        if row.get("valid_final") and row["outcome"] == "answered" and row.get("answer", "").strip():
            valid.setdefault(slot, row)
    new_rows, grid = [], []
    for group in groups:
        for qid in group["ids"]:
            key = group["dataset"], group["split"], qid
            record = frame[key]
            for method in methods:
                slot = (*key, method)
                original = first[slot]
                new_rows.append(new_first.get(slot) or empty_row(key, method))
                chosen = valid.get(slot)
                cell = dict(chosen or empty_row(key, method))
                available = chosen is not None
                carry = available and chosen["source_kind"] == "explicit_carry_in"
                original_id = original.get("attempt_uid") or original.get("attempt_id")
                retry = bool(available and not carry and original_id and
                             (chosen.get("attempt_uid") or chosen.get("attempt_id")) != original_id)
                cell.update(question=record["question"], choices=record.get("choices", {}),
                    reference=_reference(record), gold_answers=record.get("gold_answers", []),
                    reference_key="/".join(key),
                    final_available=available, selection_kind="explicit_carry_in" if carry else
                        "retry" if retry else "first_attempt" if available else "no_valid_answer",
                    is_retry=retry, original_attempt_uid=original.get("attempt_uid"),
                    original_attempt_id=original.get("attempt_id"),
                    source_is_retry=bool((cell.get("source_attempt_ordinal") or 0) > 1),
                    attempts_recorded=counts[slot], new_attempts_recorded=new_counts[slot],
                    pending_attempts=pending[slot],
                    original_status=original["status"], original_outcome=original["outcome"],
                    original_answer=original.get("answer", ""), original_raw=original["raw"],
                    web_observations=cell.get("web_observations",unknown_web_observations()),
                    original_web_observations=original.get("web_observations",unknown_web_observations()),
                    attempt_web_observations=actual_web[slot],
                    target_profile_sha256=profile, settings=profile, model=cfg["model"])
                grid.append(cell)
    valid_groups, valid_paired = aggregate(grid)
    new_groups, new_paired = aggregate(new_rows)
    page_omissions = Counter(
        row["web_observations"].get("returned_batch_with_omitted_page_hits") for row in grid
        if row["final_available"] and row["method"] in {"std_rag", "search_o1", "search_o1_raw"}
        and (row.get("source_settings") or {}).get("retrieval_backend", row.get("backend")) == "web"
    )
    observed = page_omissions[True] + page_omissions[False]
    references = {"/".join(key): {"question": record["question"], "choices": record.get("choices", {}),
                    "gold_answers": record.get("gold_answers", []), "task_type": record["task_type"],
                    **({"test_cases": record.get("test_cases", []),
                        "fn_name": (record.get("metadata") or {}).get("fn_name")}
                       if record["task_type"] == "code_generation" else {})} for key, record in frame.items()}
    return {"result_grid": grid, "references": references, "new_first_attempts": new_rows,
        "matched_first_attempts": matched_first_attempts(new_rows, frame, methods),
        "new_first_groups": new_groups, "new_first_paired": new_paired,
        "first_valid_groups": valid_groups, "first_valid_paired": valid_paired,
        "result_grid_coverage": {"slots": len(grid), "valid_answers": sum(row["final_available"] for row in grid),
            "explicit_carry_in": sum(row["selection_kind"] == "explicit_carry_in" for row in grid),
            "retry_answers": sum(row["is_retry"] for row in grid),
            "not_answered": sum(not row["final_available"] for row in grid),
            "selected_web_page_answers_with_observed_selection": observed,
            "selected_web_page_answers_with_omissions": page_omissions[True] if observed else None,
            "selected_web_page_answers_with_unknown_selection": page_omissions[None],
            **score_token_coverage(grid,frame,methods)},
        "token_summaries": {"primary_first_attempts": usage_summaries(first_rows),
                            "new_first_attempts": usage_summaries(new_rows),
                            "all_new_attempts":usage_summaries([row for row in attempts if row["source_kind"] in
                                {"batch_job","batch_job_missing_artifact"} and row["outcome"] not in
                                {"not_run","dry_run","not_applicable"}],provider_only=True),
                            "selected_first_valid": usage_summaries(grid)},
        "search_o1_vs_raw": paired_search_raw(new_rows, view="new_first_attempts", profile=profile, interval=interval) +
                            paired_search_raw(grid, view="selected_first_valid", profile=profile, interval=interval),
        "secondary_selection_rule": "First valid final answer per slot, including explicitly named historical carry-ins. "
            "This conditions on answer availability and retries; carry-ins were filtered retrospectively and are not new independent first attempts.",
        "token_rule": "Totals include all recorded main and refiner calls in the selected attempt; unknown values are never filled with zero. "
            "Role splits require call logs. Token comparisons require complete, non-estimated logged provider usage; manifest-only totals remain descriptive. "
            "all_new_attempts sums only observed provider usage, including failed attempts, missing final answers and retries. "
            "Verified returned calls from interrupted attempts contribute to all_new_attempts only as a lower bound. "
            "Whole-attempt totals remain unknown where calls or transport replays lack usage. "
            "Completed refiner use means a nonempty error-free refiner output was recorded."}


def grid_csv(report):
    """A complete, spreadsheet-readable companion; multiline answers stay quoted."""
    output = io.StringIO(newline="")
    fields = ["dataset", "split", "qid", "method", "question", "reference", "answer", "final_available",
              "reference_key", "selection_kind", "source_kind", "source_profile_sha256", "target_profile_sha256", "attempt_uid",
              "original_attempt_uid", "original_attempt_id", "original_status", "original_outcome", "is_retry", "source_attempt_ordinal",
              "source_first_attempt_uid", "source_is_retry", "attempts_recorded", "new_attempts_recorded", "pending_attempts",
              "journal_series","supplement_wave","supplement_classification","supplement_proof",
              "provider_usage_complete","estimated_usage_calls",
              "status", "outcome", "raw", "input_tokens", "output_tokens", "total_tokens", "usage_status",
              "main_input_tokens", "main_output_tokens", "refiner_input_tokens", "refiner_output_tokens",
              "refiner_calls", "completed_refiner_calls", "manifest"]
    web_fields = ("observability","event_search_policies","provider_attempt_search_policies","captured_content_search_policies",
        "provider_search_attempts_observed","provider_search_errors_observed","search_cache_hits_observed",
        "search_cache_misses_observed","search_cache_unknown_events","page_cache_hits_observed",
        "snippet_fallbacks_observed","content_policy_unknown_events","page_selection_policies","returned_batch_with_omitted_page_hits")
    fields += ["web_" + key for key in web_fields] + ["original_web_observations","attempt_web_observations"]
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for row in report.get("result_grid", []):
        entry = {key: row.get(key) for key in fields}
        for role in ("main", "refiner"):
            for key in ("input_tokens", "output_tokens"):
                entry[role + "_" + key] = (row.get("role_usage", {}).get(role) or {}).get(key)
        for key in ("reference", "raw", "supplement_proof"):
            entry[key] = json.dumps(row.get(key), ensure_ascii=False)
        metadata = row.get("web_observations",unknown_web_observations())
        for key in web_fields:
            value = metadata.get(key)
            entry["web_" + key] = json.dumps(value,ensure_ascii=False) if key.endswith("policies") else value
        for key in ("original_web_observations","attempt_web_observations"):
            entry[key] = json.dumps(row.get(key),ensure_ascii=False)
        writer.writerow(entry)
    return output.getvalue()


def extended_markdown(report):
    if "result_grid" not in report:
        return []
    coverage = report["result_grid_coverage"]
    lines = ["", "## Complete result grid", "",
        f"{coverage['slots']} planned slots; {coverage['valid_answers']} valid final answers, including "
        f"{coverage['explicit_carry_in']} explicit historical carry-ins and {coverage['retry_answers']} retry answers. "
        f"{coverage['not_answered']} slots have no valid final answer.", "",
        report["secondary_selection_rule"], "",
        "The JSON includes every question/reference/answer, the original attempt, source settings and role usage. "
        "Code references are the recorded public cases in `references`, linked by each cell's `reference_key`."]
    if "valid_answers_with_score_and_provider_tokens" in coverage:
        lines[5:5] = [
            f"Of {coverage['valid_answers']} valid grid answers, {coverage['valid_answers_with_score_and_provider_tokens']} have both a numeric primary score and complete, non-estimated provider input/output tokens; "
            f"missing score: {coverage['valid_answers_missing_score']}, missing tokens: {coverage['valid_answers_missing_provider_tokens']} "
            f"({coverage['valid_answers_missing_both']} missing both). "
            f"Questions meeting these requirements across all {len(report.get('methods', []))} methods: {coverage['all_methods_score_and_provider_tokens_questions']}.", ""]
    if "valid_answers_with_reported_transport_retries" in coverage:
        lines += ["",
            f"Among selected valid grid answers, {coverage['valid_answers_with_reported_transport_retries']} report a transport retry; "
            f"transport metadata are missing or incomplete for {coverage['valid_answers_with_unknown_transport_metadata']} "
            "(these counts may overlap). Provider input/output tokens measure the returned calls. "
            "Additional token use by transport replays is undetermined and is not added retrospectively."]
    if report.get("files", {}).get("result_grid_csv"):
        lines += ["", f"[Complete question/method grid (CSV)]({report['files']['result_grid_csv']})"]
    if report.get("web_observation_rule"):
        lines += ["", report["web_observation_rule"]]
    if "selected_web_page_answers_with_observed_selection" in coverage:
        known = coverage["selected_web_page_answers_with_observed_selection"]
        missing = coverage["selected_web_page_answers_with_unknown_selection"]
        affected = coverage["selected_web_page_answers_with_omissions"]
        count = (f"Among the {known} with recorded page selection, {affected} received a batch with inaccessible ranks omitted."
                 if known else "The number receiving a batch with inaccessible ranks omitted is unknown.")
        lines += ["", f"**Page selection for valid web Std-RAG, Search-o1 and Raw answers.** {count} "
                  f"Answers with unknown page selection total {missing}. Each selected answer counts once. "
                  "The method’s `retrieval_calls.jsonl` lists the returned and omitted ranks."]
    lines += ["", "## First valid answers (conditional, descriptive)", "",
        "| Dataset / split | Method | Valid answers / planned | Score (scored n) |",
        "|---|---|---:|---|"]
    for row in report["first_valid_groups"]:
        metrics = ", ".join(f"{key} {value['mean']:.3f} ({value['n']})" if value["n"] else f"{key} — (0)"
                            for key, value in row["raw"].items())
        lines.append(f"| {row['dataset']} / {row['split']} | {row['method']} | {row['outcomes'].get('answered', 0)} / {row['registered']} | {metrics} |")
    lines += ["", "## Token usage of selected first valid answers", "", report["token_rule"], "",
        "Means use the explicitly shown known-count denominator and may include partial observations, which are labelled in the source counts. "
        "The JSON also gives separate primary and new-series first-attempt token summaries.", "",
        "| Dataset / split | Method | Input mean (n) | Output mean (n) | Refiner questions | Usage sources |",
        "|---|---|---:|---:|---:|---|"]
    def number(value):
        return f"{value['mean']:.1f} ({value['n']})" if value["n"] else "— (0)"
    for row in report["token_summaries"]["selected_first_valid"]:
        lines.append(f"| {row['dataset']} / {row['split']} | {row['method']} | {number(row['totals']['input_tokens'])} | "
                     f"{number(row['totals']['output_tokens'])} | {row['completed_refiner_questions']} | "
                     + ", ".join(f"{key}: {value}" for key, value in sorted(row["usage_sources"].items())) + " |")
    lines += ["", "## All new attempts: observed provider usage", "",
        "Includes failures, missing final answers and retries across authorized campaign journals. "
        "Verified provider usage from returned calls includes partial logs of interrupted attempts. "
        "The sums are lower bounds whenever usage for later calls or transport replays is unknown.", "",
        "| Dataset / split | Method | Attempt entries | Input sum | Output sum | Provider input/output calls / logged calls | Extra transport attempts reported |",
        "|---|---|---:|---:|---:|---|---:|"]
    for row in report["token_summaries"]["all_new_attempts"]:
        total = lambda key: str(row["totals"][key]["sum"]) if row["totals"][key]["sum"] is not None else "unknown"
        lines.append(f"| {row['dataset']} / {row['split']} | {row['method']} | {row['entries']} | {total('input_tokens')} | "
                     f"{total('output_tokens')} | {row['provider_input_known_calls']}/{row['provider_output_known_calls']} / {row['logged_calls']} | "
                     f"{row['transport_replays_reported'] if row['transport_replays_reported'] is not None else 'unknown'} "
                     f"(metadata unknown for {row['transport_metadata_unknown_calls']} calls) |")
    partial_roles = [role for row in report.get("attempts", []) if row.get("usage_status") == "partial_observed_provider_usage"
                     for role in row["role_usage"].values()]
    if partial_roles:
        lines += ["", f"The table includes {sum(role['provider_input_tokens'] for role in partial_roles):,} input and "
                  f"{sum(role['provider_output_tokens'] for role in partial_roles):,} output tokens from verified responses "
                  "in interrupted attempts. Their full attempt costs remain unknown."]
    lines += ["", "## Search-o1 minus Raw: paired comparisons", "",
        "Primary pairs contain two attempted slots; secondary pairs require two valid final answers. Score and token denominators are separate. "
        "New-series first attempts and retrospectively selected first valid answers are separate views. "
        "Same-target, same-historical and mixed-profile cohorts are never pooled.", "",
        "| View | Dataset / split | Source cohort | Score difference (n) | Input difference (n) | Output difference (n) | Refiner questions |",
        "|---|---|---|---|---:|---:|---:|"]
    def delta(value):
        return f"{value['mean_search_minus_raw']:+.3f} ({value['n']})" if value["n"] else "— (0)"
    for row in report["search_o1_vs_raw"]:
        metrics = ", ".join(f"{key} {delta(value)}" for key, value in row["accuracy"].items())
        lines.append(f"| {row['view']} | {row['dataset']} / {row['split']} | {row['cohort']} | {metrics} | "
                     f"{delta(row['tokens']['input_tokens'])} | {delta(row['tokens']['output_tokens'])} | {row['completed_refiner_questions']} |")
    from .evidence_cohorts import cohort_markdown
    lines += cohort_markdown(report)
    return lines

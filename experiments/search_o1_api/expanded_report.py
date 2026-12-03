"""Publish the cumulative expanded frame, one first-attempt row per question and method."""

import argparse
import csv
import fcntl
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

from .batch import _hash
from .evaluation import METRICS
from .high_limit_report import publish as publish_delta
from .records import atomic_write_text, utc_now


def _index(rows):
    by_key = {}
    for row in rows:
        key = tuple(row[k] for k in ("dataset", "split", "qid", "method"))
        if key in by_key:
            raise ValueError(f"Duplicate primary row {key}")
        by_key[key] = row
    return by_key


def _state(score, outcome, other_valid, latest):
    if score is not None:
        return "graded"
    if outcome == "not_run":
        return "no_registered_first" if other_valid else "not_run"
    if outcome or latest in {"failed", "uncertain", "exhausted", "retry", "rate_limited", "auth"}:
        return "ungraded_or_technical"
    return "pending"


def _old(first, final, metric):
    outcome = first["outcome"]
    score = first["raw"][metric]
    measured = first.get("provider_usage_complete") and not first["estimated_usage_calls"]
    any_valid = final["final_available"]
    values = dict(first_outcome=outcome, first_status=_state(score, outcome, any_valid, None),
                  first_raw_score=score, first_valid=first["valid_final"], any_valid=any_valid,
                  valid_source=final["selection_kind"] if any_valid else None,
                  first_manifest=first["manifest"], source_prefix=None)
    for side in ("input", "output"):
        values["first_new_" + side] = values["first_logical_" + side] = first[side + "_tokens"] if measured else None
    return values


def _trial(row):
    score, outcome = row["first_raw_score"], row["first_status"]
    any_valid = row["valid_final_available"]
    ordinal = row["first_valid_attempt"]
    values = dict(first_outcome=outcome, first_status=_state(score, outcome, any_valid, row["latest_attempt_state"]),
                  first_raw_score=score, first_valid=outcome == "answered" and score is not None,
                  any_valid=any_valid, valid_source="first_attempt" if ordinal == 1 else "retry" if ordinal else None,
                  first_manifest=row["first_manifest"], source_prefix=row.get("source_run_id"))
    for basis in ("new", "logical"):
        for side in ("input", "output"):
            key = f"first_{basis}_{side}"
            values[key] = row[key + "_tokens"]
    return values


def _aggregate(frame, methods):
    questions = defaultdict(list)
    for row in frame:
        questions[row["dataset"], row["split"], row["qid"]].append(row)
    for key, group in questions.items():
        if len(group) != len(methods) or {r["method"] for r in group} != set(methods):
            raise ValueError(f"Method coverage inconsistent for {key}")
        common = all(r["first_raw_score"] is not None and
                     all(r[f"first_{basis}_{side}"] is not None for basis in ("new", "logical") for side in ("input", "output"))
                     for r in group)
        for row in group:
            row["matched_question"] = common


def _summaries(rows):
    benchmarks, comparison = defaultdict(list), defaultdict(list)
    for row in rows:
        benchmarks[row["dataset"]].append(row)
        comparison[row["protocol"], row["method"]].append(row)
    lines = ["| Benchmark | Fragen | Frage-Methoden-Paare | Bewertet im Erstversuch | Gültige Endantwort inkl. Nachholungen | Alle fünf vergleichbar (Fragen) |",
             "|---|---:|---:|---:|---:|---:|"]
    for dataset, group in [*benchmarks.items(), ("Gesamt", rows)]:
        def unique(group):
            return len({(r["dataset"], r["split"], r["qid"]) for r in group})
        lines.append(f"| {dataset} | {unique(group)} | {len(group)} | {sum(r['first_raw_score'] is not None for r in group)} | "
                     f"{sum(r['any_valid'] for r in group)} | {unique([r for r in group if r['matched_question']])} |")
    states = Counter(r["first_status"] for r in rows)
    lines.extend(["", f"Erstversuche mit Bewertung: {states['graded']}. Ohne Bewertung oder mit technischem Fehler: {states['ungraded_or_technical']}. "
                  f"Ausstehend oder ohne begonnenen Erstversuch: {states['pending'] + states['not_run']}. "
                  f"Historische Endantwort verfügbar, ohne neuen Erstversuch im ursprünglichen Rahmen: {states['no_registered_first']}.",
                  "", "## Erstversuche nach Protokoll und Methode", "",
                  "Die gemeinsamen Fragen haben für alle fünf Methoden eine Bewertung und vollständigen gemeldeten Tokenverbrauch. "
                  "Alle Durchschnittswerte beziehen sich auf dieselben Fragen innerhalb der jeweiligen Protokollgruppe.",
                  "", "| Protokoll | Methode | Richtig / alle bewerteten | Richtig / gemeinsam | Ø neue Input / Output | Ø logische Input / Output |",
                  "|---|---|---:|---:|---:|---:|"])
    for (protocol, method), group in comparison.items():
        graded = [r for r in group if r["first_raw_score"] is not None]
        matched = [r for r in group if r["matched_question"]]
        def score(rs):
            return f"{sum(r['first_raw_score'] for r in rs):g}/{len(rs)}" if rs else "–"
        def tokens(basis):
            return " / ".join(f"{sum(r[f'first_{basis}_{side}'] for r in matched)/len(matched):,.0f}".replace(",", ".")
                              for side in ("input", "output")) if matched else "–"
        lines.append(f"| {protocol} | {method} | {score(graded)} | {score(matched)} | {tokens('new')} | {tokens('logical')} |")
    return lines


def publish(directory: Path):
    directory = Path(directory).resolve()
    plan = json.loads((directory / "plan.json").read_bytes())
    tests = directory.parent.parent
    sample = json.loads(Path(plan["sample_plan"]).read_bytes())
    if (sample["sha256"] != plan["sample_plan_sha256"] or
            _hash({k:v for k,v in sample.items() if k not in {"sha256", "plan_id"}}) != sample["sha256"]):
        raise ValueError("Expanded sample checksum mismatch.")
    old_report = tests / "_evaluation" / (plan["source_series"] + ".json")
    high_dir = directory.parent / "seminar_highlimit_032k"
    high_plan = json.loads((high_dir / "plan.json").read_bytes())
    if high_plan["sha256"] != plan["livecodebench_reference_sha256"]:
        raise ValueError("Historical 32K series checksum mismatch.")
    old = json.loads(old_report.read_bytes())
    if (old["batch_plan_sha256"] != plan["source_plan_sha256"] or old["profile_sha256"] != plan["source_profile_sha256"]
            or list(old["methods"]) != list(plan["methods"])):
        raise ValueError("Original evaluation frame mismatch.")
    first, finals = _index(old["new_first_attempts"]), _index(old["result_grid"])
    samples = {(b["dataset"], b["split"], r["id"]):(r["selection_tier"], r["record_sha256"])
               for b in sample["benchmarks"] for r in b["questions"]}
    delta_tasks = _index(plan["slots"])
    new_keys = {(*q, m) for q,(tier, _) in samples.items() if tier != "parent" for m in plan["methods"]}
    old_keys = {(*q, m) for q,(tier, _) in samples.items() if tier == "parent" for m in plan["methods"]}
    if (old_keys != set(first) or old_keys != set(finals) or new_keys != set(delta_tasks) or
            any(samples[k[:3]][1] != t["record_sha256"] for k,t in delta_tasks.items())):
        raise ValueError("Original and added slots do not partition the expanded sample.")
    old_lcb = {k for k in old_keys if k[0] == "livecodebench"}
    expected_high = _index(t for t in high_plan["slots"] if t["dataset"] == "livecodebench")
    if set(expected_high) != old_lcb or any(samples[k[:3]][1] != t["record_sha256"] for k,t in expected_high.items()):
        raise ValueError("The previous 32K primary frame does not cover the original LiveCodeBench tasks.")

    with (directory / "coverage.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        high = _index(r for r in publish_delta(high_dir) if r["cohort"] == "primary" and r["dataset"] == "livecodebench")
        new = _index(r for r in publish_delta(directory) if r["cohort"] == "primary")
        frame = []
        for (dataset, split, qid), (tier, record_hash) in samples.items():
            for method in plan["methods"]:
                key = dataset, split, qid, method
                if tier != "parent":
                    task = delta_tasks[key]
                    metric = METRICS[task["task_type"]][0]
                    source, values = plan["series"], _trial(new[key])
                    protocol = "32K neue Fragen mit Segmentierung" if task.get("continue_at_provider_cap") else "16K neue Fragen"
                elif dataset == "livecodebench":
                    metric = "public_pass_at_1"
                    source, values = high_plan["series"], _trial(high[key])
                    protocol = "32K bestehende Codefragen"
                else:
                    # Per-benchmark primary metric in the original registered report.
                    metric = next(g["metric"] for g in old["matched_first_attempts"] if g["dataset"] == dataset and g["split"] == split)
                    source, values = plan["source_series"], _old(first[key], finals[key], metric)
                    protocol = "16K bestehende Fragen"
                if values["first_raw_score"] not in (0, 1, None):
                    raise ValueError(f"Expected a binary raw score for {key}")
                frame.append(dict(dataset=dataset,split=split,qid=qid,method=method,metric=metric,record_sha256=record_hash,
                                  tier=tier,source_series=source,protocol=protocol,**values))
        _aggregate(frame, plan["methods"])
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=frame[0])
        writer.writeheader()
        writer.writerows(frame)
        text = ["# Kumulative Stichprobe", "", f"{directory.name} · Stand {utc_now()} · 16K-Auswertung {old['evaluated_at']}",
                "", "Jede ausgewählte Frage und Methode hat eine Zeile. Die Erstbewertung stammt aus dem registrierten Methodenversuch. "
                "Eine durch das Modell unbeantwortete, bewertbare Frage zählt als falsch. Technische Ausfälle, fehlende Bewertungen und offene Versuche bleiben bei der Trefferquote unberücksichtigt.",
                "", "Die Spalte mit gültigen Endantworten umfasst auch spätere Versuche und ausdrücklich übernommene historische Ergebnisse. "
                "Sie beschreibt die Abdeckung. Diese Antworten ersetzen keine fehlende Erstbewertung.",
                "", "Bestehende LiveCodeBench-Fragen verwenden den ersten Versuch der primären 32K-Serie einschließlich registrierter Präfixfortsetzungen. "
                "Weitere Präfixvarianten und die gezielt ausgewählten 32K-Mathematikfragen zählen nicht zusätzlich. "
                "Neue LiveCodeBench-Fragen verwenden einen 32K-Hauptaufruf mit Fortsetzung im selben Schritt bei einer niedrigeren Providergrenze.",
                "", *_summaries(frame), "", "[Einzelergebnisse](coverage.csv) · [Laufstatus der zusätzlichen Fragen](progress.md)", ""]
        atomic_write_text(directory / "coverage.csv", buffer.getvalue())
        atomic_write_text(directory / "coverage.md", "\n".join(text))
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    publish(parser.parse_args().directory)

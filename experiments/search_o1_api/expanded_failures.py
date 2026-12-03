"""Publish an offline audit of first attempts and recoveries in the added n=60 sample."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import os
from pathlib import Path
from zoneinfo import ZoneInfo

from .batch import _hash
from .high_limit_report import _attempt, _calls, _read
from .records import atomic_write_text


PENDING = "Noch ohne bewertbares Ergebnis"
CORRECT = "Gültig und richtig"
WRONG = "Gültig und falsch"
UNGRADED = "Endantwort ohne numerische Bewertung"


def _cause(observation, method):
    """Classify a committed method result, using physical evidence for infrastructure and budgets."""
    if not observation["result"]:
        state = observation.get("state", "pending")
        if state not in {"pending", "running"}:
            return "Abbruch ohne veröffentlichtes Methodenergebnis", state
        return PENDING, state
    manifest = Path(observation["manifest"])
    data = _read(manifest)
    method_result = data["methods"][method]
    evaluation = method_result.get("evaluation") or {}
    outcome = evaluation.get("outcome")
    status = method_result["status"]
    if outcome == "answered":
        score = observation["score"]
        if score is None:
            grader = evaluation.get("code_tests") or {}
            return UNGRADED, grader.get("infrastructure_status") or grader.get("status") or "Bewertung fehlt"
        return (CORRECT if score == 1 else WRONG), ""
    method_dir = manifest.parent / method
    calls = _calls(method_dir / "calls.jsonl")
    if status == "length":
        main = [c for c in calls if c["role"] == "main"]
        if not main or main[-1]["response"].get("finish_reason") != "length":
            return "Längenstopp ohne vollständigen Aufrufbeleg", status
        last = main[-1]
        logical_turn = (last.get("extra") or {}).get("logical_turn", last["turn"])
        turn = [c for c in main if (c.get("extra") or {}).get("logical_turn", c["turn"]) == logical_turn]
        emitted = sum(c["tokens"].get("completion") or 0 for c in turn)
        effective = (last.get("extra") or {}).get("effective_max_tokens")
        physical = last["tokens"].get("completion")
        nominal = data["method_budgets"][method]["max_tokens_per_call"]
        rule = "Längenstopp am wirksamen Budget"
        if isinstance(effective, int) and isinstance(physical, int) and physical < effective:
            rule = "Provider stoppte vor dem angeforderten Limit"
        elif emitted >= nominal:
            rule = "Logisches Ausgabelimit erreicht"
        elif effective is None or physical is None:
            rule = "Längenstopp ohne vollständigen Aufrufbeleg"
        return rule, (f"Turn {logical_turn}, logisch {emitted} von nominell {nominal}; "
                      f"letztes Segment {physical} von angeforderten {effective} Tokens").replace(";", ",")
    kind = evaluation.get("error_type")
    if kind == "SearchError":
        events = _calls(method_dir / "retrieval_calls.jsonl")
        errors = [e for e in events if e.get("status") == "error"]
        provider = next((e for e in reversed(errors) if e.get("operation") == "search_provider_attempt"), {})
        diagnostics = provider.get("diagnostics") or {}
        final = next((e for e in reversed(errors) if e.get("operation") in {"search","search_snippets"}), {})
        reason = diagnostics.get("reason") or (final.get("error") or {}).get("reason") or "ohne Detail"
        http = diagnostics.get("http_statuses") or []
        if reason == "sdk_empty_or_unparsed_response":
            if http and set(http) == {200} and set(diagnostics.get("engine_result_counts") or []) == {0}:
                return "Yahoo HTTP 200 ohne auslesbare Treffer", "0 Suchtreffer im SDK"
            return "Yahoo ohne auslesbare Treffer", f"SDK-Fehler, HTTP {http or 'unbekannt'}"
        if diagnostics.get("retryable"):
            return "Temporärer Suchfehler", reason
        return "Sonstiger Suchfehler", reason
    if kind:
        if kind in {"BudgetExceeded", "ContextExceeded"}:
            return ("Gesamtbudget ausgeschöpft" if kind == "BudgetExceeded" else "Kontextfenster erschöpft"), kind
        last = next((c["response"] for c in reversed(calls) if c["response"].get("error_type")), {})
        events = last.get("transport_events") or []
        code = events[-1].get("http_status") if events else None
        if kind in {"APITimeoutError","APIConnectionError","TimeoutError","InternalServerError","RateLimitError"} or code in {408,409,429,500,502,503,504}:
            return "Temporärer Modell- oder Transportfehler", f"{kind}, HTTP {code}" if code else kind
        return "Sonstiger Ausführungsfehler", kind
    if status == "max_turns":
        return "Maximale Anzahl Modellschritte erreicht", status
    if outcome == "invalid_choice":
        return "Ungültige Antwortoption", status
    if outcome == "missing_answer":
        return "Keine extrahierbare Endantwort", status
    return (PENDING if not outcome else "Anderes Ergebnis"), outcome or status


def _link(path, base):
    return f'[Manifest]({os.path.relpath(path, base)})' if path and Path(path).is_file() else '–'


def publish(directory):
    directory = Path(directory).resolve()
    plan = _read(directory / "plan.json")
    if (plan.get("series") != "seminar_web_060" or
            plan.get("sha256") != _hash({k:v for k,v in plan.items() if k != "sha256"})):
        raise ValueError("Expected the frozen n=60 expansion plan.")
    seen = set()
    counts, retries, segments = Counter(), Counter(), Counter()
    details = []
    for task in plan["slots"]:
        journals = sorted((directory / "jobs" / task["id"]).glob("attempt-*/scheduler_attempt.json"))
        attempts = [_attempt(j.parent, task, plan, "primary", seen) for j in journals]
        estimates = [_cause(a, task["method"]) for a in attempts]
        first, note = estimates[0] if attempts else (PENDING, "noch nicht gestartet")
        last_available = next((c for a,(c,_) in reversed(list(zip(attempts,estimates))) if a["result"]),
                              estimates[-1][0] if estimates else PENDING)
        counts["erster",first]+=1
        counts["letzter",last_available]+=1
        if len(attempts)>1:
            retries["slots"]+=1
            retries["weitere_versuche"]+=len(attempts)-1
            if any(a["valid"] for a in attempts[1:]) and not attempts[0]["valid"]:
                retries["wiederhergestellt"]+=1
            if any(a["score"] is not None for a in attempts[1:]) and attempts[0]["score"] is None:
                retries["bewertbar"]+=1
        for a in attempts:
            if not a["manifest"]:
                continue
            calls = _calls(Path(a["manifest"]).parent/task["method"]/"calls.jsonl")
            turns = defaultdict(list)
            for c in calls:
                response = c["response"]
                if response.get("attempts",1)>1 and response.get("finish_reason"):
                    retries["interner_transport_erfolg"]+=1
                if c["role"] == "main":
                    turns[(c.get("extra") or {}).get("logical_turn",c["turn"])].append(c)
            for t in turns.values():
                segments["physisch_length"]+=sum(c["response"].get("finish_reason")=="length" for c in t)
                if len(t)>1:
                    segments["fortgesetzt"]+=1
                    if t[-1]["response"].get("finish_reason")=="stop":
                        segments["stop"]+=1
            segments["logisch_length"] += a["logical_main_length"]
        if first not in {CORRECT,WRONG,PENDING} or (first==PENDING and attempts and attempts[0]["state"] not in {"running","pending"}):
            first_manifest=attempts[0]["manifest"]
            details.append((task["dataset"], task["qid"], task["method"], first, note, len(attempts),
                            last_available, _link(first_manifest,directory)))
    now = datetime.now(ZoneInfo("Europe/Berlin"))
    progress = _read(directory/"progress.json")
    causes = sorted({cause for _,cause in counts})
    lines = ["# Ursachen der offenen und fehlerhaften Zusatzläufe", "",
             f"Stand {now:%d.%m.%Y um %H:%M} Uhr. Serie `{directory.name}` · {len(plan['slots'])} neue Frage-Methoden-Paare · Scheduler `{progress.get('status','pending')}`.",
             "",
             "Die erste Spalte zählt die Ergebnisse des ersten Versuchs. Die zweite verwendet den jüngsten Versuch mit veröffentlichtem Methodenergebnis. Laufende und ausstehende Aufgaben stehen bis dahin in der eigenen Zeile. Die Bewertung bezieht sich bei Code auf öffentliche Testfälle.",
             "", "| Ergebnis | Erstversuch | Zuletzt verfügbar |", "|---|---:|---:|",
             *(f"| {cause} | {counts['erster',cause]} | {counts['letzter',cause]} |" for cause in causes),
             "", "## Wiederholungen und Tokenlimits", "",
             f"- {retries['slots']} Frage-Methoden-Paare mit Wiederholungen, {retries['weitere_versuche']} zusätzliche Versuche. "
             f"Davon erreichten {retries['bewertbar']} nach einem unbewerteten Erstversuch eine Bewertung und "
             f"{retries['wiederhergestellt']} nach einem Versuch ohne gültige Endantwort eine gültige Endantwort.",
             f"- {retries['interner_transport_erfolg']} erfolgreiche Modellaufrufe meldeten mehrere interne Transportversuche.",
             f"- {segments['physisch_length']} physische Hauptaufrufe endeten mit `length`, {segments['logisch_length']} logische Hauptschritte endeten mit diesem Signal. "
             f"{segments['fortgesetzt']} Hauptschritte wurden innerhalb desselben Modells über einen weiteren API-Aufruf fortgesetzt. "
             f"Bei {segments['stop']} davon meldete das letzte Segment einen normalen Stopp. "
             "Eine Fortsetzung ist ein weiterer abrechenbarer Aufruf innerhalb desselben Versuchs.",
             "", "## Nachholbarkeit", "",
             "- Vorübergehende Modell- und Suchtransportfehler nach einer Wartezeit erneut versuchen. Falsch bewertete Endantworten beim Pass@1-Vergleich beibehalten.",
             "- Bei Yahoo-Antworten ohne auslesbare Treffer rechtfertigen später nachweisbare Treffer für dieselbe Abfrage oder ein überprüfter Parser-Fix einen erneuten Versuch. Geänderte Suchabfrage, anderer Suchdienst oder leere Dokumentliste ergeben eigene Bedingungen.",
             "- Ein vorzeitiger Providerstopp kann eine Fortsetzung mit dem bisherigen Text erlauben. Bei ausgeschöpftem logischem oder Kontextbudget erfordert zusätzliche Generierung eine geänderte Versuchsbedingung.",
             "", "## Belegte Einzelereignisse im Erstversuch", "",
             "| Benchmark | Frage | Methode | Ergebnis | Belegtes Detail | Versuche | Zuletzt verfügbar | Quelle |",
             "|---|---|---|---|---|---:|---|---|",
             *("| "+" | ".join(map(str,row))+" |" for row in details)]
    if not details:
        lines.append("| – | – | – | Bisher keine entsprechenden abgeschlossenen Erstversuche | – | – | – | – |")
    atomic_write_text(directory/"failures.md","\n".join(lines)+"\n")
    return counts


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    publish(parser.parse_args().directory)

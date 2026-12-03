"""Render cumulative paired first attempts from a coverage CSV or the saved aggregate.

From the repository root, refresh with
    python tex/tests/stichprobe_060.py --bericht tests/_batches/seminar_web_060/coverage.csv
Without an argument the saved aggregates suffice.
"""

import argparse
import csv
from collections import defaultdict
from datetime import datetime
import fcntl
import hashlib
import io
import json
from pathlib import Path
import tempfile
from zoneinfo import ZoneInfo

from diagramme import BENCHMARKS, INPUT, INK, METHODS, MUTED, OUTPUT, footnote, integer, matrix, percent
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator


HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE / "stichprobe_060.json"
OUTPUT_FILE = HERE / "stichprobe_060.pdf"
TOKEN_FIELDS = ("new_input", "new_output", "logical_input", "logical_output")
SOURCE_LIMITS = {
    "16K bestehende Fragen": ("parent", "seminar_web_040"),
    "16K neue Fragen": ("new_stratified", "seminar_web_060"),
    "32K bestehende Codefragen": ("parent", "seminar_highlimit_032k"),
    "32K neue Fragen mit Segmentierung": ("new_stratified", "seminar_web_060"),
}


def partition(dataset, protocol):
    if dataset != "livecodebench":
        if not protocol.startswith("16K"):
            raise ValueError(f"Unexpected protocol for {dataset}: {protocol}")
        return dataset
    return {"32K bestehende Codefragen": "lcb_parent",
            "32K neue Fragen mit Segmentierung": "lcb_new"}[protocol]


def empty_group():
    return {"planned": 0, "matched": 0,
            "methods": {m: {"correct": 0, **dict.fromkeys(TOKEN_FIELDS, 0)} for m in METHODS}}


def load_coverage(source):
    # The publisher replaces coverage.csv and its dated Markdown while holding this lock.
    with (source.parent / "coverage.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        raw = source.read_bytes()
        stamp_line = (source.parent / "coverage.md").read_text().splitlines()[2]
        plan = json.loads((source.parent / "plan.json").read_bytes())
    stamp = stamp_line.split(" · Stand ")[1].split(" · ")[0]
    if not datetime.fromisoformat(stamp).tzinfo or plan["methods"] != list(METHODS):
        raise ValueError("Unexpected coverage metadata or methods.")
    groups = {g: empty_group() for g in BENCHMARKS if g != "livecodebench"}
    groups.update(lcb_parent=empty_group(), lcb_new=empty_group())
    by_q = defaultdict(dict)
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8"))):
        key = row["dataset"], row["split"], row["qid"]
        if row["method"] in by_q[key] or row["method"] not in METHODS:
            raise ValueError(f"Duplicate or unknown method at {key}.")
        by_q[key][row["method"]] = row
    if len(by_q) != sum(plan["questions_per_benchmark"].values()):
        raise ValueError("Coverage CSV and registration have different question counts.")
    for (dataset, split, qid), by_method in by_q.items():
        rows = list(by_method.values())
        if set(by_method) != set(METHODS):
            raise ValueError(f"Missing methods for {dataset}/{split}/{qid}.")
        protocols = {r["protocol"] for r in rows}
        if len(protocols) != 1 or any((r["tier"], r["source_series"]) != SOURCE_LIMITS[r["protocol"]] for r in rows):
            raise ValueError("Methods for one question must belong to its registered condition.")
        group = groups[partition(dataset, protocols.pop())]
        group["planned"] += 1
        paired = all(r["first_raw_score"] != "" and all(r["first_" + k] != "" for k in TOKEN_FIELDS) for r in rows)
        if any(r["matched_question"] != str(paired) for r in rows):
            raise ValueError("Mathematical complete-case mask differs from the published mask.")
        if not paired:
            continue
        group["matched"] += 1
        for method, row in by_method.items():
            score = float(row["first_raw_score"])
            if score not in (0., 1.):
                raise ValueError("Non-binary first-attempt score.")
            values = group["methods"][method]
            values["correct"] += int(score)
            for k in TOKEN_FIELDS:
                n = int(row["first_" + k])
                if n < 0:
                    raise ValueError("Negative token count.")
                values[k] += n

    checks = {k: group["planned"] for k, group in groups.items() if not k.startswith("lcb_")}
    checks["livecodebench"] = groups["lcb_parent"]["planned"] + groups["lcb_new"]["planned"]
    if (checks != plan["questions_per_benchmark"]
            or groups["lcb_parent"]["planned"] != plan["questions_before"]["livecodebench"]):
        raise ValueError("Per-benchmark denominators differ from the registration.")
    return {"series": plan["series"], "sample_sha256": plan["sample_plan_sha256"], "batch_sha256": plan["sha256"],
            "coverage_sha256": hashlib.sha256(raw).hexdigest(), "evaluated_at": stamp,
            "protocols": list(SOURCE_LIMITS), "groups": groups}


def plot_rows(data):
    groups = data["groups"]
    subtotal = empty_group()
    for name in BENCHMARKS:
        if name == "livecodebench":
            continue
        group = groups[name]
        for k in ("planned", "matched"):
            subtotal[k] += group[k]
        for m, subtotal_values in subtotal["methods"].items():
            for k in subtotal_values:
                subtotal_values[k] += group["methods"][m][k]
    return ([(BENCHMARKS[k], groups[k]) for k in BENCHMARKS if k != "livecodebench"]
            + [("Alle 16K-Fragen", subtotal), ("LiveCodeBench · Bestand", groups["lcb_parent"]),
               ("LiveCodeBench · Neu", groups["lcb_new"])])


def page(data, title, subtitle):
    fig = plt.figure(figsize=(12, 7.6), facecolor="white")
    stamp = datetime.fromisoformat(data["evaluated_at"]).astimezone(ZoneInfo("Europe/Berlin"))
    fig.text(.055, .943, title, fontsize=22, weight="bold", va="center")
    fig.text(.055, .89, subtitle, fontsize=11, color=MUTED, va="center")
    fig.text(.945, .026, f"Qwen3-32B  ·  Websuche über Yahoo  ·  Datenstand {stamp:%d.%m.%Y %H:%M}",
             ha="right", fontsize=8.6, color=MUTED)
    return fig


def grid_page(data, tokens=False):
    rows = plot_rows(data)
    planned = sum(g["planned"] for g in data["groups"].values())
    n = sum(g["matched"] for g in data["groups"].values())
    subtitle = f"Gleiche Fragen für alle fünf Methoden · {n} von {planned} ausgewählten Fragen vollständig vergleichbar"
    title = "Gemeldete Tokens je Frage" if tokens else "Trefferquote nach Benchmark"
    fig = page(data, title, subtitle)
    labels = [f"{name}   {g['matched']}/{g['planned']}" for name, g in rows]
    if tokens:
        panels = ((.24, .336, "new_input"), (.607, .336, "new_output"))
        all_values = [v[k] / g["matched"] for _, g in rows if g["matched"]
                      for v in g["methods"].values() for k in ("new_input", "new_output")]
        norm = Normalize(0, max(all_values, default=1))
    else:
        panels = ((.252, .692, "correct"),)
        norm = Normalize(0, 100)
    for i, (x, width, key) in enumerate(panels):
        values = [[(g["methods"][m][key] / g["matched"] * (1 if tokens else 100)) if g["matched"] else None
                   for m in METHODS] for _, g in rows]
        if tokens:
            fig.text(x + width/2, .805, "Inputtokens" if i == 0 else "Outputtokens", ha="center",
                     fontsize=13, weight="bold", color=INPUT if i == 0 else OUTPUT)
        ax = fig.add_axes([x, .181, width, .542 if tokens else .596])
        matrix(ax, values, list(METHODS), norm, labels=labels if i == 0 else None,
               mark=lambda r, c: ((integer if tokens else percent)(values[r][c]), ""), small=tokens)
        ax.axhline(10, color="white", linewidth=3.3)
        ax.axhline(11, color=INK, linewidth=.95)
        if i == 0:
            ax.get_yticklabels()[10].set_weight("bold")
    if tokens:
        note = ["Mittelwerte aus den vom Provider gemeldeten Tokens je Erstversuch, einschließlich Refiner. Fehlt bei einer Methode ein Messwert, entfällt die Frage.",
                "16K umfasst die zehn Benchmarks oberhalb der Trennlinie. Bei 32K-Bestandsfortsetzungen wird der erneut übermittelte Präfix als Input berechnet."]
    else:
        note = ["Zeilenangabe = gemeinsam bewertbare / ausgewählte Fragen. Eine reguläre Nullwertung bei fehlender Endantwort zählt mit. Infrastrukturfehler bleiben offen.",
                "Metriken · Lösungsäquivalenz bei Mathematik, richtige Option bei GPQA, Exact Match bei Wissensfragen, öffentliche Tests bei LiveCodeBench (Pass@1)."]
    footnote(fig, note)
    return fig


def coding(data):
    fig = page(data, "LiveCodeBench mit 32K · Verbrauch und Verlaufslänge",
               "Logische Länge des Modellverlaufs und neu gemeldeter Verbrauch · mittlere Tokens je gepaarter Frage")
    groups = [(data["groups"]["lcb_parent"], "Bestand", "teilweise aus gespeicherten Präfixen fortgesetzt"),
              (data["groups"]["lcb_new"], "Erweiterung", "mit Fortsetzung im selben Modellschritt")]
    maximum = max((sum(values[b + side] for side in ("_input", "_output")) / g["matched"]
                   for g, _, _ in groups if g["matched"] for values in g["methods"].values()
                   for b in ("new", "logical")), default=1)
    for i, (group, title, qualifier) in enumerate(groups):
        x = .163 + .423 * i
        n = group["matched"]
        fig.text(x + .166, .81, f"{title} · {n}/{group['planned']} Fragen", fontsize=12.3, weight="bold", ha="center")
        fig.text(x + .166, .777, qualifier, fontsize=9.4, ha="center", color=MUTED)
        ax = fig.add_axes([x, .248, .342, .478])
        ax.set(xlim=(0, max(maximum * 1.30, 1)), ylim=(4.50, -.48))
        ax.set_yticks(range(5), [METHODS[m] for m in METHODS] if i == 0 else [""] * 5, fontsize=10)
        ax.tick_params(axis="both", length=0, pad=5)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", alpha=.28, color=MUTED, linewidth=.6)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: integer(value)))
        if not n:
            ax.text(.5, .5, "Noch keine gemeinsam bewertbare Frage", transform=ax.transAxes,
                    ha="center", va="center", color=MUTED, fontsize=9)
            continue
        for j, method in enumerate(METHODS):
            values = group["methods"][method]
            for basis, offset in (("new", -.145), ("logical", .145)):
                y = j + offset
                inp, out = [values[basis + "_" + side] / n for side in ("input", "output")]
                ax.barh(y, inp, .245, color=INPUT, hatch="//" if basis == "logical" else None, edgecolor="white", linewidth=.3)
                ax.barh(y, out, .245, left=inp, color=OUTPUT, hatch="//" if basis == "logical" else None, edgecolor="white", linewidth=.3)
                ax.text(inp + out + maximum*.015, y, integer(inp + out), fontsize=8.2, va="center")
    fig.legend(handles=[Patch(color=INPUT, label="Input"), Patch(color=OUTPUT, label="Output"),
                        Patch(facecolor=MUTED, label="Neu gemeldet (oben)"),
                        Patch(facecolor=MUTED, edgecolor="white", hatch="//", label="Logischer Verlauf (unten)")],
               frameon=False, loc="center", bbox_to_anchor=(.50, .175), ncol=4, fontsize=10)
    footnote(fig, ["Die logische Länge zählt ein historisches Präfix als ursprünglichen Output. Die neue Anfrage übermittelt diesen Text als kostenpflichtigen Input.",
                   "Bei einer Fortsetzung innerhalb desselben Modellschritts wird bereits generierter Text erneut gesendet. Die Datenlabels zeigen Input und Output zusammen."])
    return fig


def render(data, path):
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        target = Path(temp) / path.name
        with PdfPages(target, metadata={"Title": "Erweiterte Stichprobe · gepaarte Erstversuche"}) as pdf:
            for draw in (lambda d: grid_page(d), lambda d: grid_page(d, tokens=True), coding):
                fig = draw(data)
                pdf.savefig(fig)
                plt.close(fig)
        target.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bericht", type=Path, help="Pfad zur kumulativen coverage.csv. Aktualisiert den gespeicherten Stand.")
    args = parser.parse_args()
    if args.bericht:
        data = load_coverage(args.bericht)
    else:
        data = json.loads(SNAPSHOT.read_text())
    render(data, OUTPUT_FILE)
    if args.bericht:
        with tempfile.TemporaryDirectory(dir=HERE) as temp:
            saved = Path(temp) / SNAPSHOT.name
            saved.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
            saved.replace(SNAPSHOT)
    print(f"{OUTPUT_FILE} · {sum(g['matched'] for g in data['groups'].values())} gemeinsame Fragen · {data['evaluated_at']}")


if __name__ == "__main__":
    main()

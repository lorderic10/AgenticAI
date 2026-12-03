"""Render the seminar figures from the saved aggregate or refresh it from a series report."""

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator

from ergebnisdaten import load_high_limit, load_results


HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE / "ergebnisstand.json"
METHODS = {"direct": "Direct", "std_rag": "Std RAG", "agentic_rag": "Agentic RAG",
           "search_o1": "Search-o1", "search_o1_raw": "Search-o1 Raw"}
BENCHMARKS = {"math500": "MATH-500", "amc2023": "AMC 2023", "aime2024": "AIME 2024",
              "gpqa": "GPQA Diamond", "nq": "Natural Questions", "triviaqa": "TriviaQA",
              "hotpotqa": "HotpotQA", "2wiki": "2WikiMultiHopQA", "musique": "MuSiQue",
              "bamboogle": "Bamboogle", "livecodebench": "LiveCodeBench"}
INK, MUTED, RULE = "#172D32", "#4F6267", "#D7E0E0"
INPUT, OUTPUT = "#5B6E96", "#C68133"  # Same encodings as the presentation.
SCALE = LinearSegmentedColormap.from_list(
    "accuracy", ["#F2F6F5", "#D7E9E3", "#9FCDBF", "#579B89", "#2D6D63", "#143F41"])
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": INK, "ytick.color": INK,
                     "pdf.fonttype": 42, "axes.unicode_minus": False})


def integer(value):
    return f"{value:,.0f}".replace(",", ".")


def percent(value):
    return f"{value:.1f}".removesuffix(".0").replace(".", ",") + " %"


def new_page(data, title, subtitle):
    fig = plt.figure(figsize=(12, 7.6), facecolor="white")
    stamp = datetime.fromisoformat(data["evaluated_at"]).astimezone(ZoneInfo("Europe/Berlin"))
    backend = data["retrieval_backend"]
    if backend == "web":
        backend = "Websuche" + (" über " + ", ".join(p.title() for p in data["web_providers"])
                                 if data["web_providers"] else "")
    fig.text(.055, .943, title, fontsize=22, weight="bold", va="center")
    fig.text(.055, .89, subtitle, fontsize=11, color=MUTED, va="center")
    fig.text(.945, .026, f"{data['model'].split('/')[-1]}  ·  {backend}  ·  Hauptaufruf bis {integer(data.get('main_limit', 16384))} Outputtokens  ·  Stand {stamp:%d.%m.%Y}",
             ha="right", fontsize=8.6, color=MUTED)
    return fig


def footnote(fig, lines):
    fig.text(.055, .063, "\n".join(lines), va="bottom", fontsize=9.1, color=MUTED, linespacing=1.45)


def text_color(value, norm):
    rgb = np.array(to_rgb(SCALE(norm(value))))
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    return "white" if linear @ [.2126, .7152, .0722] < .24 else INK


def matrix(ax, values, methods, norm, *, labels, mark, with_counts=False, small=False):
    array = np.asarray(values, dtype=float)
    rows, cols = array.shape
    ax.pcolormesh(np.arange(cols + 1), np.arange(rows + 1), np.ma.masked_invalid(array),
                  cmap=SCALE, norm=norm, edgecolors="white", linewidth=1.25)
    ax.set(xlim=(0, cols), ylim=(rows, 0), aspect="auto")
    ax.set_xticks(np.arange(cols) + .5, [METHODS[m].replace(" ", "\n", 1) if small
                                        else METHODS[m] for m in methods], fontsize=9 if small else 11)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(rows) + .5, labels if labels is not None else [""] * rows, fontsize=10)
    ax.tick_params(length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, row in enumerate(array):
        for j, v in enumerate(row):
            number, count = mark(i, j) if np.isfinite(v) else ("–", "")
            color = text_color(v, norm) if np.isfinite(v) else MUTED
            ax.text(j + .5, i + (.37 if with_counts else .5), number, color=color,
                    ha="center", va="center", fontsize=9.3 if small else 11.2, weight="semibold")
            if with_counts:
                ax.text(j + .5, i + .72, count, color=color, ha="center", va="center", fontsize=8.2)


def accuracy(data, cohort):
    bs, ms, groups = data["benchmarks"], data["methods"], data[cohort]
    paired = cohort == "matched"
    n = sum(groups[b][ms[0]]["n"] for b in bs)
    total = data["coverage"]["valid_answers"]
    subtitle = (f"Gemeinsame Erstversuche  ·  {n} identische Fragen je Methode"
                if paired else f"Alle {integer(total)} verfügbaren Endantworten  ·  jede Zelle zeigt Prozent und richtige / beantwortete Fragen")
    fig = new_page(data, "Trefferquote nach Benchmark", subtitle)
    ax = fig.add_axes([.225, .185, .718, .612])
    cells = [[groups[b][m] for m in ms] for b in bs]
    cells.append([{k: sum(groups[b][m][k] for b in bs) for k in ("correct", "n")} for m in ms])
    values = [[100 * c["correct"] / c["n"] if c["n"] else np.nan for c in row] for row in cells]
    labels = [BENCHMARKS[b] + (f"   ({groups[b][ms[0]]['n']})" if paired else "") for b in bs]
    labels.append(f"Gesamt   ({n})" if paired else "Gesamt")

    def mark(i, j):
        cell = cells[i][j]
        return percent(values[i][j]), f"{cell['correct']}/{cell['n']}"

    matrix(ax, values, ms, Normalize(0, 100), labels=labels, mark=mark, with_counts=not paired)
    ax.axhline(len(bs), color="white", linewidth=3.5)
    ax.get_yticklabels()[-1].set_weight("bold")
    fig.text(.214, .828, "Benchmark (n)" if paired else "Benchmark", ha="right", color=MUTED, fontsize=9)
    footnote(fig, [
        "Lösungsäquivalenz bei Mathematik   ·   richtige Option bei GPQA   ·   Exact Match bei Wissensfragen   ·   öffentliche Tests (Pass@1) bei LiveCodeBench",
        "Die Gesamtquote gewichtet jede Frage gleich. Ein bewertbarer Erstversuch ohne gültige Antwort zählt als falsch." if paired else
        "Je Frage und Methode zählt die erste gültige Endantwort, einschließlich übernommener Ergebnisse und Nachholungen. Die Fragenmengen variieren.",
    ])
    return fig


def mean_by_method(data, cohort):
    result = {}
    for m in data["methods"]:
        cells = [group[m] for group in data[cohort].values() if group[m]["n"]]
        n = sum(c["n"] for c in cells)
        result[m] = {"n": n, **{k: sum(c["n"] * c[k] for c in cells) / n if n else None
                                 for k in ("input", "output")}}
    return result


def token_bars(data, cohort):
    absolute = cohort == "recorded_cost"
    rows = data[cohort] if absolute else mean_by_method(data, cohort)
    n = rows["direct"]["n"]
    if absolute:
        title = "Gemeldeter Tokenverbrauch der neuen Versuche"
        subtitle = "Kumulierte Providerangaben je Methode  ·  einschließlich fehlgeschlagener Versuche und Wiederholungen"
        note = ["n = neue Methodenversuche, einschließlich Suchfehlern vor dem Modellaufruf. Historisch übernommene Antworten sind ausgenommen.",
                "Die Summen sind Untergrenzen. Für abgebrochene Aufrufe ohne Providerangabe ist der Verbrauch unbekannt."]
    else:
        title = "Input- und Outputtokens je Frage"
        subtitle = (f"Gemeinsame Erstversuche  ·  dieselben {n} Fragen je Methode" if cohort == "matched" else
                    f"Alle {integer(data['coverage']['valid_answers'])} verfügbaren Endantworten  ·  Mittelwerte je Methode")
        note = ["Jede Frage hat dasselbe Gewicht. Input und Output enthalten sämtliche Haupt- und Refiner-Aufrufe des jeweiligen Versuchs.",
                ("Die Balken bilden die rechnerischen Mittelwerte ab. Tabellenwerte sind einzeln auf ganze Tokens gerundet."
                 if cohort == "matched" else
                 "n = verfügbare Endantworten je Methode. Unterschiedliche Fragenmengen und Nachholungen beeinflussen den Vergleich.")]
    fig = new_page(data, title, subtitle)
    ax = fig.add_axes([.22, .23, .435, .487])
    ms = data["methods"]
    in_values = np.array([rows[m]["input"] if rows[m]["input"] is not None else np.nan for m in ms])
    out_values = np.array([rows[m]["output"] if rows[m]["output"] is not None else np.nan for m in ms])
    y = np.arange(len(ms))
    ax.barh(y, in_values, color=INPUT, height=.51)
    ax.barh(y, out_values, left=in_values, color=OUTPUT, height=.51)
    ax.set_ylim(len(ms) - .5, -.5)
    labels = [METHODS[m] if cohort == "matched" else f"{METHODS[m]}   ({rows[m]['n']})" for m in ms]
    ax.set_yticks(y, labels)
    ax.tick_params(axis="both", length=0, pad=7)
    ax.set_xlim(left=0)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x / 1e6:g}".replace(".", ",") if absolute else integer(x)))
    ax.set_xlabel("Mio. gemeldete Tokens" if absolute else "Mittlere Tokens je Frage", labelpad=8)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=RULE, linewidth=.8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.legend(handles=[Patch(color=INPUT, label="Input"), Patch(color=OUTPUT, label="Output")],
               bbox_to_anchor=(.215, .826), loc="upper left", frameon=False, ncol=2,
               handlelength=1.25, columnspacing=2, borderpad=0)
    xs = [.755, .845, .945]
    for x, label, c in zip(xs, ["Input", "Output", "Summe"], [INPUT, "#926024", INK]):
        fig.text(x, .755, label, ha="right", weight="bold", fontsize=10.4, color=c)
    for i, (inp, out) in enumerate(zip(in_values, out_values)):
        for x, value in zip(xs, [inp, out, inp + out]):
            fig.text(x, .23 + .487 * (1 - (i + .5) / len(ms)),
                     integer(value) if math.isfinite(value) else "–",
                     ha="right", va="center", fontsize=11.4, weight="semibold" if x == xs[-1] else "normal")
    footnote(fig, note)
    return fig


def tokens_by_benchmark(data):
    bs, ms, groups = data["benchmarks"], data["methods"], data["matched"]
    n = sum(groups[b][ms[0]]["n"] for b in bs)
    fig = new_page(data, "Tokenbedarf nach Benchmark", f"Gemeinsame Erstversuche  ·  mittlere Tokens je Frage  ·  {n} Fragen je Methode")
    values = {k: [[groups[b][m][k] for m in ms] for b in bs] for k in ["input", "output"]}
    peak = max((v for a in values.values() for row in a for v in row if v is not None), default=1)
    norm = Normalize(0, peak)
    for x, k, title, color in [(.20, "input", "Inputtokens", INPUT), (.589, "output", "Outputtokens", "#926024")]:
        ax = fig.add_axes([x, .173, .362, .55])
        labels = [f"{BENCHMARKS[b]}   ({groups[b][ms[0]]['n']})" for b in bs] if k == "input" else None
        matrix(ax, values[k], ms, norm, labels=labels,
               mark=lambda i, j: (integer(values[k][i][j]), ""), small=True)
        fig.text(x + .181, .818, title, color=color, weight="bold", fontsize=13, ha="center")
    footnote(fig, ["Beide Felder verwenden dieselbe lineare Farbskala. Dunklere Felder stehen für mehr Tokens.",
                   "In Klammern steht die Zahl der gemeinsamen Fragen. Erneut gesendeter Kontext zählt bei jedem Aufruf zum Input."])
    return fig


def high_limit_figures(data):
    high = data["high_limit"]
    info = {**data, "main_limit": high["main_limit"], "evaluated_at": high["evaluated_at"]}
    ms = data["methods"]
    groups = high["results"]
    bs = [name for name in BENCHMARKS if name in groups]
    planned = sum(g["planned"] for g in groups.values())
    n = sum(g["matched"][ms[0]]["n"] for g in groups.values())
    title = f"Trefferquote mit bis zu {integer(high['main_limit'])} Outputtokens"
    n_code = groups["livecodebench"]["planned"]
    fig = new_page(info, title, f"{n_code} LiveCodeBench-Fragen und {planned - n_code} Mathematikfragen mit früherem Abbruch  ·  Erstversuche")
    for x, mode, label in [(.15, "matched", f"Gemeinsame {n} von {planned} Fragen"), (.594, "graded", "Alle bewerteten Erstversuche")]:
        ax = fig.add_axes([x, .237, .354, .431])
        rows = [[groups[b][mode][m] for m in ms] for b in bs]
        rows.append([{key: sum(groups[b][mode][m][key] for b in bs) for key in ("correct", "n")} for m in ms])
        values = [[100 * c["correct"] / c["n"] if c["n"] else np.nan for c in row] for row in rows]
        labels = [BENCHMARKS[b] for b in bs] + ["Gesamt"] if mode == "matched" else None
        matrix(ax, values, ms, Normalize(0, 100), labels=labels, small=True, with_counts=True,
               mark=lambda i, j: (percent(values[i][j]), f"{rows[i][j]['correct']}/{rows[i][j]['n']}"))
        ax.axhline(len(bs), color="white", linewidth=3.5)
        if labels:
            ax.get_yticklabels()[-1].set_weight("bold")
        fig.text(x + .177, .785, label, fontsize=13, ha="center", weight="bold")
    footnote(fig, ["Jede Zelle zeigt Trefferquote und richtige / bewertete Fragen. Rechts variiert die Abdeckung durch Suchfehler und fehlende Bewertungen.",
                   "Mathematik nach Lösungsäquivalenz, LiveCodeBench nach öffentlichen Tests. Eine bewertete fehlende Endantwort zählt als falsch."])

    tokens = new_page(info, "Tokenverbrauch der 32K-Serie",
                      f"Dieselben {n} Fragen je Methode  ·  mittlere Input- und Outputtokens pro Erstversuch")
    ax = tokens.add_axes([.267, .22, .403, .519])
    ys, new_inputs, new_outputs, labels = [], [], [], []
    for i, method in enumerate(ms):
        for offset, basis, name in [(0, "new", "Neu"), (.65, "logical", "Gesamtverlauf")]:
            ys.append(2 * i + offset)
            new_inputs.append(sum(g["matched"][method][f"first_{basis}_input_tokens"] for g in groups.values()) / n if n else np.nan)
            new_outputs.append(sum(g["matched"][method][f"first_{basis}_output_tokens"] for g in groups.values()) / n if n else np.nan)
            labels.append(name)
    ax.barh(ys, new_inputs, height=.54, color=INPUT)
    ax.barh(ys, new_outputs, left=new_inputs, height=.54, color=OUTPUT)
    ax.set_ylim(9.27, -.61)
    ax.set_yticks(ys, labels, fontsize=9, color=MUTED)
    ax.tick_params(length=0, pad=5)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=RULE)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: integer(x)))
    ax.set_xlabel("Mittlere Tokens je Frage")
    for spine in ax.spines.values():
        spine.set_visible(False)
    table_xs = [.753, .85, .945]
    for x, heading, color in zip(table_xs, ["Input", "Output", "Summe"], [INPUT, "#926024", INK]):
        tokens.text(x, .763, heading, ha="right", fontsize=10.4, weight="bold", color=color)
    for j, y in enumerate(ys):
        fig_y = .22 + .519 * (9.27 - y) / 9.88
        if j % 2 == 0:
            tokens.text(.05, fig_y - .017, METHODS[ms[j // 2]], va="center", fontsize=11, weight="semibold")
        for x, number in zip(table_xs, [new_inputs[j], new_outputs[j], new_inputs[j] + new_outputs[j]]):
            tokens.text(x, fig_y, integer(number) if np.isfinite(number) else "–", ha="right", va="center", fontsize=10.4)
    tokens.legend(handles=[Patch(color=INPUT, label="Input"), Patch(color=OUTPUT, label="Output")],
                  loc="upper left", bbox_to_anchor=(.26, .825), frameon=False, ncol=2, borderpad=0)
    footnote(tokens, ["Neu = in der 32K-Serie gemeldete Tokens. Bei einer Fortsetzung zählt das erneut gesendete Präfix als Input.",
                      "Gesamtverlauf = ursprünglicher Prompt und zusammengesetzte Antwort plus Folgeaufrufe. Das alte Präfix zählt einmal als Output."])
    return [fig, tokens, cutoff_recovery(info, high["continuations"])]


def cutoff_recovery(info, cohorts):
    ms = info["methods"]
    colors = {"correct": ("Richtig", "#33796D"), "wrong": ("Beantwortet, falsch", "#9FCDBF"),
              "no_answer": ("Ohne Endantwort", "#CA8F53"), "ungraded": ("Ohne Bewertung", "#C6CDCF")}
    primary = cohorts.get("primary", {})
    totals = {key: sum(c[key] for c in primary.values()) for key in colors}
    extra = {key: sum(c[key] for c in cohorts.get("additional", {}).values()) for key in colors}
    n = sum(totals.values())
    valid = totals["correct"] + totals["wrong"]
    fig = new_page(info, "Fortsetzungen nach Abbruch bei 16.384 Outputtokens",
                   f"{n} primäre Fortsetzungen  ·  {valid} auswertbare Endantworten, darunter {totals['correct']} richtige")
    ax = fig.add_axes([.23, .225, .68, .47])
    y = np.arange(len(ms))
    left = np.zeros(len(ms))
    handles = []
    for key, (title, color) in colors.items():
        values = np.asarray([primary.get(m, {}).get(key, 0) for m in ms])
        if not np.any(values):
            continue
        ax.barh(y, values, height=.54, left=left, color=color, edgecolor="white", linewidth=.9)
        for i, count in enumerate(values):
            if count:
                ax.text(left[i] + count / 2, i, str(count), color="white" if key == "correct" else INK,
                        ha="center", va="center", weight="bold", fontsize=12)
        left += values
        handles.append(Patch(color=color, label=title))
    ax.set_yticks(y, [f"{METHODS[m]}   ({int(left[i])})" for i, m in enumerate(ms)])
    ax.set_ylim(len(ms) - .5, -.5)
    ax.set_xlim(0, max(1, max(left)))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Anzahl der primären Präfixe")
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=RULE)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.224, .804), frameon=False, ncol=4, borderpad=0)
    footnote(fig, ["Jedes gespeicherte Präfix endete beim früheren Limit ohne auswertbare Antwort. Auswahl und Anzahl variieren je Methode.",
                   f"Weitere {sum(extra.values())} Präfixe zu denselben Frage-Methoden-Paaren lieferten separat {extra['correct'] + extra['wrong']} auswertbare Antworten, darunter {extra['correct']} richtige."])
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bericht", type=Path, help="Update the aggregate from an official evaluation JSON.")
    parser.add_argument("--hochlimit", type=Path, help="32K series directory with plan.json and results.csv.")
    args = parser.parse_args()
    data = json.loads(SNAPSHOT.read_text(encoding="utf-8")) if SNAPSHOT.exists() else {}
    if args.bericht:
        data.update(load_results(args.bericht))
    if args.hochlimit:
        data["high_limit"] = load_high_limit(args.hochlimit)
    if args.bericht or args.hochlimit:
        SNAPSHOT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    plots = {"accuracy_benchmarks": [accuracy(data, "matched"), accuracy(data, "available")],
             "tokens_methoden": [token_bars(data, mode) for mode in ("matched", "available", "recorded_cost")],
             "tokens_benchmarks": [tokens_by_benchmark(data)]}
    if "high_limit" in data:
        plots["highlimit_32k"] = high_limit_figures(data)
    for name, pages in plots.items():
        with PdfPages(HERE / (name + ".pdf"), metadata={"Title": pages[0].texts[0].get_text()}) as pdf:
            for fig in pages:
                pdf.savefig(fig)
                plt.close(fig)


if __name__ == "__main__":
    main()

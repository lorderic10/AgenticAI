# Benchmarkdaten

Einheitliche Aufgabenlisten für Auswahl, Promptaufbau und spätere Auswertung. Jede Datei unter `<dataset>/<split>.json` enthält ein UTF-8-JSON-Array. [catalog.json](catalog.json) nennt Quellen, Revisionen, Auswahlregeln sowie Anzahl und SHA-256 jedes Splits; [schema.json](schema.json) beschreibt das gemeinsame Format nach JSON Schema 2020-12.

## Enthaltene Datensätze

| ID | Bereich | Aufgabentyp | Splits und Anzahl |
|---|---|---|---|
| `gpqa` | Naturwissenschaften | `multiple_choice` | [diamond: 198](gpqa/diamond.json), [extended: 546](gpqa/extended.json) |
| `math500` | Mathematik | `math` | [test: 500](math500/test.json) |
| `amc2023` | Mathematik | `math` | [test: 40](amc2023/test.json) |
| `aime2024` | Mathematik | `math` | [test: 30](aime2024/test.json) |
| `livecodebench` | Programmierung | `code_generation` | [test: 112](livecodebench/test.json) |
| `nq` | Offene Wissensfragen | `short_answer` | [test: 500](nq/test.json) |
| `triviaqa` | Offene Wissensfragen | `short_answer` | [test: 500](triviaqa/test.json) |
| `hotpotqa` | Multi-Hop-Wissensfragen | `short_answer` | [dev: 500](hotpotqa/dev.json) |
| `2wiki` | Multi-Hop-Wissensfragen | `short_answer` | [dev: 500](2wiki/dev.json) |
| `musique` | Multi-Hop-Wissensfragen | `short_answer` | [dev: 500](musique/dev.json) |
| `bamboogle` | Multi-Hop-Wissensfragen | `short_answer` | [test: 125](bamboogle/test.json) |

Insgesamt sind es **4.051 Einträge in zwölf Splitdateien**. GPQA Diamond ist in Extended enthalten; die beiden Splits sind keine unabhängigen Stichproben. Für die offenen Wissensfragen wurden die ersten 500 Quellzeilen übernommen, bei Bamboogle alle 125. Der Default-Split steht im Katalog (`diamond` für GPQA).

## Auswählen ohne Modellaufruf

Vom Repository-Verzeichnis aus, ohne zusätzliche Installation:

```python
from benchmarks import get_question, list_benchmarks, load_questions

print([entry["id"] for entry in list_benchmarks()])

physics = load_questions("gpqa", split="diamond", subject="Physics", limit=3)
hard_math = load_questions("math500", difficulty="5", limit=2)
functions = load_questions(
    "livecodebench", platform="leetcode", test_type="functional", limit=2
)
question = get_question("hotpotqa", "dev_0")
print(question["question"])
```

```bash
python -m benchmarks list
python -m benchmarks select gpqa --split diamond --subject Physics --limit 3
python -m benchmarks show hotpotqa --id dev_0
```

`load_questions(dataset, split=None, ids=None, subject=None, difficulty=None, task_type=None, platform=None, test_type=None, with_documents=None, limit=None, root=None)` gibt eine Liste von Dictionaries zurück. `with_documents=True` wählt Aufgaben mit Kontext aus; `False` solche ohne. `root` kann auf eine andere Sammlung mit `catalog.json` zeigen. Die Funktionen lesen und filtern Daten; sie erzeugen keine Antworten und führen keine Lösungsprogramme aus.

## Gemeinsames Format

Alle Einträge haben dieselben Top-Level-Felder. Nicht benötigte Listen und `choices` sind leer; fehlende optionale Einzelwerte sind `null`.

| Feld | Bedeutung |
|---|---|
| `schema_version` | Ganzzahl `1` |
| `id`, `dataset`, `split` | Kennung innerhalb des Datensatzes/Splits, z. B. `dev_0`, `test_0`, `diamond_0` |
| `category`, `task_type` | Bereich und Auswahl des passenden Prompt-/Auswertungsverfahrens |
| `subject`, `difficulty` | Fachgebiet und native Schwierigkeit als String oder `null` |
| `question` | Aufgabenstamm; GPQA-Optionen stehen getrennt in `choices` |
| `choices` | Zuordnung von Optionslabel zu vollständigem Text, etwa `{"A": "…", "B": "…"}` |
| `gold_answers` | Liste akzeptierter Antworttexte; bei GPQA das richtige Label, bei Codeaufgaben leer |
| `reference_solution` | Originalerklärung beziehungsweise Lösung, soweit die Quelle eine liefert |
| `documents` | Kontextabschnitte mit `id`, `title`, `text`, `sentences`, `url` |
| `supporting_facts` | Referenzbelege mit `title` und `sentence_id` (`null`, wenn nur der Absatz bekannt ist) |
| `test_cases` | Code-Testfälle als Objekte mit `input`, `output` und `type` (`stdin` oder `functional`) |
| `metadata` | Datensatzabhängige Angaben, z. B. Subdomain, Plattform, `fn_name`, `test_type`, `retrieval_pool` |
| `source` | Original-ID in `id`, Quellzeile in `row`, Aufgaben-URL oder `null` |

Die globale Kennung besteht aus **Datensatz, Split und `id`**. `source.row` zählt ab null im übernommenen, bereits ausgewählten Split; bei gefilterten AIME-/AMC-Daten ist das nicht die Position im vollständigen Ursprungsdatensatz. `source.id` bewahrt die ursprüngliche Kennung, etwa GPQAs Record-ID, AIME-IDs 60–89, eine MATH-Dateikennung oder eine LiveCodeBench-Aufgaben-ID.

`difficulty` ist kein benchmarkübergreifend einheitlicher Zahlenmaßstab: MATH verwendet etwa `"1"` bis `"5"`, LiveCodeBench `easy`/`medium`/`hard` und GPQA die längeren Einschätzungen der Aufgabenautoren.

## Promptaufbau und Auswertung

| Typ | Eingabe für das Modell | Passende Auswertung |
|---|---|---|
| `short_answer` | Frage und gegebenenfalls ein ausdrücklich gewählter Retrieval-Kontext | QA-Exact-Match und Token-F1 gegen alle akzeptierten `gold_answers` |
| `multiple_choice` | `question` plus die unverändert angeordneten `choices` | Accuracy des ausgegebenen Labels gegen `gold_answers` |
| `math` | Aufgabe mit ursprünglicher mathematischer Notation | Mathematische Äquivalenz; bei Ganzzahlaufgaben entsprechende numerische Prüfung |
| `code_generation` | Aufgabe und gegebenenfalls `metadata.starter_code` | Öffentliche Tests ausführen; `stdin` und funktionale Aufrufe getrennt behandeln |

`gold_answers`, `reference_solution`, `supporting_facts` und Antwortinformationen in `metadata` sind Auswertungsmaterial. Sie gehören nicht ungeprüft in Modellprompts. Auch vollständige Datensatzobjekte sollten nicht pauschal als Prompt serialisiert werden.

- **GPQA:** Optionen sind strukturiert aus den CSV-Feldern aufgebaut; die Reihenfolge ist mit Seed `0` pro Split festgehalten. Nachträgliches Mischen erfordert eine passende Änderung des Goldlabels. Die historische Optionsreihenfolge des Search-o1-Laufs ist nicht bekannt.
- **Mathematik:** LaTeX, Brüche, Vorzeichen, Tupel und Textantworten bleiben erhalten. Eine QA-Normalisierung, die Satzzeichen entfernt, ist hier ungeeignet. AMC2023 enthält bereits zu Ganzzahlaufgaben umgeformte Fragen und auch eine negative Referenzantwort; es ist kein ursprünglicher Multiple-Choice-Satz.
- **LiveCodeBench:** 70 Aufgaben verwenden `stdin`, 42 funktionale LeetCode-Aufrufe; es gibt 295 öffentliche Tests. Für funktionale Auswertung muss `metadata.fn_name` als `fn_name` an den Testadapter weitergegeben werden. Referenzcode und private Tests sind nicht enthalten. Die 112 ausgewählten Aufgaben stammen tatsächlich vom **03.08.–05.10.2024**, ohne Novemberaufgaben. Ein bestandener öffentlicher Testsatz ist kein Beleg, dass sämtliche versteckten Tests bestanden würden.

Diese Sammlung legt die Eingabedaten bereit. Die typabhängigen Auswerter sind damit noch nicht implementiert. Der bestehende Runner unter `experiments/search_o1_api` unterstützt weiterhin sein bisheriges HotpotQA-Verfahren; die übrigen Datensätze werden durch diese Migration nicht automatisch zu ausführbaren Experimenten.

## Retrieval-Kontext richtig einordnen

`metadata.retrieval_pool` kennzeichnet die Herkunft des lokalen Kontextes:

- `none`: kein Dokumentenpool mitgeliefert; ein späterer Versuch muss seine Suchquelle separat festlegen.
- `provided_context`: mitgelieferte Kontextabschnitte, etwa bei HotpotQA und 2Wiki. Nicht jeder Pool enthält alle Referenzbelege.
- `gold_support_only`: bei MuSiQue ausschließlich aus der annotierten Fragezerlegung übernommene Belegabsätze. Das ist eine Auswahl anhand der Referenzannotation und kein vollständiger Distraktorpool oder offene Websuche.

Bei HotpotQA hat eine der 500 Aufgaben keinen lokalen Kontext. Weitere Aufgaben haben fehlende Belegtitel; `metadata.missing_supporting_titles` hält diese fest. `with_documents=True` garantiert deshalb nicht die Lösbarkeit aus dem Pool. 2Wiki kann gleichnamige Abschnitte enthalten: Abschnitte über ihre `documents[].id` unterscheiden und nicht stillschweigend nach Titel zusammenfassen. Satznummern in `supporting_facts` beziehen sich auf `sentences`, nicht auf neu segmentierten Fließtext.

Für den bisherigen HotpotQA-Loader lässt sich das frühere Kontextformat beispielsweise so aus einem normalisierten Eintrag bilden:

```python
q = get_question("hotpotqa", "dev_0")
legacy = {
    "id": q["id"],
    "question": q["question"],
    "golden_answers": q["gold_answers"],
    "metadata": {
        **q["metadata"],
        "context": {
            "title": [d["title"] for d in q["documents"]],
            "sentences": [d["sentences"] for d in q["documents"]],
        },
        "supporting_facts": {
            "title": [f["title"] for f in q["supporting_facts"]],
            "sent_id": [f["sentence_id"] for f in q["supporting_facts"]],
        },
    },
}
```

Das ist eine Datenabbildung für einen Adapter; der bestehende Runner liest die neuen JSON-Arrays nicht automatisch anstelle seines bisherigen JSONL-Formats.

## Herkunft und Lizenzen

Im [Katalog](catalog.json) stehen öffentliche Quellen, festgehaltene Revisionen, Transformationen und Dateiprüfsummen. Die Zahlen stimmen mit der veröffentlichten Auswahlbeschreibung überein; eine identische historische Autorenauswahl ist damit nicht für jeden Benchmark nachgewiesen.

Die GPQA-Quelle nennt **CC-BY-4.0**, die AIME-/AMC-Dataset-Cards **Apache-2.0**. Für MATH500 ist in den übernommenen Metadaten keine eindeutige Lizenz ausgewiesen. Bei LiveCodeBench nennt die Dataset-Card lediglich `cc`, während das Dataset-Ladeskript MIT angibt; diese unterschiedlichen Angaben sind im Katalog ausdrücklich gekennzeichnet. Die sechs FlashRAG-QA-Exporte übernehmen die dortige Lizenzangabe samt Links zu den ursprünglichen Datensätzen. Quellenangaben, Attribution und diese Unterschiede bleiben bei der Weiterverwendung erhalten.

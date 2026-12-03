"""Render the completed descriptive graph study; no model evaluation or fitting."""
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'runs/graph-diagnosis-20261030'
OUT = ROOT / 'reports/GNN/DIAGNOSE_2026-10-30'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def number(value, places=2):
    return f'{value:,.{places}f}'.replace(',', '_').replace('.', ',').replace('_', '.')


def main():
    proof = read(OUT / 'independent-check.json')
    assert proof['passed'] and proof['completed_slot_endpoint_records_verified'] == 62159
    pop = read(WORK / 'population.json')
    endpoints = read(WORK / 'completed-topologies.json')
    case = read(WORK / 'case-study/report.json')
    assert not (OUT / 'ERGEBNIS.md').exists(), 'Preserve an already written report'
    with gzip.open(WORK / 'case-study/layer-metrics.jsonl.gz', 'rt', encoding='utf-8') as f:
        rows = list(map(json.loads, f))
    grouped = defaultdict(list)
    for row in rows:
        if row['group'] in ['home', 'away']:
            grouped[row['weights'], row['topology'], row['layer']].append(row['stats'])
    curves = {}
    columns = ['mean_pair_cosine', 'centered_variance_fraction', 'centered_participation_rank', 'mean_l2_norm']
    for weights in ['original', 'completed']:
        for topology in ['original', 'completed']:
            curves[weights, topology] = {}
            for metric in columns:
                curves[weights, topology][metric] = np.array([
                    np.mean([r[metric] for r in grouped[weights, topology, depth]]) for depth in range(21)
                ])
    with (OUT / 'schichtmittel.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['weights', 'topology', 'layer', *columns])
        writer.writeheader()
        for (weights, topology), values in curves.items():
            for depth in range(21):
                writer.writerow(dict(weights=weights, topology=topology, layer=depth, **{k: v[depth] for k, v in values.items()}))

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    labels = {'original': 'Original', 'completed': 'ergänzt'}
    colors = {'original': '#167d9a', 'completed': '#c16c24'}
    titles = [
        'Ähnlichkeit der Spielervektoren\nKosinus; vergrößerter Ausschnitt 0,93–1,00',
        'Unterschiede relativ zur Gesamtgröße\nZentrierte Varianz / mittlere quadratische Norm',
        'Wie viele Richtungen tragen die Unterschiede?\nZentrierter Beteiligungsrang (kein Klassifikationsscore)',
        'Größe der Spielervektoren\nMittlere L2-Norm',
    ]
    for ax, metric, title in zip(axes.flat, columns, titles):
        for (weights, topology), values in curves.items():
            ax.plot(range(21), values[metric], color=colors[weights], linestyle='-' if topology == 'original' else '--',
                    linewidth=2, label=f'Gewichte: {labels[weights]} · Graph: {labels[topology]}')
        ax.set_title(title, loc='left', fontsize=10, pad=12)
        ax.set_xlabel('Schicht (0 = vor der ersten Nachrichtenübertragung)')
        ax.set_xticks([0, 5, 10, 15, 20]); ax.set_xlim(0, 20); ax.grid(alpha=.18)
    axes[0, 0].set_ylim(.93, 1.001)
    axes[0, 1].set_ylim(0, .06)
    axes[1, 0].set_ylim(0, 3)
    axes[1, 1].set_ylim(0, 21)
    fig.suptitle('GNN-Diagnose: Der eine untersuchte Clip zeigt keinen einfachen Gleichmach-Effekt\n'
                 'train_025108 · je Team und Zeitpunkt gemessen, Mittel über 2 Teams × 16 Zeitpunkte',
                 x=.07, y=.98, ha='left', fontsize=14, weight='bold')
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc='lower center', bbox_to_anchor=(.5, .042), ncol=2, frameon=False, fontsize=9)
    fig.text(.07, .018, 'Eine bekannte TRAIN-Fallstudie; gekreuzte Gewichte/Graphen sind Diagnoseeingriffe. Keine Leistungsstichprobe oder Fehlerbalken.', fontsize=9)
    fig.subplots_adjust(left=.07, right=.98, top=.84, bottom=.18, hspace=.60, wspace=.24)
    fig.savefig(OUT / 'schichten.png', dpi=160)
    fig.savefig(OUT / 'schichten.svg')
    plt.close(fig)

    total = pop['samples']
    structural_rows = []
    for label, values in pop['by_class'].items():
        old, new = values['original'], values['completed']
        exact = endpoints['by_class'][label]['constant_endpoint_topology_clips']
        structural_rows.append(f"|{label}|{values['samples']}|{number(old['mean_player_neighbors'])} → {number(new['mean_player_neighbors'])}|"
                               f"≤ {old['clips_with_constant_edge_count']} / {values['samples']}|{exact} / {values['samples']}|")
    cross_rows = '\n'.join(f"|{labels[r['weights']]}|{labels[r['topology']]}|{r['label']}|{number(100*r['max_softmax'])} %|"
                           f"{'passende Kombination' if r['native_input'] else 'synthetisch gekreuzt'}|" for r in case['outputs'])
    rank_rows = []
    for weights in ['original', 'completed']:
        for topology in ['original', 'completed']:
            v = curves[weights, topology]
            rank_rows.append(f"|{labels[weights]} / {labels[topology]}|{number(v['mean_pair_cosine'][0], 4)} → {number(v['mean_pair_cosine'][-1], 4)}|"
                             f"{number(100*v['centered_variance_fraction'][0], 3)} → {number(100*v['centered_variance_fraction'][-1], 3)} %|"
                             f"{number(v['centered_participation_rank'][0], 3)} → {number(v['centered_participation_rank'][-1], 3)}|")
    norms = case['first_layer_aggregate_player_norms']
    text = f'''# GNN-Diagnose nach G02: mehr und statischere Kanten, kein belegtes Oversmoothing

Stand: 30. Oktober 2026. Vom Nutzer beauftragte Diagnose, ohne neues Training. **Die Rollenergänzung bleibt verworfen:** Der abgeschlossene G02-Vergleich ergab 77,1285 % gegen 71,9068 % Balanced Accuracy. Die Diagnose erklärt mögliche Mechanismen; sie erzeugt keinen neuen Leistungsscore.

## Was wir tatsächlich untersucht haben

- Strukturstatistik aller **62.159 TRAIN-Clips, 45 Spiele, zehn Klassen und 994.544 Zeitpunkte** aus den bereits geprüften, unveränderten Auditdateien. Keine neue Rohdatensammlung.
- Schichtanalyse des einen bereits lokal gesicherten und früher betrachteten Originalclips **train_025108**, Spiel 3813. Auswahl wegen lokaler Verfügbarkeit vor Betrachtung der Schichtergebnisse; keine Auswahl nach richtig/falsch. Fold 1: Dieses Spiel war weder in Gewichtstraining noch innerer Checkpointauswahl der benutzten Modelle.
- Beide eingefrorenen G02-Modelle, jeweils mit ursprünglichem und ergänztem Graph: vier Kombinationen, 16 Zeitpunkte, alle 21 Zustände vom Knotenencoder bis Schicht 20. Die gekreuzten Kombinationen dienen allein der Diagnose bei konstanten Gewichten.

[Vorab festgelegter Diagnoseumfang](plan.json). Die Prüfung identischer Kantenendpunkte wurde als [explorative Fortsetzung](exploratory-endpoints-plan.json) nach dem Kantenzahlbefund festgelegt, bevor ihre Ergebnisse betrachtet wurden. Beide MUSICA-Loginserver lieferten Banner-Timeouts; deshalb blieb die Schichtmessung auf den vorhandenen lokalen Fall beschränkt.

## 1. Der Graph ändert sich stark

| Messgröße | Originalrollen | Ergänzte Rollen |
|---|---:|---:|
|Gerichtete Kanten insgesamt|70.643.466|192.849.584|
|Mittlere gerichtete Kanten je Zeitpunkt|71,03|193,91|
|Nachbarn je gültigem Spielerknoten, einschließlich Ball|2,29|7,88|
|Davon andere Spieler|1,34|6,93|
|Mittlere Standardabweichung der Kantenzahl innerhalb eines Clips|31,00|2,37|
|Clips mit konstanter Kantenzahl|3.846 / 62.159 (6,19 %)|54.370 / 62.159 (87,47 %)|
|Clips mit derselben Slot-Kantenmatrix an allen 16 Zeitpunkten|höchstens 3.846 / 62.159 (6,19 %)|54.369 / 62.159 (87,47 %)|

Die ursprünglichen Kantenendpunkte sind nicht für alle Clips lokal gespeichert. Wechselnde Kantenzahl beweist wechselnde Kantenmatrix; konstante Kantenzahl beweist keine konstante Matrix. Deshalb ist der Originalwert in der letzten Zeile nur eine **obere Schranke**. Bei ergänzten Rollen wurde die gesamte boolesche 23×23-Matrix je Zeitpunkt aus den fest geprüften Rollentabellen rekonstruiert. Ihre Kantenzahlhistogramme und Spieler-Spieler-Kantensummen stimmen für jeden Clip mit dem nativen Audit überein; alle globalen Zähler stimmen ebenfalls.

**Slot-Kantenmatrix bedeutet Verbindungen zwischen den Modellindizes:** Ball 0, Heimteam 1–11, Auswärtsteam 12–22; die Spieler werden je Team nach Trikotnummer sortiert. Das ist ohne zusätzliche Identitätsprüfung kein populationsweiter Beweis identischer Personenpaare bei etwaigen Slotwechseln. Auch bei konstanter Matrix bewegen sich die Knotenkoordinaten weiterhin. Statische Kanten bedeuten keinen Stillstand des Spiels.

Die Rollen verbinden dieselbe beziehungsweise benachbarte taktische Linie innerhalb eines Teams. Geometrische Nähe entscheidet diese Kanten nicht. Durch die Ergänzung entstehen weiterhin **keine direkten Gegnerkanten**. Bei vorhandenem Ball können Gegner indirekt über dessen Stern verbunden sein. Mehr Rolleninformation macht diesen bestimmten Kantenbauer dichter und wesentlich statischer; sie macht ihn nicht automatisch besser auf konkrete Ballaktionen ausgerichtet.

### Strukturwerte für alle zehn Klassen

Nachbarn umfassen gegebenenfalls den Ball; gemittelt über gültige Spielerbeobachtungen. Die letzten beiden Spalten betreffen Slot-Kantenmatrizen, keine richtige Klassifikation.

| Klasse | Clips | Nachbarn original → ergänzt | Original: konstant höchstens | Ergänzt: konstant exakt |
|---|---:|---:|---:|---:|
{chr(10).join(structural_rows)}

Diese Tabelle ist beschreibend. Unterschiede nach Klasse können unter anderem mit Aufnahmeart, Rollenverfügbarkeit und Spielkontext zusammenhängen. Dass das Modell diese Muster tatsächlich als Hinweis verwendet oder dass ihr Entfernen den BA-Verlust verursacht, ist damit **nicht bewiesen**. Keine zusätzliche Labelinformation wurde in die Modelleingaben aufgenommen.

## 2. Was im GIN mit zusätzlichen Nachbarn passiert

Die exakt gepinnte Implementierung verwendet 20 residuale GIN-Schichten mit 64 Kanälen. Vereinfacht im Evaluationsmodus:

```
u_i = ReLU(LayerNorm(h_i))
a_i = (1 + epsilon) * u_i + Summe(u_j für Nachbarn j)
h_i_neu = h_i + MLP(a_i)
```

Das MLP enthält zwei Linear-/BatchNorm-/ReLU-Folgen. Im Training kommt vor der Nachbarschaftsaggregation Dropout hinzu. **Die Nachbarn werden summiert, nicht durch ihre Anzahl geteilt.** LayerNorm, BatchNorm und Residualverbindungen sind vorhanden; das Modell ist also keineswegs vollständig unnormalisiert. Es nutzt hier keine expliziten Abstands-/Richtungsmerkmale an den Kanten. Danach werden die 23 Slots je Zeitpunkt gemittelt; über die Zeit folgt Max-Pooling nach Addition der gelernten Zeitpositionskodierung und schließlich der Klassifikator.

Im untersuchten Clip steigt bei unveränderten Originalgewichten die mittlere Norm des Aggregats vor dem ersten GIN-MLP von **{number(norms['original__original'], 3)} auf {number(norms['original__completed'], 3)}**. Bei den ergänzten Gewichten steigt sie von {number(norms['completed__original'], 3)} auf {number(norms['completed__completed'], 3)}. Mehr Kanten verändern somit sowohl die enthaltenen Nachrichten als auch ihre gemeinsame Größenordnung. Die Messung trennt diese beiden Ursachen nicht und beweist keine schädliche Skalierung im gesamten Datensatz.

[Exakter GraphEncoder-Quellstand](https://github.com/OpenSportsLab/opensportslib/blob/b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68/opensportslib/models/backbones/builder.py), [exakter Tracking-Kantenbauer](https://github.com/OpenSportsLab/opensportslib/blob/b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68/opensportslib/datasets/utils/tracking.py).

## 3. Oversmoothing ist hier nicht nachgewiesen

Die Spielervektoren zeigen schon **vor der ersten GNN-Schicht** eine Kosinusähnlichkeit um 0,999 innerhalb eines Teams. Ein hoher Wert am Ende allein würde daher keine durch Nachrichtenaustausch entstandene Angleichung belegen. Gemeinsame Teammerkmale, Eingabekonstanten und Encoderanteile sind dabei mögliche Beiträge; wir haben ihren Einzelbeitrag nicht zerlegt.

Wir betrachten zusätzlich die zentrierte Streuung relativ zur mittleren quadratischen Norm sowie Beteiligungsränge. Der Rang misst, auf wie viele Richtungen sich die Vektoren beziehungsweise ihre Unterschiede verteilen. Mehr Rang ist für sich genommen kein Qualitätskriterium.

| Gewichte / Graph | Kosinus Schicht 0 → 20 | Relative zentrierte Varianz 0 → 20 | Zentrierter Beteiligungsrang 0 → 20 |
|---|---:|---:|---:|
{chr(10).join(rank_rows)}

Die Kosinusähnlichkeit nimmt in allen vier Bedingungen ab, während die relative zentrierte Streuung zunimmt. Die Rangverläufe zeigen keinen einheitlichen Kollaps. **Die einfache Erklärung „mehr Kanten macht alle Spieler gleich“ wird durch diesen Fall nicht gestützt.** Ein einzelner Fall schließt Oversmoothing in anderen Clips, Teilräumen oder im Training nicht aus; er erklärt auch nicht den gesamten G02-Rückstand.

![Schichtdiagnose eines bekannten TRAIN-Clips](schichten.png)

Alle Linien mitteln Messungen innerhalb der zwei Teams über alle 16 Zeitpunkte; die Zeitpunkte sind keine unabhängigen Leistungsstichproben. Kosinusachse ausdrücklich vergrößert. [Alle 84 Schichtmittel](schichtmittel.csv). Die wissenschaftliche Warnung, hohe Kosinusähnlichkeit allein als Oversmoothing zu interpretieren, wird auch in [Zhang et al., ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e830d5039c08492baff635fb8beac4a0-Abstract-Conference.html) diskutiert; diese Arbeit diagnostiziert unser konkretes Modell nicht.

## 4. Gekreuzte Gewichte und Graphen: Empfindlichkeit, kein Leistungsgewinn

| Gewichte | Graph | Vorhersage | Größte Softmax-Ausgabe | Bedingung |
|---|---|---|---:|---|
{cross_rows}

Insbesondere der Graphwechsel bei eingefrorenen Originalgewichten ändert in diesem Fall die Entscheidung deutlich. Die größte Softmax-Ausgabe ist keine kalibrierte Wahrscheinlichkeit, dass die Vorhersage stimmt. Die gekreuzten Varianten sind nicht auf ihrer jeweiligen Eingabe trainiert; weder ihre Konfidenz noch ihre Entscheidung belegt eine Verbesserung. Das Label des Einzelfalls wurde nicht zur Auswahl oder Bewertung dieser Diagnose verwendet.

## 5. Nachweise und Grenzen

- Exakter OpenSportsLib-Commit `b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68`, fünf Quelldateien mit Git-Blob-/SHA-256-Prüfung. Der Trackingparser stimmt zusätzlich mit dem früheren nativen Prüfnachweis überein.
- Originale Klassendefinitionen unverändert aus den gepinnten Dateien extrahiert und die drei Trackingkomponenten ausdrücklich zusammengesetzt; vollständiges striktes Laden beider Zustände mit jeweils 180.510 Parametern. Unbenutzte Videobibliotheken wurden dabei nicht importiert.
- Rohdatei-, numerische Merkmals- und Auditprüfsummen stimmen; Rollenvarianten haben identische numerische Eingaben, native Kantenanzahlen reproduziert. Spieltrennung der passenden OOF-Gewichte geprüft.
- Beide historischen Float32-Entscheidungen und ihre gespeicherten Konfidenzen lokal exakt reproduziert: maximale Konfidenzabweichung **0,0**. Lokales Torch 2.14.1 CPU gegenüber nativ 2.12.1 CUDA; PyG jeweils 2.8.1. Das belegt keine allgemeine Gleichheit dieser Umgebungen.
- Schichtdiagnose in Float64. Alle **80 GIN-Schichtrechnungen** durch eine explizite dichte Adjazenz-/Linear-/Normierungsrechnung geprüft, maximale Abweichung 0,0.
- Alle **4.032 Messzeilen** unabhängig aus den gespeicherten Vektoren mit Torch-Paarabständen und Gram-Matrizen statt NumPy-Zentrierung/SVD nachgerechnet. Größte Abweichung {proof['max_independent_metric_difference']:.3g}. Vollständige IDs und Strukturzähler aller 62.159 Clips erneut geprüft.
- Vier gezielte Tests für die Diagnosemetriken bestanden. Keine eingefrorenen Trainingsprogramme oder Schwellen geändert; kein neues Training, keine offizielle Validierungs-/Testauswertung, keine zusätzlichen Videos und keine Submission. Die bisher betrachteten G01-Spiele bleiben Entwicklungsevidenz.

[Unabhängiger Prüfnachweis](independent-check.json). Die vollständigen Rohbefunde und Prüfsummen stehen im lokalen `runs/graph-diagnosis-20261030/`; [Dateiverzeichnis mit SHA-256](evidence-manifest.json). Im Rohfeld `population.json/totals/*/within_clip_edge_count_std` ist der Name historisch missverständlich: Es enthält die globale Zeitpunkts-Standardabweichung. Für den Bericht wird ausschließlich das korrekt benannte Wurzelfeld `mean_within_clip_edge_count_std` verwendet.

## 6. Was ich als nächsten Versuch vorschlage

**Zuerst eine kleine kontrollierte Prüfung der Aggregation**, bevor wir weitere Rollen oder komplizierte Zweige ergänzen. Der unmittelbare Befund ist: mehr Nachbarn plus SUM ändern die Nachrichtenstärke. Ein sauberer nächster Vergleich wäre das Raster **Original-/ergänzte Rollen × SUM-/nachbarzahlnormierte Aggregation**, wobei die Selbstnachricht gleich bleibt. So ließe sich untersuchen, ob Normierung bei dichterem Graph hilft oder ob schon die Nachbarschaftsauswahl ungünstig ist. Die bisherigen beiden SUM-Varianten bleiben Referenzen; eine eventuelle Wiederverwendung ihrer eingefrorenen Ergebnisse müsste durch exakten Pipelineabgleich abgesichert werden.

Das ist eine **Hypothese und ein Vorschlag, kein gestarteter Versuch**. Mitteln kann auch nützliche Information über die Anzahl ähnlicher Nachbarn verlieren. Vor Umsetzung legen wir gemeinsam genaue Formel, Kontrollen, Rechenbudget und Abbruch-/Erfolgskriterien fest. Maßstab bleibt gepoolte Zehn-Klassen-BA gegen E01, mit einzelnen Folds, allen Klassen und Spielunsicherheit. Ein Anstieg nur gegenüber dem schwachen G02-Kandidaten reicht nicht zur Übernahme. Insbesondere GOAL (135 Fälle) und HIGH PASS (64 Fälle) behalten ihre vollständigen Zähler.

Eine anschließend getrennt zu prüfende Richtung sind wenige geometrisch begründete, direkte Interaktionen zwischen Ball, Mitspielern und Gegnern. Das passt zu unseren gemeinsamen Szenenbeobachtungen. Es wäre eine weitere Graphänderung und sollte nicht im selben Versuch mit der Aggregationsänderung vermischt werden.
'''
    (OUT / 'ERGEBNIS.md').write_text(text, encoding='utf-8')
    files = [p for p in WORK.rglob('*') if p.is_file() and 'dependencies' not in p.parts and '__pycache__' not in p.parts and not p.name.endswith('.b64')]
    files += [p for p in OUT.iterdir() if p.is_file() and p.name != 'evidence-manifest.json']
    files += [ROOT / p for p in ['gar_models/graph_diagnostics.py', 'tests/test_graph_diagnostics.py',
              'scripts/diagnose_graph_population.py', 'scripts/diagnose_known_graph_layers.py',
              'scripts/check_completed_topologies.py', 'scripts/check_graph_diagnosis.py', 'scripts/write_graph_diagnosis_report.py']]
    manifest = {}
    for path in sorted(set(files)):
        with path.open('rb') as f:
            manifest[path.relative_to(ROOT).as_posix()] = dict(bytes=path.stat().st_size, sha256=hashlib.file_digest(f, 'sha256').hexdigest())
    (OUT / 'evidence-manifest.json').write_text(json.dumps(dict(date='2026-10-30', files=manifest), indent=2), encoding='utf-8')
    print(json.dumps(dict(report=str(OUT / 'ERGEBNIS.md'), figure=str(OUT / 'schichten.png'), evidence_files=len(manifest)), ensure_ascii=False))


if __name__ == '__main__':
    main()

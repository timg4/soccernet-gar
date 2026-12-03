"""Render the independently verified E02 result in German."""
import csv
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def number(x, digits=4):
    return f'{x:.{digits}f}'.replace('.', ',')


def main():
    out = ROOT / 'reports/ENSEMBLE'; run = ROOT / 'runs/e02-results-20261029-r2'
    proof = json.loads((out / 'independent-check-2026-10-29.json').read_text())
    assert proof['passed']
    summary = json.loads((run / 'summary.json').read_text())
    passed = summary['predeclared_criterion_met']
    title = 'Kriterium erfüllt; vorläufiger Entwicklungsgewinn' if passed else 'Kriterium verfehlt; kein belastbarer Entwicklungsgewinn'
    metrics = summary['pooled_oof_metrics']; ci = summary['game_cluster_bootstrap']['gain_pp_percentile_95_interval']
    text = f'''# E02: {title}

Stand29. Oktober2026. Genau eine vorab festgelegte Mischung geprüft:50% E01 und50% zeitliches R01, vollständige zehn Softmax-Ausgaben nach Klassenausrichtung arithmetisch gemittelt. Bestehende sechs Fold-Checkpoints unverändert. Kein Training, keine Kalibrierung, keine Gewichts-/Klassen-/Schwellen-/Seed-Suche. [Vorabprotokoll](PROTOKOLL_2026-10-29.md).

**Hauptergebnis: Ensemble−E01 {number(summary['gain_pp'])} Prozentpunkte gepoolte Zehn-Klassen-BA**, beschreibendes95-%-Spielbootstrapintervall[{number(ci[0])}; {number(ci[1])}]. Positive Folds: {sum(g>0 for g in summary['fold_gains_pp'])}/3. Vorabkriterium {'erfüllt' if passed else 'nicht erfüllt'}. Keine automatische Übernahme oder Einreichung.

## Gesamtergebnis auf allen62.159 TRAIN-OOF-Clips

| Modell | Balanced Accuracy | Macro-F1 | Accuracy |
|---|---:|---:|---:|
'''
    for v in ['E01', 'temporal', 'mixture']:
        m = metrics[v]
        text += f'|{v}|{number(100*m["balanced_accuracy"])} %|{number(100*m["macro_f1"])} %|{number(100*m["accuracy"])} %|\n'
    text += '''
Diese internen Werte sind keine neuen Codabench-Testscores. Der Vergleich verwendet alle45 offiziellen TRAIN-Spiele in drei bekannten G01-Folds. Je Komponente lagen24 Trainingsspiele und sechs Auswahlspiele vor; die jetzigen Ausgaben stammen pro Fold aus den15 davon getrennten Bewertungsspielen. Die Hypothese wurde nach R01 und der gezielten Sichtung dreier PASS-Beispiele formuliert. G01 ist deshalb ausdrücklich Entwicklungsevidenz, kein unabhängiger Bestätigungs-Holdout. Kein Vergleichsgewicht wurde an diesen neuen Ergebnissen ausgewählt.

## Einzelne Folds

| Fold | E01 BA | Zeitliches R01 BA | Mischung BA | Mischung−E01, pp |
|---|---:|---:|---:|---:|
'''
    for i in range(3):
        fm = {v: next(r['metrics'] for r in summary['folds'] if r['fold'] == i and r['variant'] == v) for v in metrics}
        text += f'|{i}|{number(100*fm["E01"]["balanced_accuracy"])} %|{number(100*fm["temporal"]["balanced_accuracy"])} %|{number(100*fm["mixture"]["balanced_accuracy"])} %|{number(summary["fold_gains_pp"][i])}|\n'
    text += '''
Vorabkriterium: positiver gepoolter BA-Unterschied, mindestens zwei positive Folds und positive untere Intervallgrenze.10.000 gepaarte Ziehungen ganzer Spiele, Seed20261029; keine Einzelclip-Bootstrapannahme. Das Intervall berücksichtigt feste Vorhersagen, keine Neuinitialisierung oder adaptive Forschungsgeschichte; Folds teilen Trainingsspiele. Der Anteil fehlender Klassen wird im vollständigen JSON ausgewiesen.

## Alle zehn Klassen

| Klasse | Anzahl | E01 richtig / Recall | Zeitlich richtig / Recall | Mischung richtig / Recall | Mischung−E01: Beitrag zu Gesamt-BA, pp |
|---|---:|---:|---:|---:|---:|
'''
    for i, row in enumerate(metrics['E01']['per_class']):
        rows = [metrics[v]['per_class'][i] for v in ['E01', 'temporal', 'mixture']]
        cells = '|'.join(f'{r["correct"]} / {number(100*r["recall"],2)} %' for r in rows)
        text += f'|{row["label"]}|{row["support"]}|{cells}|{number(10*(rows[2]["recall"]-rows[0]["recall"]))}|\n'
    text += '''
Ein einzelner HIGH-PASS-Treffer verändert die gepoolte BA um0,15625pp, ein GOAL-Treffer um0,07407pp. Kleine Trefferänderungen nicht als stabilen Klassenfortschritt darstellen. Günstige Klassen-/Spielgruppen ersetzen das Zehn-Klassen-Gesamtergebnis nicht. Alle120 Kombinationen aus Modell × (drei Folds und gepoolt) × zehn Klassen mit Support, richtigen und vorhergesagten Anzahlen, Recall, Precision und F1 sind in [klassen-2026-10-29.csv](klassen-2026-10-29.csv) enthalten. [Vollständige native Zusammenfassung](summary-2026-10-29.json) enthält Konfusionsmatrizen und Spielzähler.

## Warum ist das ein anderer Versuch als R01?

In R01 wurden GNN-Kontext und Paarzweig gemeinsam gelernt. E02 verbindet dagegen die vollständigen Ausgaben zweier bereits trainierter und getrennt eingefrorener Modelle. Unterschiedliche Fehler können sich ausgleichen; die Mischung kann ebenso eine richtige Einzelentscheidung verschlechtern. Sie lernt keinen situationsabhängigen Gate-Mechanismus. Aus einem festen50/50-Versuch folgt keine Aussage über sämtliche möglichen Mischungen, und wir suchen nach diesem Ergebnis keine günstigeren Gewichte.

## Technische und unabhängige Nachweise

PlanR2 SHA256 `cd97ece1206fc9be68bbe149b24cc689d46d66b7afc984ea1ebfa78ba5919bd8`, Quellarchiv SHA256 `32daabcac502b836ddea75e5ade09d2b21ed864d77de186f1363aeda32297721`. Alle31 Implementierungsdateien gegen lokales Programm und Archiv geprüft. Fünf zusätzliche Tests lokal/nativ bestanden: Klassenausrichtung, vollständige Vektoren statt Gewinnerklassen, ungültige Klassen/Softmax-Werte und deterministische Gleichstände.

Alle sechs tatsächlichen Modellklassen streng auf CPU geladen,180.510 bzw.194.750 Parameter; keine Gradienten oder Optimierungsschritte. Labelblinder Leser projiziert Tracking-/Zeitspalten und hält Eventmetadaten/Beispiellabels aus dem Modellpfad. Neue Kollation gegen die eingefrorene ursprüngliche Kollation auf deterministischen Eingabeprüffällen einschließlich vorhandenen Slotroutings getestet. Alle ursprünglichen historischen Klassenentscheidungen über vollständige62.159 IDs pro Komponente exakt reproduziert. Die vorab gewählte CPU/GPU-Toleranz für maximale Softmax-Abweichung beträgt1e−5. Checkpoints unverändert vor/nach Inferenz.

Das Framework legt beim Lesen seiner Konfiguration zusätzliche Ausführungsverzeichnisse an. Die gewählten Checkpoints, ursprünglichen Konfigurationen, Programme und Vorhersagen werden nicht ersetzt; deren Prüfsummen werden im Export erneut geprüft. Neue Ergebnisse liegen ausschließlich im eigenen E02-Ergebnisordner.

Unabhängige lokale Nachprüfung aller IDs,24/6/15 Spieltrennung,31 Codehashes, sechs Komponentenbezüge, vollständiger Klassenvektoren, fester Mischung, sklearn-Metriken aller Folds und gepoolt, Klassen-/Konfusionszähler sowie Spielbootstrap. Gewichte aller sechs Komponenten und Vektoren lokal mit Einzeldateiprüfsummen gesichert. [Unabhängige Kontrolle](independent-check-2026-10-29.json).

CPU-Array1888689 und Zusammenfassung1888690; keine H100. Zusammengezählte reine Inferenzzeit beider Modelle über alle drei Aufgaben: ''' + number(summary['cpu_inference_seconds'], 2) + ''' Sekunden, parallelisierte Aufgaben; das ist weder verstrichene Gesamtzeit noch CPU-Kernstunden. Slurm-Laufzeiten separat dokumentiert. Kein offizielles Validierungs-/Testlesen, keine neuen Videos und keine Submission.

Der Rollenvergleich bleibt getrennt vorbereitet. Ein zukünftiger neuer Versuch braucht eine eigene vorab festgelegte Frage und Kontrolle; keine automatische weitere Gewichtssuche oder Gate-Ausbildung.
'''
    (out / 'ERGEBNIS_2026-10-29.md').write_text(text, encoding='utf-8')
    shutil.copyfile(run / 'summary.json', out / 'summary-2026-10-29.json')
    with (out / 'klassen-2026-10-29.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['scope', 'variant', 'label', 'support', 'correct', 'predicted', 'recall', 'precision', 'f1'])
        writer.writeheader()
        for row in summary['folds']:
            for c in row['metrics']['per_class']:
                writer.writerow(dict(scope=f'fold-{row["fold"]}', variant=row['variant'], **c))
        for v, m in metrics.items():
            for c in m['per_class']:
                writer.writerow(dict(scope='pooled-oof', variant=v, **c))
    print(title)


if __name__ == '__main__':
    main()

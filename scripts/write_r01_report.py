"""Write the verified German R01 result and role-audit report, without changing research plans."""
import csv
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def pct(value, digits=2):
    return f'{100 * value:.{digits}f}'.replace('.', ',')


def main():
    out = ROOT / 'reports/RELATIONEN'
    folder = ROOT / 'runs/r01-results-20261029'
    proof = load(out / 'independent-check-2026-10-29.json')
    assert proof['passed']
    source_check = load(out / 'inspection-source-check-2026-10-29.json')
    assert source_check['passed']
    summary = load(folder / 'summary.json')
    shutil.copyfile(folder / 'summary.json', out / 'summary-2026-10-29.json')
    metrics = summary['pooled_oof_metrics']
    text = '''# R01 abgeschlossen: kein Fortschritt bei Balanced Accuracy

Stand: 29. Oktober 2026. Alle sechs Vollaufgaben im Array1886616 sowie Zusammenfassung1886617 sind erfolgreich abgeschlossen. Das vorab festgelegte Erfolgskriterium ist **nicht erfüllt**. Weder den punktweisen noch den zeitlichen Relationszweig übernehmen; E01 bleibt die vorläufige Arbeitsreferenz.

## Was wurde getestet?

R01 ergänzt das bestehende Tracking-GNN um einen Paarzweig für Ball–Spieler und gerichtete Gegenspielerpaare. Die punktweise Kontrolle verarbeitet jeden Zeitpunkt getrennt, die zeitliche Variante zusätzlich den Verlauf über fünf benachbarte Originalframes. Das ist ein spezifischer Paarzweig mit zeitlichen Faltungen; es testet noch kein vollständiges zeitliches GNN oder geometrische Kantenmerkmale im Message Passing.

Beide verwenden dieselben16 ursprünglichen Zeitpunkte, acht Trackingmerkmale, denselben Trainings-/Auswahlablauf und eine gemeinsame Initialisierung der gemeinsamen Modellteile. Keine zusätzlichen Quellflags, keine festen Kontakt- oder Ballbesitzregeln. Drei feste G01-Folds, jeweils24 Trainingsspiele, sechs innere Auswahlspiele und15 äußere Bewertungsspiele; insgesamt62.159 OOF-Vorhersagen aus45 offiziellen TRAIN-Spielen pro Modell. Auswahl über innere BA/max, maximal100 Epochen, gewichtetes Sampling mit4.000 Ziehungen je Klasse/Epoche, Adam0,001, Cross-Entropy ohne Klassengewichte, Scheduler weiter Loss/min. Seed42; keine nachträgliche Seed- oder Schwellenwahl.

## Gesamtergebnis

| Modell | Balanced Accuracy | Macro-F1 | Accuracy |
|---|---:|---:|---:|
'''
    for v, name in [('E01', 'E01-Referenz'), ('pointwise', 'R01 punktweise'), ('temporal', 'R01 zeitlich')]:
        m = metrics[v]
        text += f'|{name}|{pct(m["balanced_accuracy"], 4)} %|{pct(m["macro_f1"], 4)} %|{pct(m["accuracy"], 4)} %|\n'
    text += '''
Die zeitliche Variante hat gegenüber E01 höhere Accuracy und Macro-F1, aber **niedrigere BA**. Diese Nebenmetriken ersetzen das Wettbewerbsziel nicht. Interne G01-Werte sind nicht mit dem Codabench-Testscore gleichzusetzen.

| Vergleich | Δ BA in pp | Beschreibendes 95-%-Spielbootstrap | Positive Folds |
|---|---:|---:|---:|
'''
    for name, row in summary['comparisons'].items():
        lo, hi = row['game_cluster_bootstrap']['gain_pp_percentile_95_interval']
        text += f'|{name}|{row["gain_pp"]:+.4f}|[{lo:+.4f}; {hi:+.4f}]|{sum(g > 0 for g in row["fold_gains_pp"])}/3|\n'
    text += '''
Gepaarte Ziehung ganzer Spiele,10.000 Wiederholungen, eingefrorener Seed20261031. Alle Wiederholungen enthalten alle zehn Klassen. Unabhängige Gegenrechnung über Spielhäufigkeitsgewichte stimmt innerhalb1e−12 überein. Das Intervall beschreibt feste Vorhersagen, keine Unsicherheit durch erneutes Training oder unsere bisherige adaptive Forschung. G01-Spiele sind inzwischen **Entwicklungsevidenz**, kein frischer Holdout; die Folds teilen Trainingsspiele.

Das primäre Kriterium verlangte positive gepoolte BA gegenüber punktweise, mindestens zwei positive Folds und eine positive untere Intervallgrenze; zusätzlich positive gepoolte BA gegenüber E01 und mindestens zwei positive Folds. Bereits der Kontrollvergleich erreicht nur einen positiven Fold und ein Intervall, das null einschließt. Gegen E01 verlieren beide Zweige in allen drei Folds.

## Einzelne Folds

| Fold | E01 BA | Punktweise BA | Zeitlich BA | Zeitlich−E01, pp |
|---|---:|---:|---:|---:|
'''
    for f in range(3):
        m = {v: next(r['metrics'] for r in summary['folds'] if r['fold'] == f and r['variant'] == v) for v in metrics}
        text += f'|{f}|{pct(m["E01"]["balanced_accuracy"], 4)} %|{pct(m["pointwise"]["balanced_accuracy"], 4)} %|{pct(m["temporal"]["balanced_accuracy"], 4)} %|{100*(m["temporal"]["balanced_accuracy"]-m["E01"]["balanced_accuracy"]):+.4f}|\n'
    text += '''
## Alle zehn Klassen: gepoolt richtig/Anzahl und Recall

| Klasse | Anzahl | E01 richtig / Recall | Punktweise richtig / Recall | Zeitlich richtig / Recall | Zeitlich−E01: Beitrag zur Gesamt-BA, pp |
|---|---:|---:|---:|---:|---:|
'''
    for i, row in enumerate(metrics['E01']['per_class']):
        items = [metrics[v]['per_class'][i] for v in ['E01', 'pointwise', 'temporal']]
        cells = '|'.join(f'{r["correct"]} / {pct(r["recall"])} %' for r in items)
        contribution = 10 * (items[2]['recall'] - items[0]['recall'])
        text += f'|{row["label"]}|{row["support"]}|{cells}|{contribution:+.4f}|\n'
    text += '''
Bei HIGH PASS verliert die zeitliche Variante sechs richtige Treffer gegenüber E01; das kostet allein0,9375pp Gesamt-BA. Vier verlorene GOAL-Treffer kosten weitere0,2963pp. Ein zusätzlicher HIGH-PASS-Treffer verändert unsere gepoolte BA bereits um0,15625pp, ein GOAL-Treffer um0,07407pp. Diese kleinen Zähler verlangen Vorsicht; sie rechtfertigen weder ein Tuning an Einzelfällen noch die Behauptung einer stabilen Ursache. Auch FREE KICK, TACKLE, SHOT und THROW IN verlieren Recall. Einzelne Verbesserungen bei CROSS, HEADER, OUT und PASS sind kein Gesamtgewinn.

Alle120 Kombinationen aus drei Modellen × (drei Folds plus gepoolt) × zehn Klassen mit Support, richtigen und vorhergesagten Anzahlen, Recall, Precision und F1 stehen in [klassen-2026-10-29.csv](klassen-2026-10-29.csv). Das vollständige JSON enthält zusätzlich Konfusionsmatrizen und Spielzähler: [native Zusammenfassung](summary-2026-10-29.json).

## Provenienz und unabhängige Kontrolle

- Eingefrorener R3-Plan SHA256 `c7780151a31a5833fdaa753df652b8d76cfd05b21dc504806b2dd82350fdb836`; Quellarchiv SHA256 `a87b5f25b12ed3b544342abf3652b31eb8b920fdc85af5454d6b85072e4d01da`. Alle20 eingefrorenen lokalen Implementierungsdateien und Archivinhalte stimmen.
- Native Sicherung16MB mit102 Dateien; Archiv-SHA256 `6f0e584ed493a5018a9e2d6c93e78a2378559fe8852f95527e360134c09f48ed`. Lokal vollständig geprüft, nur reguläre Dateien innerhalb des Zielordners entpackt. Gewichte, Rohvorhersagen und manifeste Spielaufteilungen liegen privat unter `runs/r01-results-20261029`.
- Pro Fold vollständige IDs,24/6/15 getrennte Spielmengen, konsistente Labels/Spielzuordnung und vollständige OOF-Abdeckung unabhängig geprüft. E01-Evidenz gegen die im Plan registrierten Prüfsummen geprüft.
- Alle sechs ausgewählten Modelle nativ auf CPU mit tatsächlicher Modellklasse streng geladen; lokal Gewichte mit `weights_only=True`, Endlichkeit, Metadaten, Architektur-/Quell-/Planbezug und Prüfsummen geprüft. Auswahlepochen: punktweise59/66/76, zeitlich97/73/78.
- Gespeicherte, aus dem ausgewählten Checkpoint erneut berechnete innere Vorhersagen mit den ursprünglichen Epochenausgaben lokal vollständig verglichen: null abweichende Klassen, Konfidenzabweichungen höchstens1e−6. Keine neue vollständige lokale Inferenz behauptet. Native Modelle wurden vor äußerer Bewertung eingefroren; Berichte verknüpfen identische Checkpointhashes.
- Alle gepoolten und einzelnen Fold-Metriken mit sklearn nachgerechnet; alle zehn Klassen, Konfusionsmatrizen, Precision/F1 und Spielzähler stimmen. [Unabhängiger Nachweis](independent-check-2026-10-29.json).
- Sechs vollständige H100-Aufgaben zusammen7:04:54 Stunden; Zusammenfassung20 Sekunden CPU. Ausführungszeit ist nicht Trainingszeit allein. Mit den dokumentierten GPU-Fehlstarts/Hardwareproben7:05:58 Stunden, frühere wissenschaftliche Smokes separat. Keine neue Trainingsvariante, offizielle Validierungs-/Testauswertung oder Submission im Zuge dieser Auswertung.

## Gemeinsame Diagnose und nächster Kandidat

Drei Fälle sind nach der **vorab fixierten** Auswahl vorhanden: PASS/TACKLE mit vollständigem Ball, je ein Fall punktweise-falsch/zeitlich-richtig, punktweise-richtig/zeitlich-falsch sowie beide-richtig mit16 sichtbaren Ballframes. Innerhalb jeder Kategorie kleinste SHA256 von `20261101` plus Clip-ID; Kandidatenzahlen2349/2046/11645. Die unabhängige Auswahl stimmt. Bewusst ausgewählte Diagnosefälle sind keine Leistungsstichprobe. IDs und Zuordnungen stehen im privaten Export; die Ansicht zeigt Labels/Vorhersagen zunächst nicht.

Alle48 Frames und1.104 Objektbeobachtungen zusätzlich direkt gegen die drei originalen TRAIN-Parquets nachgeprüft: Koordinaten, Ballhöhen, Quellzeiten, Framenummern, Identitäten, Quellflags und fehlende Beobachtungen stimmen. Keine Zwischenpositionen oder zusätzlichen Videos. [Quellprüfung](inspection-source-check-2026-10-29.json).

Beobachtungsauftrag für FallA: **Welche Mannschaft ist zu Beginn ballnah, wohin bewegt sich der Ball, und nähert sich ein Gegenspieler tatsächlich rechtzeitig?** Ballhöhe und VISIBLE/ESTIMATED mitlesen. Nähe in der Draufsicht beweist keinen Kontakt. Zuerst eigene Beobachtung, erst danach aufdecken.

R01 widerlegt weder zeitliche Information noch GNNs insgesamt. Es liefert negative Evidenz für genau diesen zusätzlichen Paarzweig im festgelegten Rezept; eine einzelne Ursache ist nicht identifiziert. Nächster konkreter Kandidat ist der inzwischen vollständig technisch geprüfte Rollenvergleich am bestehenden E01-GNN. [Rollenbefund](../GNN/ROLLEN_ERGEBNIS_2026-10-29.md), [kontrollierter Versuch als Entwurf](../GNN/ROLLEN_VERGLEICH_ENTWURF_2026-10-29.md). Noch kein neuer Startauftrag und keine geänderten R01-Regeln.
'''
    (out / 'ERGEBNIS_2026-10-29.md').write_text(text, encoding='utf-8')
    with (out / 'klassen-2026-10-29.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['scope', 'variant', 'label', 'support', 'correct', 'predicted', 'recall', 'precision', 'f1'])
        writer.writeheader()
        for row in summary['folds']:
            for cls in row['metrics']['per_class']:
                writer.writerow(dict(scope=f'fold-{row["fold"]}', variant=row['variant'], **cls))
        for v, m in metrics.items():
            for cls in m['per_class']:
                writer.writerow(dict(scope='pooled-oof', variant=v, **cls))
    roles = load(ROOT / 'reports/GNN/role-audit-2026-10-28.json')
    assert load(ROOT / 'reports/GNN/role-independent-local-check-2026-10-29.json')['passed']
    before, after = roles['before'], roles['after']
    role_text = '''# Rollen technisch vollständig geprüft

Stand29. Oktober2026. **Der Rollenvergleich ist technisch vorbereitet; eine Verbesserung der Modellleistung ist noch nicht getestet.** Der unveränderte Parser/Kantenbauer wurde auf allen62.159 ursprünglichen TRAIN-Clips aus45 Spielen und allen zehn Klassen geprüft. Die Ergänzung ist eindeutig zuordenbar, ohne blockierende Konflikte und ohne numerische Quellabweichungen außerhalb der Rollen.

Die alte Trackingquelle bleibt erhalten. Nur fehlende `positionGroup`-Einträge werden an exakt passenden alten Zeitpunkten anhand Clip, Spiel, Periode, Zeit, Team und Trikotnummer aus der gepinnten offiziellen dichteren TRAIN-Quelle übernommen. Bekannte Rollen werden erhalten; alte leere Frames bleiben leer. Die zusätzlichen zeitlichen Zeilen werden nicht als Modelleingabe übernommen. Eventlabels/-metadaten sind keine Eingaben in diese Zuordnung.

| Merkmal | Vorher | Nachher |
|---|---:|---:|
'''
    for name, key, is_rate in [('Fehlende Rolle je gültiger Spielerbeobachtung', 'player_roles_missing', True),
                               ('Frames mit Spielern ohne direkte Spieler-Spieler-Kanten', 'frames_without_direct_player_edges', True),
                               ('Isolierte gültige Spielerbeobachtungen', 'player_observations_isolated', True),
                               ('Isolation bei fehlendem Ball', 'isolated_without_ball', True),
                               ('Gerichtete Kanten insgesamt', 'directed_edges', False)]:
        a, b = (before['rates'][key], after['rates'][key]) if is_rate else (before[key], after[key])
        role_text += f'|{name}|{pct(a, 5)+" %" if is_rate else a}|{pct(b, 5)+" %" if is_rate else b}|\n'
    role_text += '''
17.614.041 Rollen ergänzt;4.243.168 vorhandene Rollen erhalten;4.587 von21.861.796 gültigen Spielerbeobachtungen bleiben ohne Rolle. Alle826 alten vollständig leeren Spielerframes bleiben erhalten.1.042.420 zuvor isolierte gültige Spielerbeobachtungen sinken auf363. Bei vorhandenem Ball waren Spieler schon vorher nicht isoliert: Ballverbindungen bilden weiterhin indirekte Wege. Direktverbindungen zwischen Gegnern werden hier nicht ergänzt; deren Zwei-Hop-Erreichbarkeit bleibt94,53%. Mehr Verbindungen allein beweisen keinen Leistungsgewinn.

## Alle zehn Klassen

Die Prozente zählen Spieler-Frame-Beobachtungen bzw. Frames mit Spielern, keine unabhängigen Ereignisse und keine BA.

| Klasse | Clips | Rolle fehlt vorher | Rolle fehlt nachher | Frames ohne Spieler-Spieler-Kante vorher / nachher |
|---|---:|---:|---:|---:|
'''
    for name, group in sorted(roles['by_class'].items()):
        a, b = group['before'], group['after']
        role_text += f'|{name}|{a["clips"]}|{pct(a["rates"]["player_roles_missing"], 5)} %|{pct(b["rates"]["player_roles_missing"], 5)} %|{pct(a["rates"]["frames_without_direct_player_edges"], 3)} / {pct(b["rates"]["frames_without_direct_player_edges"], 3)} %|\n'
    role_text += '''
## Prüfungen und Grenzen

Die numerischen Merkmale aller ursprünglichen Beobachtungen wurden nativ mit dem gepinnten Referenzparser vor/nach Ergänzung exakt verglichen. Alle ursprünglichen Kanten bleiben erhalten. Keine Zeit-, Positions-, Ballhöhen-, Quellflag- oder Verfügbarkeitsänderung, keine erfundenen Messungen. Die lokale unabhängige Kontrolle prüft sämtliche IDs, Spiel-/Klassengruppen, Einzelclip-Merkmalsfingerprints, fünf Rollentabellen, Prüfsummen sowie alle Zähler/Raten. Sie führt nicht alle Rohparquets erneut lokal aus. Acht neue Rollen-Regressionsprüfungen lokal und nativ bestanden; ursprünglicher Parser und eingefrorener R01-Code unverändert.

Quellrevision alt `589eba2aaa71da6c3fda7c2e6396e9fd6610a369`, ergänzende TRAIN-Quelle `32c840210b7d08d06976e7f9457dfff79fb2da99`. Sieben feste Quelldateien mit veröffentlichten LFS-Prüfsummen, zusammen5.037.010.355Bytes, auf MUSICA bereitgestellt; keine zusätzlichen Videos. Source-Staging1886890 erfolgreich1:14, Rollenaudit1886891 erfolgreich5:37, beide CPU ohne GPU. Lokale Sicherung der Prüfberichte und fünf Rollentabellen rund12MB, ohne die5GB Quelle unnötig zu duplizieren.

Plan-SHA256 `ee83d93d338b8b3f665acbd18cdbd10d6d8f359e6e5bd7f3c2a9a9cf86c55c6e`; Quellarchiv-SHA256 `eb2b52b54bd7908e06cf459d74997ef575a6ca1a66239e118e19f8b0753f239b`; Audit-SHA256 `b9c67515135cb3ff4d227852b63c6cb82971689415ed971d903583cf46ce87a3`.

Die Quelle kann selbst ungenaue Rollen enthalten; technische Konsistenz beweist keine perfekte taktische Annotation. Ob vollständigere Rollenverbindungen helfen oder zu viel Nachbarinformation vermischen, ist die offene Forschungsfrage. Kein neuer trainierter Rollenklassifikator, keine offizielle Validierungs-/Testauswertung und keine Submission.

Nachweise: [vollständiger Audit](role-audit-2026-10-28.json), [lokale unabhängige Kontrolle](role-independent-local-check-2026-10-29.json), [fixierter technischer Plan](role-plan-2026-10-28.json). Nächster Schritt: [konkreter kontrollierter Entwurf](ROLLEN_VERGLEICH_ENTWURF_2026-10-29.md).
'''
    (ROOT / 'reports/GNN/ROLLEN_ERGEBNIS_2026-10-29.md').write_text(role_text, encoding='utf-8')
    print('Written R01 report, 120 class rows, and complete role-audit report.')


if __name__ == '__main__':
    main()

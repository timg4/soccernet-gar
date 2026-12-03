"""Write the independently verified G02 comparison and all class/fold evidence."""
import csv
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'runs/g02-results-20261029';OUT=ROOT/'reports/GNN/G02'


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def n(x,d=4):return f'{x:.{d}f}'.replace('.',',')


def main():
    proof=read(OUT/'independent-result-check.json');assert proof['passed']
    s=read(RUN/'summary.json');a=s['pooled_oof_metrics']['original'];b=s['pooled_oof_metrics']['completed'];ci=s['game_cluster_bootstrap']['gain_pp_percentile_95_interval']
    plan=read(RUN/'plan.json');assert not s['predeclared_criterion_met']
    checks=read(RUN/'checkpoint-checks.json');times={v:sum(read(RUN/f'fold-{i}-{v}/result.json')['training_seconds'] for i in range(3)) for v in ['original','completed']}
    text=f'''# G02 abgeschlossen: ergänzte Rollen verschlechtern diese Graphkonfiguration

Stand29. Oktober2026. **Alle sechs vollständigen Läufe und die Zusammenfassung erfolgreich; Vorabkriterium verfehlt. Keine Übernahme des Kandidaten.** Die Rolle-Ergänzung verändert in diesem Versuch ausschließlich die vom unveränderten Referenz-Kantenbauer erzeugten Nachbarschaften. Vollständigere Rollen sind in dieser Architektur kein belegter Leistungsgewinn.

## Hauptbefund

| Variante | Balanced Accuracy | Macro-F1 | Accuracy |
|---|---:|---:|---:|
|Originalrollen|{n(100*a['balanced_accuracy'])} %|{n(100*a['macro_f1'])} %|{n(100*a['accuracy'])} %|
|Ergänzte Rollen|{n(100*b['balanced_accuracy'])} %|{n(100*b['macro_f1'])} %|{n(100*b['accuracy'])} %|

**Ergänzt−original: {n(s['gain_pp'])} Prozentpunkte BA**, beschreibendes95-%-Spielbootstrapintervall[{n(ci[0])}; {n(ci[1])}]. Alle drei Folds negativ. Das vorab fixierte Kriterium verlangte positive gepoolte BA, mindestens zwei positive Folds und eine positive untere Intervallgrenze. Keine Bedingung für einen positiven Gesamtbefund erfüllt.

10.000 gepaarte Ziehungen ganzer Spiele, Seed20261029; jede Ziehung enthält alle zehn Klassen. Unabhängige Berechnung mit Spielhäufigkeitsgewichten stimmt innerhalb1e−12 überein. Das Intervall beschreibt feste Vorhersagen und berücksichtigt weder erneutes Training noch unsere adaptive Forschungshistorie. Alle45 G01-Spiele sind bekannte **Entwicklungsevidenz**; Folds teilen Trainingsspiele. Kein neuer Wettbewerbsscore oder unabhängiger finaler Holdout.

## Was genau wurde verändert?

Sechs frisch trainierte Modelle, je original/ergänzt pro Fold; identische Anfangsgewichte mit Seed42. Beide Varianten verwenden dieselbe neue Loaderklasse auf denselben Originaldateien. Die Ergänzung übernimmt ausschließlich fehlende `positionGroup`-Felder aus den bereits geprüften offiziellen dichteren TRAIN-Quellen an den16 ursprünglichen Zeitpunkten. Bestehende Rollen, Koordinaten, Ballhöhen, Displacements, Zeitpunkte, Flags und fehlende Beobachtungen bleiben erhalten. Die Rolle ist kein zusätzliches numerisches Knotenmerkmal; sie steuert Kanten.

Unverändertes GIN-Trackingmodell mit20 Schichten, räumlichem Mean-/zeitlichem Max-Pooling mit Positionskodierung,180.510 trainierbaren Parametern und acht numerischen Merkmalen. Keine zusätzliche zeitliche Dichte, Gegnerkanten, R01-Paarzweige, Ensembles, harten Besitzregeln oder Kalibrierung. Originaler Trainerdispatcher und Trackingtrainer einschließlich Loader, gewichteten Samplern, Augmentierungen und Scheduler-/Checkpointregeln. Je Fold24 Trainingsspiele, sechs innere Auswahlspiele,15 äußere Bewertungsspiele; insgesamt62.159 OOF-Vorhersagen pro Variante. [Eingefrorenes Vorabprotokoll](PROTOKOLL.md).

Die neue Kontrollvariante reproduziert **sämtliche alten E01-Klassenentscheidungen** in allen drei Folds. Größte Konfidenzabweichung gegenüber den alten GPU-Ausgaben3,58e−7. Damit ist der Rückstand kein Vergleich gegen eine inzwischen anders arbeitende Kontrollpipeline. Das identifiziert noch keine einzelne Ursache des Kandidatenfehlers.

## Einzelne Folds

| Fold | Original BA | Ergänzt BA | Differenz, pp |
|---|---:|---:|---:|
'''
    for i in range(3):
        fm={r['variant']:r['metrics'] for r in s['folds'] if r['fold']==i}
        text+=f'|{i}|{n(100*fm["original"]["balanced_accuracy"])} %|{n(100*fm["completed"]["balanced_accuracy"])} %|{n(s["fold_gains_pp"][i])}|\n'
    text+='''
## Alle zehn Klassen: gepoolt

| Klasse | Anzahl | Original richtig / Recall | Ergänzt richtig / Recall | Beitrag zur BA-Differenz, pp |
|---|---:|---:|---:|---:|
'''
    for x,y in zip(a['per_class'],b['per_class']):
        text+=f'|{x["label"]}|{x["support"]}|{x["correct"]} / {n(100*x["recall"],2)} %|{y["correct"]} / {n(100*y["recall"],2)} %|{n(10*(y["recall"]-x["recall"]))}|\n'
    text+='''
OUT verliert968 richtige Treffer, TACKLE988, PASS3.527, GOAL16 und HIGH PASS4. Der Rückgang allein bei OUT kostet2,3136pp Gesamt-BA; GOAL1,1852pp, HIGH PASS0,6250pp. HEADER gewinnt493 richtige Treffer und1,2368pp Gesamt-BA. CROSS, SHOT und THROW IN verbessern sich ebenfalls, sind aber kein Zehn-Klassen-Gesamtgewinn. Ein einzelner HIGH-PASS-Treffer verändert die gepoolte BA um0,15625pp, ein GOAL-Treffer um0,07407pp; kleine Zähleränderungen nicht als stabilen Durchbruch deuten.

Alle80 Kombinationen aus zwei Varianten × (drei Folds plus gepoolt) × zehn Klassen enthalten Support, richtig/vorhergesagt, Recall, Precision und F1: [klassen-2026-10-29.csv](klassen-2026-10-29.csv). [Vollständige native Zusammenfassung](summary-2026-10-29.json) enthält sämtliche Konfusionsmatrizen und Spielzähler.

## Beschreibende Fehlerdiagnose nach abgeschlossenem Vergleich

Aus denselben bereits ausgewerteten Vorhersagen, ohne neue Clips oder Modelländerungen:

- OUT→TACKLE:98→510; OUT→HEADER:51→238.
- TACKLE→HEADER:1.003→2.068.
- PASS→TACKLE:3.287→5.100; PASS→FREE KICK:2.519→4.090.
- GOAL→SHOT:38→52.

Dies beschreibt die Fehlerverteilung, keine nachgewiesene Ursache und keine neue unabhängige Leistungsprobe. Den HEADER-Gewinn isoliert als Fortschritt zu verkaufen wäre angesichts der übrigen Verluste falsch.

## Technische und unabhängige Prüfung

- Maschinenplan SHA256 `a0cc81f4d663f7528ca1795cffce7536b2aa75d0dc033dd3c5d15fb5cd47145f`; Quellarchiv SHA256 `ff05d4208c6bb2dda5a0420982b5c3761ccde0f1e59a1735ed7f37915b09e278`.33 unveränderte Programmdateien gegen lokale Quellen und Archiv geprüft, zehn Rollen-/Auditdateien gegen die lokal gesicherte vollständige Rollenprüfung abgeglichen.
- Frühere Vollprüfung aller62.159 Originalclips: numerische Merkmale vor/nach ursprünglicher Rollenergänzung exakt gleich. Neuer tatsächlicher Loader auf17 festen TRAIN-Clips mit allen zehn Klassen, leeren Frames und Slotwechseln geprüft: Referenz/Kontrolle identische Merkmale, Kanten und Anfangslogits; Kandidat identische Merkmale und exakt nach Rollencodes erzeugte Kanten, jeweils unaugmentiert und mit Trainingstransformationen. Laufzeitprüfung bindet jede geladene Originaldatei per SHA256 an die geprüfte Tabelle. Keine Behauptung einer zweiten vollständigen lokalen Rohparquet-Ausführung.
- Sieben neue Rollen-Regressionsprüfungen lokal/nativ bestanden. Zwei H100-Funktionsvarianten bestanden vor sechs Vollläufen; keine äußeren Qualitätswerte aus den Funktionstests verwendet.
- Alle62.159 IDs/45 Spiele/zehn Klassen vollständig, je Fold24/6/15 getrennte Spielmengen, unveränderte Labels/Manifeste und vollständige OOF-Abdeckung unabhängig überprüft. Sechs Anfangsgewichtsbezüge identisch, jeweils180.510 Parameter.
- Alle sechs ausgewählten Checkpoints nativ mit tatsächlichem TrackingModel streng auf CPU geladen; lokal `weights_only=True`, Endlichkeit, Klassenreihenfolge, Modell-/Datenfactory, Plan-/Rollen-/Quell-/Initialisierungsbezug und Prüfsummen geprüft. Gewählte Epochen unten.
- Alle inneren Vorhersagen aus den gewählten Checkpoints gegen die gespeicherte ursprüngliche Epoche lokal vollständig nachgerechnet: null abweichende Klassen, maximale Konfidenzabweichung<=1e−6. Gespeicherter BA/max-Wert passt zur ausgewählten Epoche. Kein erneutes vollständiges lokales Modellinferieren behauptet.
- Alle Fold-/OOF-Metriken mit sklearn nachgerechnet: zehn Klassen mit Anzahlen/Recall/Precision/F1, Konfusionsmatrizen und Spielzähler. Gepaarter Spielbootstrap und sämtliche Fold-Differenzen unabhängig geprüft. [Prüfbericht](independent-result-check.json).
- Lokale Sicherung mit92 Dateien und allen sechs ausgewählten Gewichten/Rohvorhersagen, Archiv13.280.081Bytes, SHA256 `c270847c97823df151f35601b07c672be350a4f9ac2cd6b52d9ba61fc7dbae3d`; alle Einzeldateihashes und sichere Entpackpfade geprüft. Privat unter `runs/g02-results-20261029`, native Sicherung unter dem festgelegten G02-Laufordner.

| Fold | Auswahlepoche original | Auswahlepoche ergänzt |
|---|---:|---:|
'''
    for i in range(3):
        epochs={c['variant']:c['epoch'] for c in checks if c['fold']==i};text+=f'|{i}|{epochs["original"]}|{epochs["completed"]}|\n'
    text+=f'''
## Ressourcen und Konsequenz

Funktionstest1888740 erfolgreich33s, CPU-Fortsetzung1888741 erfolgreich37s, sechs Vollaufgaben1888768 erfolgreich, CPU-Zusammenfassung1888769 erfolgreich21s. Summierte vollständige GPU-Aufgabenlaufzeiten10:29:21; einschließlich Funktionstest **10:29:54 H100-Stundenlaufzeit**, unter der18-Stunden-Grenze. Das ist die Summe der Aufgaben, nicht die verstrichene Dauer bei parallelem Training. Slurm-Zustände separat dokumentiert: [Abschlussnachweis](slurm-completion-2026-10-29.txt).

Summierte reine Trainingszeit original{n(times['original'],2)}s, ergänzt{n(times['completed'],2)}s, Verhältnis{n(times['completed']/times['original'],2)}. Der Kandidat benötigt also ungefähr1,88-mal so viel Trainingszeit und verliert BA. Mehr Kanten sind auch ein Rechenkostenfaktor, kein Qualitätsnachweis.

Die im Vollrollen-Audit festgestellte Kantenzahl steigt von70.643.466 auf192.849.584 über alle Originalframes. Bei20 Nachrichtenschichten könnte die stärkere Nachbarschaftsmischung Informationen ungünstig verteilen. Auch Sum-Aggregation, Gradverteilung und die Semantik der zusätzlichen Rollen sind mögliche Beiträge. Eine weitere offene Hypothese: Ursprüngliche Rollenlücken erzeugen Graphmuster, die mit Aufnahmesituation oder Klasse zusammenhängen könnten; die Ergänzung verändert auch diese Muster. Frühere Qualitätsaudits zeigten Klasseninformation in anderen Quellflags, aber ein entsprechender Rollenlücken-Effekt wurde hier nicht isoliert geprüft. **Oversmoothing, ein Rollenlücken-Signal oder eine einzelne Ursache sind nicht diagnostiziert.** Vollständigere Rollen widerlegen nicht den Nutzen von GNNs oder jeder Rollenrepräsentation; getestet wurde genau diese rollenabhängige Kantenregel im festen Rezept.

E01 bleibt Referenz. Keine Übernahme, neue Submission, nachträgliche Schwellen-/Gewichtssuche oder weitere Trainingsjobs aus diesem Ergebnis. Nächste Forschungsfrage gemeinsam festlegen: welche Beziehungen und geometrischen Nachrichten das GNN benötigt, statt pauschal mehr Verbindungen anzunehmen. Ein künftiger sparsamer Nachbarschafts- oder kantenmerkmalbasierter Versuch braucht eigene Kontrolle und vorab festgelegte Auswertung. Kein solcher Folgeversuch hier gestartet.
'''
    (OUT/'ERGEBNIS_2026-10-29.md').write_text(text,encoding='utf-8');shutil.copyfile(RUN/'summary.json',OUT/'summary-2026-10-29.json')
    with (OUT/'klassen-2026-10-29.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=['scope','variant','label','support','correct','predicted','recall','precision','f1']);writer.writeheader()
        for row in s['folds']:
            for cls in row['metrics']['per_class']:writer.writerow(dict(scope=f'fold-{row["fold"]}',variant=row['variant'],**cls))
        for v,m in s['pooled_oof_metrics'].items():
            for cls in m['per_class']:writer.writerow(dict(scope='pooled-oof',variant=v,**cls))
    print('Wrote verified G02 report and80 class rows.')


if __name__=='__main__':main()

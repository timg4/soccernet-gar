"""Report the independently verified fixed G04 mixture, including all class losses."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/GNN/G04';RUN=ROOT/'runs/g04-results-20261031'


def number(x,n=4):return f'{x:.{n}f}'.replace('.',',')


def main():
    proof=json.loads((OUT/'independent-check-20261031.json').read_text());assert proof['passed']
    s=json.loads((RUN/'summary.json').read_text());p=json.loads((OUT/'plan-20261031.json').read_text())
    target=OUT/'ERGEBNIS_2026-10-31.md';assert not target.exists()
    metrics=s['pooled_oof_metrics'];variants=['E01','MEAN','mixture'];names={'E01':'E01 / Original-SUM','MEAN':'Original-MEAN','mixture':'Feste 50/50-Mischung'}
    ci=s['game_cluster_bootstrap']['gain_pp_percentile_95_interval'];passed=s['predeclared_criterion_met']
    rows=[]
    for record in s['folds']:
        rows.extend(dict(scope='fold-'+str(record['fold']),variant=record['variant'],**row) for row in record['metrics']['per_class'])
    for variant,m in metrics.items():rows.extend(dict(scope='pooled',variant=variant,**row) for row in m['per_class'])
    with (OUT/'klassen-20261031.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    shutil.copyfile(RUN/'summary.json',OUT/'summary-20261031.json')
    table='\n'.join(f"|{names[v]}|{number(100*metrics[v]['balanced_accuracy'])} %|{number(100*metrics[v]['macro_f1'])} %|{number(100*metrics[v]['accuracy'])} %|" for v in variants)
    folds=[]
    for i in range(3):
        values={v:next(r['metrics'] for r in s['folds'] if r['fold']==i and r['variant']==v) for v in variants}
        folds.append('|'+str(i)+'|'+'|'.join(number(100*values[v]['balanced_accuracy'])+' %' for v in variants)+'|'+number(s['fold_gains_pp'][i])+'|')
    classrows=[]
    for i,row in enumerate(metrics['E01']['per_class']):
        values=[metrics[v]['per_class'][i] for v in variants]
        classrows.append('|'+row['label']+'|'+str(row['support'])+'|'+'|'.join(str(a['correct'])+' / '+number(100*a['recall'],2)+' %' for a in values)+'|'+number(10*(values[2]['recall']-row['recall']))+'|')
    rare=[]
    for label in ['GOAL','HIGH PASS']:
        for fold in range(3):
            a={v:next(row for row in next(r['metrics'] for r in s['folds'] if r['variant']==v and r['fold']==fold)['per_class'] if row['label']==label) for v in variants}
            rare.append('|'+label+'|'+str(fold)+'|'+'|'.join(f"{a[v]['correct']} / {a[v]['support']}" for v in variants)+'|')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(14,7),gridspec_kw={'width_ratios':[1.3,1]})
    y=np.arange(10);colors={'E01':'#167d9a','MEAN':'#929292','mixture':'#c77927'}
    for offset,variant in zip([-.24,0,.24],variants):
        ax.barh(y+offset,[100*r['recall'] for r in metrics[variant]['per_class']],height=.23,label={'E01':'E01','MEAN':'MEAN','mixture':'50/50'}[variant],color=colors[variant])
    labels=[('TACKLE' if r['label']=='PLAYER SUCCESSFUL TACKLE' else r['label'])+'  (n='+str(r['support'])+')' for r in metrics['E01']['per_class']]
    ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('Recall (%)');ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    ax.set_title('Alle zehn Klassen: Mischung und Komponenten',loc='left',pad=15)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.11),ncol=3,frameon=False)
    bx.scatter(s['fold_gains_pp'],[3,2,1],s=48,color='#777777')
    bx.hlines(0,ci[0],ci[1],color='#555555',linewidth=2.5);bx.plot(ci,[0,0],'|',color='#555555',markersize=12)
    bx.plot(s['gain_pp'],0,'D',color=colors['mixture'],markersize=9)
    for value,position in zip(s['fold_gains_pp']+[s['gain_pp']],[3,2,1,0]):bx.text(value,position+.15,'+'+number(value,2)+' pp',ha='center',fontsize=10)
    bx.axvline(0,color='#333333',linewidth=1);bx.set_xlim(-.4,3);bx.set_ylim(-.45,3.5)
    bx.set_yticks([3,2,1,0],['Fold 0','Fold 1','Fold 2','Gepoolt\n95-%-Intervall'])
    bx.set_xlabel('BA-Differenz zu E01 (Prozentpunkte)');bx.set_title('Primärer Vergleich: 50/50 minus E01',loc='left',pad=15);bx.grid(axis='x',alpha=.2)
    fig.suptitle('G04: feste SUM/MEAN-Mischung erfüllt das Entwicklungskriterium',x=.03,y=.97,ha='left',fontsize=15,weight='bold')
    fig.text(.03,.90,'78,48 % interne BA; +1,35 Prozentpunkte gegenüber E01; alle drei Folds positiv.',fontsize=11)
    fig.text(.03,.055,'62.159 TRAIN-Clips aus 45 bereits bekannten Entwicklungsspielen. Kein neuer Codabench-Score oder unabhängiger finaler Bestätigungs-Holdout.',fontsize=9)
    fig.text(.03,.025,'Rechts: gepaartes Spielbootstrapintervall für feste Vorhersagen; adaptive Forschung und erneutes Training nicht enthalten. TACKLE = PLAYER SUCCESSFUL TACKLE.',fontsize=9)
    fig.subplots_adjust(left=.20,right=.97,top=.81,bottom=.23,wspace=.52)
    fig.savefig(OUT/'ergebnis-20261031.png',dpi=160);fig.savefig(OUT/'ergebnis-20261031.svg');plt.close(fig)
    replay_max=max(r['max_confidence_difference'] for r in proof['replay_checks'])
    text=f'''# G04: feste SUM/MEAN-Mischung – positives Entwicklungsergebnis

Stand: 31. Oktober 2026. **Das vorab festgelegte Kriterium ist {'erfüllt' if passed else 'verfehlt'}.** Genau eine feste Mischung getestet: 50 % E01/Original-SUM und 50 % Original-MEAN, vollständige Zehn-Klassen-Wahrscheinlichkeiten. Keine neuen Fits, Kalibrierung, Klassenschwellen oder Mischgewichtssuche. [Vorabprotokoll](PROTOKOLL.md).

## Hauptergebnis

**Mischung: {number(100*metrics['mixture']['balanced_accuracy'])} % BA; gegenüber E01 +{number(s['gain_pp'])} Prozentpunkte.** Alle drei Folds positiv. Beschreibendes 95-%-Spielbootstrapintervall **[+{number(ci[0])}; +{number(ci[1])}] pp**.

| Modell | Balanced Accuracy | Macro-F1 | Accuracy |
|---|---:|---:|---:|
{table}

Die Mischung liegt außerdem beschreibend {number(100*(metrics['mixture']['balanced_accuracy']-metrics['MEAN']['balanced_accuracy']))} pp über MEAN allein. MEAN hat die etwas höhere Accuracy, die Mischung die höhere BA. Unsere Entscheidung richtet sich nach der Zehn-Klassen-BA.

**Dies ist ein Ergebnis auf bekannten Entwicklungsspielen, kein neuer Codabench-Testscore und keine unabhängige finale Bestätigung.** Keine automatische Übernahme oder Submission. G04 ist damit ein geeigneter Kandidat für den nächsten, getrennt festzulegenden Schritt; E01 bleibt die benannte Kontrollreferenz.

## Einzelne Folds und Unsicherheit

| Fold | E01 BA | MEAN BA | Mischung BA | Mischung−E01, pp |
|---|---:|---:|---:|---:|
{chr(10).join(folds)}

Vorabkriterium: positive gepoolte BA-Differenz, mindestens zwei positive Folds und positive untere 95-%-Intervallgrenze. 10.000 gepaarte Ziehungen ganzer Spiele, Seed 20261031. Null Ziehungen ohne vollständige zehn Klassen. Das Intervall wurde unabhängig mit Spielhäufigkeitsgewichten statt der produktiven Arraysummen reproduziert.

Alle 45 G01-Spiele waren bereits Entwicklungsevidenz, und die Idee folgte den betrachteten G03-Ergebnissen. Das Intervall beschreibt feste Vorhersagen; Unsicherheit durch erneutes Training, adaptive Forschungsentscheidungen und gemeinsame Trainingsspiele der Folds ist darin nicht enthalten. Die positive Grenze darf deshalb nicht als Garantie für unbekannte Wettbewerbsdaten verstanden werden.

![G04-Auswertung](<{(OUT/'ergebnis-20261031.png').as_posix()}>)

## Alle zehn Klassen, einschließlich Rückgängen

Jede Klasse hat in der BA dasselbe Gewicht. Die letzte Spalte zeigt ihren Beitrag zur gesamten BA-Differenz Mischung−E01.

| Klasse | Anzahl | E01 richtig / Recall | MEAN richtig / Recall | Mischung richtig / Recall | BA-Beitrag, pp |
|---|---:|---:|---:|---:|---:|
{chr(10).join(classrows)}

GOAL steigt von 81 auf **97/135** richtige Treffer, HIGH PASS fällt von 44 auf **43/64**. TACKLE fällt von 4.429 auf **4.220/7.716**, SHOT von 551 auf **544/720**, THROW IN von 1.591 auf **1.586/1.834**. CROSS, FREE KICK, HEADER, OUT und PASS verbessern sich gegenüber E01. Der Gewinn wird besonders von GOAL getragen; es gibt keinen allgemeinen Gewinn in jeder seltenen Klasse. Ein HIGH-PASS-Treffer entspricht 0,15625 pp Gesamt-BA, ein GOAL-Treffer etwa 0,07407 pp.

| Seltene Klasse | Fold | E01 richtig / Gesamt | MEAN richtig / Gesamt | Mischung richtig / Gesamt |
|---|---:|---:|---:|---:|
{chr(10).join(rare)}

Alle **120 Kombinationen** aus drei Varianten × (drei Folds plus gepoolt) × zehn Klassen mit Support, richtigen und vorhergesagten Anzahlen, Recall, Precision und F1: [vollständige Klassentabelle](klassen-20261031.csv). [Native Gesamtzusammenfassung](summary-20261031.json) enthält sämtliche Konfusionsmatrizen und Spielzähler.

## Was genau gemischt wurde

Pro Fold zwei bestehende, separat trainierte Modelle derselben Architektur mit jeweils 180.510 Parametern und identischer Originaleingabe. Der festgelegte Unterschied im Lernverfahren ist der parameterlose Nachbarreduzierer SUM beziehungsweise MEAN; dadurch unterscheiden sich auch die separat gelernten Gewichte. SUM-Komponenten sind die geprüften E01-Kontrollen aus G02, MEAN-Komponenten die Originalrollen-Modelle aus G03. Der separat wiederholte ergänzte Rollengraph ist keine Komponente.

Beide Modelle erhalten denselben Batch mit den ursprünglichen 16 Zeitpunkten und acht numerischen Merkmalen. Die sechs Checkpoints bleiben unverändert. Alle zehn Softmax-Werte werden anhand ihrer Klassennamen ausgerichtet; der arithmetische Mittelwert wird in float64 aus den gespeicherten float32-Werten berechnet. Die neue Klassifikation ist das Maximum dieses Vektors, keine Abstimmung nur der Gewinnerklassen und kein gelerntes Gate.

Komponentengleichstände behalten die Reihenfolge ihrer Checkpointklassen; Gleichstände der Mischung nutzen die vorab festgelegte alphabetische Reihenfolge. Die Wahrscheinlichkeiten wurden nicht kalibriert. Unterschiedliche Fehler motivierten diesen Test, sind aber keine Erklärung jedes einzelnen Gewinns oder eine Garantie für andere Mischgewichte.

## Technische und unabhängige Nachweise

- Sieben zusätzliche Tests lokal/nativ bestanden. CPU-Vorprüfung 1898583 erfolgreich, keine Paket-/Umgebungsänderung.
- Labelblinde Manifeste enthalten je Beispiel ausschließlich ID und Eingabeverweise. Der ursprüngliche geprüfte RoleTrackingDataset läuft im Modus `original`, prüft die Rohdateibytes gegen den Audit und liest nur Trackingfelder. Keine Rollenergänzung oder Inferenzaugmentierung.
- Echte Knotenmerkmale, Kanten und Batchzuordnung gegen den ursprünglichen beschrifteten Loader/Kollator auf vorab deterministisch gewählten Fällen mit allen zehn Klassen exakt geprüft. Labels gelangen nicht in die tatsächlichen Modellbatches.
- Alle sechs Komponenten nativ strikt geladen; ihre unveränderten Checkpoints stimmen mit der früheren unabhängigen G03-Prüfung überein. **Sämtliche historischen Klassenentscheidungen auf 62.159 Clips je Komponente reproduziert.** Größte CPU/GPU-Konfidenzabweichung {replay_max:.8g}, unter der vorab festgelegten E02-kompatiblen CPU-Grenze 1e−5.
- Alle 69 Exportdateien einschließlich sechs Gewichtedateien, vollständiger Vektoren und Eingabekopien lokal gesichert; Einzeldatei-/Archivhashes geprüft. Alle 64 eingefrorenen Programm-/Protokollquellen mit Archiv und lokalem Code abgeglichen.
- Vollständige IDs, 45 Spiele, ursprüngliche 24/6/15-Spieltrennung je Fold, alle zehn Klassen, native Klassenzuordnung, explizite Gleichstände, feste 50/50-Rechnung, Sklearn-Metriken aller Folds/OOF, Konfusions-/Spielzähler und Bootstrap unabhängig reproduziert.

Plan SHA-256 `47571fd86f68618b6314c816827a31be572f4b34ee05810d54b4bf3971138743`; Quellarchiv SHA-256 `71e90c922535a8d30651ef684bc4e9315592148d284927aadefd895bb3786e61`. [Unabhängiger Prüfnachweis](independent-check-20261031.json), [eingefrorener Plan](plan-20261031.json).

CPU-Array 1898584 vollständig erfolgreich: 2:23 / 2:15 / 2:19 min je Aufgabe, höchstens zwei gleichzeitig. Zusammenfassung 1898585 erfolgreich in neun Sekunden. Zusammengezählte reine Inferenzzeit {number(s['cpu_inference_seconds'],2)} Sekunden; dies ist weder gesamte verstrichene Zeit noch CPU-Kernstunden. **Keine GPU-Stunden und kein Training.** Keine offiziellen Validierungs-/Testdaten, neuen Videos oder Submission.

## Nächster Schritt zur Competition

Empfehlung: G04 als nächsten Entwicklungskandidaten nehmen und vorab ein finales Trainings-/Inferenzprotokoll für die Competition festlegen. Für neue Spiele brauchen wir ein festes endgültiges Modellpaar; die drei OOF-Paare sind die Grundlage dieser Entwicklungsauswertung. Ein Mittelwert über alle Foldmodelle wäre ein anderes, hier nicht ausgewertetes Verfahren.

Als konkreten nächsten Schritt das vorhandene finale E01-Modell auf Rezeptkompatibilität prüfen und einen passenden MEAN-Partner auf den vollständigen 45 Trainingsspielen planen. Dabei Datenrollen, Nutzung der bereits bekannten offiziellen Validierung für die Checkpointwahl, korrekte Sicherung vor LR-Rücksprung, Seed und Budget ausdrücklich vorher festlegen. Das 50/50-Gewicht bleibt unverändert. Testinferenz und Upload erst mit eingefrorenem, geprüftem endgültigem Paar.

Das ist eine Empfehlung zur gemeinsamen Festlegung. **Noch kein neuer finaler Fit, keine offizielle Validierungs-/Testauswertung und keine neue Submission gestartet.** Keine weitere Mischgewichtssuche aus diesem positiven Ergebnis ableiten.
'''
    target.write_text(text,encoding='utf-8')
    files=[target,OUT/'klassen-20261031.csv',OUT/'ergebnis-20261031.png',OUT/'ergebnis-20261031.svg',OUT/'summary-20261031.json',OUT/'independent-check-20261031.json',Path(__file__),ROOT/'scripts/check_gin_mixture.py',RUN/'export-manifest.json']
    hashes={}
    for path in files:
        with path.open('rb') as f:hashes[path.relative_to(ROOT).as_posix()]=hashlib.file_digest(f,'sha256').hexdigest()
    (OUT/'report-artifacts-20261031.json').write_text(json.dumps(hashes,indent=2))
    print(json.dumps(dict(report=str(target),criterion_met=passed,class_rows=len(rows),gain_pp=s['gain_pp']),indent=2))


if __name__=='__main__':main()

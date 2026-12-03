"""Present both frozen quality-only variants, including weak classes and precision."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parents[1];out=root/'reports/QUALITAET_ONLY'
r=json.loads((out/'summary.json').read_text());metrics=r['pooled_oof_metrics']
fmt=lambda n:f'{n:.2f}'.replace('.',',')
names={'ball_only':'Nur Ballflags','ball_and_player_quality':'Ballflags + Spielerqualität'}
main=[]
for view in ['ball_only','ball_and_player_quality']:
    m=metrics[view];ci=r['bootstrap'][view]['balanced_accuracy_percentile_95_interval']
    main.append(f"| {names[view]} | {fmt(m['balanced_accuracy']*100)} % | {fmt(ci[0])}–{fmt(ci[1])} % | {fmt(m['macro_f1']*100)} % | {fmt(m['accuracy']*100)} % |")
folds=[]
for fold in range(3):
    scores=[next(f['metrics']['balanced_accuracy'] for f in r['folds'] if f['view']==view and f['fold']==fold)*100 for view in names]
    folds.append(f'| {fold} | {fmt(scores[0])} % | {fmt(scores[1])} % |')
classes=[]
for i,c in enumerate(metrics['ball_only']['per_class']):
    b=metrics['ball_and_player_quality']['per_class'][i]
    classes.append(f"| {c['label']} | {c['support']} | {c['correct']} / {fmt(c['recall']*100)} % | {b['correct']} / {fmt(b['recall']*100)} % | {fmt(b['precision']*100)} % |")
report='''# Q02: Quellflags tragen deutliche Klasseninformation

Stand 26. Oktober 2026. Sechs kleine CPU-Modelle mit vorab fixierten Einstellungen, ausschließlich offizielle Trainingsdaten. Je Fit 24 Trainingsspiele, Bewertung auf 15 getrennten Spielen, sechs innere Auswahlspiele ungenutzt. Alle 62.159 Clips aus 45 Spielen je Qualitätsvariante genau einmal außen vorhergesagt. Keine Koordinaten oder bisherigen Modellvorhersagen als Eingabe, keine offizielle Validierung oder Testdaten und keine GPU.

## Ergebnis

| Eingaben | Balanced Accuracy | Deskriptives 95-%-Intervall | Macro-F1 | Accuracy |
|---|---:|---:|---:|---:|
| Konstant PASS | 10,00 % | 10,00–10,00 % | '''+fmt(r['constant_pass']['macro_f1']*100)+''' % | '''+fmt(r['constant_pass']['accuracy']*100)+''' % |
'''+ '\n'.join(main)+'''

Beide Varianten erfüllen die vorab festgelegte beschreibende Bedingung gegenüber konstanter PASS-Vorhersage: BA >10 % insgesamt und in jedem Fold, positive untere Intervallgrenze des Unterschieds. Die Spielerqualitätsmerkmale erhöhen die gepoolte BA gegenüber Ballflags allein um 6,86 pp; gepaartes 95-%-Spielbootstrap-Intervall 5,14 bis 8,62 pp. Beide Varianten waren vorab festgelegt; es wurde nicht nachträglich die beste ausgewählt.

| Äußerer Fold | Nur Ballflags | Ballflags + Spielerqualität |
|---|---:|---:|
'''+ '\n'.join(folds)+'''

## Was wir daraus lernen

Quellqualität enthält Informationen, die auf andere Spiele übertragbar sind. Dafür braucht dieser Klassifikator keine x/y-Positionen, Höhen, Geschwindigkeiten oder Distanzen. Das ist ein Hinweis auf eine mögliche Abkürzung für ein kombiniertes Modell. Es beweist weder Datenleckage noch, dass allein Kameraführung dafür verantwortlich ist: Ballflug, Verdeckung, Aufnahme und Annotation können gemeinsam mit Ereignisklassen zusammenhängen.

Diese Ergebnisse belegen auch keinen Zusatzgewinn im Positionsmodell. Die Positionen können die entsprechenden Hinweise bereits enthalten. Die bestehende G01-Positionsbaseline hat 77,13 % BA; sie nutzt eine andere Modellklasse und Trainingsprozedur. Ein Subtrahieren dieser Scores ist keine Ablation des Quellenstatus.

Die Qualitätsmodelle lösen insbesondere keine zuverlässige Zweikampferkennung: Recall nur 9,02 % bzw. 16,36 %. Die stärkere Variante erreicht bei HEADER zwar 78,93 % Recall, aber nur 41,19 % Präzision. Ein hoher Recall allein ist keine hohe Trefferzuverlässigkeit. Bei HIGH PASS sinkt der Recall durch zusätzliche Spielerqualität von 25,00 % auf 12,50 %; die Präzision bleibt mit 1,07 % sehr niedrig. Der mittlere Score verdeckt diese Unterschiede.

![Klasseninformation aus Qualitätsflags](qualitaetsflags-allein.png)

## Alle zehn Klassen

Richtig-Zahlen und Recall; letzte Spalte Präzision der Variante mit Spielerqualität. Keine weggelassenen schwachen Klassen.

| Klasse | Beispiele | Nur Ball: richtig / Recall | Ball + Spieler: richtig / Recall | Ball + Spieler: Präzision |
|---|---:|---:|---:|---:|
'''+ '\n'.join(classes)+'''

Accuracy fällt bei den Qualitätsmodellen unter die konstante PASS-Vorhersage, während BA und Macro-F1 steigen. Die reine Trefferquote wird hier von den vielen Pässen geprägt. Der festgelegte Hauptmaßstab bleibt die gleichgewichtete Trefferquote der zehn Klassen.

## Nächste gemeinsame Forschungsentscheidung

Zuerst nur den Quellenstatus des Balls im Positionsmodell ergänzen und gegen dieselben konstanten Zusatzkanäle vergleichen. Spielerqualität wird trotz höherem Q02-Score nicht automatisch hinzugefügt; der erste Vergleich soll eine Erklärung prüfbar halten. Geschätzte Positionen bleiben erhalten. Der Nutzen muss sich im kontrollierten Vergleich zeigen, nicht aus dem Q01-Fehlerunterschied oder diesem Qualitätsklassifikator abgeleitet werden.

Der [konkrete Q03-Vorschlag](NAECHSTER_VERGLEICH.md) beschreibt Merkmale, Kontrollen, vorläufiges Budget und Erfolgskriterium. Technisch sind ein Adapter und die Modellerweiterung geprüft: beide Varianten 180.766 Parameter gegenüber 180.510 der Referenz, gemeinsame Anfangsfunktion, unveränderte acht Features und Kanten auf unseren zwei Originalclips. Noch keine Q03-H100-Trainingsläufe; der Trainings-/Replay-Ablauf muss vor dem Start vollständig integriert werden. Diese technische Prüfung berechnet keine Leistungsmetrik und macht keine Optimierungsschritte.

## Nachvollziehbarkeit und Ausführung

[Vorabprotokoll](PROTOKOLL.md), [fixierter Plan](plan-2026-10-26.json), [native Ergebnisse](summary.json), [unabhängige Kontrolle](independent-check.json), [technische Adapterprüfung](ball-adapter-prototype-check.json).

CPU-Job 1881850 erfolgreich in 1:28 Minuten. Der erste Versuch 1881814 überschritt mit vier OpenMP-Threads das Zehn-Minuten-Limit. Vor Einsicht in Klassifikationsergebnisse wurde nur die Ausführung auf einen Thread geändert, ohne Modell-, Merkmals-, Seed- oder Splitänderung; anschließend alle sechs Fits frisch wiederholt. Der abgebrochene Versuch wurde nicht zur Auswahl verwendet. Keine H100-Stunden verbraucht. Die genaue Ursache des Thread-Unterschieds ist nicht isoliert; deshalb keine Behauptung eines allgemein gültigen Beschleunigungsfaktors.

Alle sechs gespeicherten Modelle reproduzieren ihre nativen Wahrscheinlichkeiten exakt. Zusätzlich unabhängig lokal geprüft: vollständige IDs und Spieltrennung, sechs Modell-/Vorhersage-Hashes, feste Einstellungen, alle gepoolten BA/F1/Accuracy-Werte und Klassenfallzahlen mit scikit-learn. Alle sechs exportierten Linux-Modelle lokal unter Windows erneut angewandt: keine abweichende Klasse; maximale Wahrscheinlichkeiten innerhalb 1e-12. Archiv SHA-256 `6f0e38f43d91d81624d7bd45c00bce62c5ed0369af5e7afd7d00efeed4f90663`. 68 Tests auf MUSICA bestanden, lokal 65 bestanden und drei plattformbedingt übersprungen.

Die 95-%-Intervalle stammen aus 10.000 Stichproben ganzer Spiele mit festen Vorhersagen, Seed 20261028; keine Stichprobe mit fehlender Klasse. Sie sind nicht unabhängig neu implementiert, das Verfahren ist an kontrollierten Beispielen getestet. Kein erneutes Training im Bootstrap und keine Anpassung für mehrere Vergleiche. G01-Folds teilen teilweise Trainingsspiele und sind bereits Entwicklungsevidenz; dies ist keine unberührte Endbewertung.
'''
(out/'ERGEBNIS.md').write_text(report,encoding='utf-8')

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,(a,b)=plt.subplots(1,2,figsize=(12.8,7),gridspec_kw={'width_ratios':[1,1.35]})
fig.patch.set_facecolor('#fafbfd')
for ax in (a,b):ax.set_facecolor('#fafbfd');ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
colors=['#2b7a78','#314d6c']
for i,view in enumerate(names):
    score=metrics[view]['balanced_accuracy']*100
    low,high=r['bootstrap'][view]['balanced_accuracy_percentile_95_interval']
    a.barh(i,score,color=colors[i],height=.5)
    a.errorbar(score,i,xerr=[[score-low],[high-score]],fmt='none',color='#182c43',capsize=4)
    a.text(high+1.5,i,f'{score:.1f} %',va='center',fontweight='bold')
a.axvline(10,color='#7c8794',ls='--',lw=1.5)
a.text(10,-.64,'Konstant PASS: 10 %',ha='center',fontsize=9,color='#526071')
a.set_yticks([0,1],['Nur Ballflags','Ballflags +\nSpielerqualität'])
a.set_ylim(-1,1.8);a.set_xlim(0,56);a.set_xlabel('Balanced Accuracy über alle zehn Klassen (%)')
a.set_title('Klasseninformation ohne Positionen',loc='left',fontweight='bold',pad=16)
classes=metrics['ball_only']['per_class'];y=np.arange(len(classes));short={'PLAYER SUCCESSFUL TACKLE':'TACKLE'}
for i,view in enumerate(names):
    b.barh(y+(i-.5)*.32,[c['recall']*100 for c in metrics[view]['per_class']],height=.28,color=colors[i],label=names[view])
b.set_yticks(y,[short.get(c['label'],c['label']) for c in classes]);b.invert_yaxis();b.set_xlim(0,100)
b.set_xlabel('Recall je Klasse (%)');b.set_title('Die Aussage hängt stark von der Klasse ab',loc='left',fontweight='bold',pad=16)
b.legend(loc='lower right',frameon=False,fontsize=8)
fig.suptitle('Q02 · Was verraten die Qualitätsflags allein?',x=.04,ha='left',fontsize=18,fontweight='bold',y=.98)
fig.text(.04,.906,'62.159 Trainingsclips · 45 Spiele · sechs feste CPU-Fits · keine Koordinaten oder bisherigen Modellvorhersagen',fontsize=10.5,color='#445568')
fig.text(.04,.055,'Links: deskriptive 95-%-Spielbootstrap-Intervalle für feste OOF-Vorhersagen. Jeder Fit nutzt andere Spiele als seine Bewertung.',fontsize=9)
fig.text(.04,.027,'Klasseninformation in Quellflags ist kein Beweis für Kamera als Ursache, Datenleckage oder einen Zusatznutzen im Positionsmodell.',fontsize=9,color='#445568')
fig.subplots_adjust(left=.17,right=.97,bottom=.18,top=.76,wspace=.62)
for extension in ['png','svg']:fig.savefig(out/f'qualitaetsflags-allein.{extension}',dpi=160,facecolor=fig.get_facecolor())
print('Saved Q02 report and figure')

"""Render the aggregate Q01 evidence for joint scientific discussion."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parents[1]
out=root/'reports/QUALITAET'
r=json.loads((out/'quality-analysis.json').read_text())
v=r['matched_associations']['ball_estimated_majority_complete']['balanced_accuracy']
fmt=lambda n:f'{n:.2f}'.replace('.',',')
nfmt=lambda n:f'{n:,}'.replace(',','.')
rows=[]
for label in ['PASS','PLAYER SUCCESSFUL TACKLE','OUT']:
    cs=[c for c in v['cells'] if c['label']==label]
    lo=np.mean([c['low']['error_rate'] for c in cs])*100
    hi=np.mean([c['high']['error_rate'] for c in cs])*100
    rows.append(f"| {label} | {len(cs)} | {nfmt(sum(c['low']['samples'] for c in cs))} / {nfmt(sum(c['high']['samples'] for c in cs))} | {fmt(lo)} % | {fmt(hi)} % | +{fmt(hi-lo)} pp |")
secondary=[]
for name,title in [('ball_estimated_majority_complete','Ball mindestens zur Hälfte geschätzt'),
                   ('players_estimated_majority_complete','Spieler mindestens zur Hälfte geschätzt'),
                   ('ball_any_missing','Mindestens eine Ballposition fehlt')]:
    vs=r['matched_associations'][name]
    ba=vs['balanced_accuracy'];loss=vs['loss'];ci=ba['bootstrap']['interval']
    secondary.append(f"| {title} | +{fmt(ba['adjusted_error_gap_pp'])} pp | {fmt(ci[0])} bis {fmt(ci[1])} pp | +{fmt(loss['adjusted_error_gap_pp'])} pp | {', '.join(ba['eligible_classes'])} |")
quality=[]
for c in r['per_class_quality']:
    quality.append(f"| {c['label']} | {nfmt(c['samples'])} | {fmt(c['ball_estimated_majority']/c['samples']*100)} % | {fmt(c['ball_any_missing']/c['samples']*100)} % |")
bins=[]
for label in ['ALL']+sorted(c['label'] for c in r['per_class_quality']):
    columns=[]
    for group in ['16','8-15','1-7','0']:
        m=next(c for c in r['visible_bin_errors'] if c['label']==label and c['ball_visible_frames']==group)['metrics']['balanced_accuracy']
        columns.append(f"{fmt(m['error_rate']*100)} % ({m['errors']}/{m['samples']})" if m['samples'] else 'keine Fälle')
    bins.append('| '+label+' | '+' | '.join(columns)+' |')
report='''# Q01: Geschätzte Ballpositionen markieren eine deutliche Fehlerschwerstelle

Stand: 26. Oktober 2026. Vollständiger Audit von **62.159 offiziellen Trainingsclips aus 45 Spielen**, verknüpft mit den bereits vorhandenen spielgetrennten G01-Vorhersagen. Kein neues Training, keine offizielle Validierung oder Testdaten. CPU-Job `1881788` erfolgreich in 1:10 Minuten; null Lesefehler. Alle 55 Tests auf MUSICA bestanden; lokal 52 bestanden und drei plattformbedingt übersprungen.

## Wichtigster Befund

Bei mindestens acht als ESTIMATED markierten Ballpositionen liegt die Fehlerquote der BA-Arbeitsbaseline im Mittel **20,28 Prozentpunkte höher** als bei weniger als acht. Verglichen werden dieselbe Aktionsklasse und dasselbe Spiel; fehlende oder unbekannte Ballpositionen sind aus diesem Hauptvergleich ausgeschlossen. Deskriptives 95-%-Spielbootstrap-Intervall: **18,87 bis 21,74 pp**. Die frühere Loss-Auswahl zeigt denselben Befund (+20,45 pp).

Die vorab festgelegte Unterstützung reicht für **PASS, PLAYER SUCCESSFUL TACKLE und OUT**, nicht für alle zehn Klassen. Dies ist keine Veränderung der Balanced Accuracy, kein Trainingsergebnis und keine Schätzung eines durch neue Features erreichbaren Gewinns.

| Klasse | Vergleichbare Spiele | Clips weniger / stärker geschätzt | Fehler weniger geschätzt | Fehler stärker geschätzt | Unterschied |
|---|---:|---:|---:|---:|---:|
'''+ '\n'.join(rows)+'''

Fehlerquoten und Unterschiede sind Mittel über Spiele, nicht einfach über Clips gepoolt. Mindestens 20 Clips je Gruppe und Spiel, mindestens zehn vergleichbare Spiele je Klasse. Das Gesamtmittel gewichtet die drei Klassen gleich.

![Qualität und Fehler](qualitaet-und-fehler.png)

## Was zusätzlich auffällt

Von 994.544 möglichen Ballpositionen sind 61,22 % VISIBLE, 33,24 % ESTIMATED und 5,55 % fehlend. Bei Spielern sind es 57,29 %, 42,63 % und 0,08 %. Es gibt keine UNKNOWN-Flags unter vorhandenen Koordinaten. In 19.410 Clips (31,23 %) ist mindestens die Hälfte der Ballpositionen geschätzt; in 8.663 Clips (13,94 %) fehlt der Ball mindestens einmal. Diese beiden Clipgruppen können sich überschneiden.

| Vergleich | Fehlerunterschied BA-Auswahl | 95-%-Intervall | Fehlerunterschied Loss-Auswahl | Eingeschlossene Klassen |
|---|---:|---:|---:|---|
'''+ '\n'.join(secondary)+'''

Die drei Zeilen betreffen unterschiedliche Clipgruppen und Klassen; ihre Größen sind nicht unmittelbar vergleichbar. Der Spielerbefund ist außerdem nicht einheitlich: bei PASS +9,43 pp und HEADER +9,12 pp, bei TACKLE dagegen −4,49 pp und OUT −2,01 pp. „Geschätzte Positionen sind immer schlecht“ wäre daher eine falsche Schlussfolgerung.

Der besonders große Ball-Unterschied bei Pässen kann auch mit schwierigen Flugbahnen, Verdeckungen oder anderen Spielsituationen zusammenhängen. Gleiche Klasse und gleiches Spiel bedeuten noch keine identische Schwierigkeit oder Kameraperspektive. Eine bestimmte Ursache wurde nicht isoliert.

## Ein Risiko für Abkürzungen im Modell

Die Flags sind stark mit den Klassen verbunden: 97,44 % der HEADER-Clips, aber nur 16,18 % der PASS-Clips haben einen mindestens zur Hälfte geschätzten Ball. Ein Modell könnte Qualitätsmerkmale als Hinweis auf eine Klasse verwenden. Ein höherer Score allein würde deshalb nicht belegen, dass es die Fußballinteraktion besser versteht.

| Klasse | Clips | Ball mindestens zur Hälfte geschätzt | Ball mindestens einmal fehlend |
|---|---:|---:|---:|
'''+ '\n'.join(quality)+'''

Unser besprochener Clip `train_025108` hat einen fehlenden, 14 geschätzte und einen sichtbaren Ballpunkt. Er wird deshalb **nicht** in den vollständigen Ball-Hauptvergleich aufgenommen. Das schützt davor, verschiedene Arten fehlender Information zu vermischen. Seine Beobachtungen sind in den beschreibenden Häufigkeiten enthalten.

## Gemeinsamer nächster Versuch – Vorschlag, nicht gestartet

Die Befunde rechtfertigen einen eng begrenzten Versuch: **zuerst nur Sichtbarkeitsmerkmale des Balls hinzufügen**. Geschätzte Koordinaten bleiben erhalten. Spielerqualität, Confidence, zeitliche Architektur und Videofusion werden dabei noch nicht verändert.

1. Vorhandene BA-Arbeitsbaseline als Referenz; gleiche Daten, Spielaufteilungen und Auswahlregel.
2. Gleich große Kontrolle mit konstanten Zusatzkanälen.
3. Dieselben Zusatzkanäle mit echten Ball-Sichtbarkeitszuständen.
4. Ein kleines separates Modell ausschließlich mit Qualitätsmerkmalen, ohne Positionen, zur Prüfung möglicher Klassen-/Kamerahinweise.

Vor dem Training gemeinsam Merkmalskodierung, Trainingsbudget und Erfolgskriterium festlegen. Berichten würden wir alle zehn Klassen, die festgelegten Qualitätsgruppen und alle äußeren Spiele, einschließlich möglicher Verschlechterungen bei gut sichtbarem Ball. Keine Auswahl der besten Teilgruppe als Gesamtergebnis. Bereits betrachtete G01-Spiele bleiben Entwicklungsevidenz; ein künftiger Vergleich dort wäre keine unberührte externe Bestätigung.

Unsere praktische Frage beim nächsten gemeinsamen Blick auf Beispiele: **Fehlt in den geschätzten Ballbahnen wirklich die entscheidende Bewegung, oder könnte ein Modell die vorhandene Bewegung besser nutzen, wenn es ihren Quellenstatus kennt?** Im ersten Fall können die Flags keine Information zurückholen; im zweiten könnten sie eine gezieltere Nutzung ermöglichen. Beides kann gleichzeitig vorkommen.

## Vorabregeln, Prüfung und Grenzen

[Vorab festgelegtes Protokoll](PROTOKOLL.md), [maschinenlesbarer Plan](plan-2026-10-26.json), [native Analyse](quality-analysis.json), [unabhängige Kontrolle](independent-check.json). Plan und Programme wurden vor dem vollständigen Vergleich fixiert. Schwellen und Mindestfallzahlen wurden danach nicht geändert. Alle sechs ursprünglichen Vorhersagedateien sind per Hash fixiert. Der Audit liest nur Ball-/Spielerpositionen und Quellflags aus Parquet; Klassen und Spiele kommen aus dem ursprünglichen Trainingsmanifest.

Die unabhängige lokale Kontrolle bestätigt sämtliche IDs, Annotationen, Qualitätszählungen, sechs Vorhersage-Hashes, alle sechs angepassten Punktschätzungen sowie die 88 beschreibenden Gruppen-Fehlerzählungen. Bootstrap-Intervalle sind nicht separat neu implementiert; das Verfahren wurde an kontrollierten Beispielen geprüft. 10.000 Wiederholungen ganzer Spiele, keine Wiederholung ohne eingeschlossene Klasse, Seed 20261027.

Intervalle beschreiben feste OOF-Vorhersagen. Sie enthalten kein erneutes Training und keine Korrektur für mehrere Vergleiche. Die drei OOF-Modelle je Verfahren teilen teilweise Trainingsspiele. Assoziation beweist keine Kausalität; VISIBLE ist keine kalibrierte Korrektheitsgarantie und ESTIMATED kein Beweis einer falschen Position. Keine Relabels oder Datenlöschungen abgeleitet.

## Anhang: rein beschreibende Fehlerquoten

BA-Auswahl. Zellen zeigen Fehlerquote und falsch/gesamt. Spalten zählen VISIBLE-Ballpositionen pro Clip; verbleibende Positionen können geschätzt oder fehlend sein. Die Gesamtzeile ist durch unterschiedliche Klassenhäufigkeiten beeinflusst und ersetzt nicht den Hauptvergleich.

| Klasse | 16 sichtbar | 8–15 sichtbar | 1–7 sichtbar | 0 sichtbar |
|---|---:|---:|---:|---:|
'''+ '\n'.join(bins)+'\n'
(out/'ERGEBNIS.md').write_text(report,encoding='utf-8')

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,(a,b)=plt.subplots(1,2,figsize=(12.8,7),gridspec_kw={'width_ratios':[1.12,1]})
fig.patch.set_facecolor('#fafbfd')
for ax in (a,b):ax.set_facecolor('#fafbfd')
classes=sorted(r['per_class_quality'],key=lambda c:c['ball_estimated_majority']/c['samples'])
names={'PLAYER SUCCESSFUL TACKLE':'TACKLE'}
y=np.arange(len(classes));values=[100*c['ball_estimated_majority']/c['samples'] for c in classes]
a.barh(y,values,color='#647d99',height=.62)
a.set_yticks(y,[f"{names.get(c['label'],c['label'])}  (n={nfmt(c['samples'])})" for c in classes]);a.set_xlim(0,110)
for yi,value in zip(y,values):a.text(value+1.2,yi,f'{value:.1f} %',va='center',fontsize=9)
a.set_xlabel('Clips mit ≥8 geschätzten Ballpositionen (%)')
a.set_title('Qualität hängt stark von\nder Aktionsklasse ab',loc='left',fontweight='bold',pad=16)
a.grid(axis='x',alpha=.15);a.set_axisbelow(True)
for yi,label in enumerate(['OUT','PLAYER SUCCESSFUL TACKLE','PASS'],start=1):
    c=next(c for c in v['per_class'] if c['label']==label)
    b.barh(yi,c['error_gap_pp'],height=.5,color='#2b7a78')
    b.text(c['error_gap_pp']+.7,yi,f"+{c['error_gap_pp']:.1f} pp",va='center',fontsize=10)
mean=v['adjusted_error_gap_pp'];lo,hi=v['bootstrap']['interval']
b.errorbar(mean,0,xerr=[[mean-lo],[hi-mean]],fmt='D',color='#142d45',capsize=5,markersize=8)
b.text(mean,-.36,f'+{mean:.1f} pp  [95 %: {lo:.1f}; {hi:.1f}]',ha='center',color='#142d45',fontsize=10)
b.set_yticks([0,1,2,3],['Mittel über 3 Klassen','OUT · 38 Spiele','TACKLE · 45 Spiele','PASS · 45 Spiele'])
b.set_xlim(0,43);b.set_ylim(-.85,3.75);b.set_xlabel('Fehlerunterschied (Prozentpunkte)')
b.set_title('Mehr Fehler trotz gleichem Spiel\nund gleicher Aktionsklasse',loc='left',fontweight='bold',pad=16)
b.grid(axis='x',alpha=.15);b.set_axisbelow(True)
fig.suptitle('Q01 · Geschätzte Ballpositionen und Modellfehler',x=.04,ha='left',fontsize=18,fontweight='bold',y=.98)
fig.text(.04,.906,'62.159 Trainingsclips · 45 Spiele · spielgetrennte OOF-Vorhersagen · kein neues Training',fontsize=11,color='#445568')
fig.text(.04,.055,'Rechts: BA-Auswahl; vollständige Ballkoordinaten, ≥8 vs. <8 geschätzte Frames. Mindestens 20 Clips je Gruppe/Spiel, ≥10 Spiele je Klasse.',fontsize=9)
fig.text(.04,.027,'Gleiche Gewichte für Spiele innerhalb einer Klasse, dann für Klassen. Assoziation; kein kausaler Nachweis oder gemessener Modellgewinn.',fontsize=9,color='#445568')
fig.subplots_adjust(left=.20,right=.97,bottom=.18,top=.76,wspace=.65)
for ext in ['png','svg']:fig.savefig(out/f'qualitaet-und-fehler.{ext}',dpi=160,facecolor=fig.get_facecolor())
print('Saved aggregate report and figure')

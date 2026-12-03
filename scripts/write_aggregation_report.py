"""German G03 result artifact from independently verified complete OOF results."""
import csv
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/GNN/G03';REC=ROOT/'runs/g03-recovery-results-20261031'
NAMES={'original_sum':'Originalrollen + SUM / E01','completed_sum':'Ergänzte Rollen + SUM','original_mean':'Originalrollen + MEAN','completed_mean':'Ergänzte Rollen + MEAN'}
CELLS=list(NAMES)


def read(p):return json.loads(p.read_text())


def fmt(x,d=2):return f'{x:.{d}f}'.replace('.',',')


def interval(v):return '['+'; '.join(fmt(x,3) for x in v)+']'


def main():
    proof=read(OUT/'independent-result-check-20261031.json');s=read(REC/'summary.json');assert proof['passed'] and proof['models_strictly_loaded']==12
    target=OUT/'ERGEBNIS_2026-10-31.md';assert not target.exists(),'Preserve an already written report'
    metrics=s['pooled_oof_metrics'];classes=[r['label'] for r in metrics['original_sum']['per_class']]
    records=[]
    for scope in ['pooled',0,1,2]:
        for cell in CELLS:
            m=metrics[cell] if scope=='pooled' else next(f['metrics'] for f in s['folds'] if f['cell']==cell and f['fold']==scope)
            for row in m['per_class']:records.append(dict(scope=scope,cell=cell,**row))
    with (OUT/'klassen-20261031.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    with (OUT/'fehlerpaare-20261031.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['label',*next(iter(proof['paired_original_sum_mean'].values())).keys()]);writer.writeheader()
        writer.writerows(dict(label=k,**v) for k,v in proof['paired_original_sum_mean'].items())
    with (OUT/'folds-20261031.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['fold','cell','balanced_accuracy','accuracy','macro_f1']);writer.writeheader()
        writer.writerows(dict(fold=r['fold'],cell=r['cell'],**{k:r['metrics'][k] for k in ['balanced_accuracy','accuracy','macro_f1']}) for r in s['folds'])
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(14,7),gridspec_kw={'width_ratios':[1.25,1]})
    positions=np.arange(10);height=.34
    ax.barh(positions-height/2,[100*r['recall'] for r in metrics['original_sum']['per_class']],height,color='#167d9a',label='SUM / E01')
    ax.barh(positions+height/2,[100*r['recall'] for r in metrics['original_mean']['per_class']],height,color='#c77927',label='MEAN')
    label_names=['TACKLE' if k=='PLAYER SUCCESSFUL TACKLE' else k for k in classes]
    ax.set_yticks(positions,[name+'  (n='+str(metrics['original_sum']['per_class'][i]['support'])+')' for i,name in enumerate(label_names)])
    ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('Recall (%)');ax.set_title('Originalrollen: alle zehn Klassen',loc='left',pad=15)
    ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True);ax.legend(loc='upper center',bbox_to_anchor=(.5,-.10),ncol=2,frameon=False)
    for y,name in [(1,'original_mean_vs_original_sum'),(0,'completed_mean_vs_original_sum')]:
        c=s['comparisons'][name];lo,hi=c['interval_97_5'];bx.hlines(y,lo,hi,color='#555555',linewidth=2.2)
        bx.plot([lo,hi],[y,y],'|',color='#555555',markersize=12)
        bx.plot(c['gain_pp'],y,'D',color='#111111',markersize=7)
        bx.scatter(c['fold_gains_pp'],[y+.18,y+.23,y+.28],color='#777777',s=24)
        bx.text(c['gain_pp'],y-.16,('+' if c['gain_pp']>0 else '')+fmt(c['gain_pp'],2)+' pp',ha='center',va='top',fontsize=10)
    bx.axvline(0,color='#333333',linewidth=1);bx.set_xlim(-8,3);bx.set_ylim(-.45,1.55)
    bx.set_yticks([1,0],['Originalrollen\nMEAN − E01','Ergänzte Rollen\nMEAN − E01'])
    bx.set_xlabel('BA-Differenz zu E01 (Prozentpunkte)');bx.set_title('Gepoolter Gewinn und Unsicherheit',loc='left',pad=15)
    bx.grid(axis='x',alpha=.2);bx.legend(handles=[Line2D([],[],marker='D',color='black',linestyle='',label='Gepoolte BA'),Line2D([],[],marker='o',color='#777777',linestyle='',label='Einzelne Folds')],loc='upper center',bbox_to_anchor=(.5,-.10),frameon=False,ncol=1)
    fig.suptitle('G03: kleiner, uneinheitlicher BA-Zuwachs; beide Vorabkriterien verfehlt',x=.03,y=.97,ha='left',fontsize=15,weight='bold')
    fig.text(.03,.9,'Original-MEAN: 77,45 % BA gegenüber 77,13 % E01; nur einer von drei Folds positiv.',fontsize=11)
    fig.text(.03,.055,'62.159 TRAIN-Clips aus 45 Spielen; bekannte Entwicklungsevidenz. Rechts: gepaarte 97,5-%-Spielbootstrapintervalle für zwei feste Kandidaten.',fontsize=9)
    fig.text(.03,.025,'Keine offizielle Testauswertung. TACKLE = PLAYER SUCCESSFUL TACKLE. Intervalle enthalten keine Unsicherheit durch erneutes Training oder adaptive Forschung.',fontsize=9)
    fig.subplots_adjust(left=.20,right=.97,top=.81,bottom=.23,wspace=.58)
    fig.savefig(OUT/'ergebnis-20261031.png',dpi=160);fig.savefig(OUT/'ergebnis-20261031.svg');plt.close(fig)
    top='\n'.join(f"|{NAMES[k]}|{fmt(100*metrics[k]['balanced_accuracy'],4)} %|{fmt(100*metrics[k]['macro_f1'],4)} %|{fmt(100*metrics[k]['accuracy'],4)} %|" for k in CELLS)
    comparisons=[]
    for name,label in [('original_mean_vs_original_sum','Original-MEAN − E01'),('completed_mean_vs_original_sum','Ergänzt-MEAN − E01')]:
        c=s['comparisons'][name];comparisons.append(f"|{label}|{fmt(c['gain_pp'],4)}|{' / '.join(fmt(v,4) for v in c['fold_gains_pp'])}|{interval(c['interval_97_5'])}|verfehlt|")
    foldrows=[]
    for i in range(3):
        values={k:next(f['metrics']['balanced_accuracy'] for f in s['folds'] if f['cell']==k and f['fold']==i) for k in CELLS}
        foldrows.append('|'+str(i)+'|'+'|'.join(fmt(100*values[k],4)+' %' for k in CELLS)+'|')
    classrows=[]
    for i,label in enumerate(classes):
        a=metrics['original_sum']['per_class'][i];b=metrics['original_mean']['per_class'][i]
        contribution=10*(b['recall']-a['recall'])
        counts=[f"{metrics[k]['per_class'][i]['correct']} / {fmt(100*metrics[k]['per_class'][i]['recall'])} %" for k in CELLS]
        classrows.append('|'+label+'|'+str(a['support'])+'|'+'|'.join(counts)+'|'+fmt(contribution,4)+'|')
    rare=[]
    for label in ['GOAL','HIGH PASS']:
        for fold in range(3):
            values=[]
            for k in ['original_sum','original_mean']:
                row=next(r for r in next(f['metrics'] for f in s['folds'] if f['cell']==k and f['fold']==fold)['per_class'] if r['label']==label)
                values.append(f"{row['correct']} / {row['support']} ({fmt(100*row['recall'])} %)")
            rare.append('|'+label+'|'+str(fold)+'|'+'|'.join(values)+'|')
    paired=proof['paired_original_sum_mean'];sum_only=sum(v['only_original_sum_correct'] for v in paired.values());mean_only=sum(v['only_original_mean_correct'] for v in paired.values())
    text=f'''# G03 abgeschlossen: MEAN leicht höher im Mittel, kein stabiler BA-Gewinn

Stand: 31. Oktober 2026. Vollständiger Vergleich nach erfolgreicher einmaliger Wiederholung des betroffenen Folds. **Beide vorab festgelegten Erfolgskriterien verfehlt. E01 bleibt Referenz; keine Übernahme von MEAN als neuem Standard und keine neue Submission.** Original-MEAN bleibt ein möglicher Baustein für einen separat zu prüfenden Versuch, nicht der nachgewiesene Sieger.

## Hauptbefund

| Variante | Balanced Accuracy | Macro-F1 | Accuracy |
|---|---:|---:|---:|
{top}

Original-MEAN liegt gepoolt **0,3206 Prozentpunkte BA** über E01. Nur **einer von drei Folds** ist positiv. Das vorab maßgebliche beschreibende 97,5-%-Spielbootstrapintervall **[−1,009; +1,785] pp** umfasst null. Der größere Accuracy-/Macro-F1-Wert ersetzt die BA-Kriterien nicht.

Ergänzte Rollen mit MEAN liegen **5,4634 pp unter E01**, in allen drei Folds negativ. Das Mitteln behebt den Rückstand dieser Rollengraphen in diesem Versuch nicht. Gegen ergänzte Rollen mit SUM beträgt die gepoolte Differenz −0,2417 pp; das beschreibende 95-%-Intervall {interval(s['comparisons']['completed_mean_vs_completed_sum']['interval_95'])} pp umfasst null. Daraus folgt keine präzise Einzelursache des Rückstands.

## Vorabkriterien und einzelne Folds

Je Kandidat: positive gepoolte Zehn-Klassen-BA gegen E01, mindestens zwei positive Fold-Differenzen und positive untere Grenze des 97,5-%-Spielbootstrapintervalls. Zwei feste Kandidaten, nominelle Bonferroni-Familienabdeckung 95 %; keine Suche nach Aggregationsgewichten oder Seeds.

| Vergleich | Gepoolte BA-Differenz, pp | Fold-Differenzen 0 / 1 / 2, pp | 97,5-%-Intervall, pp | Kriterium |
|---|---:|---|---|---|
{chr(10).join(comparisons)}

| Fold | Original-SUM | Ergänzt-SUM | Original-MEAN | Ergänzt-MEAN |
|---|---:|---:|---:|---:|
{chr(10).join(foldrows)}

10.000 gepaarte Ziehungen ganzer Spiele, Seed 20261030; alle vier Zellen erhalten dieselben Spielhäufigkeiten. Null Ziehungen ohne vollständige zehn Klassen. Alle Intervalle wurden unabhängig über Spielgewichte statt der produktiven Array-Summen nachgerechnet. 95-%-Intervalle für alle vier festgelegten Kontraste, einschließlich Interaktion, stehen im [Prüfnachweis](independent-result-check-20261031.json). Die Interaktion ist −0,5623 pp mit 95-%-Intervall {interval(s['comparisons']['interaction']['interval_95'])} pp; kein belegter spezifischer Normierungsvorteil bei ergänzten Rollen.

![Vollständige G03-Auswertung](<{(OUT/'ergebnis-20261031.png').as_posix()}>)

## Alle zehn Klassen: richtig und Recall

Jede Klasse trägt gleich viel zur BA bei. Die letzte Spalte zeigt den Beitrag der Änderung Original-MEAN − E01 zur gesamten BA-Differenz.

| Klasse | Anzahl | Original-SUM richtig / Recall | Ergänzt-SUM richtig / Recall | Original-MEAN richtig / Recall | Ergänzt-MEAN richtig / Recall | Original-MEAN BA-Beitrag, pp |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(classrows)}

GOAL gewinnt bei Original-MEAN **17 Treffer** (81→98), HIGH PASS verliert **drei** (44→41). TACKLE verliert **362** (4.429→4.067), SHOT **35** (551→516). PASS gewinnt 1.569 Treffer, ist aber die häufigste Klasse; dieser Gewinn dominiert die Accuracy stärker als die Balanced Accuracy. Einen GOAL-Gewinn als allgemeinen Gewinn bei seltenen Klassen darzustellen wäre falsch.

| Seltene Klasse | Fold | Original-SUM richtig / Gesamtzahl | Original-MEAN richtig / Gesamtzahl |
|---|---:|---|---|
{chr(10).join(rare)}

Alle **160 Kombinationen** aus vier Zellen × (gepoolt plus drei Folds) × zehn Klassen enthalten richtig, Support, vorhergesagt, Recall, Precision und F1: [Klassentabelle](klassen-20261031.csv). Die vollständigen Konfusionsmatrizen und Spielzähler stehen in der [gesicherten nativen Zusammenfassung](../../../runs/g03-recovery-results-20261031/summary.json). Kleine seltene Zähler bleiben unsicher; ein weiterer HIGH-PASS-Treffer entspräche 0,15625 pp Gesamt-BA.

## Wiederholung und Checkpointsicherung

Der ursprüngliche Fold 1/ergänzt/MEAN hatte nach dem Training einen gespeicherten Zustand aus Epoche 83 unter der Metadatenangabe Epoche 86. Ursache: LR-Rücksprung nach Validierung, aber vor Checkpoint-Speicherung. [Gesicherter Fehlerbefund](REPLAY_BEFUND_2026-10-31.md).

Die vom Nutzer freigegebene Wiederholung beließ den originalen Trainingsablauf unverändert. Ein zusätzlicher Beobachter sicherte die validierten Gewichte vor dem Rücksprung. **Epoche 86 wurde erneut ausgewählt.** Neue historische innere Vorhersagen gegen die ursprünglichen: alle 8.515 Klassen und Konfidenzen exakt gleich, maxconfΔ **0,0**. Separat gesicherter Zustand nach striktem Laden gegen beide Historien: null andere Klassen, maxconfΔ **3,5763e−7**, innerhalb der unveränderten Toleranz 1e−6. Erst danach wurde die äußere Bewertung ausgeführt.

Ausgewählter korrekter Inferenzcheckpoint SHA-256: `95331e4cffc965a21c3c67e9db1269c56517e8d7372cc88c7468e7a442ab0ebc`. Die ursprünglichen fehlerhaften Artefakte bleiben erhalten. Kein stiller Austausch durch eine andere Epoche oder Lockerung der Prüfschwelle. [Wiederholungsprotokoll](RECOVERY/PROTOKOLL.md), [vorab gebundener Plan](RECOVERY/plan-20261031.json).

## Prüfungen, Ressourcen und Grenzen

- Alle zwölf tatsächlich verwendeten Modelle/Checkpoints lokal mit den unveränderten, exakt gepinnten Klassendefinitionen strikt geladen, jeweils 180.510 Parameter; SUM/MEAN explizit rekonstruiert. Lokales Torch 2.14.1 CPU gegenüber nativ 2.12.1 CUDA, PyG jeweils 2.8.1; keine frische vollständige lokale Inferenz behauptet.
- Alle 62.159 IDs, 45 Spiele, zehn Klassen und drei Folds geprüft. Je Fold 24 Trainings-, sechs innere Auswahl- und 15 äußere Bewertungsspiele, disjunkt; die äußeren Mengen decken TRAIN genau einmal je Variante ab. Keine offiziellen Validierungs-/Testdaten verwendet.
- 51 unveränderte G03- und 15 zusätzliche Wiederholungsquellen, Quellarchive, exportierte Dateien und Checkpoint-/Plan-/Metadatenbindungen geprüft. Alle inneren Replays und die drei gesonderten Wiederholungsprüfungen nachgerechnet. {proof['archive_files_verified']} gesicherte Exportdateien über G02/G03/Wiederholung geprüft.
- Sklearn-Metriken, sämtliche zehn Klassenwerte, Konfusionsmatrizen, Spielzähler, Fold-/OOF-Differenzen und 10.000 Spielbootstrapziehungen unabhängig reproduziert. Beide negativen Übernahmeentscheidungen bestätigt.
- Slurm-Wiederholung **1898267 COMPLETED/0:0 (2:19:41 h)**, Zusammenfassung **1898268 COMPLETED/0:0 (1:26 min)**. Gesamte G03-GPU-Aufgaben einschließlich ursprünglichem Fehlversuch, Funktionstests und Diagnose: **13:06:08 h**, unter 18 h. Keine weiteren Fits gestartet.
- Alle G01-Spiele waren bereits Entwicklungsevidenz; keine neue unabhängige Bestätigung, kein neuer Wettbewerbsscore. Folds teilen Trainingsspiele. Bootstrapintervalle beschreiben feste Vorhersagen und enthalten weder adaptive Forschungshistorie noch Unsicherheit erneuten Trainings.

[Unabhängiger Gesamtprüfnachweis](independent-result-check-20261031.json), [Fold-Tabelle](folds-20261031.csv). Die Beobachtersicherung ist ein reiner Inferenzcheckpoint und kein Zustand zum Fortsetzen des Trainings. MEAN muss beim Laden explizit rekonstruiert werden; ein reines state_dict enthält die Wahl des parameterlosen Reduzierers nicht.

## Was wir daraus lernen und als Nächstes prüfen könnten

Eine einfache Nachbarzahl-Normierung liefert keinen stabilen Einzelmodellgewinn und rettet den ergänzten Rollengraphen nicht. Die Diagnose rechtfertigt keine Behauptung, dass lediglich Nachrichten zu groß waren. Die Auswahl der Nachbarn, Informationslücken und frühe Zusammenfassung bleiben getrennte Hypothesen.

Original-SUM und Original-MEAN machen teilweise unterschiedliche Fehler: {sum_only} Beispiele sind nur mit SUM richtig, {mean_only} nur mit MEAN. Das ist **keine erreichbare Ensembleleistung**; wir kennen die richtigen Antworten bei der Anwendung nicht. Vollständige Zähler je Klasse: [gepaarte Fehler](fehlerpaare-20261031.csv).

Mein nächster kleiner Vorschlag wäre ein **einmaliger, vorab fester 50/50-Mittelwert ihrer vollständigen Zehn-Klassen-Wahrscheinlichkeiten**, mit denselben spielgetrennten OOF-Zuordnungen und Replayanforderungen. Keine klassenweisen Handregeln, Suche nach Mischgewichten oder Training eines Gates aus bereits betrachteten äußeren Fehlern. Die unterschiedlichen Fehlermuster motivieren den Test, garantieren aber keinen Gewinn. Das ist ein Vorschlag für die gemeinsame Festlegung; weder neue Vollvektorinferenz noch Mischung, Training oder Submission wurden gestartet. E01 bleibt bis zu einem bestandenen unabhängigen Vergleich Referenz.
'''
    target.write_text(text,encoding='utf-8')
    files=[target,OUT/'ergebnis-20261031.png',OUT/'ergebnis-20261031.svg',OUT/'klassen-20261031.csv',OUT/'fehlerpaare-20261031.csv',OUT/'folds-20261031.csv',OUT/'independent-result-check-20261031.json',Path(__file__),ROOT/'scripts/check_aggregation_results.py',ROOT/'runs/g03-results-20261031/five-successful-export-20261031.json',REC/'export-manifest-20261031.json']
    def digest(p):
        with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    (OUT/'report-artifacts-20261031.json').write_text(json.dumps({p.relative_to(ROOT).as_posix():digest(p) for p in files},indent=2))
    print(json.dumps(dict(report=str(target),class_rows=len(records),paired_sum_only=sum_only,paired_mean_only=mean_only),indent=2))


if __name__=='__main__':main()

"""Read-only G09 report from independently verified existing TRAIN predictions."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BACK=ROOT/'runs/g09-results-20261110'
REPORT=ROOT/'reports/GNN/G09'
DATE='2026-11-12'
VARIANTS=['original','duel','G04','mixture']
NAMES=dict(original='Original-SUM / E01',duel='G09 Zweikampf-SUM',G04='G04 SUM/MEAN',mixture='G09 Zweikampf-SUM/MEAN')
TACKLE='PLAYER SUCCESSFUL TACKLE'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def short(c):return c.replace(TACKLE,'TACKLE')
def pct(x):return f'{100*x:.4f}'
def row(m,c):return next(r for r in m['per_class'] if r['label']==c)

def main():
    proof=read(REPORT/'independent-results-20261112.json');assert proof['passed'] and not proof['criterion_met']
    assert sha(BACK/'plan.json')=='9ca1c33cbaf2ef9fa1d3ba45e6fa481a9a662921dcfd8209a367fb6e116358d7'
    s=read(BACK/'summary.json');classes=s['metrics']['original']['classes']
    assert len(classes)==10 and all(proof['metrics'][v]['confusion_matrix']==s['metrics'][v]['confusion_matrix'] for v in VARIANTS)
    source=read(BACK/'source-train.json');truth={r['id']:r for r in source['data']}
    docs=read(BACK/'pooled-decisions.json');decisions={v:{r['id']:r['labels']['action']['label'] for r in docs[v]['data']} for v in VARIANTS}
    assert all(set(v)==set(truth) for v in decisions.values())
    decompositions={}
    for first,second in [('original','duel'),('G04','mixture')]:
        byclass=[]
        for c in classes:
            lost=[];rescued=[];dest=Counter();games=defaultdict(lambda:[0,0])
            for sid,r in truth.items():
                if r['labels']['action']['label']!=c:continue
                a=decisions[first][sid]==c;b=decisions[second][sid]==c;g=str(r['metadata']['game_id'])
                games[g][0]+=int(a);games[g][1]+=int(b)
                if a and not b:lost.append(sid);dest[decisions[second][sid]]+=1
                if b and not a:rescued.append(sid)
            a=row(s['metrics'][first],c);b=row(s['metrics'][second],c)
            assert len(rescued)-len(lost)==b['correct']-a['correct']
            byclass.append(dict(label=c,support=a['support'],lost=len(lost),rescued=len(rescued),net=len(rescued)-len(lost),
                 lost_ids=sorted(lost),rescued_ids=sorted(rescued),lost_destinations=dict(dest),
                 games=[dict(game=g,first=v[0],second=v[1],net=v[1]-v[0]) for g,v in sorted(games.items())],
                 negative_games=sum(v[1]<v[0] for v in games.values()),positive_games=sum(v[1]>v[0] for v in games.values()),tied_games=sum(v[1]==v[0] for v in games.values())))
        decompositions[f'{second}-{first}']=byclass
    examples=[]
    with np.load(BACK/'pooled-probabilities.npz',allow_pickle=False) as z:
        ids=z['ids'].tolist();cs=z['classes'].tolist()
        for sid in ['train_012921','train_016749','train_001125']:
            i=ids.index(sid)
            examples.append(dict(id=sid,truth=truth[sid]['labels']['action']['label'],predictions={v:decisions[v][sid] for v in VARIANTS},
                 softmax={v:{c:float(z[v][i,cs.index(c)]) for c in [TACKLE,'PASS','HEADER']} for v in VARIANTS},
                 limits='Previously fixed diagnostic scene, not a performance sample. Softmax values are not calibrated probabilities or causal explanations.'))
    supplement=dict(independent_check_sha256=sha(REPORT/'independent-results-20261112.json'),summary_sha256=sha(BACK/'summary.json'),decompositions=decompositions,previously_fixed_examples=examples,
                    complete_fold_metrics=s['folds'],complete_pooled_metrics=s['metrics'],new_inference=False,new_training=False,official_validation_used=False,official_test_used=False)
    target=REPORT/f'detailed-results-{DATE}.json';assert not target.exists();target.write_text(json.dumps(supplement,indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':13})
    fig,axes=plt.subplots(1,2,figsize=(12.5,7.8),sharey=True,layout='constrained')
    y=np.arange(10);labels=[f"{short(c)} ({row(s['metrics']['original'],c)['support']:,})" for c in classes]
    for ax,(first,second,title) in zip(axes,[('original','duel','Zweikampf-SUM − Original-SUM'),('G04','mixture','Neues Paar − G04')],strict=True):
        delta=np.asarray([100*(row(s['metrics'][second],c)['recall']-row(s['metrics'][first],c)['recall']) for c in classes])
        ax.barh(y,delta,color=['#247ba0' if x>0 else '#bf4b45' if x<0 else '#777777' for x in delta],height=.65)
        ax.axvline(0,color='#444444',lw=.8);ax.set_yticks(y,labels);ax.set_title(title,fontsize=13)
        ax.set_xlabel('Recall-Differenz (Prozentpunkte)',fontsize=12)
        ax.set_xlim(min(-4.5,float(delta.min())-1),max(4.9,float(delta.max())+1));ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
        for i,x in enumerate(delta):ax.text(x+(.10 if x>=0 else -.10),i,f'{x:+.2f}',ha='left' if x>=0 else 'right',va='center',fontsize=12)
        ax.spines[['top','right']].set_visible(False)
    axes[0].invert_yaxis();fig.suptitle('G09: kein Gewinn bei Gesamt-BA oder TACKLE-Recall',fontsize=16)
    fig.supxlabel('62.159 bekannte TRAIN-Entwicklungsclips · 45 Spiele · Seed42 · alle zehn Klassen',fontsize=11)
    for suffix in ['png','svg']:
        path=REPORT/f'ergebnis-{DATE}.{suffix}';assert not path.exists();fig.savefig(path,dpi=160)
    plt.close(fig)
    ci=s['primary_bootstrap']['gain_pp_percentile_95_interval']
    text=['# G09 vollständig geprüft: Zweikampf-Zusatz wird nicht übernommen',
          '',f'Stand: 12. November 2026. Alle sechs Fits und die Zusammenfassung sind erfolgreich abgeschlossen. Die unabhängige Prüfung bestätigt das negative Ergebnis: **G09 erreicht 76,7746 % BA gegenüber 77,1285 % Original-SUM (−0,3539 pp). TACKLE-Recall fällt um 3,6029 pp.** Die feste neue Zweikampf-SUM/alte-MEAN-Mischung erreicht 78,1750 % gegenüber 78,4834 % G04 (−0,3085 pp), in allen drei Folds negativ. G04 bleibt die verwendete Lösung.',
          '', 'Diese Werte stammen aus unseren bekannten drei G01-Entwicklungsfolds. **Kein neuer Codabench-Score, kein neuer Holdout.** Keine neuen Videos, offiziellen VALID-/TEST-Dateien, Submission oder Folgetrainings.',
          '', '## Hauptvergleich', '', '| Variante | BA % | Macro-F1 % | Accuracy % | TACKLE richtig / 7.716 | TACKLE-Recall % | TACKLE-Precision % | TACKLE-F1 % |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for v in VARIANTS:
        m=s['metrics'][v];r=row(m,TACKLE)
        text.append(f"| {NAMES[v]} | {pct(m['balanced_accuracy'])} | {pct(m['macro_f1'])} | {pct(m['accuracy'])} | {r['correct']} | {pct(r['recall'])} | {pct(r['precision'])} | {pct(r['f1'])} |")
    text+=['','Die frische echte Originalkontrolle reproduziert alle 62.159 historischen E01-Klassenentscheidungen. Das in G08 aufgetretene Problem einer Kontrolle mit zusätzlichen inaktiven Parametern tritt hier nicht auf. Das primäre Vorabkriterium und das Lieferkriterium sind verfehlt. Die niedriger werdende Zahl von TACKLE-Vorhersagen erhöht deren Precision leicht; der Verlust an Recall und F1 bleibt bestehen.',
           '',f'Das 95-%-Spielbootstrapintervall für G09−Original ist **[{ci[0]:+.4f}; {ci[1]:+.4f}] pp**. 10.000 gepaarte Ziehungen ganzer Spiele mit Seed20261110, keine Ziehung ohne alle zehn Klassen. Es enthält null: kein von null getrennter negativer Populationseffekt belegt, aber auch kein bestätigter Gewinn. Der beobachtete Rückgang und die verfehlten vorab festgelegten Kriterien rechtfertigen keine Übernahme. Das Intervall erfasst keine adaptive Modellwahl oder Retrainunsicherheit.',
           '', '## Alle drei Folds', '', '| Fold | Variante | BA % | Macro-F1 % | Accuracy % | TACKLE richtig / Anzahl | TACKLE-Recall % | TACKLE-F1 % |', '|---:|---|---:|---:|---:|---:|---:|---:|']
    for f in s['folds']:
        for v in VARIANTS:
            m=f['metrics'][v];r=row(m,TACKLE)
            text.append(f"| {f['fold']} | {NAMES[v]} | {pct(m['balanced_accuracy'])} | {pct(m['macro_f1'])} | {pct(m['accuracy'])} | {r['correct']} / {r['support']} | {pct(r['recall'])} | {pct(r['f1'])} |")
    text+=['','BA-Differenzen G09−Original: −0,3620 / −0,7995 / +0,1696 pp, nur ein positiver Fold. Neues Paar−G04: −0,1634 / −0,0655 / −0,6506 pp, kein positiver Fold. **TACKLE-Recall sinkt in beiden Vergleichen in allen drei Folds.**',
           '', '## Alle zehn Klassen', '', '| Klasse | Anzahl | Original richtig (Recall %) | G09 richtig (Recall %) | G04 richtig (Recall %) | Neues Paar richtig (Recall %) |', '|---|---:|---:|---:|---:|---:|']
    for c in classes:
        cells=[short(c),str(row(s['metrics']['original'],c)['support'])]
        for v in VARIANTS:
            r=row(s['metrics'][v],c);cells.append(f"{r['correct']} ({pct(r['recall'])})")
        text.append('| '+' | '.join(cells)+' |')
    text+=['','| Klasse | Original Precision / F1 % | G09 Precision / F1 % | G04 Precision / F1 % | Neues Paar Precision / F1 % |','|---|---:|---:|---:|---:|']
    for c in classes:
        cells=[short(c)]+[f"{pct(row(s['metrics'][v],c)['precision'])} / {pct(row(s['metrics'][v],c)['f1'])}" for v in VARIANTS]
        text.append('| '+' | '.join(cells)+' |')
    text+=['','HIGH PASS fällt im Einzelmodell 44→42 von nur64 Fällen: −3,1250 Recall-pp, entsprechend −0,3125 pp Gesamt-BA. GOAL steigt dort 81→83 von135, was keinen Gesamterfolg ersetzt. Im tatsächlich vorgesehenen Paar fällt GOAL gegenüber G04 97→93, HIGH PASS bleibt43/64. HEADER gewinnt Recall deutlich; auch das macht den Verlust an Gesamt-BA und TACKLE nicht zu einem Gewinn. Die leicht höhere normale Accuracy des neuen Paars ist kein BA-Gewinn.',
           '', '![Recall-Differenzen aller zehn Klassen](ergebnis-2026-11-12.png)',
           '', '## Was konkret bei TACKLE verloren geht',
           '', 'G09 verliert738 zuvor von SUM korrekt erkannte TACKLE und rettet460 zuvor falsche: netto−278. Die Nettotreffer sinken in35 Spielen, steigen in8, bleiben in2 gleich. Von den verlorenen738 werden356 als HEADER und226 als PASS ausgegeben. Insgesamt steigen TACKLE→HEADER-Fehler1003→1224 und TACKLE→PASS1009→1054.',
           '', 'Das neue Paar verliert369 zuvor von G04 richtig erkannte TACKLE und rettet215: netto−154. Nettotreffer sinken in38 Spielen, steigen in6, bleiben in1 gleich. Von den verlorenen369 gehen191 zu HEADER und113 zu PASS. Alle zehn Klassen mit vollständigen Verlust-/Rettungs-IDs und Spielzählungen stehen im ergänzenden JSON; es wurde kein positiver Falltyp herausgefiltert.',
           '', '## Unsere drei vorab festgelegten Sichtungsfälle', '', '| Clip | Referenz | Original-SUM | G09-SUM | G04 | Neues Paar |','|---|---|---|---|---|---|']
    for e in examples:text.append('| '+' | '.join([e['id'],short(e['truth'])]+[short(e['predictions'][v]) for v in VARIANTS])+' |')
    text+=['','Im gemeinsam im Originalvideo betrachteten England–Frankreich-Clip train_016749 bleiben beide Einzelmodelle bei TACKLE. Sein TACKLE-Softmaxwert steigt von0,5349 auf0,6131; beide Mischungen bleiben bei PASS. Diese unkalibrierten Werte belegen weder Wahrscheinlichkeit noch Ursache. Die Szene wurde schon vor diesem Versuch gezielt zur Diagnose gewählt: Sie ist keine Leistungsstichprobe. Ihre lokale Veränderung ersetzt den negativen Gesamtbefund nicht.',
           '', '## Einordnung der Arbeitshypothese und nächster Schritt',
           '', 'Die Annahme, einen direkten Zweikampf um den Ball erkennen zu wollen, war unser Forschungsansatz. Die konkrete zusätzliche GNN-Zusammenfassung verbessert diese Erkennung hier nicht. Das Netz erhielt weiche ballnahe Merkmale beider Teams und eine kurze zeitliche Wechselwirkung; es erhielt keinen verifizierten Ballbesitz oder Kontakt. Die Fehlerzahlen zeigen eine Verschiebung in Richtung HEADER und weniger TACKLE-Vorhersagen. Sie beweisen weder eine falsche Fußballannahme, mangelnde Trackinginformation, Overfitting als Ursache noch einen bestimmten internen Mechanismus.',
           '', 'G09 wird abgeschlossen, G04 bleibt die Basis. Vor einem weiteren Architekturfit sollte ein separat festgelegter Diagnoseblock klären, ob der angenommene Kontrollwechsel in den vorhandenen Trackingdaten zuverlässig messbar ist und wie häufig dieselben Nähemuster bei echten PASS auftreten. Erst dann eine einzelne neue Änderung festlegen. Keine Regeln oder Abstands-/Mischschwellen aus diesem Ergebnis nachjustiert; kein neuer Versuch gestartet.',
           '', '## Prüfung, Sicherung und Ressourcen',
           '', 'Alle703 exportierten Belegdateien geprüft, Plan/Archiv und alle54 eingefrorenen Quellen bitweise bestätigt. Vollständige62.159 IDs/45 Spiele, je Fold24/6/15 disjunkte Spiele, alle zehn Klassen. Sechs validierte Modelle strikt mit gepinnten Original-/DuelTracking-Klassen und korrektem Mode/180.510 bzw.182.782 Parametern geladen. Native Rohcheckpoints separat gehasht, Epochen/Monitor/Modus/gewählte innere BA bestätigt. Alle565 inneren Validierungshistorien der sechs vollen Fits unabhängig nachgerechnet, native Auswahl mit ursprünglicher Gleichstands- und terminaler EarlyStop-Behandlung geprüft. Eigene Replays mit null Klassenunterschieden/maxDelta3,5762786865234375e−7; keine Toleranzlockerung und kein Neutraining.',
           '', 'Historische E01/G04-Vektoren aus vorab gebundenen Artefakten einschließlich Original-E01-Gleichstandspriorität reproduziert. Neue Mischung exakt aus Float64-50/50-Vektoren nach semantischer Ausrichtung und alphabetischer Priorität nachgerechnet. Alle Fold-/gepoolten BA/Accuracy/Macro-F1, Klassenwerte, Konfusionsmatrizen und 10.000 Spielziehungen unabhängig bestätigt. Prüfbericht und vollständige ergänzende Fold-/Klassenmetriken verlinkt unten. Keine zusätzliche vollständige lokale Modellinferenz behauptet; lokal wurden die gespeicherten nativen Replays unabhängig verglichen.',
           '', 'Alle sechs Fits und Zusammenfassung COMPLETED/0:0. GPU-Slurmzeit der sechs Fits7:38:30h, plus41s GPU-Probe inklusive isolierter Identitätsprüfung, insgesamt **7:39:11 H100h**, unter18h; höchstens zwei H100 parallel. Keine automatische Wiederholung. CPU-Gate15s, Zusammenfassung15s.',
           '', 'Plan-SHA-256: `9ca1c33cbaf2ef9fa1d3ba45e6fa481a9a662921dcfd8209a367fb6e116358d7`. Quellarchiv: `e4c27d3da2b0f3bcce944adf6f0fa8a7ac4e0d8ba2263fadeb64f7c0f8e866a0`. Ergebnispaket116.619.981 Bytes, SHA-256 `4e6fedfc7dfa2bd84e75fcb87ec9298f28bc27332b363317598d3816b8bd916a`, lokal unter `runs/g09-results-20261110.tar.gz` und entpackt in `runs/g09-results-20261110`.',
           '', '[Unabhängiger Prüfbericht](independent-results-20261112.json) · [Vollständige Klassen-/Foldmetriken, Konfusionsmatrizen und Fehlerzerlegung](detailed-results-2026-11-12.json) · [Eingefrorenes Protokoll](PROTOKOLL.md).']
    path=REPORT/f'ERGEBNIS_{DATE}.md';assert not path.exists();path.write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(json.dumps(dict(report=str(path),supplement=str(target),primary_criterion_met=False,delivery_criterion_met=False,plots=True,new_training=False)))

if __name__=='__main__':main()

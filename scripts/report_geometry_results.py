"""Complete G06 report only after independent verification."""
from pathlib import Path
import json,csv,hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/GNN/G06'
def main():
    checked=json.loads((OUT/'independent-check-20261102.json').read_text());assert checked['passed']
    source=json.loads((ROOT/'runs/g06-results-20261102/summary.json').read_text());assert not source['criterion_met']
    metrics=source['metrics'];contrasts=source['contrasts'];ci=source['primary_bootstrap']['gain_pp_percentile_95_interval']
    rows=[]
    for variant,m in metrics.items():
        for item in m['per_class']:rows.append(dict(variant=variant,fold='pooled',**item))
    for fold in source['folds']:
        for variant,m in fold['metrics'].items():
            for item in m['per_class']:rows.append(dict(variant=variant,fold=fold['fold'],**item))
    assert len(rows)==160
    with (OUT/'klassen-20261102.csv').open('w',newline='',encoding='utf-8') as file:
        writer=csv.DictWriter(file,fieldnames=['variant','fold','label','support','correct','predicted','recall','precision','f1'],extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    fig,axes=plt.subplots(1,2,figsize=(12,5.3));fig.subplots_adjust(left=.09,right=.98,bottom=.26,top=.78,wspace=.38)
    ax=axes[0];names=['Zero','Geometrie','E01','G04'];values=[100*metrics[v]['balanced_accuracy'] for v in ['zero','geometry','E01','G04']]
    ax.barh(names,values,color=['#94a3b8','#2563eb','#64748b','#059669']);ax.set_xlim(75,80);ax.invert_yaxis();ax.set_xlabel('Gepoolte Balanced Accuracy (%)')
    for j,v in enumerate(values):ax.text(v+.05,j,f'{v:.2f}',va='center')
    ax=axes[1];gains=contrasts['zero']['fold_gains_pp'];ax.barh(['Fold 0','Fold 1','Fold 2'],gains,color=['#2563eb' if v>0 else '#dc2626' for v in gains]);ax.invert_yaxis();ax.axvline(0,color='#555');ax.set_xlabel('Geometrie − Zero, BA-Prozentpunkte');ax.set_xlim(-1.3,3.5)
    for j,v in enumerate(gains):ax.text(v+(.05 if v>=0 else -.05),j,f'{v:+.2f}',va='center',ha='left' if v>=0 else 'right')
    fig.suptitle('G06: gepoolter Zuwachs, Vorabkriterium verfehlt',fontweight='bold',fontsize=14)
    fig.text(.09,.84,f'Hauptvergleich +{contrasts["zero"]["gain_pp"]:.2f} pp; 95-%-Spielbootstrap [{ci[0]:+.2f}; {ci[1]:+.2f}] pp.',fontsize=11)
    fig.text(.04,.055,'Nur 1/3 Folds positiv gegenüber Zero. G04 bleibt stärker.\nBekannte Entwicklungsspiele; kein neuer Wettbewerbsscore.',fontsize=11)
    fig.savefig(OUT/'ergebnis-20261102.png',dpi=170);fig.savefig(OUT/'ergebnis-20261102.svg');plt.close(fig)
    lines=['**G06 vollständig geprüft: kein robuster Vorteil der geometrischen Nachrichtengewichtung.**','',
        'Stand: 2. November 2026. Alle sechs Fits und die Zusammenfassung erfolgreich. Das vorab festgelegte Erfolgskriterium ist **nicht erfüllt**. G06 wird nicht übernommen; G04 bleibt stärkster geprüfter Entwicklungskandidat, E01 die benannte Kontrollreferenz.','',
        '| Variante | Balanced Accuracy | Macro-F1 | Accuracy |','|---|---:|---:|---:|']
    for variant in ['zero','geometry','E01','G04']:
        m=metrics[variant];lines.append(f"|{variant}|{m['balanced_accuracy']*100:.4f} %|{m['macro_f1']*100:.4f} %|{m['accuracy']*100:.4f} %|")
    lines += ['','Zero und Geometry besitzen dieselben180.591Parameter. Die beiden neuen Varianten unterscheiden sich nur im Input des gemeinsam über20GIN-Schichten genutzten Gates: konstantnull gegenüber metrischerRelativposition/Abstand. E01 ist das ursprünglicheSUM-Modell; G04 dessen feste50/50-Mischung mitMEAN. Die vorhandenen Kontrollvektoren und ihre native Gleichstandspriorität wurden vorab gebunden und unabhängig reproduziert. Keine neue Mischung gesucht.','',
        '**Der entscheidende Vergleich ist Geometry gegen Zero.** Gepoolt +0,6481pp, aber nur ein positiver Fold. Beschreibendes gepaartes95%-Spielbootstrapintervall **[−0,3037; +1,7071]pp**,10.000Ziehungen,Seed20261102,keine Ziehung ohne vollständige zehnKlassen. Die geforderte positive untere Grenze wird verfehlt.','',
        '| Vergleich | Gepoolt, pp | Fold0 | Fold1 | Fold2 | Positive Folds |','|---|---:|---:|---:|---:|---:|']
    for base in ['zero','E01','G04']:
        c=contrasts[base];g=c['fold_gains_pp'];lines.append(f"|Geometry−{base}|{c['gain_pp']:+.4f}|{g[0]:+.4f}|{g[1]:+.4f}|{g[2]:+.4f}|{sum(v>0 for v in g)}/3|")
    lines += ['','Das zusätzliche E01-Kriterium (+0,5pp und mindestens zwei positiveFolds) wäre erfüllt. Es ersetzt den gescheiterten Hauptvergleich nicht. Gegen G04 verliert der Kandidat gepoolt0,5750pp und in zweiFolds. Ein guter ersterFold oder der gepoolte Gewinn allein rechtfertigt keine Übernahme.','',
        '![G06-Ergebnis](<C:/Users/timgr/OneDrive/Dokumente/ChatGPT/Group Activity Recognition/reports/GNN/G06/ergebnis-20261102.png>)','',
        '**Alle zehn Klassen, richtig/Gesamtzahl.**','',
        '| Klasse | Anzahl | Zero | Geometry | E01 | G04 |','|---|---:|---:|---:|---:|---:|']
    for i,entry in enumerate(metrics['E01']['per_class']):
        lines.append('|'+entry['label']+'|'+str(entry['support'])+'|'+'|'.join(str(metrics[v]['per_class'][i]['correct']) for v in ['zero','geometry','E01','G04'])+'|')
    lines += ['','Geometry verbessert gegenüber E01 insbesondere GOAL81→91 und HEADER3050→3225. Gleichzeitig fallen HIGH PASS44→42, TACKLE4429→4292, FREE KICK1110→1102 und OUT3881→3860. Gegen Zero verliert es unter anderem GOAL98→91 und TACKLE4403→4292. Das ist kein allgemeiner Gewinn für seltene Klassen. HIGH PASS hat nur64Beispiele; ein Treffer entspricht0,15625pp Gesamt-BA.','',
        '[Alle160Klassen-/Fold-/gepooltenZeilen mitRecall,Precision,F1 undVorhersagezahlen](klassen-20261102.csv). [Unabhängiger Prüfnachweis einschließlich allerMetriken/Konfusionsmatrizen](independent-check-20261102.json).','',
        '**Was das Ergebnis erklärt und offenlässt.** Die getestete skalareGewichtung vorhandenerNachrichten verbessert den Hauptvergleich nicht ausreichend stabil. Daraus folgt weder, dass Geometrie generell nutzlos wäre, noch dass eine bestimmte Overfitting- oder Oversmoothing-Ursache bewiesen ist. Die zusätzliche Geometrie ist überwiegend aus bereits vorhandenenKnotenpositionen abgeleitet und schafft keine neue Messinformation. Topologie, Ballstern und räumlichesMean-Pooling wurden in diesem Versuch nicht verändert; direkteGegnerbeziehungen oder ein andererReadout sind deshalb weiterhin offene Fragen.','',
        '**Technische Nachweise.** Vollständige81Exportdateien samt sechs validierten und sechs nativenGewichtedateien, innerenHistorien, äußerenVollvektoren, Konfigurationen, Manifesten undKontrollartefakten lokal gesichert. Archiv24.899.076Bytes, SHA256 `76955e8b18d20f353f5e38404bb5a25ee950d15bf95a3bd6cbe532a83d37414e`. PlanSHA `e3093bb2635e400fd50ec9ba939065cbe6c9ff09f3183d530757dfdf04bec052`; QuellarchivSHA `9de039b74e1bbb184d7c79343ae90834a4258bcec4a721d199322124e191932b`. Alle45eingefrorenenQuellen unverändert mitlokalenDateien undArchiv verglichen.','',
        'Alle62.159IDs/45Spiele und24/6/15-Spieltrennung, exakt-einmaligeOOF-Abdeckung, sämtlicheRohmanifest-/Checkpoint-/Konfigurationshashes, innereHistorien und nativeReplaychecks geprüft. Alle sechsZustände endlich und lokal strikt in die tatsächlichegepinntenKlassen plusGeometryTracking mitpassendemMode geladen,180.591Parameter. NativeinnereReplays hatten0Klassenunterschiede/maxKonfidenzdelta≤1e−6; ihreBelege und dieBA-Auswahlepochen wurden unabhängig geprüft. Keine neue vollständige lokaleInferenz behauptet. AllevierVarianten inallenFolds/gepoolt sowie160Klassenzeilen,Konfusionsmatrizen undBootstrap unabhängig reproduziert.','',
        'Array1902312_0–5 undZusammenfassung1902313 COMPLETED/0:0. ZusammengezählteSlurm-Laufzeit allerGPU-Aufgaben einschließlichProbe **8:06:28h**, unter18h. CPU-Zusammenfassung13s. VorherigerSSH-Zertifikatsablauf verzögerte nur dieErgebnissicherung; keine Trainingswiederholung oderÄnderungwissenschaftlicherRegeln.','',
        '**Grenzen.** Bekannte45Entwicklungsspiele, einTrainingsseed42, keineunabhängigeFinalbestätigung. Spielbootstrap beschreibtfesteVorhersagen, nichtdiegesamteadaptiveForschung oderRetrainunsicherheit. InterneBA istkeinCodabench-Score. KeineoffiziellenVALID-/TEST-Dateien, neuenVideos, Folgefits oderSubmission.','',
        '**Konkreter nächster Vorschlag.** G04 als Entwicklungsreferenz sichern und als nächste getrennteArchitekturfrage wenige direkte lokaleGegnerbeziehungen im ursprünglichenSUM-GNN untersuchen. Das würde den bisher nur indirektenWeg über denBall verändern; G06 hatte ausschließlich vorhandeneNachrichten gewichtet. Vorher dieverbleibendenTACKLE/PASS/HEADER-Fehler an höchstens drei festgewähltenTRAIN-Beispielen ansehen und Nachbarschaft, Kontrolle undKriterium vorab bestimmen. Kein pauschalerWechsel zu einemdichtenGraphen undkein Weiterbauen aufdemnichtbestätigtenGate alsneuerBasis. Alternative bei fehlender sichtbarerInteraktionsevidenz: gezielterReadout stattweitererKanten. Dies ist ein Vorschlag zur gemeinsamen Festlegung, kein gestarteter neuerVersuch.']
    (OUT/'ERGEBNIS_2026-11-02.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    names=['ERGEBNIS_2026-11-02.md','klassen-20261102.csv','ergebnis-20261102.png','ergebnis-20261102.svg','independent-check-20261102.json']
    (OUT/'report-artifacts-20261102.json').write_text(json.dumps({n:hashlib.sha256((OUT/n).read_bytes()).hexdigest() for n in names},indent=2))
    print('Complete G06 report and160class rows written.')
if __name__=='__main__':main()

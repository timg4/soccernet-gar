"""Write the complete G05 development report after independent verification."""
from pathlib import Path
import json,csv,hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/GNN/G05'
def read(p):return json.loads(p.read_text())
def main():
    checked=read(OUT/'independent-check-20261102.json');assert checked['passed']
    g04=read(ROOT/'reports/GNN/G04/summary-20261031.json');g05=read(ROOT/'runs/g05-results-20261102/summary.json')
    data={42:dict(metrics={'sum':g04['pooled_oof_metrics']['E01'],'mean':g04['pooled_oof_metrics']['MEAN'],'mixture':g04['pooled_oof_metrics']['mixture']},
        gain_pp=g04['gain_pp'],fold_gains_pp=g04['fold_gains_pp'],ci=g04['game_cluster_bootstrap']['gain_pp_percentile_95_interval'])}
    for seed in [43,44]:
        v=g05['seeds'][str(seed)];data[seed]=dict(metrics=v['metrics'],gain_pp=v['gain_pp'],fold_gains_pp=[f['gain_pp'] for f in v['folds']],ci=v['paired_game_bootstrap_95_interval_pp'])
    rows=[]
    for seed,v in data.items():
        for variant,m in v['metrics'].items():
            for item in m['per_class']:rows.append(dict(seed=seed,fold='pooled',variant=variant,**item))
    for f in g04['folds']:
        for item in f['metrics']['per_class']:rows.append(dict(seed=42,fold=f['fold'],variant={'E01':'sum','MEAN':'mean','mixture':'mixture'}[f['variant']],**item))
    for seed in [43,44]:
        for f in g05['seeds'][str(seed)]['folds']:
            for variant,m in f['metrics'].items():
                for item in m['per_class']:rows.append(dict(seed=seed,fold=f['fold'],variant=variant,**item))
    # Common explicit schema because G04 also records predicted counts.
    keys=['seed','fold','variant','label','support','correct','recall','precision','f1']
    with (OUT/'klassen-20261102.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    assert len(rows)==360
    means={v:sum(d['metrics'][v]['balanced_accuracy'] for d in data.values())/3*100 for v in ['sum','mean','mixture']}
    fig,ax=plt.subplots(figsize=(10,4.7));fig.subplots_adjust(left=.20,right=.96,bottom=.29,top=.79)
    for j,(seed,d) in enumerate(data.items()):
        lo,hi=d['ci'];ax.errorbar(d['gain_pp'],j,xerr=[[d['gain_pp']-lo],[hi-d['gain_pp']]],fmt='o',capsize=6,color='#2563eb')
        ax.text(2.53,j,f"+{d['gain_pp']:.2f} pp",va='center',ha='right')
    ax.axvline(0,color='#555',linestyle='--');ax.set_yticks([0,1,2],['Seed 42 (G04)','Seed 43 (G05)','Seed 44 (G05)']);ax.invert_yaxis()
    ax.set_xlim(-.7,2.6);ax.set_xlabel('BA-Differenz: feste 50/50-Mischung minus SUM, Prozentpunkte');ax.grid(axis='x',alpha=.2)
    fig.suptitle('SUM/MEAN gewinnt bei allen drei Seeds; Effekt bei neuen Seeds kleiner',fontsize=13,fontweight='bold')
    fig.text(.20,.84,'Punkte: gepoolte Gewinne. Balken: beschreibende 95-%-Spielbootstrapintervalle.',fontsize=10)
    fig.text(.03,.055,'Bekannte 45 Entwicklungsspiele; kein neuer Wettbewerbsscore.\nNeue Seeds prüfen Trainingsstreuung. Intervalle für Seed 43 und 44 enthalten null.',fontsize=10)
    fig.savefig(OUT/'ergebnis-20261102.png',dpi=170);fig.savefig(OUT/'ergebnis-20261102.svg');plt.close(fig)
    lines=['**G05 abgeschlossen und unabhängig geprüft: SUM/MEAN-Vorteil wiederholt sich, fällt aber kleiner aus.**','',
        'Stand: 2. November 2026. Alle zwölf Fits und die Zusammenfassung erfolgreich. Das vorab festgelegte Stabilitätskriterium ist bei beiden neuen Seeds erfüllt. Feste 50/50-Mischung, keine Gewichtssuche und keine Auswahl eines günstigen Seeds.','',
        '| Seed | SUM BA | MEAN BA | Mischung BA | Mischung−SUM, pp | Positive Folds | 95-%-Spielbootstrap, pp |',
        '|---|---:|---:|---:|---:|---:|---|']
    for seed,d in data.items():
        a,b,c=[d['metrics'][v]['balanced_accuracy']*100 for v in ['sum','mean','mixture']]
        lines.append(f"|{seed}{' (bisheriges G04)' if seed==42 else ''}|{a:.4f} %|{b:.4f} %|{c:.4f} %|+{d['gain_pp']:.4f}|{sum(v>0 for v in d['fold_gains_pp'])}/3|[{d['ci'][0]:+.4f}; {d['ci'][1]:+.4f}]|")
    lines += ['',f"Über die drei Seeds beträgt die mittlere BA {means['sum']:.4f} % für SUM, {means['mean']:.4f} % für MEAN und **{means['mixture']:.4f} % für die Mischung**; mittlerer Vorteil **+{means['mixture']-means['sum']:.4f} pp**. Das sind Mittelwerte dreier Entwicklungsmetriken, kein zusätzlich getestetes Ensemble über Seeds. Der mittlere Gewinn nur der zwei neuen Seeds beträgt +{sum(data[s]['gain_pp'] for s in [43,44])/2:.4f} pp.",'',
        'Kriterium: Jeder neue Seed muss eine positive gepoolte Mischung−SUM-Differenz und mindestens zwei positive Folds haben. Eine positive untere Intervallgrenze war für G05 ausdrücklich kein zusätzliches Kriterium. **Beide neuen Intervalle enthalten null.** Das Ergebnis stützt Trainingsstabilität, jedoch weder die volle ursprüngliche Effektgröße noch einen sicheren Vorteil auf neuen Spielen.','',
        '![Vollständiger Seedvergleich](ergebnis-20261102.png)','',
        '| Seed | Fold 0, pp | Fold 1, pp | Fold 2, pp |','|---|---:|---:|---:|']
    for seed,d in data.items():lines.append('|'+str(seed)+'|'+'|'.join(f'{v:+.4f}' for v in d['fold_gains_pp'])+'|')
    lines += ['','**Alle zehn Klassen bleiben sichtbar.** Die folgende Tabelle zeigt richtige Treffer/Gesamtzahl für SUM → Mischung. Positive Teilklassen ersetzen das Gesamtergebnis nicht.','',
        '| Klasse | Seed 42 | Seed 43 | Seed 44 |','|---|---:|---:|---:|']
    for k,item in enumerate(data[42]['metrics']['sum']['per_class']):
        cells=[]
        for seed,d in data.items():
            a=d['metrics']['sum']['per_class'][k];b=d['metrics']['mixture']['per_class'][k];assert a['label']==b['label']==item['label']
            cells.append(f"{a['correct']} → {b['correct']} / {a['support']}")
        lines.append('|'+item['label']+'|'+'|'.join(cells)+'|')
    lines += ['','Alle 360 Zeilen für drei Seeds × drei Varianten × (drei Folds plus gepoolt), mit richtig/gesamt, Recall, Precision und F1: [Klassentabelle](klassen-20261102.csv). Konfusionsmatrizen und native Einzelmetriken liegen in der gesicherten Zusammenfassung und im unabhängigen Prüfnachweis.','',
        '**Was geprüft wurde.** Alle 137 Exportdateien einschließlich zwölf validierter und zwölf nativer Checkpoints, vollständiger Wahrscheinlichkeitsvektoren und innerer Epochenvorhersagen sind lokal gesichert. Archiv-SHA256 `4f6e24aeeb2afdae682416d65867da3832e0f62aa0abaf19b9da3bdc4910cdd3`, 37.493.875 Bytes. Plan und Quellarchiv sowie sämtliche 42 eingefrorenen Quellen stimmen unverändert überein. Alle 62.159 IDs pro Seed, 45 Spiele, 24/6/15-Spieltrennung, vollständige OOF-Abdeckung und zehn Klassen wurden gegen die TRAIN-Quelle geprüft.','',
        'Alle zwölf validierten Zustände lokal strikt in die tatsächlichen gepinnten Modellklassen geladen und SUM/MEAN explizit rekonstruiert. Innere historische IDs, BA-Auswahl und native Replaynachweise geprüft; native Replays hatten null Klassenunterschiede und höchstens1e−6 Konfidenzdifferenz. Keine neue vollständige lokale Inferenz behauptet. Klassen semantisch ausgerichtet, native Komponenten-Gleichstände und alphabetische Mischungsgleichstände erhalten. Wahrscheinlichkeiten und sämtliche Konfusionsmatrizen, Fold-/gepoolte BA und gepaarte 10.000-Spielziehungen unabhängig reproduziert. Beide Seeds haben je identische gemeinsame Initialzustände über alle Folds/Reduktionen, verschiedene Seeds unterschiedliche Zustände. [Unabhängiger Nachweis](independent-check-20261102.json).','',
        '**Ausführung und Grenzen.** Array1901801_0–11 sowie Zusammenfassung1901802 COMPLETED/0:0. Die zusammengezählte Slurm-Laufzeit der zwölf GPU-Aufgaben plus Probe betrug 14:22:05 Stunden, unter36h; die wissenschaftlichen Trainingszeiten sind separat in den Einzelergebnissen erfasst. CPU-Zusammenfassung17s. Separate CPU-Startkorrektur (vanilla,8GB,10min) änderte weder eingefrorene Programme noch die wissenschaftlichen Regeln.','',
        'Alle45G01Spiele und die Architekturideen sind bekannte Entwicklungsevidenz. Neue Seeds sind keine neuen Spiele. Die Bootstrapintervalle beschreiben feste Vorhersagen und erfassen weder adaptive Forschungsentscheidungen noch alle Trainingsabhängigkeiten. Keine offiziellen VALID-/TEST-Daten, neuen Videos oder Submission in diesem Block.','',
        '**Nächster Schritt.** G04 bleibt der stärkste wiederholt positive Entwicklungskandidat; E01/SUM bleibt Kontrollreferenz. Der kleinere neue Effekt ist die realistischere Planungsgrundlage. Geometrie-GNN:81Zusatzparameter, vier lokale und vier native Tests bestanden; ursprüngliche Logits am bekannten TRAIN-Clip initial exakt reproduziert und Gradienten vorhanden. Der nächste Forschungsversuch prüft echte Relativgeometrie gegen Nullinputkontrolle bei unveränderter Topologie. Vor Training fehlen noch die native vollständige Loader-/Augmentationsintegration und das eingefrorene G06-Ausführungsprotokoll. Keine neuen G06-Fits oder finale Competition-Abgabe gestartet. [G06-Einstieg](../G06/START_2026-11-02.md).']
    (OUT/'ERGEBNIS_2026-11-02.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (OUT/'seed-summary-20261102.json').write_text(json.dumps(dict(seeds=data,mean_ba_percent=means,criterion_met=True),indent=2))
    print(json.dumps(means))
if __name__=='__main__':main()

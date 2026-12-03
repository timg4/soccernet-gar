"""Render the independently checked D09 diagnosis and fixed inspection plan."""
from pathlib import Path
import hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'reports/GNN/DIAGNOSE_2026-11-09'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    r=read(D/'results.json');check=read(D/'independent-check.json');assert check['passed'] and check['results_sha256']==sha(D/'results.json')
    classes=r['classes'];t=classes.index('PLAYER SUCCESSFUL TACKLE');seeds=['42','43','44'];names=[c.replace('PLAYER SUCCESSFUL TACKLE','TACKLE') for c in classes]
    fig,axes=plt.subplots(1,3,figsize=(20,6.8),layout='constrained')
    gains=np.array([[v['overall_BA_change_pp'] for v in r['seeds'][s]['decomposition']] for s in seeds]).T
    limit=max(abs(gains.min()),abs(gains.max()));im=axes[0].imshow(gains,cmap='RdBu',vmin=-limit,vmax=limit,aspect='auto')
    axes[0].set(xticks=range(3),xticklabels=[f'Seed {s}' for s in seeds],yticks=range(10),yticklabels=names,title='Alle Klassen: Beitrag zur BA-Änderung\nMischung minus SUM, Prozentpunkte')
    for i in range(10):
        for j in range(3):axes[0].text(j,i,f'{gains[i,j]:+.3f}',ha='center',va='center',fontsize=10,color='white' if abs(gains[i,j])>limit*.65 else 'black')
    fig.colorbar(im,ax=axes[0],shrink=.7,label='BA-Prozentpunkte')
    perseed=[r['seeds'][s] for s in seeds];x=np.arange(3);w=.24
    for j,mode in enumerate(['SUM','MEAN','mixture']):
        recall=[100*s['metrics'][mode]['per_class'][t]['recall'] for s in perseed]
        axes[1].bar(x+(j-1)*w,recall,w,label='50/50' if mode=='mixture' else mode)
    axes[1].set(xticks=x,xticklabels=[f'Seed {s}' for s in seeds],ylim=(0,65),ylabel='TACKLE-Recall (%)',title='TACKLE-Recall sinkt\nPrecision steigt dagegen (siehe Bericht)');axes[1].legend();axes[1].grid(axis='y',alpha=.2)
    cohort=[s['decomposition'][t] for s in perseed];lost=np.array([s['lost_from_SUM'] for s in cohort]);rescued=np.array([s['rescued_from_SUM'] for s in cohort])
    axes[2].bar(x-w/2,lost,w,label='SUM richtig → Mischung falsch',color='#c5584c');axes[2].bar(x+w/2,rescued,w,label='SUM falsch → Mischung richtig',color='#3e8b85')
    for i in range(3):axes[2].text(i, max(lost[i],rescued[i])+18,f'Netto {rescued[i]-lost[i]:+d}',ha='center')
    axes[2].set(xticks=x,xticklabels=[f'Seed {s}' for s in seeds],ylim=(0,600),ylabel='Anzahl echter TACKLE-Clips (je 7.716)',title='Mischung verliert mehr richtige\nTACKLE-Entscheidungen, als sie rettet');axes[2].legend(fontsize=9);axes[2].grid(axis='y',alpha=.2)
    fig.suptitle('SUM/MEAN-Diagnose: dieselben 62.159 Entwicklungsclips / 45 Spiele je Seed\nBekannte Entwicklungsevidenz · keine neue Inferenz · kein Testscore',fontsize=15)
    for ext in ['png','svg']:fig.savefig(D/f'diagnose.{ext}',dpi=150)
    plt.close(fig)
    statrows=[];cohortrows=[];classrows=[];destrows=[]
    for seed in seeds:
        s=r['seeds'][seed];ts=s['decomposition'][t];ms=s['metrics']
        statrows.append(f"| {seed} | {100*ms['SUM']['balanced_accuracy']:.4f} | {100*ms['MEAN']['balanced_accuracy']:.4f} | {100*ms['mixture']['balanced_accuracy']:.4f} | {100*(ms['mixture']['balanced_accuracy']-ms['SUM']['balanced_accuracy']):+.4f} |")
        c=ts['cohorts'];cohortrows.append(f"| {seed} | {c['both_correct']['samples']} | {c['SUM_only_correct']['samples']} | {c['MEAN_only_correct']['samples']} | {c['both_wrong']['samples']} | {ts['lost_from_SUM']} | {ts['rescued_from_SUM']} | {ts['net_correct']:+d} |")
        dest=s['tackle_destinations']['mixture'];wrong=7716-dest['PLAYER SUCCESSFUL TACKLE'];destrows.append(f"| {seed} | {dest['HEADER']} | {dest['PASS']} | {dest['OUT']} | {wrong-dest['HEADER']-dest['PASS']-dest['OUT']} | {wrong} | {100*(dest['HEADER']+dest['PASS'])/wrong:.2f} % |")
    for i,label in enumerate(classes):
        cells=[]
        for seed in seeds:
            s=r['seeds'][seed];a=s['metrics']['SUM']['per_class'][i];b=s['metrics']['mixture']['per_class'][i];cells.extend([f"{100*a['recall']:.2f}→{100*b['recall']:.2f}",f"{s['decomposition'][i]['overall_BA_change_pp']:+.4f}"])
        classrows.append('| '+label+' | '+str(r['seeds']['42']['metrics']['SUM']['per_class'][i]['support'])+' | '+' | '.join(cells)+' |')
    tackle_metrics=[]
    for seed in seeds:
        for mode in ['SUM','MEAN','mixture']:
            q=r['seeds'][seed]['metrics'][mode]['per_class'][t];tackle_metrics.append(f"| {seed} | {mode} | {q['correct']} | {q['predicted']-q['correct']} | {100*q['recall']:.3f} | {100*q['precision']:.3f} | {100*q['f1']:.3f} |")
    stability=r['cross_seed_stability'][t]
    text=f'''**SUM/MEAN-Fehlerdiagnose abgeschlossen – 9. November 2026.**

Die feste Mischung verbessert die Gesamt-BA in allen drei bisherigen Seeds, verliert aber bei TACKLE jeweils Recall und gewinnt dort Precision. Bei echten TACKLE-Szenen dominieren Verwechslungen mit HEADER und PASS. Die meisten verbleibenden TACKLE-Fehler entstehen schon in beiden Einzelmodellen. Die Diagnose rechtfertigt weder eine neue Schwelle noch eine behauptete kausale Architekturursache.

![Übersicht der Diagnose](<{(D/'diagnose.png').as_posix()}>)

**Daten und Grenzen.** Nur bereits gesicherte äußere G04/G05-Vorhersagen auf den offiziellen TRAIN-Spielen: 62.159 eindeutige Clips aus 45 bekannten Entwicklungsspielen je Seed, davon 7.716 echte TACKLE-Clips. Seeds 42/43/44 sind Wiederholungen derselben Szenen, keine 186.477 unabhängigen Beobachtungen. Drei feste Folds mit 24 Trainings-, sechs inneren Auswahl- und 15 äußeren Entwicklungsspielen; IDs und Spiele getrennt. G01 ist bekannte Entwicklungsevidenz, kein neuer Holdout. Keine neue Inferenz, kein Training, keine Jobs oder GPU-Stunden. Offizielle VALID-/TEST-Dateien wurden für diese Diagnose nicht geöffnet. Der früher gemeldete Wettbewerbsscore 78,9445 % ist eine separate Datenrolle.

**Gesamt-BA und alle zehn Klassen.** Die Fusionsgewichte bleiben exakt 50/50; native Klassenpriorität für Einzelmodelle und alphabetische Gleichstände für die Float64-Mischung sind erhalten.

| Seed | SUM BA % | MEAN BA % | Mischung BA % | Mischung−SUM pp |
|---|---:|---:|---:|---:|
{chr(10).join(statrows)}

In der folgenden Tabelle ist Recall als SUM→Mischung angegeben. Der BA-Beitrag ist ein Zehntel der jeweiligen Recalländerung in Prozentpunkten. So werden Rückgänge seltener Klassen vollständig sichtbar. Alle Recall-/Precision-/F1-Zähler für jede Klasse, jeden Fold und jedes Modell liegen im JSON-Bericht; kein nur positives Teilgruppenresultat ersetzt die Gesamtbilanz.

| Klasse | N je Seed | Recall42 % | BA-Beitrag42 pp | Recall43 % | BA-Beitrag43 pp | Recall44 % | BA-Beitrag44 pp |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(classrows)}

**TACKLE: kein reines Recall-Problem.** Die Mischung erkennt je Seed 209/153/113 echte TACKLE-Clips weniger als SUM, erzeugt gleichzeitig aber 929/436/509 weniger falsche TACKLE-Meldungen. Precision und F1 steigen in allen drei Seeds. Eine einfache Anhebung der TACKLE-Wahrscheinlichkeit könnte den erreichten Precision-Vorteil wieder verlieren. Das ist eine begründete Vorsicht, keine gemessene Wirkung einer solchen Anhebung; keine Logits oder Schwellen wurden verändert.

| Seed | Modell | TACKLE richtig | TACKLE-Fehlalarme | Recall % | Precision % | F1 % |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(tackle_metrics)}

**Wo echte TACKLE-Szenen landen.** Diese Tabelle enthält nur echte TACKLE-Labels, also die Richtung TACKLE→Vorhersage. Sie darf nicht mit den Ursprüngen falscher TACKLE-Meldungen verwechselt werden.

| Seed | als HEADER | als PASS | als OUT | andere falsche Klassen | alle TACKLE-Fehler | HEADER+PASS-Anteil |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(destrows)}

In der Gegenrichtung stammen bei Seed42 2.447 der 2.986 falschen TACKLE-Meldungen aus echten PASS-Szenen und 393 aus HEADER. Bei Seed43 sind es 2.262/2.710 aus PASS und 321 aus HEADER, bei Seed44 2.880/3.316 aus PASS und 309 aus HEADER. Wir müssen also beide Verwechslungsrichtungen betrachten.

**Ergänzen sich die Modelle?** Vier Fälle werden anhand der tatsächlichen TRAIN-Labels getrennt. Diese nachträgliche Zuordnung ist Diagnosewissen und keine im Betrieb verfügbare Auswahlregel.

| Seed | beide richtig | nur SUM richtig | nur MEAN richtig | beide falsch | SUM-Erfolge verloren | SUM-Fehler gerettet | Netto |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(cohortrows)}

Von den Fällen, bei denen beide Einzelmodelle falsch liegen, rettet die Mischung nur 25/11/12. Es gibt also begrenzte Ergänzung, zugleich einen großen gemeinsamen Fehlerbestand. Selbst die nachträgliche Wahl der richtigen Top1-Komponente könnte die gemeinsamen Fehler nicht beheben. Daraus folgt nicht, dass die Szenen unlernbar oder die Eingaben grundsätzlich unzureichend sind.

Bei Seed42 gehen 225 der 487 durch die Mischung verlorenen TACKLE-Erfolge zu HEADER und 194 zu PASS; bei Seed43 155/113 und bei Seed44 178/135. Die verlorenen Fälle sind damit überwiegend dieselbe Aktionsabgrenzung. Über die 45 Spiele sinkt die TACKLE-Trefferzahl bei Seed42 in 26 Spielen, steigt in17 und bleibt in2 gleich; bei Seed43 27/10/8 und bei Seed44 25/15/5 (negativ/positiv/gleich). Einzelne Spielzahlen sind keine neuen unabhängigen Trainingsreplikate.

**Stabilität derselben Szenen.** Die Mischung erkennt {stability['mixture_correct_seed_count_histogram']['3']} der7.716TACKLE-Clips in allen drei Seeds richtig und {stability['mixture_correct_seed_count_histogram']['0']} in keinem Seed. Weitere {stability['mixture_correct_seed_count_histogram']['1']} sind in genau einem, {stability['mixture_correct_seed_count_histogram']['2']} in genau zwei Seeds richtig. Unter den durchgehend falschen Clips landen863 immer beiHEADER,758 immer beiPASS und511 immer beiOUT. Diese wiederkehrenden Fälle eignen sich für eine gezielte, ausdrücklich nicht repräsentative Tracking-Sichtung.

**Was wir jetzt sinnvoll tun können.** Vor einem weiteren großen Architekturjob drei echte TRAIN-Clips mit festen, transparenten Falltypen auswählen: durchgehend TACKLE→HEADER, durchgehend TACKLE→PASS und ein durch die Mischung verlorener SUM-Erfolg. Zunächst ohne Label-/Vorhersageanzeige gemeinsam fragen: Welche Ballbewegung, Höhe und Gegnerinteraktion ist im nativen Tracking tatsächlich sichtbar? Welche Teile fehlen oder sind geschätzt? Es werden keine Ballbesitzregeln, Zwischenpositionen oder Körperkontakte erfunden. Die Fallwahl steht separat in SICHTUNGSPLAN.md und ist keine Leistungsstichprobe.

Als möglicher anschließender Versuch ist ein kleiner zeitlicher Residualfilter auf den bereits vorhandenen GNN-Frame-Repräsentationen vorbereitet. Das Originalmodell verarbeitet die Framegraphen räumlich, fügt Zeitpositionskodierung hinzu und nimmt dann ein zeitliches Maximum; eine gelernte Wechselwirkung benachbarter Frame-Repräsentationen fehlt in diesem Pfad. Der Filter wäre eine neue Hypothese über die Abgrenzung kurzer Abläufe, kein aus den Fehlertabellen bewiesener Reparaturmechanismus. Frühere E12-/R01-Zeitzweige waren negativ und bleiben Gegenbelege gegen pauschale Zeitversprechen. Details und ausstehende technische Bedingungen stehen in VERSUCHSENTWURF.md. Kein neuer Versuch ist mit dieser Diagnose gestartet oder als Erfolg übernommen.

**Prüfung und Reproduzierbarkeit.** Drei gezielte Regressionstests bestanden (native Gleichstände, vollständige Verlust-/Rettungszerlegung inklusive Sonderfälle und Zehn-Klassen-BA-Zerlegung). 212 Eingabehashes einschließlich aller206gesicherten G04/G05-Artefakte sind gebunden. Eine zweite Implementierung rechnet Entscheidungen direkt aus Rohwahrscheinlichkeiten und sämtliche Metriken mit sklearn nach:360Klassenzeilen,120Klassenzerlegungen,alle135Spielzeilen und Persistenz derselbenIDs. Plan-SHA256 `{r['plan_sha256']}`. Quellen und frühere Protokolle wurden nicht überschrieben. [Unabhängiger Nachweis](<{(D/'independent-check.json').as_posix()}>) · [vollständige Ergebnisse](<{(D/'results.json').as_posix()}>) · [gesicherte Entscheidungen](<{(D/'decisions.npz').as_posix()}>).
'''
    (D/'ERGEBNIS.md').write_text(text,encoding='utf-8')
    print(json.dumps(dict(report=str(D/'ERGEBNIS.md'),figure=str(D/'diagnose.png')),indent=2))
if __name__=='__main__':main()

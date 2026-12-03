"""D11 descriptive report only; no possession labels or classifier selection."""
from pathlib import Path
from collections import Counter
import hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/GNN/KONTROLLWECHSEL_2026-11-12';BACK=ROOT/'runs/d11-control-audit-20261112'
KEYS=['nearest_team_switch','near_pressure_switch','stable_near_pressure_switch']
TITLES=['Näher gelegenes Team wechselt','Zusätzlich Ball-/Gegnernähe ≤2m','Zusätzlich zeitlich bestätigt']
TARGET='PLAYER SUCCESSFUL TACKLE'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def short(c):return c.replace(TARGET,'TACKLE')
def states(rows,key):return dict(positive=sum(r['anchor_signals'][key] is True for r in rows),negative=sum(r['anchor_signals'][key] is False for r in rows),unknown=sum(r['anchor_signals'][key] is None for r in rows))
def quant(values):return dict(n=len(values),min=float(min(values)),median=float(np.median(values)),max=float(max(values))) if values else dict(n=0,min=None,median=None,max=None)

def main():
    proof=read(REPORT/'independent-check-20261112.json');assert proof['passed']
    audit=read(BACK/'audit.json');records=audit['records'];rows=[r for r in records if r['scope']=='primary'];technical=[r for r in records if r['scope']=='technical'];groups=audit['grouped_counts']
    pooled={r['label']:r for r in groups if r['fold'] is None};classes=sorted(pooled)
    preds={r['id']:r['predictions'] for r in read(BACK/'selected-predictions.json')['data']}
    context=[]
    for model in ['original','duel','G04','mixture']:
        for label in classes:
            for fold in [None,0,1,2]:
                for correct in [False,True]:
                    subset=[r for r in rows if r['label']==label and (fold is None or r['fold']==fold) and (preds[r['id']][model]==label)==correct]
                    context.append(dict(model=model,label=label,fold=fold,correct=correct,clips=len(subset),signals={k:states(subset,k) for k in KEYS}))
    geometry=[]
    for label in classes:
        for key in KEYS:
            selected=[r for r in rows if r['label']==label and r['anchor_signals'][key] is True]
            heights=[];margins=[];flags=Counter()
            for r in selected:
                indices=set()
                for j in [7,8]:
                    if r['transitions'][j][key] is True:indices.update([j,j+1])
                z=[r['frames'][j]['ball_z'] for j in indices if r['frames'][j]['ball_z'] is not None]
                m=[r['frames'][j]['distance_margin_m'] for j in indices if r['frames'][j]['distance_margin_m'] is not None]
                if z:heights.append(max(z))
                if m:margins.append(min(m))
                flags.update(r['frames'][j]['ball_flag'] for j in indices)
            geometry.append(dict(label=label,signal=key,positive_clips=len(selected),max_source_ball_z_on_positive_boundaries=quant(heights),min_margin_m_on_positive_boundaries=quant(margins),ball_source_flags_on_boundaries=dict(flags)))
    detail=dict(plan_sha256=proof['plan_sha256'],independent_check_sha256=sha(REPORT/'independent-check-20261112.json'),all_class_fold_counts=groups,prior_prediction_context=context,positive_geometry=geometry,technical=technical,training=False,model_inference=False,
                limitation='Action labels are not ground-truth possession/contact. Stratified known-game diagnosis, no population prevalence, classifier precision or competition performance estimate.')
    target=REPORT/'details-20261112.json';assert not target.exists();target.write_text(json.dumps(detail,indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':12})
    fig,axes=plt.subplots(1,3,figsize=(14,7),sharey=True,sharex=True,layout='constrained')
    y=np.arange(10);labels=[f'{short(c)} ({pooled[c]["clips"]})' for c in classes]
    for ax,key,title in zip(axes,KEYS,TITLES,strict=True):
        positive=np.asarray([100*pooled[c]['signals'][key]['positive']/pooled[c]['clips'] for c in classes])
        unknown=np.asarray([100*pooled[c]['signals'][key]['unknown']/pooled[c]['clips'] for c in classes])
        ax.barh(y,100-positive-unknown,left=positive+unknown,color='#e3e6e8',label='negativ')
        ax.barh(y,positive,color='#247ba0',label='positiv')
        ax.barh(y,unknown,left=positive,color='#d69a3b',hatch='//',label='unbekannt')
        for i,c in enumerate(classes):ax.text(101,i,str(pooled[c]['signals'][key]['positive']),va='center',fontsize=11)
        ax.set_yticks(y,labels);ax.set_xlim(0,114);ax.set_xticks([0,25,50,75,100]);ax.set_xlabel('Anteil an ausgewählten Clips (%)',fontsize=11);ax.set_title(title,fontsize=11)
        ax.spines[['top','right']].set_visible(False)
    axes[0].invert_yaxis();axes[-1].legend(loc='lower right',fontsize=9)
    fig.suptitle('D11: Geometrie-Näherungen am Ereignisanker',fontsize=15)
    fig.supxlabel('847 bekannte TRAIN-Clips /45 Spiele · rechts: Anzahl positiver Fälle · keine Ballbesitz-/Klassifikationsgenauigkeit',fontsize=10)
    for suffix in ['png','svg']:
        path=REPORT/f'naehemuster-20261112.{suffix}';assert not path.exists();fig.savefig(path,dpi=160)
    plt.close(fig)
    lines=['# D11 – Nähewechsel ist kein verifiziertes Ballbesitzsignal','','Stand: 12. November 2026. Reine Diagnose auf der vorab unverändert übernommenen D10-Auswahl:847 TRAIN-Clips/45 bekannte Spiele/alle zehn Klassen, plus drei separat betrachtete technische Fälle. Kein Training, keine Modellinferenz, keine GPU, keine neuen Videos oder offiziellen VALID-/TEST-Dateien.','',
      'Gemessen wird, welches Team horizontal näher am Ball liegt und ob dieser Zustand am Anker wechselt. Wir kennen damit weder echte Ballkontrolle noch einen bestätigten Kontakt. Die Messkonvention verwendet feste2m, keine nachträgliche Suche. Die drei Signale sind verschachtelte Diagnosevarianten, keine gegeneinander optimierten Klassifikatoren.','',
      '## PASS und TACKLE am Zielanker','','| Signal | PASS positiv / negativ / unbekannt | TACKLE positiv / negativ / unbekannt |','|---|---:|---:|']
    for key,title in zip(KEYS,TITLES,strict=True):
        fmt=lambda c:' / '.join(str(pooled[c]['signals'][key][v]) for v in ['positive','negative','unknown'])
        lines.append(f'| {title} | {fmt("PASS")} | {fmt(TARGET)} |')
    lines+=['','Je90 Clips, je zwei pro Spiel. Die drei Zustände summieren sich immer zum vollständigen Nenner; unbekannt wird nicht negativ umgedeutet. Die Zählungen beschreiben diese stratifizierte Auswahl und sind keine Populationshäufigkeiten oder Präzision eines Zweikampfdetektors.','',
      '## Alle zehn Klassen','','| Klasse | N | Einfacher Wechsel: + / − / ? | Mit Ball-/Gegnernähe: + / − / ? | Zusätzlich bestätigt: + / − / ? |','|---|---:|---:|---:|---:|']
    for c in classes:
        cells=[short(c),str(pooled[c]['clips'])]+[' / '.join(str(pooled[c]['signals'][k][v]) for v in ['positive','negative','unknown']) for k in KEYS]
        lines.append('| '+' | '.join(cells)+' |')
    lines+=['','Ein einfacher Näherungswechsel kann während einer Flugbahn, einer Ballannahme oder einer wechselnden Schätzung auftreten. Die nahe Variante verlangt zusätzlich einen Gegner≤2m zum eindeutig nächsten Ballkandidaten und Ballnähe≤2m an beiden Intervallenden. Die bestätigte Variante verlangt je zwei echte Frames mit derselben alten/neuen Teamnähe. Alle Messungen bleiben horizontal; eine hoch geschätzte Ballposition wird nicht in einen Bodenkontakt umgewandelt.','',
      '![Alle zehn Klassen und unbekannte Fälle](naehemuster-20261112.png)','',
      '## Bereits gemeinsam betrachteter Videofall','','Der Nutzer beschrieb train_016749 nach Originalvideosichtung als Zweikampf mit anschließendem Ballbesitzwechsel. Das ist eine qualitative Referenz für diesen einzelnen gezielt ausgewählten Fall, keine unabhängige Besitzannotation für die847 Clips.','',
      '| Clip | Einfacher Wechsel | Nahe Variante | Zeitlich bestätigt |','|---|---|---|---|']
    state=lambda v:'positiv' if v is True else 'negativ' if v is False else 'unbekannt'
    for r in technical:lines.append('| '+' | '.join([r['id']]+[state(r['anchor_signals'][k]) for k in KEYS])+' |')
    lines+=['','Für train_016749 sind die tatsächlichen Quellzeitpunkte/Abstände um Bild9 separat aufgeschlüsselt:','',
      '| Bild | Näheres Team | Abstand Ball–Home m | Abstand Ball–Away m | Gegnerabstand zum Ballkandidaten m | Ballhöhe m | Ballflag |','|---:|---|---:|---:|---:|---:|---|']
    r=next(r for r in technical if r['id']=='train_016749')
    num=lambda v:'unbekannt' if v is None else f'{v:.3f}'
    for j in range(6,11):
        f=r['frames'][j];lines.append('| '+' | '.join([str(j+1),str(f['nearest_team'] or 'unbekannt'),num(f['min_home_m']),num(f['min_away_m']),num(f['opponent_distance_m']),num(f['ball_z']),f['ball_flag']])+' |')
    lines+=['','## Folgerung und Grenzen','','Die tatsächlich gemessenen Fallzahlen und die fehlenden Besitzlabels sind die Grundlage für die nächste gemeinsame Entscheidung. Selbst eine Häufung bei TACKLE würde aus diesem Signal keine sichere Zweikampfregel machen. Ein Muster in PASS ist zunächst eine Überlappung mit dem Aktionslabel; es beweist keinen falsch erkannten realen Besitzwechsel, denn PASS-Erfolgsdefinition und spätere Aktionen im Fenster bleiben getrennte Fragen.','',
      'G09s negatives Ergebnis wird hier nicht nachträglich durch eine andere Schwelle repariert. G04 bleibt die Basis. Vor einem weiteren Fit zuerst prüfen, welche konkreten Kontakt-/Kontrollinformationen das Modell aus den vorhandenen Inputs lernen kann. Es wurde keine neue Architektur, Regel oder Submission übernommen.','',
      '## Unabhängiger Nachweis','',f'Alle {proof["files_verified"]} Exportdateien, alle Originalparquets und sechs eingefrorene Quellen geprüft.847 primäre IDs/45 Spiele/zehn Klassen und drei technische IDs exakt erhalten. Alle13.600 Frames und12.750 Intervalle separat aus Originalparquets mit Python-Skalarrechnung rekonstruiert; kategoriale Zustände exakt gleich, größte numerische Differenz{proof["max_numeric_difference"]:.3g}, unter vorab festem1e−9m. Alle40 Klassen-/Foldzählungen stimmen überein. Originale Quellflags, fehlende Werte, native Zeitpunkte und Höhen erhalten.','',
      'Alle Foldzählungen,320 vollständige Richtig-/Falsch-Gruppen der bereits vorhandenen Original/G09/G04/Mischungsentscheidungen sowie Quellhöhen/Margen der positiven Fälle stehen im ergänzenden JSON. Diese Gruppen beeinflussten weder Auswahl noch Schwellen und sind keine kausale Erklärung des Modellverhaltens.','',
      '[Unabhängige Prüfung](independent-check-20261112.json) · [Vollständige Gruppen und Geometrie](details-20261112.json) · [Vorab gebundenes Protokoll](PROTOKOLL.md).']
    path=REPORT/'ERGEBNIS_2026-11-12.md';assert not path.exists();path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(report=str(path),PASS=pooled['PASS'],TACKLE=pooled[TARGET],training=False),indent=2))

if __name__=='__main__':main()

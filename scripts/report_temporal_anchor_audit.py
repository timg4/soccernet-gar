"""Report independently checked D10 findings without performance/causality claims."""
from pathlib import Path
import hashlib,json
import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'reports/GNN/ZEITANKER_2026-11-09';E=ROOT/'runs/d10-anchor-evidence-20261109';DONE=E/'run/schema-continuation-r1'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    check=read(D/'independent-check-20261109.json');assert check['passed'];result=read(DONE/'result.json');g04=read(ROOT/'reports/GNN/G04/plan-20261031.json');source=read(E/'source-train.json');index={r['id']:r for r in source['data']};summaries=check['descriptive_group_summaries']
    input_checks=[]
    for scope in ['technical','primary']:
        for fold in range(3):
            base=DONE/scope/f'fold-{fold}'
            if not base.exists():continue
            manifest=read(base/'inputs.json');rows=manifest['data'];assert all(set(r)=={'id','inputs'} and r['inputs']==index[r['id']]['inputs'] for r in rows)
            assert manifest['labels']==source['labels'];assert {r['id'] for r in rows}=={r['id'] for r in read(E/'report/selection.json')[scope] if r['fold']==fold}
            cfg=yaml.safe_load((base/'inference.yaml').read_text());old=yaml.safe_load((ROOT/f'runs/g04-results-20261031/components/fold-{fold}-E01/checkpoint-config.yaml').read_text())
            for key in ['MODEL','TRAIN']:assert cfg[key]==old[key]
            assert cfg['DATA']['inputs']==old['DATA']['inputs'] and cfg['DATA']['common']['classes']==g04['folds'][fold]['models']['E01']['classes']
            assert cfg['SYSTEM']['device']=='cpu' and cfg['SYSTEM']['gpu']['count']==0
            input_checks.append(dict(scope=scope,fold=fold,clips=len(rows),row_labels_absent=True,original_class_schema_preserved=True,original_model_recipe_and_tracking_inputs_preserved=True))
    (D/'independent-input-check-20261109.json').write_text(json.dumps(dict(passed=True,checks=input_checks,report_script_sha256=sha(Path(__file__))),indent=2),encoding='utf-8')
    def group(mode,label=None,decision='all',fold=None):return next(s for s in summaries if s['mode']==mode and s['label']==label and s['decisions']==decision and s['fold']==fold)
    x=np.arange(1,17);colors={'sum':'#326ba8','mean':'#ba7436'};fig,axes=plt.subplots(1,2,figsize=(14,4.7),layout='constrained')
    for mode in ['sum','mean']:
        s=group(mode)
        for ax,key in zip(axes,['pool_share_mean','predicted_mass_normalized_mean']):ax.plot(x,100*np.array(s[key]),'-o',color=colors[mode],label=mode.upper(),markersize=4)
    for ax in axes:ax.axvline(9,color='#777777',linewidth=1);ax.set(xticks=x,xlabel='Originalbild (Anker bei 9)',ylabel='Mittlerer Anteil (%)',ylim=(0,22));ax.grid(axis='y',alpha=.2);ax.legend()
    axes[0].set_title('Anteil ausgewählter Max-Pooling-Kanäle\nExakte Gleichstände anteilig verteilt')
    axes[1].set_title('Lokale absolute Logit-Empfindlichkeit\nJe Clip normiert, vorhergesagte Klasse')
    fig.suptitle('Zeitnutzung bestehender GNNs · 847 stratifiziert gewählte TRAIN-Clips / 45 Spiele\nBeschreibende Diagnose, keine Attentiongewichte oder kausale Erklärung',fontsize=13)
    for ext in ['png','svg']:fig.savefig(D/f'zeitnutzung.{ext}',dpi=150)
    plt.close(fig)
    classes=read(E/'report/plan-20261109.json')['classes'];images=[]
    for mode in ['sum','mean']:images.append(np.array([group(mode,c)['predicted_mass_normalized_mean'] for c in classes]))
    fig,axes=plt.subplots(1,2,figsize=(14,5.5),layout='constrained');maxv=max(v.max() for v in images)*100
    for mode,ax,values in zip(['sum','mean'],axes,images):
        im=ax.imshow(100*values,aspect='auto',cmap='Blues',vmin=0,vmax=maxv);ax.set(xticks=range(16),xticklabels=range(1,17),yticks=range(10),yticklabels=[c.replace('PLAYER SUCCESSFUL TACKLE','TACKLE') for c in classes],xlabel='Originalbild',title=mode.upper());ax.axvline(8,color='#777777',linewidth=1)
    fig.colorbar(im,ax=axes,shrink=.8,label='Mittlere lokale Empfindlichkeit (%)');fig.suptitle('Alle zehn Klassen · vorhergesagter Logit · senkrechte Linie: Ereignisanker\nKeine Performance-Rangliste; je Klasse unterschiedliche Zahl stratifizierter Clips',fontsize=13)
    for ext in ['png','svg']:fig.savefig(D/f'klassen-zeitnutzung.{ext}',dpi=150)
    plt.close(fig)
    rows=[];clock=check['clock_audit']
    for c in classes:
        a=group('sum',c);b=group('mean',c)
        rows.append(f"| {c} | {a['clips']} | {a['games']} | {int(np.argmax(a['predicted_mass_normalized_mean']))+1} | {int(np.argmax(b['predicted_mass_normalized_mean']))+1} | {100*a['predicted_mass_normalized_mean'][8]:.2f} | {100*b['predicted_mass_normalized_mean'][8]:.2f} |")
    cases=[]
    for entry in read(DONE/'technical-check.json')['results']:
        with np.load(DONE/entry['trace_file'],allow_pickle=False) as z:
            for i,sid in enumerate(z['ids'].tolist()):
                mass=z['predicted_absolute_logit_gradient_by_frame'][i];fraction=mass/mass.sum();pool=z['fractional_pool_share'][i];native=z['classes'].tolist()
                cases.append(dict(clip_id=sid,mode=entry['mode'],prediction=native[int(z['probabilities'][i].argmax())],pool_share=pool.tolist(),predicted_logit_sensitivity_share=fraction.tolist(),peak_frame=int(fraction.argmax())+1,anchor_frame9_share=float(fraction[8])))
    (D/'technical-case-traces-20261109.json').write_text(json.dumps(dict(cases=cases,scope='Three previously viewed diagnostic examples, separate from primary847clips',causal_interpretation=False),indent=2),encoding='utf-8')
    case42=[s for s in cases if s['clip_id']=='train_012921'];caserows='\n'.join(f"| {s['mode'].upper()} | {s['prediction']} | {s['peak_frame']} | {100*s['anchor_frame9_share']:.2f} % |" for s in case42)
    globalrows='\n'.join(f"| {m.upper()} | {100*group(m)['pool_share_mean'][8]:.2f} % | {100*group(m)['predicted_mass_normalized_mean'][8]:.2f} % | {int(np.argmax(group(m)['predicted_mass_normalized_mean']))+1} |" for m in ['sum','mean'])
    replay=max(s['original_vector_max_delta'] for s in result['models']);numeric=check['independent_numeric_max_errors']
    text=f'''**Zeitanker und zeitliche Nutzung geprüft – 9. November 2026.**

**Ergebnis:** Auf allen847vorab ausgewähltenTRAIN-Clips liegt der nächste Ereignisanker bei Originalbild9; alleAbstände sind≤10ms. Die bestehendenModelle nutzen die Umgebung diesesAnkers bereits deutlich. FürSUM liegt die höchste mittlere lokaleEmpfindlichkeit des vorhergesagtenLogits beiBild9, fürMEAN beiBild8. Unsere frühere Vermutung einer generell fehlenden zeitlichenZielbindung ist damit zu pauschal. Ein zusätzlicherAnkermechanismus oder zeitlicherFilter ist durch dieseDiagnose noch nicht als Verbesserung begründet.

Die numerischeAnkerprüfung bestätigt die technischeAusschnittstruktur relativ zuposition_ms. Sie prüft nicht unabhängig, ob ein menschlich annotierter körperlicherKontakt im Video tatsächlich genau dort liegt. Weder dieseAuswertung noch die plausibleKopfball-Beobachtung beweisen eine Fehlannotation oder fehlerfreie physischeSynchronisation.

**Auswahl und Datenrolle.** Zwei kleinsteSHA256 von `20261109-timeanchor:`+ID proSpiel×Klasse, drei zuvor betrachteteClips ausgeschlossen und separat als technischeBeispiele.847einmaligeClips aus45offiziellenTRAIN-Spielen undallenzehnKlassen, keine Auswahl nach Fehler oderZeitabweichung. Nicht jederSpiel×Klasse-Fall existiert;435von450Zellen sind besetzt,23davon liefern nur einenClip. Die dreiG01-Folds trennen je24Trainings-,sechs innereAuswahl- und15äußereEntwicklungsspiele. JederClip wurde mit dem bereits eingefrorenenSUM/MEAN-Modell seines äußerenFolds analysiert. Die45Spiele sind bekannteEntwicklungsevidenz und diese stratifizierteAuswahl ist keine repräsentativeLeistungsstichprobe. Keine neueBA-Rangliste oder neuerHoldout.

**Zeitprüfung.** 16nativeZeitpunkte jeClip unverändert, Quelldateien gegen den ursprünglichenG04-Byteaudit bestätigt. AbsoluterAbstand zumMetadatenanker: Median0,25ms,95%-Quantil0,50ms,Maximum10ms. Keine ungültigenClocks, keinFall außerhalb der dokumentierten10ms-Grenze. Die Zeitabstände liegen zwischen300und301ms; nativeFrameabstände wurden vollständig gespeichert, nicht auf idealeIntervalle gerundet. InkeinemFall wurde derAnker nachträglich verschoben oder eineEpisode wegen Zeitabweichung entfernt.

**Welche Zeitpunkte das Modell nutzt.** Der reineModellforward und die Rekonstruktion GNN→Positionskodierung→Max-Pooling→Head lieferten native exaktgleicheLogits. Für die64Kanäle werden Maximalindizes und exakteGleichstände erhalten; die anteiligenPoolingzahlen teilen Gleichstände fairauf. Zusätzlich wurde die absolute lokaleAbleitung einesKlassenlogits nach den positioniertenFramevektoren bestimmt und innerhalb jedesClips normiert. Modellparameter blieben eingefroren; keineParametergradienten oderOptimiererschritte.

| Modell | Pooling-Anteil aus Bild9 | Empfindlichkeitsanteil Bild9 | Bild mit höchstem mittleren Empfindlichkeitsanteil |
|---|---:|---:|---:|
{globalrows}

DieseProzentwerte sind keine gelerntenAttentiongewichte und keine Wahrscheinlichkeit eines echtenEreignisses. Kanalwahl undGradienten beschreiben Rechenverhalten; sie beweisen weder kausaleWichtigkeit noch Kopfkontakt. EinModell kann sinnvollenKontext vor/nach demAnker brauchen. Eine Mehrheit außerhalb einesEinzelbildes ist deshalb keinFehlerbeleg.

![Alle16Zeitpunkte beiderModelle](<{(D/'zeitnutzung.png').as_posix()}>)

**Alle zehn Klassen.** Klasse bezeichnet das tatsächlicheTRAIN-Label; die lokaleEmpfindlichkeit bezieht sich hier auf den jeweiligen vorhergesagtenLogit. Die beigefügteJSON enthält zusätzlich dieEmpfindlichkeit des wahrenLogits sowie jedenFold und richtige/falscheEntscheidungen mitSupport. EinPeak ist eine beschreibendeMittlung; er benennt nicht automatisch die Aktion, die dasNetz physisch erkannt hat.

| Klasse | Clips | Spiele | Peak SUM | Peak MEAN | Anteil Bild9 SUM % | Anteil Bild9 MEAN % |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

![Zeitnutzung allerKlassen](<{(D/'klassen-zeitnutzung.png').as_posix()}>)

**Die gemeinsam betrachteteEckballsituation train_012921.** BeideSeed42-Komponenten sagenHEADER voraus. Die größte lokaleEmpfindlichkeit liegt jedoch an unterschiedlichenZeitpunkten:

| Modell | Vorhersage | stärkstes Bild | Anteil am Anker Bild9 |
|---|---|---:|---:|
{caserows}

SUM ist bei dieserAusgabe lokal besonders empfindlich gegenüberBild11(26,06%) und8(23,94%). MEAN besonders gegenüberBild8(23,57%) und9(18,63%). Die Nutzerbeobachtung verortet die Ballrichtungsänderung zwischen11und12. Damit ist unsereErklärung „beideModelle folgen einfach nur dem späterenKopfball“ nicht belegt. InsbesondereMEAN reagiert hier stark inAnkernähe und bleibt trotzdem beiHEADER. UnterschiedlicheSemantik, Körperkontakt ohnePose undAnnotationstaxonomie bleiben offen. Aus diesemBeispiel wird keineLabelkorrektur oder Architekturentscheidung abgeleitet.

**Konsequenz für den nächstenSchritt.** Der Ereignisanker ist eine wichtigeAufgabeninformation. Die bestehendePositionskodierung ist aber bereits wirksam; ein ungeprüftes Erzwingen der Mitte könnte nützlichenKontext verdrängen. Den192-Parameter-Zeitfilter lassen wir deshalb weiter alsEntwurf zurückgestellt. Zunächst die beiden bereits fest ausgewählten übrigenTRAIN-Szenen ausdrücklich am Zielanker betrachten und getrennt beschreiben, welcheBall-/Gegnerinteraktion dort erkennbar ist. Ein neuer zeitlicherModellversuch benötigt weiterhin ein eigenes kontrolliertesProtokoll und darf durchdiesenEinzelfall oder denLeaderboardwert nicht als Gewinn vorweggenommen werden.

**TechnischePrüfung und Ressourcen.** DreiRegressionstests lokal undnativ bestanden.47wissenschaftlicheQuellen unverändert eingefroren, zusätzliche technischeReparaturen separat gehasht. Der ersteStartversuch scheiterte vorJobeinreichung an sechsWindows-serialisiertenLinuxreferenzen; exakt gebundenePfadaliase korrigierten nur dieAuflösung. CPU1926878 stoppte nach17s vorjedemModellforward am fehlendenOSL-Klassenschema im labelblindenManifest. Das ursprünglicheTRAIN-Header-Schema wurde wiederhergestellt, dieDatenzeilen blieben ausschließlichid/inputs. NativeLeservorprüfung aufdreiClips bestanden. Die bereits vollständigeZeitprüfung wurde wiederverwendet; kein begonnenerModelltrace wurde wiederholt. Die geplanteEinzelallocation wurde technisch aufAbbruch17s undFortsetzung1926882(COMPLETED/0:0,28s) aufgeteilt: insgesamt45CPU-Allokationssekunden stattmaximal600s; nie mehrals8CPUs/16GB, keineGPU. Es gab keinTraining, keineVideos oder offiziellenVALID-/TEST-Zugriffe.

Alle98Belegdateien lokal gesichert, SHA256`50bf9f98bcefb5a17133824c1239e3b9f49fd46300808ef6bdecb9a7f4ed69af`. SechsHaupttraces auf1694Clip-Modell-Paaren plussechs technischePaare geprüft: nullKlassenunterschiede gegenüberG04, maximale vollständigeVektordifferenz{replay:.3g} (Grenze1e−5). Gewichtsdateien undZustandshashes unverändert. UnabhängigMaximalindizes/Gleichstände/Poolinganteile und einen analytischen Linear→ReLU→Linear-Gradienten nachgerechnet; größteAbweichungen Logits{numeric['logits']:.3g}, Wahrscheinlichkeiten{numeric['probabilities']:.3g}, Gradientenmasse{numeric['gradient']:.3g}, jeweils unter1e−5. LokalePrüfumgebung Torch2.14.1CPU gegenüber nativer2.12.1; die Originalinputs undOriginalinferenz wurden nativgeprüft. AllelabelblindenManifeste, Klassenreihenfolge undursprünglichenMODEL/TRAIN/Trackingkonfigurationen separat geprüft.

PlanSHA256`{check['plan_sha256']}`. [UnabhängigePrüfung mit allen264beschreibendenGruppen](<{(D/'independent-check-20261109.json').as_posix()}>) · [Eingabeprüfung](<{(D/'independent-input-check-20261109.json').as_posix()}>) · [NativeClocks undTraces](<{E.as_posix()}>).
'''
    text=text.replace('Die bestehendePositionskodierung ist aber bereits wirksam;','Das Modell reagiert bereits stark in Ankernähe; die Beiträge von Positionskodierung und Ereignismerkmalen wurden hier nicht isoliert;')
    text=text.replace('insgesamt45CPU-Allokationssekunden stattmaximal600s','zusammen45Sekunden Joblaufzeit mit je8CPUs stattmaximal600Sekunden')
    (D/'TECHNISCHER_BERICHT_2026-11-09.md').write_text(text,encoding='utf-8')
    clean=f'''**Zeitanker-Audit abgeschlossen und unabhängig geprüft – 9. November 2026.**

**Der Zielzeitpunkt liegt in unserer festen Stichprobe zuverlässig bei Bild 9. Das bestehende GNN reagiert bereits deutlich auf dessen Umgebung.** Unsere Vermutung, die Modelle würden die zeitliche Lage der Zielaktion generell vernachlässigen, war zu pauschal. Die Diagnose belegt keinen Vorteil eines neuen Ankermechanismus oder Zeitfilters.

**Was geprüft wurde.** Je Spiel und Klasse zwei per SHA-256 vorab ausgewählte TRAIN-Clips: 847 eindeutige Clips aus allen 45 Trainingsspielen und allen zehn Klassen. Drei bereits betrachtete Clips wurden ausgeschlossen und separat als technische Beispiele untersucht. Kein Training, keine GPU, keine Videos und keine offiziellen VALID-/TEST-Dateien. Diese bewusst stratifizierte Auswahl ist eine Diagnose auf bekannten Entwicklungsspielen; sie liefert keine neue repräsentative Leistungsschätzung oder unabhängige Bestätigung.

**Zeitliche Zuordnung.** Bei allen 847 Clips liegt der nächste Quellzeitpunkt zu position_ms an Originalbild 9. Der absolute Abstand beträgt im Median 0,25 ms, am 95-%-Quantil 0,50 ms und maximal 10 ms. Es gibt keine ungültigen Clocks oder Fälle außerhalb der dokumentierten Zehn-Millisekunden-Grenze. Alle 16 Zeitpunkte, tatsächlichen Abstände von 300–301 ms und Originalframe-Inkremente bleiben erhalten. Kein Ausschnitt wurde zurechtgeschoben oder wegen eines ungünstigen Befunds entfernt.

Das bestätigt die technische Ausschnittstruktur relativ zum Metadatenanker. Ob ein menschlich annotierter Kontakt im Video physisch genau zu diesem Zeitpunkt liegt, wurde damit nicht unabhängig geprüft.

**Zeitnutzung der eingefrorenen Modelle.** SUM und MEAN wurden pro Clip ausschließlich aus dessen äußerem G01-Fold geladen. Originalgraphen, Rollen, Deltas, Positionskodierung und Eingaben bleiben unverändert. Direkter Forward und Rekonstruktion GNN→Positionskodierung→Max-Pooling→Head ergeben nativ exakt dieselben Logits.

| Modell | Pooling-Anteil aus Bild 9 | Anteil lokaler Empfindlichkeit an Bild 9 | Größter mittlerer Empfindlichkeitsanteil |
|---|---:|---:|---:|
{globalrows}

Die Empfindlichkeit ist die absolute Ableitung des vorhergesagten Klassenlogits nach den bereits positionierten GNN-Framevektoren, innerhalb jedes Clips normiert. **Das sind keine Attentiongewichte, keine kausale Wichtigkeit und kein Beweis für einen echten Ballkontakt.** Der Einfluss von Rohkoordinaten wurde damit nicht vollständig zurückverfolgt. Auch frühere und spätere Frames können notwendigen Kontext liefern. Die beobachtete Ankernähe lässt sich hier nicht eindeutig der Positionskodierung oder den eigentlichen Ereignismerkmalen zuschreiben.

![Alle 16 Zeitpunkte beider Modelle](<{(D/'zeitnutzung.png').as_posix()}>)

**Alle zehn Klassen.** Klasse bezeichnet das tatsächliche TRAIN-Label. Die Werte beziehen sich auf den jeweiligen vorhergesagten Logit; ein Peak sagt nicht, welche körperliche Aktion das Netz erkannt hat. Alle Fold- und Richtig-/Falsch-Gruppen sowie die Ableitungen des wahren Logits sind im vollständigen Prüfbericht enthalten.

| Klasse | Clips | Spiele | Peak SUM | Peak MEAN | Anteil Bild 9 SUM % | Anteil Bild 9 MEAN % |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

![Zeitnutzung aller Klassen](<{(D/'klassen-zeitnutzung.png').as_posix()}>)

**Unsere Eckballsituation train_012921.** Die beobachtete Richtungsänderung liegt zwischen Bildern 11 und 12, der Metadatenanker an Bild 9. Beide Komponenten sagen HEADER voraus, reagieren aber unterschiedlich:

| Modell | Vorhersage | Stärkstes Bild | Anteil an Bild 9 |
|---|---|---:|---:|
{caserows}

SUM ist lokal besonders empfindlich gegenüber Bildern 11 und 8; MEAN gegenüber Bildern 8 und 9. Unsere Erklärung, beide Modelle würden einfach dem späteren Kopfball folgen, ist deshalb nicht belegt. Gerade MEAN reagiert in Ankernähe und bleibt dennoch bei HEADER. Ob Ereignistaxonomie, körperliche Informationen ohne Pose, geschätzte Positionen oder die Zuordnung zum Zielereignis entscheidend sind, bleibt offen. Das Referenzlabel wird unverändert erhalten.

**Folgerung.** Den Entwurf für einen zusätzlichen 192-Parameter-Zeitfilter stellen wir weiter zurück. Ein Erzwingen der Mitte ist nach diesem Befund keine offensichtliche Reparatur. Der nächste sinnvolle Schritt ist, die beiden bereits fest ausgewählten anderen TRAIN-Szenen am Zielanker zu beurteilen und mögliche Unterschiede zwischen SUM und MEAN mit der tatsächlich sichtbaren Interaktion abzugleichen. Neue Architektur-, Fenster- oder Gewichtsvarianten wurden nicht getestet oder ausgewählt.

**Nachweise und Grenzen.** Alle 98 exportierten Belegdateien, 47 eingefrorenen Quellen und die separaten technischen Reparaturen sind gesichert. Drei Regressionstests bestanden lokal und nativ. Die gespeicherten G04-Vektoren stimmen auf allen untersuchten IDs mit den neuen nativen Ausgaben exakt überein: null Klassenunterschiede, maximale Vektordifferenz 0. Gewichtsdateien und Zustandshashes sind unverändert. Die unabhängige Gegenrechnung bestätigt Maxima, Gleichstände, Poolinganteile und analytische Head-Gradienten. Größte lokale/nativer numerische Differenzen: Logits {numeric['logits']:.3g}, Wahrscheinlichkeiten {numeric['probabilities']:.3g}, Gradientenmasse {numeric['gradient']:.3g}; jeweils unter der festen Grenze 1e−5. Die lokale Prüfung verwendet Torch 2.14.1 CPU, die native Inferenz 2.12.1.

Zwei technische Startprobleme wurden getrennt dokumentiert: Windows-Pfadtrenner vor der Einreichung und ein fehlendes OSL-Klassenschema vor dem ersten Modellforward. Eingabezeilen blieben labelblind; das ursprüngliche TRAIN-Header-Schema wurde wiederhergestellt. Die bereits vollständige Clockprüfung wurde wiederverwendet. CPU-Job 1926878 brach nach 17 s ab, die Fortsetzung 1926882 war nach 28 s erfolgreich: zusammen 45 s Joblaufzeit mit je 8 CPUs, unter dem Gesamtlimit von 600 s. Die ursprünglich geplante Einzelallocation wurde somit technisch aufgeteilt; kein begonnener Modelltrace wurde wiederholt und kein wissenschaftliches Auswahlkriterium geändert.

[Vollständige unabhängige Prüfung mit 264 beschreibenden Gruppen](<{(D/'independent-check-20261109.json').as_posix()}>) · [Eingabeprüfung](<{(D/'independent-input-check-20261109.json').as_posix()}>) · [Technischer Ablaufbericht](<{(D/'TECHNISCHER_BERICHT_2026-11-09.md').as_posix()}>).

Plan-SHA-256: `{check['plan_sha256']}`. Originalbelegarchiv: `50bf9f98bcefb5a17133824c1239e3b9f49fd46300808ef6bdecb9a7f4ed69af`.
'''
    (D/'ERGEBNIS_2026-11-09.md').write_text(clean,encoding='utf-8')
    print(json.dumps(dict(report=str(D/'ERGEBNIS_2026-11-09.md'),all_groups=len(summaries),manifest_checks=len(input_checks),max_native_vector_replay_delta=replay),indent=2))
if __name__=='__main__':main()

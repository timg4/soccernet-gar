"""German G07 report from independently checked complete predictions."""
from pathlib import Path
import json,csv,hashlib,re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/GNN/G07';BACK=ROOT/'runs/g07-results-20261102'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def readable(text):
    # Leave hashes, filesystem targets and code spans untouched.
    parts=re.split(r'(`[^`]*`|<[^>]*>|TrackingModel)',text)
    for j in range(0,len(parts),2):
        value=parts[j]
        value=re.sub(r'(?<=[a-zäöüß])(?=[A-ZÄÖÜ])',' ',value)
        value=re.sub(r'(?<=[a-zäöüß])(?=\d)',' ',value)
        value=re.sub(r'\b(\d[\d.,/→:+−-]*)(?=[A-Za-zÄÖÜäöü])',r'\1 ',value)
        value=re.sub(r'(?<=\d)(?=[A-ZÄÖÜ])',' ',value)
        value=re.sub(r',(?=[A-Za-zÄÖÜäöü])',', ',value)
        value=re.sub(r'\.(?=\d{2}[.,\d]*gepaarte)', '. ',value)
        value=re.sub(r'(\d(?:[.,]\d+)?) e([−-]\d+)',r'\1e\2',value)
        value=re.sub(r'(?<=\d)- (?=Spielbootstrap|Grenze)','-',value)
        value=re.sub(r',(?=\d{3}\.)',', ',value)
        for old,new in {'vonnull':'von null','exaktentscheidungsidentisch':'exakt entscheidungsidentisch','zuhistorischer':'zu historischer','Keineoffiziellen':'Keine offiziellen','H100parallel':'H100 parallel',']pp':'] pp','von+':'von +','**7:32:28 h**':'**7:32:28 h**'}.items():value=value.replace(old,new)
        for old,new in {'exakt-einmaligeäußere':'exakt einmalige äußere','TRAINClips':'TRAIN-Clips','bisherigeadaptive':'bisherige adaptive','fehlendenäußeren':'fehlenden äußeren','exaktgleichem':'exakt gleichem'}.items():value=value.replace(old,new)
        parts[j]=value
    return ''.join(parts)
def main():
    check=read(OUT/'independent-check-20261102.json');assert check['passed']
    s=read(BACK/'summary.json');assert not s['criterion_met']
    metrics=s['metrics'];contrasts=s['contrasts'];ci=s['primary_bootstrap']['gain_pp_percentile_95_interval']
    rows=[]
    for mode,m in metrics.items():
        for r in m['per_class']:rows.append(dict(variant=mode,fold='pooled',**r))
    for fold in s['folds']:
        for mode,m in fold['metrics'].items():
            for r in m['per_class']:rows.append(dict(variant=mode,fold=fold['fold'],**r))
    assert len(rows)==160
    with (OUT/'klassen-20261102.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['variant','fold','label','support','correct','predicted','recall','precision','f1']);w.writeheader();w.writerows(rows)
    fig,axes=plt.subplots(1,2,figsize=(12,5.3));fig.subplots_adjust(left=.1,right=.98,bottom=.26,top=.78,wspace=.4)
    ax=axes[0];values=[100*metrics[v]['balanced_accuracy'] for v in ['control','opponents','G04']]
    ax.barh(['Kontrolle / E01','Gegnerkanten','G04'],values,color=['#64748b','#dc2626','#059669']);ax.invert_yaxis();ax.set_xlim(75,80);ax.set_xlabel('Gepoolte Balanced Accuracy (%)')
    for j,v in enumerate(values):ax.text(v+.06,j,f'{v:.2f}',va='center')
    ax=axes[1];gains=contrasts['control']['fold_gains_pp'];ax.barh(['Fold 0','Fold 1','Fold 2'],gains,color='#dc2626');ax.axvline(0,color='#555');ax.invert_yaxis();ax.set_xlim(-1.6,.4);ax.set_xlabel('Gegnerkanten − Kontrolle, BA-Prozentpunkte')
    for j,v in enumerate(gains):ax.text(v-.04,j,f'{v:+.2f}',ha='right',va='center')
    fig.suptitle('G07: direkte Gegnerkanten helfen in dieser Form nicht',fontweight='bold',fontsize=14)
    fig.text(.1,.84,f'Hauptvergleich {contrasts["control"]["gain_pp"]:+.2f} pp; 95-%-Spielbootstrap [{ci[0]:+.2f}; {ci[1]:+.2f}] pp.',fontsize=11)
    fig.text(.04,.055,'Alle drei Folds negativ; Vorabkriterium verfehlt. G04 bleibt Entwicklungskandidat.\nBekannte Entwicklungsspiele; kein neuer Wettbewerbsscore.',fontsize=11)
    fig.savefig(OUT/'ergebnis-20261102.png',dpi=170);fig.savefig(OUT/'ergebnis-20261102.svg');plt.close(fig)
    def link(n):return '<'+str((OUT/n).resolve()).replace('\\','/')+'>'
    lines=['**G07 vollständig gesichert und unabhängig geprüft: Gegnerkanten werden nicht übernommen.**','',
      'Stand: 2. November 2026. Der vollständige Vergleich aller sechs Zellen ist nach der ausdrücklich freigegebenen technischen Fortsetzung ohne Neutraining ausgewertet. Gegnerkanten erreichen **76,3327 % Balanced Accuracy**, Kontrolle/E01 **77,1285 %**. Hauptunterschied **−0,7958 Prozentpunkte**, in allen drei Folds negativ. Das Vorabkriterium ist nicht erfüllt. G04 bleibt mit78,4834 % unser stärkster geprüfter Entwicklungskandidat.','',
      '| Variante | Balanced Accuracy | Macro-F1 | Accuracy |','|---|---:|---:|---:|']
    for mode in ['control','opponents','E01','G04']:
        m=metrics[mode];lines.append(f"|{mode}|{m['balanced_accuracy']*100:.4f} %|{m['macro_f1']*100:.4f} %|{m['accuracy']*100:.4f} %|")
    lines+=['','**Was genau getestet wurde.** Das ursprüngliche GIN/SUM mit180.510Parametern, Originalrollen,16Zeitpunkten und unverändertem E01-Rezept. Einzige beabsichtigte Änderung: pro gültigem Spieler höchstens eine zusätzliche eingehende Nachricht vom nächsten gültigen Gegner innerhalb von fünf Metern, nach nativer Augmentation. Ball, Missing und exakte Nähegleichstände ausgeschlossen; bestehende Kanten und Reihenfolge erhalten. Keine G06-Gates, neuen Qualitätsmerkmale oder zeitlichen Zweige. Kein Radius-/k-/Schwellen-/Ensemblesuchen.','',
      '**Alle Folds und der Hauptvergleich.**','',
      '| Fold | Kontrolle/E01 BA | Gegnerkanten BA | G04 BA | Gegnerkanten−Kontrolle, pp |','|---|---:|---:|---:|---:|']
    for f in s['folds']:
        m=f['metrics'];i=f['fold'];lines.append(f"|{i}|{100*m['control']['balanced_accuracy']:.4f} %|{100*m['opponents']['balanced_accuracy']:.4f} %|{100*m['G04']['balanced_accuracy']:.4f} %|{contrasts['control']['fold_gains_pp'][i]:+.4f}|")
    lines+=['','| Vergleich | Gepoolt, pp | Fold0 | Fold1 | Fold2 | Positive Folds |','|---|---:|---:|---:|---:|---:|']
    for mode in ['control','E01','G04']:
        c=contrasts[mode];g=c['fold_gains_pp'];lines.append(f"|Opponents−{mode}|{c['gain_pp']:+.4f}|{g[0]:+.4f}|{g[1]:+.4f}|{g[2]:+.4f}|{sum(v>0 for v in g)}/3|")
    lines+=['',f'Das beschreibende95-%-Spielbootstrapintervall des Hauptvergleichs ist **[{ci[0]:+.4f}; {ci[1]:+.4f}]pp**.10.000gepaarteZiehungen ganzerSpiele,Seed20261102; keine Ziehung ohne vollständige zehnKlassen. Die geforderte positive untere Grenze wird verfehlt, ebenso gepoolter positiver Gewinn, mindestens zwei positiveFolds und das zusätzliche E01-Kriterium von+0,5pp. Das Intervall enthält null: Es belegt keinen vonnull getrennten negativen Populationseffekt auf95-%-Niveau. Es rechtfertigt zusammen mit den Punktschätzungen keine Übernahme. G04 ist ein beschreibender Vergleich, kein zusätzliches Suchziel.','',
      '![G07-Ergebnis]('+link('ergebnis-20261102.png')+')','',
      '**Alle zehn Klassen.** Richtig/Gesamtzahl und Recall; BA-Beitrag ist ein Zehntel der Recall-Differenz. Kontrolle und E01 haben auf sämtlichen62.159Clips identische Klassenentscheidungen.','',
      '| Klasse | Anzahl | Kontrolle richtig (Recall) | Gegnerkanten richtig (Recall) | G04 richtig | BA-Beitrag Gegner−Kontrolle, pp |','|---|---:|---:|---:|---:|---:|']
    for i,a in enumerate(metrics['control']['per_class']):
        b=metrics['opponents']['per_class'][i];g=metrics['G04']['per_class'][i]
        lines.append(f"|{a['label']}|{a['support']}|{a['correct']} ({100*a['recall']:.2f} %)|{b['correct']} ({100*b['recall']:.2f} %)|{g['correct']}|{10*(b['recall']-a['recall']):+.4f}|")
    lines+=['','HIGH PASS fällt44→38von64Fällen: allein−0,9375pp Gesamt-BA. GOAL steigt81→92von135Fällen:+0,8148pp; das kompensiert die Verluste aller Klassen nicht. HEADER3050→2956, SHOT551→527, TACKLE4429→4375, FREE KICK1110→1094 und OUT3881→3834 verlieren ebenfalls. PASS steigt30878→31195, CROSS1344→1360 und THROW IN1591→1595. Deshalb steigt normaleAccuracy leicht um0,1721pp, während BA um0,7958pp und Macro-F1 um0,7016pp fallen. Mehr korrekte häufige Pässe sind kein Zehn-Klassen-Gesamtgewinn. Die beiden seltensten Klassen haben weiterhin nur64/135Beispiele.','',
      '[Alle160Klassen-/Fold-/gepooltenZeilen inklusivePrecision/F1]('+link('klassen-20261102.csv')+'). [Unabhängiger Nachweis allerMetriken undKonfusionsmatrizen]('+link('independent-check-20261102.json')+').','',
      '**Technische Unterbrechung und erlaubte Fortsetzung.** Vier ursprüngliche Aufgaben erzeugten vollständige Ergebnisse. Fold1/Opponents und Fold2/Control trainierten regulär bisEarlyStop95/97, stoppten anschließend vor äußererInferenz an der eingefrorenen Epochengleichheitsprüfung. Der Beobachter berücksichtigte bereits die terminaleValidierung, während der gepinnte Originaltrainer davor abbricht und deshalb54/96 auswählt. Alle95/97innerenHistorieneinträge bestätigen54/96 als beste jeweils berechtigte Epoche vor dem terminalenAbbruch.','',
      'Die ursprünglichen nativenCheckpoints54/96 wurden unverändert verwendet; keine neueEpoche, keine Änderung vonSeed, Training, Toleranz oder Auswahlrezept. ReinerGPU-Diagnosejob1903365 reproduzierte ihre eigenen historischen innerenVorhersagen mit0Klassenunterschieden und maximal5,96e−7/5,36e−7Konfidenzabweichung, innerhalb der unveränderten1e−6-Grenze. Nach ausdrücklichem Nutzer-„ja“ wurde eine separate Fortsetzung mit eigenem Protokoll,Plan,Quellarchiv und exklusivemStartclaim eingefroren. Nur für diese zwei Fälle ersetzt der Nachweis der originalen berechtigtenAuswahl plus striktemReplay den gescheitertenBeobachtervergleich.','',
      'Inferenzjob1903403 wiederholte zuerst beide strikten innerenReplays und erzeugte erst danach die zwei fehlenden äußerenVollvektoren. NeueSnapshot-Tensoren sind lokal bitgleich mit allenTensoren der unveränderten nativenOriginalgewichte geprüft. NurMetadaten undArbeitsverzeichnisse wurden ergänzt. Keine Trainingswiederholung und keine Aussage, das ursprünglicheArray sei vollständig erfolgreich gewesen. Die unerfüllbare alteCPU-Zusammenfassung1903022 wurde nach erfolgreicherNachfolgeauswertung kontrolliert abgebrochen.','',
      '**Sicherung und unabhängige Prüfung.** Archiv34.995.532Bytes mit132Belegdateien, lokal unter `runs/g07-results-20261102`; SHA256 `968c9d02218ee2b0ae735deae3ab47ceadab9a1dc70c744c7d2bfaeffdb7fb6b`. SechsInferenzsnapshots, sechs nativeGewichtedateien, sechs gewählte innereHistorien, äußereVollvektoren, neunFoldmanifeste, TRAIN-Quelle, Kontrollvektoren, Integrationsnachweis, Bindungsartefakte sowie beidePläne/Archive gesichert.','',
      'OriginalplanSHA `c1620783c1f980a988fab1d8ec16ab882aa098638c11069e2c9a262adce814cb`; OriginalquellarchivSHA `8963d388968a6e383cf0cc580b335bc32e916755e79c4658d29942a50f301ca2`. FortsetzungsplanSHA `6f52a9512ed6ef804b739a6077e225a285f5cbbb5ae98f2d6ce5466b1a14a994`; FortsetzungsarchivSHA `318353a3e4e08d5cebb7a5ac5876f5544bb52901010a08366e705a8395eb83eb`. Alle47ursprünglichen und vierFortsetzungsquellen gegen lokaleDateien undArchive gehasht; drei getrennte technischeLF-Starter gegen ihren früheren Prüfnachweis verglichen. Originalquellen blieben unverändert.','',
      'Vollständige62.159IDs/45Spiele/alle zehnKlassen, jeFold24/6/15disjunkteSpiele und exakt-einmaligeäußereAbdeckung geprüft. AlleManifeste/Konfigurationen/Checkpoints/Vollvektoren und die innereBA der gewähltenHistorien geprüft. SechsZustände lokal strikt mit den tatsächlich gepinntenOriginal-TrackingModel-Klassen geladen,180.510Parameter; Dataset-/Graphmode undOriginalrollenbindung überprüft. NativeIntegration liefert gegen unabhängigeBruteForce nachgewiesene Kantenrekonstruktion mit/ohneAugmentation auf15festenTRAINClips allerKlassen; die neue Prüfung bestätigt derenDateihash und Abdeckung. Keine neue vollständige lokaleInferenz behauptet.','',
      'Alle sechs nativen innerenReplaynachweise erfüllen0Klassenunterschiede/maxKonfidenzdelta≤1e−6. Die zweiFortsetzungsreplays zusätzlich lokal Vorhersage fürVorhersage gegen dieOriginalhistorien geprüft. E01/G04 aus vorab gehashtenVollvektoren mit semantischerKlassenreihenfolge und ursprünglicherE01-Gleichstandspriorität reproduziert; frischeKontrolle ist in allen dreiFolds exaktentscheidungsidentisch zuhistorischerE01. Alle160Klassenzeilen, Accuracy/Macro-F1/BA, Konfusionsmatrizen, Foldgewinne, gepoolteWerte und10.000-Spielbootstrap unabhängig mit scikit-learn und eigener Spielzählungsrechnung reproduziert.','',
      'Slurm: ursprünglicheFits1903021_0/1/2/5 COMPLETED, _3/4 FAILED nach reguläremTraining; Diagnose1903365 undFortsetzung1903403 COMPLETED/0:0. SummierteGPU-Slurmzeit einschließlichProbe29s, Diagnose128s undFortsetzung80s **7:32:28h**, unter18h; die sechs ursprünglichenFits zusammen7:28:31h. Nie mehr als zweiH100parallel.','',
      '**Was wir daraus lernen.** Die konkrete festeNachbarschaftsregel hilft dem ursprünglichenGIN/SUM hier nicht. Das Modell summiert zusätzlicheGegnernachrichten durch dieselbenTransformationen wie vorhandeneNachrichten; es bekommt dadurch weder einen explizitenKantentyp noch einen Nachweis vonBallbesitz oderZweikampf. Nähe allein sagt nicht, welcheInteraktion dieClipklasse erklärt. Außerdem sind Gegner imOriginalgraph meist schon über denBall erreichbar. Eine plausible nächsteFrage ist deshalb, ob die relevante lokaleInformation beim räumlichenMean-Pooling ausreichend erhalten bleibt. Diese Mechanismen sind Hypothesen, keine durch diesen Vergleich bewiesenenFehlerursachen; G07 zeigt weder generelleNutzlosigkeit vonGegnerkanten noch bewiesenesOversmoothing/Overfitting.','',
      '**Grenzen.** EinTrainingsseed42, bekannte45G01-Entwicklungsspiele. Weder neuerHoldout noch neuerWettbewerbsscore. Bootstrap beschreibtUnsicherheit festerVorhersagen, nicht die bisherigeadaptiveModellwahl oderRetrainunsicherheit. Die offen dokumentierteAusnahme derSicherungsprüfung war vor den fehlendenäußerenVorhersagen festgelegt und betrifft zweiZellen. KeineoffiziellenVALID-/TEST-Dateien, neuenVideos oderSubmission.','',
      '**Konkreter nächster Schritt zur gemeinsamen Festlegung.** G04 alsEntwicklungskandidat sichern, G07 nicht als neueBasis verwenden. Als nächste getrennteGNN-Frage zunächst einen kleinen Readout-Entwurf prüfen: ursprünglichenGraph/GIN unverändert lassen und nur untersuchen, ob ein lernbarer gewichteter Knotenreadout lokaleHandlungsträger besser erhält als das gleichgewichtete räumlicheMean. Ein nullinitialisierterScore könnte mit exaktgleichemMean beginnen; konstanteGewichte und strikteTrain/Eval-/SaveLoad-Tests müssen dieKontrolle absichern. Missing-Behandlung, Referenzmodell, Parameterkontrolle undKriterium vorab fixieren; keineAbstandsregel alsKontakt-/Besitzlabel. Das ist ein konkreter Vorschlag, kein gestarteterArchitekturversuch. Zuerst dieAnnahmen und zwei bis drei vorhandeneTRAIN-Szenen gemeinsam prüfen, dann separatProtokoll/Integration/Start freigeben. DieG07-Nachschau wird nach diesem vollständigenBericht beendet.']
    (OUT/'ERGEBNIS_2026-11-02.md').write_text(readable('\n'.join(lines)+'\n'),encoding='utf-8')
    names=['ERGEBNIS_2026-11-02.md','klassen-20261102.csv','ergebnis-20261102.png','ergebnis-20261102.svg','independent-check-20261102.json']
    (OUT/'report-artifacts-20261102.json').write_text(json.dumps({n:hashlib.sha256((OUT/n).read_bytes()).hexdigest() for n in names},indent=2))
    print('G07 complete report, figure and160class rows written.')
if __name__=='__main__':main()

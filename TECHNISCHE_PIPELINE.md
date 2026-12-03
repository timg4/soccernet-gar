# Unsere technische GAR-Pipeline

Stand: 12. November 2026. Beschreibung anhand der lokal gesicherten Originalprogramme und des endgültigen G04-Protokolls. Dieses Dokument verändert keine Features, Gewichte oder wissenschaftlichen Programme.

## 1. Aufgabe und derzeit verwendetes Modell

Ein kurzer Trackingclip erhält genau eine von zehn Ereignisklassen: PASS, TACKLE, OUT, HEADER, THROWIN, CROSS, FREEKICK, SHOT, GOAL, HIGHPASS. Ziel ist das annotierte Ereignis im Clip; gleichzeitig sichtbare andere Aktionen sind nicht automatisch das Zielereignis. In der geprüften D10-Kohorte liegt der Zeitanker bei Bild 9 (einsbasiert). Das ist ein geprüfter Befund dieser Kohorte, keine hier neu durchgeführte Prüfung aller Clips.

Unser abgegebenes G04-Verfahren besteht aus zwei getrennt trainierten GINs mit jeweils 180.510 Parametern. Sie unterscheiden sich in SUM beziehungsweise MEAN für Nachbarnachrichten. Ihre vollständigen Klassenwahrscheinlichkeiten werden fest 50/50 gemischt. Das bestätigte Nutzerergebnis der Submission 1033011 beträgt 78,9445 % Balanced Accuracy; es ist kein hier neu abgefragter Ranglistenstand.

```text
Tracking-Parquet
  -> 16 Zeitpunkte × 23 Slots × 8 Merkmale
  -> ein räumlicher Graph je Zeitpunkt
  -> GIN: 8 -> 64, dann 20 Graphschichten
  -> Mittel der 23 Knotenvektoren je Zeitpunkt
  -> 16 × 64 + gelernte Zeitpositionsvektoren
  -> Maximum über die 16 Zeitpunkte, je Merkmalskanal
  -> Klassifikationskopf: 64 -> 64 -> 10 Logits
  -> Softmax
SUM- und MEAN-Wahrscheinlichkeiten semantisch ausrichten
  -> feste 50/50-Mischung -> argmax -> Klasse + Konfidenz
```

## 2. Welche Daten gehen hinein?

Offizielles TRAIN: 62.159 Clips aus 45 Spielen. Bekannte Auswahl-VALID: 12.091 Clips aus neun anderen Spielen. Blindes TEST für die fertige Abgabe: 13.689 Clips; keine Testwahrheit wird lokal ausgewertet.

Unsere Trackingleser beschränken sich auf `videoTimeMs`, `frameNum`, `period`, `balls`, `homePlayers`, `awayPlayers`. Die letzten drei Felder enthalten Objektlisten mit Koordinaten und weiteren Quellangaben. Das Modell verarbeitet keine Videopixel. Trikotnummern werden für die Slotanordnung benutzt, sind aber kein numerisches Eingabemerkmal.

Ein Clip enthält 16 abgetastete Trackingzeitpunkte, typischerweise etwa 300 ms auseinander. Die tatsächlichen Zeitangaben bleiben in den Quellen erhalten. Das Basismodell erhält eine gelernte Kodierung des Index 0–15 und keine zusätzlichen numerischen Zeitstempel. Es gibt keinen hier eingeführten Interpolationsschritt.

Pro Zeitpunkt existieren 23 feste Slots: Ball, bis zu elf Heimspieler, bis zu elf Auswärtsspieler. Innerhalb jedes Teams wird nach Trikotnummer sortiert. Fehlende Objekte bleiben als Platzhalter erhalten. Wenn sich die vorhandene Spielerliste ändert, garantiert diese Sortierung keine stabile Spieleridentität pro Slot über die Zeit.

## 3. Wie entstehen die acht Features?

Der Originalparser baut pro Knoten diesen Vektor:

```python
[x, y, is_ball, is_home, is_away, dx, dy, z]
```

| Feature | Konstruktion / Skalierung |
| --- | --- |
| `x` | Quellposition in Metern geteilt durch 85 |
| `y` | Quellposition in Metern geteilt durch 50 |
| `is_ball` | 1 für Ball, sonst 0 bei beobachteten Objekten |
| `is_home` | 1 für Heimspieler, sonst 0 bei beobachteten Objekten |
| `is_away` | 1 für Auswärtsspieler, sonst 0 bei beobachteten Objekten |
| `dx` | Differenz der x-Position zum vorherigen abgetasteten Zeitpunkt, geteilt durch 110 |
| `dy` | entsprechende y-Differenz, geteilt durch 110 |
| `z` | Ballhöhe geteilt durch 30; Spieler haben im Original einen Platzhalter |

Die Zahlen 85 und 50 sind die konfigurierten Skalierungsfaktoren, keine hier verifizierten realen Spielfeldhalbmaße. `dx` und `dy` sind Verschiebungen pro Abtastschritt, keine Geschwindigkeiten in m/s: Es wird nicht durch die Zeitdifferenz dividiert. Berechnet wird slotweise, wenn aktueller und vorheriger Slot beobachtet sind. Für beobachtete Objekte bleiben die Deltas im ersten Bild beziehungsweise nach einem fehlenden Vorgänger bei null. Ein Slotwechsel kann deshalb eine falsche Bewegungsdifferenz erzeugen; wir ändern diese Originalsemantik nicht stillschweigend.

Reines Rechenbeispiel, kein gemessener Clip: Ein Ball bei x=17 m, y=−10 m, z=1,5 m und Verschiebung dx=1,1 m, dy=−0,55 m wird zu

```python
[0.2, -0.2, 1, 0, 0, 0.01, -0.005, 0.05]
```

Fehlende Werte sind im tatsächlichen Originalcode nicht durchgängig mit einer separaten Maske gelöst: Rohwert −200, bei fehlendem Objekt räumliche Kanäle nach Normalisierung −2; die drei Typkanäle bleiben dann −200. Bei einem beobachteten Spieler bleibt z zunächst −200 und wird durch 30 geteilt, also ungefähr −6,667. Der räumliche Mean-Readout umfasst auch die 23 Platzhalterslots. Diese Eigenheiten gehören zur reproduzierten Baseline und werden hier dokumentiert, nicht nachträglich repariert.

`VISIBLE` und `ESTIMATED` sind Quellinformationen, aber keine der acht Eingabedimensionen des abgegebenen Modells. Ebenso fehlen dort explizite Gegnerabstände, tatsächlicher Ballbesitz, Beschleunigung, Passerfolg und Kontaktindikatoren. `positionGroup` wirkt über die Kantenwahl, nicht als zusätzliches Rollen-One-Hot im Knotenvektor.

Beim Training werden zufällig x samt dx gespiegelt, y samt dy gespiegelt und Heim-/Auswärtsindikatoren vertauscht; die jeweiligen Originaltransformationen haben Wahrscheinlichkeit 0,5. Ziel ist, dieselbe Ereignisklasse auch bei gespiegelter Orientierung und vertauschten Teamindikatoren zu erkennen. Die Bewegungsfeatures müssen deshalb mitgespiegelt werden.

## 4. Wie bauen wir den Graphen?

Pro Zeitpunkt wird ein eigener Graph erzeugt. Die ursprüngliche `positional`-Strategie verbindet den beobachteten Ball bidirektional mit jedem beobachteten Spieler. Innerhalb jedes Teams verbinden Rolleninformationen:

- GK ↔ DEF;
- DEF untereinander und DEF ↔ MID;
- MID untereinander und MID ↔ FWD;
- FWD untereinander.

Es gibt im Basisgraphen keine eigenen direkten Gegner-Spieler-Kanten. Ohne passende `positionGroup` fehlen die entsprechenden taktischen Spielerkanten; eine vorhandene Ballkante bleibt möglich. Fehlende Rollen werden im abgegebenen Modell nicht geometrisch ergänzt. Der frühere Rollenergänzungsversuch wurde nicht übernommen.

Die Kanten sind nicht mit Distanz oder Kontaktwahrscheinlichkeit beschriftet. Koordinaten stehen in den Knotenfeatures; welche Beziehungen leicht gelernt werden können, hängt auch von der fest vorgegebenen Graphstruktur ab.

Ein Batch von B Clips wird als B×16 voneinander getrennte Graphen verarbeitet. Bei B=32:

```python
x.shape          == (11776, 8)       # 32 * 16 * 23
edge_index.shape == (2, E)           # variable Gesamtzahl gerichteter Kanten
batch.shape      == (11776,)         # Zuordnung jedes Knotens zum Framegraphen
```

Die Zeitpunkte sind nicht durch zeitliche GNN-Kanten verbunden. Die identischen GNN-Gewichte werden auf alle Zeitpunktgraphen angewendet; Zeitinformation kommt zusätzlich über dx/dy und die spätere zeitliche Aggregation hinein.

## 5. Was lernt das GIN?

Eine lineare Schicht projiziert acht Eingabemerkmale auf 64 gelernte Dimensionen. Diese Hidden Features sind keine von uns benannten Eigenschaften wie „Ballkontrolle“, sondern trainierbare numerische Repräsentationen.

Der Kern einer GIN-Schicht ist vereinfacht:

```text
Nachbarnachricht = SUM beziehungsweise MEAN der Nachbarvektoren
neuer Inhalt    = MLP((1 + epsilon) * eigener Vektor + Nachbarnachricht)
```

Epsilon ist pro GIN-Schicht lernbar. Das MLP enthält zwei 64→64-Schichten, BatchNorm und ReLU. Darum herum liegen die ursprünglichen DeepGCN-`res+`-Blöcke mit LayerNorm, ReLU, Dropout und Residualverbindung. Die Formel oben erklärt die Nachrichtenaggregation, nicht den gesamten normalisierten Residualblock. Es gibt 20 solcher Schichten.

SUM reagiert auch auf die Anzahl der Nachbarn; MEAN normalisiert deren Beitrag nach Anzahl. Das ist ein unterschiedlicher struktureller Bias, keine Garantie, dass eines immer besser ist. Unsere G04-Mischung nutzt die unterschiedlichen gelernten Vorhersagen beider separat trainierten Modelle.

Nach den Graphschichten hat jeder Knoten 64 Merkmale. `global_mean_pool` mittelt pro Zeitpunkt über die 23 Knoten. Aus `(B*16*23, 64)` wird `(B*16, 64)`, danach `(B,16,64)`. Dieser Readout komprimiert die räumliche Verteilung; die einzelnen Spieler sind danach nicht mehr separat verfügbar.

## 6. Wie wird aus Zeitpunkten eine Klasse?

Zu jedem Zeitpunktvektor kommt ein lernbarer Zeitpositionsvektor der Form `(1,16,64)`. Danach folgt ein Maximum über die Zeit, getrennt für jeden der 64 Kanäle:

```python
clip_features = (frame_features + learned_time_position).max(dim=1).values
# (B,16,64) -> (B,64)
```

Kanal 1 kann sein Maximum bei Bild 8 haben, Kanal 2 bei Bild 11 usw. Das Verfahren wählt also nicht ein einziges „wichtigstes Bild“. Der Basispfad hat hier weder LSTM noch zeitliche Faltung noch Self-Attention. Die Kodierung unterscheidet Zeitpositionen; sie ersetzt kein explizit gelerntes relationales Vorher-nachher-Modul. Unser D10-Audit zeigt dennoch Reaktionen nahe dem Ereignisanker; eine pauschale Zeitblindheit ist nicht belegt.

Der Kopf verarbeitet `Dropout(0.1) -> Linear(64,64) -> ReLU -> Dropout(0.05) -> Linear(64,10)`. Die zehn Logits werden mit Softmax in einen Wahrscheinlichkeitsvektor umgerechnet. Erst für die Ausgabe wählen wir dessen größte Komponente. Softmax-Konfidenz ist keine nachgewiesen kalibrierte Erfolgswahrscheinlichkeit.

Für G04 richten wir die Klassen beider Komponenten semantisch gleich aus und rechnen in Float64:

```python
p_final = 0.5 * p_sum + 0.5 * p_mean
prediction = p_final.argmax()
```

Wir mitteln Wahrscheinlichkeiten, nicht Klassen-IDs oder nur die jeweils höchste Konfidenz. Exakte Gleichstände werden im finalen Paar alphabetisch aufgelöst. Die Einzelmodelle behalten für ihre Eigenreplays ihre ursprüngliche Klassenpriorität.

## 7. Training und Bewertung

Rezept: CrossEntropyLoss, Adam mit Start-Lernrate 0,001, höchstens 100 Epochen, Gradient-Clipping 1,0. Klassenausgeglichenes Sampling verwendet 4.000 Ziehungen je Klasse und Epoche, insgesamt 40.000 Ziehungen; keine zusätzliche Lossgewichtung. Das sind bei seltenen Klassen viele Wiederholungen derselben Clips, keine neuen unabhängigen Beispiele.

Der Lernratenscheduler überwacht den Validierungsverlust. Die native Checkpointauswahl erfolgt nach Balanced Accuracy/max. Diese beiden Steuergrößen sind verschieden. Zur Inferenz sichern wir den tatsächlich ausgewählten validierten Zustand und prüfen, dass er seine damaligen Vorhersagen reproduziert; die bekannte originale LR-Rücksprungsemantik macht bloßes Laden irgendeiner Rohcheckpointdatei unzureichend.

```text
Recall_Klasse = richtige Treffer dieser Klasse / Zahl echter Fälle dieser Klasse
Balanced Accuracy = Mittelwert dieser zehn Recalls
```

Im TRAIN gibt es beispielsweise 40.745 PASS-, 7.716 TACKLE-, 135 GOAL- und 64 HIGHPASS-Clips. Trotzdem zählt jede dieser Klassen genau ein Zehntel zur BA. Wir berichten deshalb auch Zähler, Precision/F1, einzelne Folds und Unsicherheit. Ein Zugewinn bei HEADER darf einen Gesamtverlust nicht verdecken.

Die Entwicklungsvergleiche G01 verwenden drei Folds: je 24 Spiele zum Training, sechs zur inneren Auswahl und 15 zur äußeren Bewertung. Die äußeren Vorhersagen decken zusammen alle 45 Spiele/62.159 Clips einmal ab. Trennung nach Spielen verhindert, dass Ausschnitte desselben Spiels auf beiden Seiten liegen. Nach vielen Forschungsrunden sind diese Spiele bekannte Entwicklungsevidenz.

Das finale G04-Paar wurde dagegen auf allen 45 TRAIN-Spielen trainiert und auf den neun bekannten offiziellen VALID-Spielen ausgewählt. SUM-Epoche 65 und MEAN-Epoche 37 wurden vor blinder TEST-Inferenz fest gebunden. Diese Auswahl-VALID ist kein neuer unabhängiger Holdout. Ein neues Experiment muss eine passende unveränderte Kontrolle und vorab feste BA-/Fold-/Unsicherheitsregeln haben; Leaderboardfeedback bestimmt keine nachträglichen Gewichte oder Schwellen.

## 8. Was waren die letzten Erweiterungen tatsächlich?

| Pfad | Zusätzliche Featurekonstruktion | Status |
| --- | --- | --- |
| G04, abgegeben | Acht Basisknotenmerkmale; SUM- und MEAN-Nachbarnachrichten, feste Ausgabemischung | Aktueller übernommener Ansatz |
| G09, Zweikampfzweig | Ball-Hiddenvektor und zwei nach Ballnähe gewichtete Team-Hiddenvektoren: 3×64; dazu vier Skalarmerkmale = 196 pro Zeitpunkt/Richtung | Kontrolliert getestet, nicht übernommen |
| D11, Diagnose | Nächste Mannschaft zum Ball, Gegnerabstand, Wechsel und zeitliche Stabilität aus nativen Meterkoordinaten | Beschreibende Signale; kein trainiertes Modell und keine eingespeisten G04-Features |

G09 gewichtet Spieler je Team mit normalisierten Gewichten proportional zu `1/(1+d²)`, d in Metern. Hinzu kommen gewichtete Ball-Team-Abstände, erwarteter Abstand zwischen den Teams (je /100) und normalisierte Ballhöhe. Beide Teamrichtungen teilen sich `196→8`, eine zeitliche Faltung mit Kernel 3 und `8→64`; der letzte Projektionslayer startet bei null. Die 2.272 zusätzlichen Parameter erzeugen einen Residualbeitrag vor dem ursprünglichen zeitlichen Readout. Auf bekannten Entwicklungsspielen verlor der Zweig 0,3539 BA-Prozentpunkte zur Originalkontrolle und 3,6029 Punkte TACKLE-Recall. Auch seine feste Paarvariante schlug G04 nicht. Das widerlegt den Nutzen dieses konkreten Versuchs, nicht jede zeitliche Beziehungsidee.

D11 berechnet dagegen keine neuronalen Hidden Features. Es prüft drei fest definierte Proxys: Wechsel der ballnächsten Mannschaft; zusätzlich Ballnähe und Gegnerdruck ≤2 m; zusätzlich Stabilität über angrenzende Zeitpunkte. Fehlende oder mehrdeutige Information bleibt unbekannt. Insbesondere ist „nächste Mannschaft“ kein gemessener Ballbesitz. Das Muster trat auch bei SHOT auf; daraus folgt keine verlässliche harte TACKLE-Regel.

## Quellen im Workspace

- `runs/graph-diagnosis-20261030/source/tracking.py`: Parser, Deltas, Normalisierung, Augmentationen und Originalkanten.
- `runs/graph-diagnosis-20261030/source/builder.py`: GraphEncoder/GIN und räumlicher Readout.
- `runs/graph-diagnosis-20261030/source/model.py`, `neck.py`, `head.py`: Tensorfluss, Zeitpositionskodierung, zeitlicher Readout und Kopf.
- `gar_models/aggregation.py`, `fixed_ensemble.py`, `gin_mixture.py`: einzige SUM/MEAN-Änderung und feste Fusion.
- `reports/DELIVERY/G04/PROTOKOLL.md`: endgültiges Rezept und Auswahl-/Inferenzregeln. Die unveränderte allgemeine Upstream-YAML allein beschreibt unsere BA-Auswahl nicht vollständig.
- `gar_models/duel_readout.py`, `reports/GNN/G09/ERGEBNIS_2026-11-12.md`: nicht übernommene G09-Erweiterung.
- `gar_models/control_transition.py`, `reports/GNN/KONTROLLWECHSEL_2026-11-12/ERGEBNIS_2026-11-12.md`: rein beschreibende D11-Diagnose.

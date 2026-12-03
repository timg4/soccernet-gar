# SoccerNet GAR mit Tracking und GIN

Forschungscode zur Group Activity Recognition auf SoccerNet: Ein kurzer Ausschnitt mit Ball- und Spielerpositionen wird einer von zehn Fußballaktionen zugeordnet.

Der bisher beste übernommene Ansatz kombiniert zwei GIN-Modelle. Eines summiert die Nachbarnachrichten, das andere mittelt sie. Die vollständigen Klassenwahrscheinlichkeiten werden fest 50/50 gemischt. Diese Abgabe erreichte **78,9445 % Balanced Accuracy** auf Codabench, gegenüber 78,6355 % der dokumentierten Challenge-Baseline. Der Wert stammt aus Submission 1033011 vom 4. November 2026; er beschreibt keinen aktuellen Ranglistenplatz.

## Modell

```text
16 Zeitpunkte × 23 Objektslots × 8 Merkmale
    → Projektion 8 → 64
    → 20 GIN-Schichten pro Zeitpunkt
    → Mittelwert über die Knoten
    → gelernte Zeitpositionskodierung und zeitliches Maximum
    → Klassifikationskopf 64 → 64 → 10
    → Softmax
```

Die acht Merkmale sind x/y-Position, drei Ball-/Mannschaftsindikatoren, x/y-Verschiebung und Ballhöhe. Die Verschiebungen sind Differenzen zwischen abgetasteten Zeitpunkten, keine Geschwindigkeiten in m/s. Fehlende Objekte behalten die Platzhalter der ursprünglichen Implementierung.

Der Graph verbindet den Ball mit allen beobachteten Spielern und Spieler derselben Mannschaft anhand vorhandener taktischer Rollen. SUM und MEAN unterscheiden ausschließlich die Nachbaraggregation innerhalb der GIN-Schichten. Der räumliche Mittelwert und das zeitliche Maximum sind bei beiden gleich. Jedes Einzelmodell hat 180.510 Parameter.

Die genaue Featureberechnung, Skalierung und Behandlung fehlender Werte steht in [TECHNISCHE_PIPELINE.md](TECHNISCHE_PIPELINE.md).

## Ergebnisse

| Vergleich auf denselben spielgetrennten Entwicklungsfolds | Balanced Accuracy |
| --- | ---: |
| Original-GIN mit SUM und BA-basierter Checkpointauswahl | 77,1285 % |
| Original-GIN mit MEAN | 77,4491 % |
| Feste 50/50-Mischung | **78,4834 %** |

Die Mischung verbessert die interne BA um 1,3550 Prozentpunkte, bei positiven Differenzen in allen drei Folds. Bei zwei weiteren Seeds bleibt der gepoolte Gewinn positiv, fällt aber kleiner aus. TACKLE-Recall sinkt dabei in allen drei Seeds. Der Gesamtgewinn verbessert also nicht jede Klasse.

Diese Entwicklungsergebnisse und der Codabench-Wert stammen aus unterschiedlichen Auswertungen. Die Entwicklungsspiele wurden wiederholt zur Forschung verwendet und sind kein neuer Holdout. Die [Versuchsbilanz](docs/RESULTS.md) enthält auch die verworfenen Erweiterungen.

## Einstieg

Für die datenfreien Prüfungen reichen Python 3.12 oder 3.13 und die Entwicklungsabhängigkeiten:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# PowerShell:  .venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pytest
```

Die Standardtests prüfen unter anderem Klassenausrichtung, feste Fusion, Metrikberechnung, Datenaufbereitung und die Geometrie-Diagnose an synthetischen Beispielen. Sie benötigen weder SoccerNet-Daten noch GPU oder Clusterzugang. Die GPU- und Originaltrainer-Prüfungen sind davon getrennt.

Für Training werden der freigeschaltete SoccerNet-GAR-Datensatz, PyTorch/PyG und die festgelegte OpenSportsLib-Version benötigt. Anleitung und Grenzen: [Setup](docs/SETUP.md).

## Struktur

| Verzeichnis | Inhalt |
| --- | --- |
| `gar_models/` | Modelladapter, Aggregation, feste Fusion und Diagnosefunktionen |
| `scripts/` | Datenaufbereitung, Versuche, Replays und Auswertung |
| `tests/` | Datenfreie Prüfungen sowie zusätzliche Modell-/Trainerregressionen |
| `configs/` | Gesicherte Upstream-Referenzkonfiguration |
| `cluster/` | Slurm-Skripte und Beispiel für eine lokale Umgebungskonfiguration |
| `research/` | Quellen und Vorlagen für die gemeinsame Sichtung |
| `docs/` | Setup, Versuchsbilanz und Hinweise zur Weiterentwicklung |

Dies ist ein Forschungsrepository, kein Paket mit einem einzigen Trainingsbefehl. Historische Versuchsskripte setzen teilweise lokale Manifeste, eingefrorene Quellarchive oder Gewichte voraus. Datensatzdateien, Videos, Gewichte, einzelne Trackingfälle und interne Ausführungsbelege werden nicht mitgeliefert. Die automatische Testsuite deckt deshalb bewusst den ohne diese Artefakte ausführbaren Teil ab.

## Bezug zur Baseline

Die ursprüngliche Architektur und der Trainer kommen aus [OpenSportsLib](https://github.com/OpenSportsLab/opensportslib/tree/b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68). Grundlage ist [Pixels or Positions: Benchmarking Modalities in Group Activity Recognition](https://arxiv.org/abs/2511.12606). Challenge: [SoccerNet GAR2027](https://github.com/SoccerNet/sn-gar-2027), Wettbewerb: [Codabench](https://www.codabench.org/competitions/18326/).

Das Repository ist ein eigener Forschungsstand auf dieser Basis. Herkunft und externe Komponenten sind in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) aufgeführt.

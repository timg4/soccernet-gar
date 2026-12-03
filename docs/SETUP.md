# Einrichtung

## Datenfreie Tests

Die Standardtests laufen mit Python 3.12 oder 3.13 unter Linux und Windows:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

`pytest.ini` benennt die ohne private Artefakte ausführbaren Testdateien ausdrücklich. Weitere Tests im Verzeichnis prüfen PyTorch-/PyG-Modelle, den Originaltrainer oder historische Replays. Sie sind nicht Teil dieses kurzen Checks. Ein grüner Standardtest ersetzt keinen GPU-Replay und bestätigt keinen Wettbewerbsscore.

`requirements-dev.txt` enthält Versionsbereiche für diese Tests. Es ist kein Lockfile der historischen Trainingsumgebung.

## Training vorbereiten

Die wissenschaftliche Referenz ist OpenSportsLib-Commit:

```text
b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68
```

Die historischen GPU-Läufe verwendeten eine eigene Python-3.12-Umgebung mit PyTorch 2.12.1+cu130 und PyG 2.8.1. Die CUDA-/PyG-Installation muss zur eigenen Hardware passen. Eine bestehende Trainingsumgebung sollte nicht während eines laufenden Versuchs aktualisiert werden.

In einer separaten Umgebung den festgelegten Upstream-Checkout installieren:

```bash
git clone https://github.com/OpenSportsLab/opensportslib.git external/opensportslib
git -C external/opensportslib checkout b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68
python -m pip install -e external/opensportslib
python -m pip install -r requirements-dev.txt
```

PyTorch/PyG anschließend nach dem Setup der festgelegten OpenSportsLib-Version einrichten und auf der tatsächlich vorgesehenen GPU prüfen. Der dortige Setup-Helfer kann den Torch-Stack ersetzen; die Installation gehört in eine eigene Umgebung. Der Trackingpfad und eine Videodecodierung müssen separat geprüft werden.

## Datensatz

SoccerNet-GAR erfordert eine Freigabe über [Hugging Face](https://huggingface.co/datasets/OpenSportsLab/SoccerNet-GAR). Zugangsdaten gehören ausschließlich in den persönlichen Credential Store. Keine Tokens in Konfigurationen, Skripte oder Git-Commits schreiben.

Festgelegte Trackingrevision der bisherigen Versuche:

```text
589eba2aaa71da6c3fda7c2e6396e9fd6610a369
```

Erwartete extrahierte Struktur:

```text
tracking/
├── train/
│   ├── train.json
│   └── ... Tracking-Parquets
└── valid/
    ├── valid.json
    └── ... Tracking-Parquets
```

`scripts/download_tracking.py` kann einen Downloadplan erstellen, Archive bereitstellen und extrahieren. Sein erster Plan löst den Branch `tracking` auf und hält die Revision in `download-lock.json` fest. Für eine Reproduktion muss diese Revision mit dem oben genannten Stand übereinstimmen. Ein neuer Branchstand ist kein identischer Datensatz. Die Downloadfunktionen dieser Datei beschränken sich auf TRAIN und VALID.

```bash
python scripts/download_tracking.py --output-root data --plan
# Download-Lock und Freigabe prüfen, bevor Medien bereitgestellt werden.
```

Ein neuer Download ist nicht nötig, wenn die zugelassenen Daten schon vorhanden sind. Daten und erzeugte Laufartefakte sind von Git ausgeschlossen.

## Konfiguration und Slurm

`configs/upstream_tracking.yaml` ist die gesicherte ursprüngliche Referenz. Sie enthält einen fremden historischen Datenpfad und Loss-basierte Checkpointauswahl. Vor einem eigenen Lauf eine separate Konfiguration erzeugen; die Referenzdatei nicht überschreiben.

Beispiel für die reine Vorbereitung eines E01-Laufs, ohne GPU-Allokation oder Trainingsstart:

```bash
python scripts/prepare_tracking_run.py \
  --data-root /path/to/tracking \
  --run-dir runs/e01-s42 \
  --seed 42 \
  --phase baseline \
  --selection-monitor balanced_accuracy
```

Die Vorbereitung prüft Manifeste, Klassen und Spieltrennung. Eine Inhalts-/Zeitprüfung des Tracking und ein funktionierender GPU-Schritt bleiben eigene Kontrollen. E01 nutzt BA/max für die Checkpointauswahl; der Lernratenscheduler überwacht weiterhin den Validierungsverlust.

Für MUSICA existieren Slurm-Beispiele. `cluster/musica.env.example.sh` nach `cluster/musica.local.sh` kopieren und Account, Umgebung, Daten- und Laufpfade anpassen. Die lokale Datei bleibt unversioniert. Die Skripte sind an die dokumentierte Clusterumgebung gebunden; Partitionsnamen und Ressourcenanforderungen auf anderen Systemen anpassen.

Historische Start-/Freeze-Skripte sind keine allgemeine Startanleitung. Einige erwarten bereits gebundene Artefakte und können Folgejobs einreichen. Vor einem Start das jeweilige Protokoll und vorhandene Claims prüfen. Der einfache `baseline`-Pfad in `cluster/submit.sh` bereitet standardmäßig die ursprüngliche Loss-Auswahl vor; er ist nicht automatisch das endgültige G04-Rezept.

## Reproduktion des endgültigen Paars

Das abgegebene Paar verwendete Seed 42, SUM-Epoche 65 und MEAN-Epoche 37. Diese Epochen sind Ergebnisse der damaligen Auswahl und keine allgemein gültige feste Trainingsdauer. Gewichtedateien, Quellarchive und individuelle Manifeste werden hier nicht verteilt. Ein Checkout allein kann die identischen Vorhersagen deshalb nicht reproduzieren.

Vor einer eigenen Auswertung vollständige Klassenvektoren semantisch ausrichten, SUM/MEAN-Operatoren beim Laden ausdrücklich setzen und die jeweiligen Eigenreplays prüfen. Die feste Fusion mittelt in Float64. Erst danach wird die Klasse ausgewählt. Original-SUM und MEAN verwenden bei Einzelreplays ihre native Klassenpriorität; das finale Paar löst exakte Gleichstände alphabetisch auf.

Testlabels sind weder für diese Einrichtung noch für technische Replays erforderlich. Neue Architekturvergleiche zunächst auf spielgetrennten TRAIN-Folds festlegen; die bereits verwendete offizielle VALID ist kein neuer unabhängiger Holdout.

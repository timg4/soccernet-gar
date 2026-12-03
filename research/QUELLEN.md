# Quellen und Recherchegrenzen

Abgerufen am 22. Oktober 2026. Diese Liste dokumentiert den Stand des Plans und ist kein experimenteller Ergebnisbericht.

| Quelle | Verwendung |
|---|---|
| [SoccerNet 2027](https://www.soccer-net.org/challenges/2027) | Challenge, Termin, Verweise zu Daten und Evaluation |
| [Challenge-Repository](https://github.com/SoccerNet/sn-gar-2027) | Aufgabenstellung und offizieller Referenzwert |
| [Regeln](https://github.com/SoccerNet/sn-gar-2027/blob/main/RULES.md) | Testtrennung, externe Ressourcen, Submissionlimit |
| [Baseline-Anleitung](https://github.com/SoccerNet/sn-gar-2027/blob/main/baselines/README.md) | Installation, Training, veröffentlichter Checkpoint |
| [Evaluation](https://github.com/SoccerNet/sn-gar-2027/blob/main/evaluation/README.md) | Metriken, Labelnamen, OSL-JSON und ZIP-Format |
| [Datenmanifestbeschreibung](https://github.com/SoccerNet/sn-gar-2027/blob/main/data/README.md) | Branches, gemeinsame IDs, Provenienz |
| [Dataset-Karte](https://huggingface.co/datasets/OpenSportsLab/SoccerNet-GAR) | Sampling, native Fenster, Trackingmasken und Splitgrößen |
| [CVF-Abstract](https://openaccess.thecvf.com/content/CVPR2026W/CVsports/html/Karki_Pixels_or_Positions_Benchmarking_Modalities_in_Group_Activity_Recognition_CVPRW_2026_paper.html) | Veröffentlichte CVPRW-Angaben |
| [arXiv v3, vollständiger Text](https://arxiv.org/html/2511.12606v3) | Methode, Ablationen und alternative veröffentlichte Kennzahlen |
| [Autorenrepository](https://github.com/drishyakarki/pixels_vs_positions) | Vergleich der veröffentlichten Ergebnisstände |
| [OSL-Konfiguration](https://github.com/OpenSportsLab/opensportslib/blob/b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68/examples/sngar/sngar_tracking_local.yaml) | Tatsächliche Baselineeinstellungen, Loss-basierte Auswahl |
| [OSL-Trainer](https://github.com/OpenSportsLab/opensportslib/blob/b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68/opensportslib/core/trainer/classification_trainer.py) | Checkpointauswahl, Scheduler und Zurücksetzen der Gewichte |
| [OSL-Trainingsskript](https://github.com/OpenSportsLab/opensportslib/blob/b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68/tools/train/train_config.py) | Train-only-Einstiegspunkt |
| [OSL-Klassifikations-API](https://github.com/OpenSportsLab/opensportslib/blob/b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68/opensportslib/apis/classification.py) | Trennung von Training und standardmäßiger Testinferenz |

**Festgehaltene Revisionen**

- Challenge-Repository: `51261fad24fc7c70d715a700838154cbc8ef56b7`.
- OpenSportsLib, für den Plan inspizierter Stand: `b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68`.
- Autorenrepository: `46bc00cb72bb402b36c867ae6af8e33c4c62b06f`.
- Der Challenge-Scoring-Dockerfile fixiert OpenSportsLib separat auf `dc96cbfd0128fa77cb3bf1b3319e5fdf8c53b5a7`. Trainingsumgebung und Evaluator deshalb getrennt versionieren.

**Offene Punkte und Grenzen**

- Die CodaBench-Seite war über das Recherchewerkzeug nicht lesbar. Anmeldung, aktuelles Teilnehmerfeld und Live-Leaderboard wurden nicht verifiziert. Die verlinkte Adresse lautet https://www.codabench.org/competitions/18326/.
- Der CVF-Abstract war über den Suchindex verfügbar. Der direkte Abruf des CVF-PDFs scheiterte; für die vollständige Methodenrecherche wurde die explizit gekennzeichnete arXiv-v3-Fassung verwendet. Die Unterschiede der Kennzahlen sind damit dokumentiert, aber nicht aufgeklärt.
- Einzelne Häufigkeitsangaben in der Dataset-Karte sind untereinander nicht konsistent. Deshalb keine seltenen Klassenhäufigkeiten ungeprüft als Planungsgrundlage übernehmen; Train/Valid nach Freigabe selbst zählen.
- Train-/Validierungsdaten wurden nach bestätigter Freigabe und erfolgreichem HF-Login geladen und geprüft. Keine Testbeispiele oder Testlabels wurden geladen oder analysiert.
- Eigene Python-3.12.15-Umgebung und gepinnter OSL-Code sind auf MUSICA installiert. GPU-Setup `1866809` und GIN-Check `1866816` sind erfolgreich abgeschlossen. 16 Tests bestehen dort. Smoke `1866868` und abgesicherte Referenzbaseline `1866876` sind eingereiht; noch kein eigener Referenzscore und keine gemessene volle Trainingslaufzeit.
- Der Nutzer bestätigte MUSICA/H100, Partition und QoS `zen4_0768_h100x4`, SSH-Zugang und freigeschaltete Hugging-Face-Daten. Remote-Zugriff gelang über IPv4. Account `p201484`, Projektstorage und bestehende Aktivierung wurden aus den eigenen bisherigen Jobs ermittelt. Die bisherige Umgebung nutzt Python 3.11.17 und Torch 2.14.1+cu130. Die neue GAR-Umgebung wurde separat angelegt; Dateien und Jobs betreffen dieses Projekt. HF-Anmeldung erfolgreich geprüft. Der tatsächliche GPU-Check meldet Torch 2.12.1+cu130, PyG 2.8.1 und 93,09 GiB VRAM.
- Potenzielle Neuerungen sind Forschungshypothesen. Ein Anspruch auf wissenschaftliche Erstmaligkeit würde einen gesonderten aktuellen Literaturvergleich erfordern.

**MUSICA-Ergänzung**

- [Partitionen/QoS](https://docs.vsc.ac.at/musica/musica_queues.html), [Beispieljobs](https://docs.vsc.ac.at/musica/example_job_scripts.html) und [Slurm-Modi](https://docs.vsc.ac.at/musica/slurm_modes.html): ein GPU-Anteil per `--gres=gpu:1`; Comfort-Mode setzt weitere Ressourcen.
- [Storage](https://docs.vsc.ac.at/musica/storage.html): `$DATA` für Projektdateien und Ergebnisse, Scratch für temporäre Arbeitsdaten.
- [OSL-Paketdefinition](https://github.com/OpenSportsLab/opensportslib/blob/b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68/pyproject.toml): Python >=3.12.
- [OSL-Setup](https://github.com/OpenSportsLab/opensportslib/blob/b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68/opensportslib/setup/README.md): GPU-Erkennung und eigenes PyG-Profil; Setup ersetzt den Torch-Stack und gehört in eine eigene Umgebung.
- [Decord-Issue 366](https://github.com/dmlc/decord/issues/366): dieselbe `pip check`-Warnung zur Decord-0.6.0-Plattformkennung. Auf MUSICA zusätzlich direkt geprüft: Import erfolgreich, einzige Binärdatei `libdecord.so`, ctypes-Loader vorhanden. Die Warnung bleibt explizit dokumentiert; dies ist kein Nachweis einer funktionierenden Videopipeline.
- Direkt im gepinnten OSL-Downloader geprüft: `dry_run` wird für Parquet abgewiesen. Die Anleitung wurde korrigiert und ein eigener Plan-/Downloadschritt mit einem gemeinsamen unveränderlichen Commit für Train und Validierung ergänzt.
- Tatsächlicher Tracking-Commit `589eba2aaa71da6c3fda7c2e6396e9fd6610a369`: Train 62.159 Clips/45 Spiele, Validierung 12.091 Clips/neun Spiele, keine Überschneidungen. Klassenzähler und weitere Befunde stehen in reports/DATENPRUEFUNG.md; Protokolle in reports/data-release-lock.json, reports/gpu-check.json und reports/dataset-check.json.
- [Login-Node-Regeln](https://docs.vsc.ac.at/running_jobs/login_node.html): Dateitransfers und kleine Prüfungen erlaubt; rechen- oder I/O-intensive Aufbereitung auf Compute-Ressourcen. Der Archivtransfer wurde vom Entpacken getrennt; der optimierte CPU-Konverter brauchte 95 Sekunden für beide Splits. Der Referenzkonverter liest pro Sample zweimal das TAR-Inhaltsverzeichnis; die Optimierung wurde gegen ihn getestet.

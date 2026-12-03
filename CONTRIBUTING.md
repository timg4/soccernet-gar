# Weiterentwicklung

Eine Änderung sollte eine konkrete Hypothese prüfen. Vor einem Trainingsvergleich Eingaben, Kontrollmodell, Spieltrennung, veränderten Modellteil, Parameterzahl, Ressourcenbudget und Erfolgskriterien festlegen. Werden Nachbargraph, Features und zeitlicher Readout gleichzeitig geändert, lässt sich ein Unterschied schwer zuordnen.

Bei Featureänderungen die Berechnung mit Einheiten, Skalierung, fehlenden Werten und Tensorformen beschreiben. Die acht ursprünglichen Merkmale und deren Platzhaltersemantik sind in `TECHNISCHE_PIPELINE.md` dokumentiert. Eine bereinigte Behandlung fehlender Werte ist eine eigene Änderung, keine beiläufige Reparatur der Kontrolle.

Vor einer Ergebnisinterpretation prüfen:

- gleiche Eingabe-IDs und getrennte Spiele für Training, Auswahl und Bewertung;
- passende Modellfactory und SUM-/MEAN-Operatoren beim Laden;
- semantische Klassenreihenfolge und vollständige Klassenvektoren;
- Quellen-/Gewichteprüfsummen und Reproduktion der eigenen Auswahlvorhersagen;
- Balanced Accuracy, Zähler und Recall/Precision/F1 aller zehn Klassen;
- einzelne Folds und spielweise Unsicherheit zusätzlich zum gepoolten Wert.

Historische Quellarchive werden über exakte Bytes gebunden. Deshalb unterbindet `.gitattributes` eine automatische Zeilenendennormalisierung der wissenschaftlichen Quellen. Neue Slurm-Skripte mit LF speichern. Ein Replayfehler wird nicht durch Lockerung seiner vorab festgelegten Toleranz behoben.

```bash
python -m pytest
python -m compileall -q gar_models scripts tests
```

Diese datenfreien Checks vor einer Änderung einordnen; ein neues Modell braucht zusätzlich sinnvolle Integrations- und GPU-Prüfungen. Keine Datensätze, Videos, Checkpoints, Tokens oder persönliche Clusterkonfigurationen committen. Neue Experimente verwenden spielgetrennte TRAIN-Daten; der Leaderboardwert steuert keine nachträgliche Schwellen- oder Mischungssuche.

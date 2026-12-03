# Versuchsbilanz

Letzter abgeschlossener Forschungsstand: 12. November 2026. Die übernommene Lösung bleibt die feste SUM/MEAN-Mischung. Negative Versuche sind hier aufgeführt, damit sie bei der Weiterentwicklung berücksichtigt werden.

## Entwicklungsvergleich

Die drei äußeren Folds decken zusammen 62.159 TRAIN-Clips aus 45 Spielen ab. Pro Fold werden 24 Spiele zum Training, sechs zur inneren Auswahl und 15 zur äußeren Bewertung verwendet. Die Spielgruppen sind innerhalb eines Folds getrennt. Nach wiederholter Forschung sind diese Spiele bekannte Entwicklungsevidenz.

Alle folgenden Zahlen sind Balanced Accuracy in Prozent, soweit nicht anders angegeben:

| Versuch | Vergleich | Ergebnis |
| --- | --- | --- |
| G01 | BA- statt Loss-basierter Checkpointauswahl | 77,1285 vs. 76,2169; positiver gepoolter Unterschied, Spielbootstrapintervall enthält null |
| R01 | Zeitlicher relationaler Zusatzpfad | 75,5055 vs. Originalkontrolle 77,1285; nicht übernommen |
| G02 | Fehlende taktische Rollen ergänzen | 71,9068 vs. 77,1285; nicht übernommen |
| G03 | Nachbarnachrichten mitteln statt summieren | 77,4491 vs. 77,1285; nur ein Fold positiv, kein robuster Einzelsieger |
| G04 | Feste 50/50-Mischung aus SUM und MEAN | **78,4834 vs. 77,1285**, alle drei Folds positiv; übernommen |
| G06 | Geometrische Gewichtung mit 81 Zusatzparametern | 77,9085 vs. Zero-Kontrolle 77,2604; nur ein Fold positiv, Kriterium verfehlt |
| G07 | Zusätzliche Kante vom nächsten Gegner innerhalb von 5 m | 76,3327 vs. 77,1285; alle drei Folds negativ |
| G08 | Räumlicher Attention-Readout mit 64 Zusatzparametern | 77,3542 vs. frischer Uniform-Kontrolle 77,6150; zusätzlich Kontrollidentität verletzt, nur beschreibend |
| G09 | Lokaler Ball-/Teamzweig mit zeitlicher Faltung | 76,7746 vs. 77,1285; nicht übernommen |

Das beschreibende 95-%-Spielbootstrapintervall für G04−SUM beträgt [+0,3678; +2,4312] Prozentpunkte. Es berücksichtigt die Unsicherheit der vorhandenen spielweisen Vorhersagen, nicht sämtliche Unsicherheit durch erneutes Training oder adaptive Modellwahl.

## Stabilität der festen Mischung

| Seed | SUM | MEAN | Mischung | Mischung−SUM, Prozentpunkte |
| --- | ---: | ---: | ---: | ---: |
| 42 | 77,1285 | 77,4491 | 78,4834 | +1,3550 |
| 43 | 77,8942 | 76,8548 | 78,4862 | +0,5920 |
| 44 | 77,5567 | 77,4769 | 77,9690 | +0,4123 |

Beide zusätzlichen Seeds erfüllen das vorab festgelegte Kriterium aus positiver gepoolter Differenz und mindestens zwei positiven Folds. Ihre Spielbootstrapintervalle enthalten null. Es wurde kein Ensemble über Seeds getestet und kein günstiger Seed nachträglich ausgewählt.

Die Mischung senkt den TACKLE-Recall in allen drei Seeds, während TACKLE-Precision und F1 steigen. Bei Seed 42 sinken die richtigen TACKLE von 4.429 auf 4.220 bei insgesamt 7.716 Fällen. Der BA-Gewinn ist deshalb kein allgemeiner Gewinn für Zweikampferkennung.

## Weitere verworfene Erweiterungen

Ein Trajektorienzweig erzielte auf der bekannten offiziellen VALID 75,6697 % gegenüber 77,8711 % für seine Punktkontrolle. Diese Werte gehören nicht in die Tabelle der spielgetrennten Entwicklungsfolds.

Ein kontrollierter Ballflag-Vergleich erreichte intern 75,9808 % mit echten Qualitätsflags gegenüber 76,3991 % mit konstanten Zusatzkanälen. Quellflags enthalten Klasseninformation, lieferten in diesem Versuch aber keinen Zusatznutzen.

Der G09-Zweikampfzweig ergänzte 2.272 Parameter: nach Ballnähe gewichtete Teamrepräsentationen, Ballrepräsentation, geometrische Skalarmerkmale und eine kleine zeitliche Faltung. Seine frische Originalkontrolle reproduzierte alle historischen E01-Klassenentscheidungen. Die BA sank um 0,3539 Prozentpunkte, TACKLE-Recall um 3,6029 Punkte. Auch die neue feste Paarvariante verlor gegen G04: 78,1750 vs. 78,4834 %. Das ist ein negativer Modellvergleich nach bestandenen technischen Kontrollen.

## Was die Trackingdiagnose zeigt

Eine vorab gewählte, nach Spielen und Klassen geschichtete Kohorte mit 847 bekannten TRAIN-Clips wurde zur Diagnose verwendet. In dieser Kohorte liegt der Ereignisanker bei Bild 9. Die bestehenden Modelle reagieren bereits in Ankernähe; eine allgemeine Zeitblindheit wurde nicht belegt.

Ein Wechsel der ballnächsten Mannschaft ist kein gemessener Ballbesitzwechsel. Mit einer vorab festen 2-m-Konvention für zusätzliche Ballnähe und Gegnerdruck trat das Muster in 2 von 90 PASS-, 16 von 90 TACKLE- und 18 von 90 SHOT-Clips auf. Unbekannte Fälle wurden separat geführt. Das Signal überschneidet sich mit anderen Zielklassen und deckt nur einen Teil der TACKLE ab. Daraus wurde weder eine harte Entscheidungsregel noch ein neues Modell übernommen.

## Wettbewerb und Auswahl-VALID

Die finale Abgabe verwendete SUM/Seed 42/Epoche 65 und MEAN/Seed 42/Epoche 37. Beide Modelle wurden auf allen 45 TRAIN-Spielen trainiert und mit den neun bekannten VALID-Spielen ausgewählt.

| Auswertung | SUM | MEAN | Feste Mischung |
| --- | ---: | ---: | ---: |
| Bekannte Auswahl-VALID, BA | 77,6044 % | 76,8540 % | 76,6248 % |

Der Rückgang der Mischung auf diesen Auswahldaten wurde dokumentiert. Die Gewichte wurden nicht nachträglich angepasst. Die spätere Codabench-Abgabe 1033011 erreichte am 4. November 2026 **78,9445 % BA**, 57,2177 % Macro-F1 und 76,3094 % Accuracy. Dieser Plattformwert ist vom internen Entwicklungsvergleich und der Auswahl-VALID getrennt zu betrachten.

| Klasse | Codabench-Recall |
| --- | ---: |
| PASS | 78,2662 % |
| TACKLE | 51,3018 % |
| OUT | 91,8552 % |
| HEADER | 75,4325 % |
| THROW IN | 85,9694 % |
| CROSS | 88,7608 % |
| FREE KICK | 88,2353 % |
| SHOT | 77,9570 % |
| GOAL | 76,6667 % |
| HIGH PASS | 75,0000 % |

Balanced Accuracy mittelt diese zehn Recalls gleichgewichtet. Im TRAIN gibt es 40.745 PASS-, aber nur 135 GOAL- und 64 HIGH-PASS-Clips. Wenige Treffer seltener Klassen können deshalb die Gesamtmetrik merklich verändern.

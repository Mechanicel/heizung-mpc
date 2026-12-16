# Oberfläche: Bestand und Vorschlag je Zeile

Erfasst sind alle Anzeigen, Kurven, Kennzahlen und Bedienelemente der bisherigen Seiten (Stand
Commit `edac5b2`). Der Nutzer hat am 16.12.2026 über jede Zeile entschieden.

- **vorne**: in der Hauptansicht des Bereichs
- **Details**: aufklappbar, zuschaltbar oder beim Ablesen
- **weg**: entfällt
- **✔** am Zeilenende: in der neuen Oberfläche (`/neu`) vorhanden

Neue Bereiche: **Jetzt**, **Räume**, **Modell**, **Betrieb**, in der Labor-Instanz dazu **Labor**.

**Seitenaufrufe:** Sie werden nirgends protokolliert. Der Code enthält kein Zugriffsprotokoll, und
im Protokoll des Oberflächen-Dienstes steht keine einzige Anfrage. Die Einteilung stützt sich also
nicht auf gemessene Nutzung.

## 1 Übersicht

| Nr. | Anzeige oder Bedienung | Vorschlag | Begründung | Ort |
|---|---|---|---|---|
| Ü1 | Warnung „Täglicher Lauf“: Schritt fehlgeschlagen, hängt oder Abruf zu alt | vorne (fest) | Ohne den Lauf veraltet das Modell unbemerkt. | Jetzt, Störung ✔ |
| Ü2 | Warnung „Nachtraining“: Modell nicht aktiviert oder Größe gesprungen | vorne (fest) | Ein Sprung kann das Verhalten des Reglers sofort ändern. | Jetzt, Störung ✔ |
| Ü3 | Datenstand mit Alter | vorne | Eine Zeile zeigt, ob alles darunter aktuell ist. „Der Regler läuft“ folgt dagegen aus seiner letzten Entscheidung. | Jetzt ✔ |
| Ü4 | Knopf „Daten aktualisieren“ | weg | Der Regler holt jede Minute neue Daten, den Rest macht der nächtliche Lauf; die Seite bleibt damit rein lesend. | – |
| Ü5 | Protokollfenster während der Aktualisierung | weg | Entfällt mit Ü4. | – |
| Ü6 | Schalter „Live aus Home Assistant“ | weg | Der letzte Takt des Reglers ist höchstens eine Minute alt; ein zweiter Abruf hat schon einmal zur Sperre der Adresse geführt. | – |
| Ü7 | Live-Werte je Raum (Temperatur, Soll, Ventil, Modus) | weg | Entfällt mit Ü6, dieselben Werte kommen aus dem Takt. | – |
| Ü8 | Fehlertext, wenn der Live-Abruf scheitert | weg | Entfällt mit Ü6. | – |
| Ü9 | Temperatur je Raum | vorne | Die wichtigste Zahl der Seite. | Jetzt ✔ |
| Ü10 | Soll je Raum, bei offenem Fenster „Thermostat aus“ | vorne | Ohne Soll ist die Temperatur nicht zu beurteilen. | Jetzt ✔ |
| Ü11 | Ventil in Prozent und „heizt“ | vorne | Zeigt, ob gerade geheizt wird. | Jetzt ✔ |
| Ü12 | „Fenster offen“ je Raum | vorne | Erklärt, warum nicht geheizt wird. | Jetzt ✔ |
| Ü13 | Luftfeuchte je Raum | Details | Nur daran sieht man, ob „Kochen erkannt“ stimmt. | Räume, weitere Kurven ✔ |
| Ü14 | Modellstruktur und Datum je Raum („Modell LHWTs vom …“) | Details | Das Kürzel hilft nur bei der Fehlersuche, das Datum gehört zum Modell. | Modell ✔ |
| Ü15 | „Fühler ohne Lebenszeichen“ | vorne (fest) | Nach 180 min gibt der Regler den Raum zurück. | Jetzt, Störung ✔ |
| Ü16 | Tabelle „Letzte Läufe“ | Details | Vorne reichen Fehler und das Ergebnis des Nachtrainings. | Betrieb ✔ |
| Ü17 | Navigation oben | weg | Wird durch vier Bereiche ersetzt: Leiste unten am Handy, am Rand am PC. | alle |
| Ü18 | Link „Abmelden“ | Details | Selten gebraucht. | Betrieb ✔ |

## 2 Tag ansehen

| Nr. | Anzeige oder Bedienung | Vorschlag | Begründung | Ort |
|---|---|---|---|---|
| T1 | Auswahl Raum | vorne | Grundbedienung. | Räume ✔ |
| T2 | Auswahl Datum mit Feld und Pfeilen | vorne | Weg zu jedem früheren Tag. | Räume ✔ |
| T3 | Hinweis „Daten vom … bis …“ | weg | Das Datumsfeld lässt nur Tage mit Daten zu. | – |
| T4 | Hinweis zum Zoomen mit der Maus | weg | Zoomen muss ohne Anleitung gehen. | – |
| T5 | Kurve Fühler | vorne (fest) | Kern des Verlaufs. | Räume ✔ |
| T6 | Kurve Soll | vorne (fest) | Bezug für den Fühler, gestrichelt. | Räume ✔ |
| T7 | Kurve „an Thermostat gesendet“ | Details | Nur zur Fehlersuche am Thermostat. | Räume, weitere Kurven ✔ |
| T8 | Band „Fenster offen“ | vorne (fest) | Erklärt Temperaturstürze, als rote Spanne. | Räume ✔ |
| T9 | Band „nach Lüften (30 min)“ | Details | Beim Überfahren als Text; als Fläche macht es das Diagramm unruhig. | Räume, Ablesen ✔ |
| T10 | Band „Lüften vermutet“ | vorne (fest) | Wohn- und Arbeitszimmer haben keinen eigenen Kontakt; als hellere rote Spanne mit eigenem Text. | Räume ✔ |
| T11 | Band „Kochen“ | vorne | Nur Küche; erklärt Anstiege ohne Puls und die Ausnahme beim Überschwingen. | Räume ✔ |
| T12 | Band „Thermostat aus“ | Details | Deckt sich fast immer mit dem offenen Fenster. | Räume, Ablesen ✔ |
| T13 | Band „Ausschluss“ | Details | Betrifft nur das Training. | Räume, Ablesen ✔ |
| T14 | Band „nicht im Fit“ | Details | Betrifft nur das Training. | Räume, Ablesen ✔ |
| T15 | Kurve Ventil in Prozent | vorne (fest) | Zeigt jeden Puls mit Öffnung und Dauer, eigenes Diagramm. | Räume ✔ |
| T16 | Fläche „Thermostat heizt“ | vorne (fest) | Offenes Ventil ohne Heizen bedeutet keine Wärme. | Räume ✔ |
| T17 | Kurve „Restwärme (Blueprint)“ | weg | Größe des alten Reglers, für das Modell ohne Bedeutung. | – |
| T18 | Kurve Außentemperatur | Details | Erklärt Verluste über den Tag, im Alltag selten nötig; eigenes Diagramm. | Räume, weitere Kurven ✔ |
| T19 | Kurve „Sonne ×100“ | Details | Hilft bei Anstiegen ohne Puls im Wohnzimmer. | Räume, weitere Kurven ✔ |
| T20 | Legende mit Ein- und Ausblenden | weg | Feste, direkt beschriftete Kurven; Zusätzliches hat eigene Schalter. | – |
| T21 | Werkzeugleiste von Plotly | weg | Vom Nutzer gewünscht; Zoomen und Ablesen direkt im Diagramm. | – |
| T22 | Ablesen aller Werte beim Überfahren | vorne | Fadenkreuz mit allen Werten, am Handy mit dem Finger. | Räume ✔ |

## 3 Vorhersage

| Nr. | Anzeige oder Bedienung | Vorschlag | Begründung | Ort |
|---|---|---|---|---|
| V1 | Auswahl Raum, Datum und Uhrzeit | vorne (fest) | Der Zeitpunkt wird in der Zeitleiste verschoben; Datum und Uhrzeit bleiben zusätzlich als Felder. | Räume ✔ |
| V2 | Knöpfe −1 h, −10 min, +10 min, +1 h | Details | Zusätzlich zum Verschieben, dazu ± 1 Tag; die Pfeiltasten gehen in 1-min-Schritten. | Räume ✔ |
| V3 | Hinweis „Daten vom … bis …“ | weg | Wie T3. | – |
| V4 | Schalter „Puls simulieren“ | vorne (fest) | Heißt künftig „Puls durchrechnen“. | Räume ✔ |
| V5 | Felder Öffnung und Dauer | vorne (fest) | Dauer auf die Sekunde genau, dazu Tasten in 5-s-Schritten wie im Planer. | Räume ✔ |
| V6 | Erklärtext über der Kurve | Details | Einmal lesen reicht. | Räume ✔ |
| V7 | Zeile „Situation“ (ruhig oder Änderung, Merkmale, außerhalb des Fits) | Details | Bestimmt die Breite des Bandes, für das Lesen der Kurve nicht nötig. | Räume ✔ |
| V8 | Hinweis „Daten reichen bis …“ mit den Annahmen danach | Details | In der Kurve reicht „ohne weiteren Puls“, die übrigen Annahmen stehen dahinter. | Räume ✔ |
| V9 | Text zum simulierten Puls (Spitze, Zeitpunkt, Totbereich, Nachtpause) | vorne (fest) | Wird zum Urteil nach der Regel des Planers. | Räume ✔ |
| V10 | Kurve Fühler vor und nach dem Zeitpunkt | vorne (fest) | Der Vergleich mit dem tatsächlichen Verlauf. | Räume ✔ |
| V11 | Kurve Soll | vorne (fest) | Wie T6. | Räume ✔ |
| V12 | Kurve Modell | vorne (fest) | Die Vorhersage. | Räume ✔ |
| V13 | Band 95 % | vorne (fest) | Mit Beschriftung „95 %“ am Band. | Räume ✔ |
| V14 | Kurve und Band mit simuliertem Puls | vorne (fest) | Ersetzt beim Durchrechnen die normale Vorhersage, die ohne Puls bleibt dünn stehen. | Räume ✔ |
| V15 | Kurve Blueprint | Details | Für die Bewertung wichtig, im einzelnen Verlauf lenkt sie ab. | Räume, Schalter „Vergleich“ ✔ |
| V16 | Kurve „bleibt wie jetzt“ | Details | Wie V15. | Räume, Schalter „Vergleich“ ✔ |
| V17 | Ventil, simuliertes Ventil und „heizt“ unter der Kurve | vorne (fest) | Eine gemeinsame Zeitleiste mit T15 und T16. | Räume ✔ |
| V18 | Graue Fläche hinter dem Datenende | weg | Die Linie „jetzt“ sagt dasselbe. | – |
| V19 | Tabelle nach 30 und 60 min: tatsächlich, Modell ± | Details | Genaue Zahlen zur Kurve. | Räume ✔ |
| V20 | Dieselbe Tabelle: Blueprint, „bleibt“ und ihre Abweichungen | Details | Nur zum Vergleich der Verfahren. | Räume ✔ |
| V21 | Spalte „Modell mit simuliertem Puls“ | Details | Das Urteil nennt die wichtigen Werte schon. | Räume ✔ |

## 4 Regler

| Nr. | Anzeige oder Bedienung | Vorschlag | Begründung | Ort |
|---|---|---|---|---|
| R1 | Erklärung oben (Schalter, Abbruch-Kriterien) | Details | Nachschlagen, wenn ein Raum zurückgegeben wurde. | Räume ✔ |
| R2 | „ACHTUNG: Raum seit … min nicht gelesen“ | vorne (fest) | Zeigt, dass der Dienst steht. | Jetzt, Störung ✔ |
| R3 | „ACHTUNG: Lebenszeichen nicht gedrückt“ | vorne (fest) | Der Wächter gibt nach 5 min alle Räume zurück. | Jetzt, Störung ✔ |
| R4 | Wer steuert (Modell oder Blueprint) | vorne (fest) | Grundlage für jede Deutung. | Jetzt, Räume ✔ |
| R5 | Schalterzustand und seit wann | Details | Wer steuert, steht vorne; der Zeitpunkt ist eine Nachfrage. | Räume ✔ |
| R6 | Zeitpunkt, zu dem der Dienst gelesen hat | vorne | Als „Stand vor … s“, nur einmal je Seite. | Jetzt ✔ |
| R7 | Letzte Entscheidung mit Grund | vorne (fest) | Beantwortet „warum heizt er nicht?“. | Jetzt, Räume ✔ |
| R8 | Fühler und Soll | vorne | Wie Ü9 und Ü10. | Jetzt, Räume ✔ |
| R9 | „vom Modell geschätzt … °C“ | Details | Zwischen zwei Fühlerstufen nützlich, aber leicht mit der Messung zu verwechseln; mit Zeitstempel und Modellnummer. | Räume, genaue Zahlen ✔ |
| R10 | Höchster und tiefster Wert der nächsten 90 min | weg | Die Kurve zeigt beides. | – |
| R11 | Puls läuft, nächster Puls frühestens | vorne (fest) | Sagt, wann wieder etwas passieren kann. | Räume ✔ |
| R12 | Ventil in Prozent und Meldung des Thermostats | vorne | Wie Ü11; weichen beide voneinander ab, steht es als Text dabei. | Räume ✔ |
| R13 | Hinweis „geplant mit vorhandenen Daten“ | Details | Harmlos, solange die Daten höchstens 4 min alt sind. | Räume ✔ |
| R14 | Letzter Puls: Öffnung, Dauer, Temperatur und Soll beim Start | vorne (fest) | Bezug für R15. | Räume ✔ |
| R15 | Letzter Puls: erwartete Spitze, obere Grenze, gemessen höchstens | vorne (fest) | Zeigt auf einen Blick, ob das Modell getroffen hat. | Räume ✔ |
| R16 | Probe-Pulse (geplant, während der Blueprint steuert) | Details | Nur beim Vergleich interessant, deutlich als „nicht gesendet“. | Räume ✔ |
| R17 | Letzte Rückschaltung mit Zeit und Grund | vorne (fest) | Offene Rückschaltungen sind eine Störung, ältere stehen in den Details. | Jetzt, Störung ✔ |
| R18 | Zähler von heute: Pulse | vorne | Eine Zahl neben „% am Soll“. | Räume ✔ |
| R19 | Zähler von heute: Probe-Pulse, Fehler, Rückschaltungen | Details | Fehler und Rückschaltungen melden sich schon als Störung. | Räume ✔ |
| R20 | Zähler von heute: Takte ohne Puls je Grund | Details | Gut, um ein Muster zu finden. | Räume ✔ |
| R21 | Diagramm „Vorhersage gegen Fühler“ zum letzten Puls | weg | Dieselbe Ansicht entsteht in der Zeitleiste, wenn der Zeitpunkt auf dem Puls steht. | Räume |
| R22 | Erneuert sich alle 30 s | vorne | Bleibt so, ohne dass die Seite springt. | Jetzt, Räume ✔ |

## 5 Bewertung

| Nr. | Anzeige oder Bedienung | Vorschlag | Begründung | Ort |
|---|---|---|---|---|
| B1 | Auswahl der Startzeitpunkte (realistisch, bekannte Eingänge) | Details | Für den Betrieb zählt „realistisch“, das ist der Standard. | Modell, Filter ✔ |
| B2 | Auswahl Horizont (30, 60, 120 min) | Details | Die Kriterien gelten für 60 min. | Modell, Filter ✔ |
| B3 | Auswahl Situationen | Details | Standard „mit Änderung“, daran wird entschieden. | Modell, Filter ✔ |
| B4 | Auswahl Zeiträume | Details | Standard „alle Testtage“. | Modell, Filter ✔ |
| B5 | Erklärung der vier Kriterien | vorne (fest) | Als Zeilen mit „ja“ und „nein“ statt als Fließtext, mit beiden Schwellen bei ④. | Modell ✔ |
| B6 | Diagramm: ±0,2-Quote je Testtag | Details | Zeigt einen Trend, die Kriterien beantworten die Hauptfrage. | Modell ✔ |
| B7 | Linien „bleibt“ und Blueprint im Diagramm | Details | Gehören zu B6. | Modell ✔ |
| B8 | Anzahl n | vorne (fest) | Ohne n ist keine Quote zu beurteilen. | Modell ✔ |
| B9 | ±0,2-Quote des Modells | vorne (fest) | Kriterium ①. | Modell ✔ |
| B10 | Mittlere Abweichung des Modells | vorne (fest) | Grundlage für Kriterium ④. | Modell ✔ |
| B11 | Intervall trifft | vorne (fest) | Kriterium ②. | Modell ✔ |
| B12 | Breite des Intervalls | vorne (fest) | Kriterium ③, beschriftet mit „95 %“. | Modell ✔ |
| B13 | Vergleich „bleibt wie jetzt“ | vorne (fest) | Kriterium ④. | Modell ✔ |
| B14 | Vergleich Blueprint | vorne (fest) | Kriterium ④. | Modell ✔ |
| B15 | Zeile „alle Räume“ | Details | Verdeckt, welcher Raum schlecht ist. | Modell ✔ |
| B16 | Eine Zeile je Testtag | Details | Nur zur Suche nach Ausreißern. | Modell ✔ |

## 6 Modell

| Nr. | Anzeige oder Bedienung | Vorschlag | Begründung | Ort |
|---|---|---|---|---|
| M1 | Umschalter Endmodell / ML-Schätzung | Details | Nur das Endmodell steuert. | Modell ✔ |
| M2 | Umschalter Aktives Modell / Versuch (nur Labor) | weg | Versuche gibt es in Prod nicht; im Labor zeigt sie der Bereich „Labor“ (Kandidaten). | – |
| M3 | Schalter „Änderung zum vorherigen Modell“ | vorne (fest) | Immer sichtbar statt schaltbar, größte Änderungen zuerst. | Modell ✔ |
| M4 | Nummern der aktiven Modelle | Details | Nur zum Nachschlagen im Protokoll. | Modell ✔ |
| M5 | Parameter am Rand ihres Bereichs (gelb) | vorne (fest) | Hinweis auf etwas, das das Modell nicht kennt; mit Text statt nur Farbe. | Modell ✔ |
| M6 | Werte außerhalb der Erwartung (rot) | vorne | Gehört neben M5, mit Text. | Modell ✔ |
| M7 | Anzahl der Parameter am Rand | weg | M5 zählt sie schon auf. | – |
| M8 | Heizkörper: Ladezeit bei 100 % und 30 %, Abkühlzeit, Wärmekapazität, Totzeit | Details | Vollständige Tabelle; vorne nur, was sich geändert hat oder auffällt. | Modell ✔ |
| M9 | Verluste: Verlustzeit Luft → außen, Wand → außen, direkter Verlust | Details | Wie M8. | Modell ✔ |
| M10 | Verlust bei 17 °C ohne Zusatzwärme | Details | Eigene Zeile mit Bedingung (außen 0 °C, ohne Steigleitung, Nachbarn, Sonne). | Modell ✔ |
| M11 | Wärmebedarf bei 17 °C, Hausheizung an | Details | Eigene Zeile: M10 minus Steigleitung, Nachbarn und Fremdwärme. | Modell ✔ |
| M12 | Wärmebedarf bei 17 °C in der Nachtpause | Details | Eigene Zeile, nicht mit M11 vermischen. | Modell ✔ |
| M13 | Abkühlrate am Fühler, erste Stunde | vorne | Die einzige der vier Größen, die man mit Messungen vergleichen kann. | Modell ✔ |
| M14 | Abkühlrate am Fühler, zweite bis vierte Stunde | Details | Ergänzt M13. | Modell ✔ |
| M15 | Wände: Kopplungszeit, Massenverhältnis, Einschwingzeit | Details | Wie M8. | Modell ✔ |
| M16 | Fremdwärme: Steigleitung, Nachbarn, Sonne, Sonnenstunden | Details | Wie M8. | Modell ✔ |
| M17 | Ventil: Kennlinie γ, Totbereich | Details | Der Totbereich steht zusätzlich beim Durchrechnen, wenn er den Puls verhindert. | Modell ✔ |
| M18 | Fühler-Versatz | Details | Wie M8. | Modell ✔ |
| M19 | Filter-Stellgrößen (Rauschen Heizkörper, Luft, Wände) | Details | Keine Physik; springen sie beim Nachtraining, meldet es Ü2. | Modell ✔ |
| M20 | Intervall-Faktoren ruhig und mit Änderung | Details | Nur für die Breite des Bandes. | Modell ✔ |
| M21 | Hausheizung: Beginn und Ende der Pause, Abkling- und Anlaufzeit | Details | Gemeinsam für alle Räume, ändert sich nachts nicht. | Modell ✔ |
| M22 | Unsicherheit ± je Wert | Details | Immer mit „1σ“ beschriftet. | Modell ✔ |
| M23 | Spalten „Erlaubter Bereich“ und „Erwartung“ | Details | Als kleiner Balken neben dem Wert. | Modell ✔ |
| M24 | Definition beim Überfahren eines Namens | Details | Öffnet sich beim Antippen, damit es auch am Handy geht. | Modell ✔ |
| M25 | Legende der Farben | weg | Texte stehen direkt am Wert. | – |
| M26 | „Alle Parameter roh“ (JSON) | weg | Steht in der Datenbank. | – |
| M27 | Kurve „Tagesgang der Hausheizung“ | Details | Ändert sich nur bei einer neuen Schätzung. | Modell ✔ |
| M28 | „Modellbau: Stufen und Tests“ | weg | Protokoll vom Anfang Dezember, steht im Bericht. | – |

## 7 Deploy

| Nr. | Anzeige oder Bedienung | Vorschlag | Begründung | Ort |
|---|---|---|---|---|
| D1 | Letzter Deploy: Zeit, Commit, Ergebnis | vorne | Eine Zeile; ein Fehler erscheint zusätzlich als Störung. | Betrieb ✔ |
| D2 | Tabelle mit den letzten 60 Einträgen | Details | Nur bei Problemen. | Betrieb ✔ |

## 8 Neu, bisher nirgends in der Oberfläche

| Nr. | Anzeige oder Bedienung | Vorschlag | Begründung | Ort |
|---|---|---|---|---|
| N1 | Ein Satz zur Lage aller Räume | vorne (fest) | Beantwortet die Hauptfrage ohne Suchen. | Jetzt ✔ |
| N2 | Band „wer hat gesteuert“ in der Zeitleiste | vorne (fest) | Die Daten gibt es seit dem 09.12. im Minutenraster. | Räume ✔ |
| N3 | „% am Soll“ für heute | vorne | Nach der Definition unten, aus `bewertung/regelguete.py`. | Räume ✔ |
| N4 | Urteil „würde der Planer diesen Puls senden?“ mit Grund | vorne (fest) | Nutzt dieselbe Funktion wie der Planer. | Räume ✔ |
| N5 | Ergebnis des Nachtrainings je Raum (Vortag neu gegen bisher) | vorne (fest) | Steht heute nur in der Meldung des Laufs. | Betrieb ✔ |
| N6 | Hinweise „Steigt ohne Puls“ und Ausnahme Kochen | Details | Keine Rückschaltung; der Hinweis kommt schon als Push. | Räume ✔ |
| N7 | Versuchsarm („voll“ oder „teil“) beim letzten Puls | Details | Nur bis zum 21.12. von Bedeutung. | Räume ✔ |
| N8 | Aussehen: automatisch, hell, dunkel | Details | Selten geändert. | Betrieb ✔ |

## 9 Seiten nur im Labor und Anmeldung

| Nr. | Anzeige oder Bedienung | Vorschlag | Begründung | Ort |
|---|---|---|---|---|
| L1 | Identifizierbarkeit (Profile, Residuen) | weg aus Prod | Im Labor im eigenen Bereich „Labor“ derselben Oberfläche. | Labor ✔ |
| L2 | Störfaktor | weg aus Prod | Im Labor im eigenen Bereich „Labor“ derselben Oberfläche. Die Reihe enthält persönliche Daten. | Labor ✔ |
| L3 | Kandidaten | weg aus Prod | Im Labor im eigenen Bereich „Labor“ derselben Oberfläche. | Labor ✔ |
| L4 | Berichte | weg aus Prod | Im Labor im eigenen Bereich „Labor“ derselben Oberfläche. | Labor ✔ |
| L5 | Anmeldung mit Passwort | vorne | Bleibt, Feld mit `autocomplete="current-password"`. | – ✔ |
| L6 | Passwort beim ersten Start festlegen | vorne | Bleibt, erscheint nur ohne Passwort. | – ✔ |

## Eine Definition für alle Seiten

Grundlage ist die vorhandene Regelgüte (`bewertung/regelguete.zustand`), es kommt keine zweite dazu.

| Begriff | Bedeutung |
|---|---|
| **passt** | Der Fühler liegt höchstens 0,1 K neben dem Soll, meldet also die Stufe des Solls. |
| **0,2 K über Soll**, **0,2 K unter Soll** | Der Fühler liegt mehr als 0,1 K daneben. Neutral, immer mit Betrag. |
| **heizt auf**, **kühlt ab** | Zusatz, solange der Raum das aktuelle Soll noch nicht erreicht hat. |
| **zu warm**, **zu kalt** | Nur wenn der Regler einen Raum deshalb zurückgibt (`regler/abbruch.py`), also als Störung. |
| **% am Soll** | Anteil der Minuten mit „passt“ an der Haltezeit. Sie beginnt, sobald das Soll erreicht ist. Offenes Fenster, vermutetes Lüften und 30 min danach zählen nicht. Daneben „unter Soll“ und „über Soll“. |

## Störungen und wann sie verschwinden

| Störung | verschwindet |
|---|---|
| Regler entscheidet nicht mehr (5 min ohne Entscheidung, wie der Wächter in HA) | mit der nächsten Entscheidung |
| Lebenszeichen kommt nicht an | mit dem nächsten gedrückten Lebenszeichen |
| Raum nicht gerechnet (Fehler in der letzten Runde) | mit der nächsten Runde ohne Fehler |
| Raum zurückgegeben | sobald das Modell den Raum wieder steuert |
| Raumfühler stumm (180 min) | sobald er wieder meldet |
| Nächtlicher Lauf gescheitert, hängt oder Abruf zu alt | mit dem nächsten Lauf |
| Nachtraining: Größe gesprungen oder Modell nicht aktiviert | mit dem nächsten Nachtraining |
| Deploy gescheitert | mit dem nächsten Deploy |

Jede Störung folgt allein aus dem Stand der Daten; nichts wird gemerkt oder weggeklickt.

## Urteil beim Durchrechnen

Es folgt allein dem Planer (`regler.planer.beurteile`, dieselbe Rechnung wie `plane`). Ein Puls
würde gesendet, wenn alles zutrifft:

1. Nichts sperrt: Fenster zu, Ventil zu, Fühler unter Soll + 0,2 K, keine Nachtpause, kein Warten
   auf die Spitze des letzten Pulses.
2. Die Öffnung liegt mindestens 5 Punkte über dem Totbereich, die Dauer zwischen 40 und 1800 s.
3. Die obere Grenze der Vorhersage (80 %) bleibt bis Soll + 0,3 K.
4. Über seinen Zyklus ist der Puls günstiger als Nichtstun.
5. Kein anderer Puls ist günstiger. Sonst nennt das Urteil den, den der Planer nähme.

## Beschriftung der Unsicherheiten

| Wo | Was |
|---|---|
| Band der Vorhersage, ± in der Tabelle, Breite in der Bewertung | 95 % |
| „obere Grenze“ beim Puls | 80 % der Fälle liegen darunter, Maß des Planers |
| ± an Modellparametern | 1σ, nur wenn der Wert aus der ML-Schätzung stammt |

## Nebenbei geprüft: „vom Modell geschätzt – °C“

Der Filterzustand fehlt nicht, und es ist auch kein reiner Anzeigefehler: Der Dienst rechnet in
diesen Runden nichts. Solange ein Puls läuft oder der Raum auf die vorhergesagte Spitze wartet,
kehrt `regler/dienst.py` (`_raum`) zurück, bevor `plane` aufgerufen wird. Schätzung und 90-min-Spanne
entstehen aber erst dort, und der Takt wird jede Runde neu angelegt. Nach Ablauf der Wartezeit
stehen die Werte wieder da (am 16.12. um 15:11 Uhr an allen vier Räumen gesehen). Die Regelung ist
davon nicht betroffen.

In der neuen Oberfläche kommt die Schätzung aus demselben Filter mit demselben aktiven Modell wie im
Regler (`regler.planer.Rechnung`) und trägt Uhrzeit und Modellnummer. Der Dienst bleibt unverändert.

## Beim Erfassen aufgefallen, inzwischen behoben

- Im Kopftext von `regler/planer.py` stand noch die Grenze „Soll + 0,1 K“; gerechnet wird seit dem
  10.12. mit 0,3 K.
- `regelguete.py` verglich mit genau 0,1 K. Bei halben Soll-Graden entschied dann die Rundung des
  Rechners; jetzt gilt eine winzige Toleranz, mit Test.
- „Änderung zum vorherigen Modell“ verglich auch mit Modellen, die nie aktiv waren (Versuche, beim
  Nachtraining abgelehnte).
- Die Küche hatte im alten Code zwei Farben. Die neuen Farben stehen einmal in `ui/neu/stil.css`.

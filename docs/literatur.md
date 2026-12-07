# Literatur

Quellen, nach denen das Raummodell aufgebaut und geprüft wird. Zu jeder Quelle steht, was
wir daraus übernehmen. Die Angaben stammen aus der Projektplanung; Titel und DOIs sind nicht automatisch
geprüft, die Zusammenfassungen geben an, was wir übernehmen, nicht den vollen Inhalt der Arbeit.

## Modellaufbau und Statistik

**Bacher & Madsen (2011)**, Energy and Buildings, doi:10.1016/j.enbuild.2011.02.005.
Wir übernehmen die Vorwärtsauswahl: mit dem einfachsten Modell beginnen, jede Erweiterung um
einen Baustein fitten und mit dem Likelihood-Quotienten-Test gegen das aktuelle Modell prüfen.
Dazu die Residuenanalyse (Autokorrelation und kumuliertes Periodogramm der Ein-Schritt-
Residuen) als Kriterium, ob eine Struktur reicht, und den Hinweis, dass eine geeignete
Anregung (z. B. pseudozufällige Folgen, PRBS) die Parameter erst bestimmbar macht.

**Lin, Middelkoop & Barooah (2012)**, CDC 2012, doi:10.1109/cdc.2012.6425958
(Titel bitte am Original prüfen).
Wir übernehmen die Warnung, dass Daten aus dem Regelkreis falsche Parameter verbergen können:
Der Regler hält die Temperatur fast konstant, deshalb fehlt die Anregung, die Verlust und
Heizleistung trennt. Folge für uns: Identifizierbarkeit prüfen und ggf. gezielt anregen.

**De Coninck et al. (2016)**, Journal of Building Performance Simulation,
doi:10.1080/19401493.2015.1046933 (Titel bitte am Original prüfen).
Wir übernehmen: Ein Fit gilt nur, wenn keine Parameter an ihren Grenzen liegen (Grenzwerte
sind eine Warnung, kein Ergebnis), und das Modell wird am Simulationsfehler auf
Kreuzvalidierungsdaten bewertet, nicht auf den Trainingsdaten.

**Brastein et al. (2020)**, Energy and Buildings, doi:10.1016/j.enbuild.2020.110236
(Titel bitte am Original prüfen).
Wir übernehmen die Profil-Likelihood: einen Parameter festhalten, den Rest neu optimieren und
die Kurve auswerten. Damit trennen wir strukturell nicht identifizierbare (flache Kurve) von
praktisch nicht identifizierbaren Parametern (einseitig offen) und setzen Vorwissen als Priors.

**Arroyo, Spiessens & Helsen (2020)**, Journal of Building Performance Simulation,
doi:10.1080/19401493.2020.1770861 (Titel bitte am Original prüfen).
Wir übernehmen für Mehrzonen: Zonen zuerst einzeln mit den Temperaturen der Nachbarzonen als
Eingang schätzen, danach gemeinsam nachschätzen. Mehrere Startpunkte (Latin Hypercube, etwa
20), die Luftkapazität aus dem Raumvolumen ableiten und genug Anregungstage vorsehen
(eine Woche statt weniger Tage).

## Heizkörper, Ventil, Anregung

**Thilker et al. (2021)**, Energy and Buildings, doi:10.1016/j.enbuild.2021.111457
(Titel und Autorenliste bitte am Original prüfen).
Wir übernehmen das Ventil als glatte Sigmoid-Kennlinie statt einer harten Schwelle und die
schrittweise Schätzung. Außerdem: Sonne war dort nicht signifikant, deshalb wird sie bei uns
nicht je Raum, sondern über einen gemeinsamen Faktor geschätzt. Anders als dort kennen wir die
tatsächliche Ventilstellung und nehmen sie statt (Soll − Ist) als Eingang.

**Knudsen, Fiorentini & Petersen (2024)**, Journal of Building Engineering,
doi:10.1016/j.jobe.2024.110694 (Titel bitte am Original prüfen).
Wir übernehmen die nichtlineare Wärmeabgabe des Heizkörpers mit Exponent n im Bereich
1,1–1,4 (bei uns fest 1,3, nicht geschätzt) und pseudozufällige Sollwert-Folgen als
Anregung. Dort werden Rohroberflächenfühler genutzt, um Vorlauf gemessen statt geschätzt
zu bekommen.

## Messungen ohne Meldung

**Shi, Chen & Shi (2015)**, IEEE Transactions on Automatic Control,
doi:10.1109/tac.2014.2370472 (Titel bitte am Original prüfen).
Wir übernehmen den Gedanken der ereignisbasierten Kalman-Schätzung: Der Fühler meldet nur bei
Änderung, also trägt auch das Ausbleiben einer Meldung Information (die Temperatur liegt
noch im Band um den letzten Wert). Unser Filter nutzt dafür die schwache „noch in der Stufe“-
Messung; ob eine strengere Variante nötig ist, prüft der Bericht.

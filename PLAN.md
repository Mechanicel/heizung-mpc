# Plan

Jeder Schritt endet mit einem Ergebnis, das der Nutzer ansehen kann. Nach jedem Schritt kurz berichten und auf sein OK warten, bevor der nächste beginnt. Schritte 6 und 7 nur nach ausdrücklicher Freigabe.

## 0. Einrichten
- Python-Projekt anlegen (Vorschlag: `uv`, Python 3.12, Paket `heizung_mpc` unter `src/`, Tests mit pytest). Virtuelle Umgebung außerhalb des Projektordners (siehe CLAUDE.md).
- `.claude/settings.json` anlegen, damit der Token nicht in den Kontext gerät (der Nutzer bestätigt die Abfrage):
  ```json
  { "permissions": { "deny": ["Read(./.env)", "Edit(./.env)"] } }
  ```
- Prüfen, ob `.env` mit `HA_URL` und `HA_TOKEN` vorhanden ist (Inhalt nicht anzeigen); kurzer Verbindungstest gegen `GET /api/` (Antwort „API running.“).
- `git init`, `.gitignore` prüfen (`.env`, `data/`, `privat/` müssen drinstehen), erster Commit.
- **Öffentliches GitHub-Repo** anlegen, Name ohne Wohnort oder Straße, z. B. `heizung-mpc` (bei `gh repo create` den Namen ausdrücklich angeben, nicht den Ordnernamen übernehmen): `gh repo create heizung-mpc --public --source . --push` – erst nach dem Check unten und dem OK des Nutzers.
- **Check vor jedem Push:** `git ls-files` darf nichts aus `privat/`, keine `.env` und keine Daten enthalten; die versionierten Dateien und die Commit-Nachrichten nach persönlichen Angaben durchsuchen (HA-Domain, IP-Adressen `192.168.`, Personennamen, `person.`, `notify.`, `device_tracker.`). Die konkreten Suchbegriffe stehen in `privat/KONTEXT.md`. Treffer dem Nutzer zeigen und entfernen, bevor gepusht wird.
- **Ergebnis:** Projekt läuft, öffentliches Repo ohne persönliche Daten, Verbindung zu HA steht.

## 1. Export
- Skript, das den Verlauf aller Entitäten aus `privat/reference/ENTITAETEN.md` ab 26.11.2026 tageweise holt und unverändert als Parquet nach `privat/data/raw/<datum>/` schreibt. Erneuter Lauf holt nur fehlende Tage (und den laufenden Tag neu). Die Entitätenliste im Code als Konfiguration ablegen (nur Raum-Entitäten der Heizung, Fenster, Außentemperatur, Wetter, Sonne).
- Plausibilität: Werte je Entität und Tag, größte Lücken, Einheiten.
- **Ergebnis:** vollständige Rohdaten, kurzer Bericht (Tabelle: Entität × Tag).
- **Stand 06.12.:** umgesetzt (`daten/export.py`). Arbeitsgrundlage ist inzwischen die PostgreSQL-Datenbank (Tabelle `rohwerte`, inkrementell und ohne Doppelte); das Parquet-Archiv unter `privat/data/raw/` wird optional daraus geschrieben (`daten/archiv.py`).

## 2. Aufbereiten
- Je Raum eine Tabelle im 1-Minuten-Raster: Fühler (letzter Wert + Zeit seit Meldung), Soll, Ventilöffnung, `hvac_action`, an das Thermostat gesendeter externer Wert, Fenster, Feuchte, Außentemperatur, Sonnenhöhe, Hausheizungspause, Restwärme und erwartete Nachwärme des heutigen Modells.
- Störungen markieren (Lüften, Kochen, Sonne) statt sie zu löschen; harte Ausschlüsse (CLAUDE.md) in einer Konfigurationsdatei, damit der Nutzer sie sieht und ändern kann.
- Kalibrierwechsel KU/AZ am 05.12. berücksichtigen.
- **Ergebnis:** aufbereitete Daten + Übersichtsplot je Raum und Tag, beides unter `privat/data/` (nicht committen).
- **Stand 06.12.:** umgesetzt (`daten/aufbereitung.py`, `plots.py`); das Minutenraster steht in der Tabelle `minuten` und wird inkrementell fortgeschrieben, Ausschlüsse in `privat/config/ausschluesse.toml`.

## 3. Raummodell schätzen
- Graues Modell (grey box) mit drei Wärmespeichern je Raum:
  - Heizkörper: lädt bei `hvac_action` = heating mit Ventilöffnung × (Vorlauf − Heizkörper), gibt an die Luft ab.
  - Luft (= Fühler): Wärme vom Heizkörper, Austausch mit Wänden und außen, Störgrößen.
  - Wände/Möbel: großer, träger Speicher.
- Vorlauf der Hausheizung unbekannt → mitschätzen: Nachtpause 23–4 Uhr nur als Startwert, Ende (real 03:35–04:40) und langsamen Anlauf morgens schätzen; Steigleitung (WZ und AZ, je zwei Rohre) als Zusatzterm nur dort; SZ und KU ohne Steigleitung; Nachbarwohnungen als gemeinsamer Term für alle Räume.
- Sonne als Eingang (Spalte `sonne`) mit eigenem Faktor je Raum; Lüften: nur Zeit mit offenem Fenster raus (Spalte `fit_ok`), die 30 min danach drin.
- Zustandsschätzung mit Kalman-Filter, Parameter per Maximum-Likelihood oder kleinsten Quadraten; Fühler als 0,2-K-Band behandeln.
- Training etwa 28.11.–03.12., Test auf späteren Tagen, die das Modell nicht gesehen hat.
- Plausibilität der Parameter prüfen (Heizkörper Minuten, Luft Minuten bis eine Stunde, Wände Stunden).
- WZ: Residuen 28.11.–02.12. bei Ventil 0 ansehen; wird der Raum systematisch wärmer als erklärt, den Ausschluss (Ventilstift) nach vorne verlängern.
- **Ergebnis:** Parameter je Raum mit Unsicherheit, Kurven Simulation gegen Fühler.
- **Stand 06.12.:** umgesetzt als Modellbau in Stufen (`modell/modellbau.py`): Vorwärtsauswahl L → LH → LHW → LHW+ mit LR-Test, dann Totzeit, Fühler-Richtung, Nachbarräume (geprüft, nicht übernommen), gemeinsame Hausheizung, Steigleitung je Raum, Tagesgang, Endabstimmung auf die 30/60-min-Vorhersage. Training 28.11.–05.12.; Zwischenstände und Endmodelle in der Tabelle `modelle`.

## 4. Vorhersage-Test und Entscheidung
- Für viele Zeitpunkte: aktuellen Zustand schätzen, dann 30/60/120 min vorhersagen mit den tatsächlich gefahrenen Ventilbefehlen.
- Kennzahl: Trefferquote auf die richtige 0,2-Stufe (dazu mittlerer Fehler); getrennt nach Halten, Aufheizen, nach Lüften, Nacht.
- Gleiche Rechnung für das heutige Modell (Restwärme × Faktor, Verlustkurve, Schätzung te).
- **Ergebnis:** Vergleichstabelle und klare Empfehlung: MPC lohnt sich oder nicht. Der Nutzer entscheidet.
- **Stand 06.12.:** Vorhersagetest für 30 und 60 min umgesetzt (`bewertung/`), zwei Auswahlen („bekannte Eingänge“, „realistisch“), getrennt nach Situation (ruhig, Puls, morgens, nach Lüften); jeder Tag nach dem Training kommt automatisch als Testtag dazu (`heizung-mpc bewerten`). Ergebnisse in `vorhersagen`/`bewertungen` und im Bericht unter `privat/data/modell/`.

### Rollierendes Testen (Walk-Forward) und Aktivierungsregel – festgelegt am 08.12., vor dem Rechnen
Annahmekriterium für jede Modelländerung. Die Regel wird nicht nach dem Rechnen angepasst.
- **Ablauf:** Für jeden Testtag d ab 04.12. wird mit allen bereinigten Tagen vor d trainiert (Beginn 28.11.) und auf d bewertet. Die Strukturauswahl (Stufen A bis D) bleibt die des jeweiligen Modells; je Testtag neu geschätzt werden die Parameter (ML und Nachtraining) und die Kalibrierung der Intervalle. Die Ausschlüsse (Ventil undicht, Kalibrier-Fenster, Kochen, Lüften) gelten auch an den Testtagen.
- **Kennzahlen** je Testtag und gepoolt, Auswahl „realistisch“, Horizont 60 min, getrennt nach „ruhig“ und „mit Änderung“: Quote ±0,2 K, Quote ±1 Stufe (Vorhersage auf das 0,2-K-Raster gerundet höchstens eine Stufe daneben), mittlere Abweichung, Intervall-Treffer und -Breite, Vorsprung vor „bleibt wie jetzt“. Zu jeder Zahl stehen die Auswahl und die Zahl der Startpunkte.
- **Trainingslänge:** Je Testtag wird die Zahl der Trainingstage angegeben. Testtage mit weniger als 7 Trainingstagen sind als „kurzes Training“ gekennzeichnet (Arroyo et al. 2020: 5 Tage reichten dort nicht, eine Woche schon); sie zählen im gepoolten Ergebnis mit, werden aber zusätzlich getrennt ausgewiesen.
- **Aktivierungsregel:** Gepaarter Vergleich alt gegen neu auf denselben Startpunkten aller Testtage. Kennzahl ist die Differenz der mittleren Abweichung (neu − alt) in „mit Änderung“ und in „ruhig“, je Raum. Unsicherheit per Block-Bootstrap über Halbtage (2000 Ziehungen, 90-%-Intervall). Ein neues Modell gilt als „nicht schlechter“, wenn in beiden Situationen (a) die mittlere Differenz ≤ 0 ist oder das 90-%-Intervall die 0 einschließt und (b) die obere Grenze des 90-%-Intervalls höchstens +0,02 K beträgt. Es gilt als „besser“, wenn zusätzlich in „mit Änderung“ das ganze 90-%-Intervall unter 0 liegt.
- **Aktiviert wird nur nach dem OK des Nutzers**, auch wenn die Regel erfüllt ist. Die frühere Regel (ein Testtag, feste Schwellen) entfällt.
- **Stand 07.12.:** Erster Walk-Forward (04.–06.12.): keine Variante ist in allen Räumen „nicht schlechter“, nichts wird aktiviert. Entschieden wird **je Raum** (nicht „alle vier oder keiner“), nach etwa einer Woche Betrieb der Prod-Instanz, die jeden Tag bewertet. Erster Kandidat: Küche mit Totbereich (a) (ein Wert je Raum). Variante (c) (Totbereich aus dem Leerweg) ist gestrichen. Das Profil der Hausheizung bleibt fest im Rezept (`config/aktive_modelle.toml`) und wird über Commits aktualisiert.

### Zielkennzahl – festgelegt am 07.12., vor dem Rechnen
**Regelziel des Nutzers:** Ab der Uhrzeit, zu der in Home Assistant ein höheres Soll gilt, wird geheizt (kein Vorheizen). Der Raum soll so schnell wie möglich aufs Soll kommen, nicht darüber hinausschießen und dort bleiben, ohne zu pendeln. Geheizt wird mit einer berechneten Ventilöffnung für eine berechnete Dauer, dann wird geschlossen – kein Nachstellen in Schritten (30 → 25 → 22 %), nie weniger als 10 % Öffnung, so wenige Bewegungen des Ventilmotors wie möglich. „Am Soll“ heißt: Die Fühlermeldung ist genau das Soll. Jede Meldung darüber ist Überschwingen, jede darunter „zu kalt“.

Entschieden wird in zwei Stufen, je Raum:
- **Stufe 1, Vorhersagegüte** (Bedingung für den Schattenbetrieb): Quote ±1 Stufe nach 60 min bei bekannten Ventilbefehlen, Auswahl „realistisch“, getrennt nach „ruhig“ und „mit Änderung“. Starts, bei denen bis zum Zielzeitpunkt gelüftet oder gekocht wird, zählen nicht (das kann kein Modell vorhersehen); ihr Anteil steht als eigene Zahl daneben. **Schwelle: 97 % in „mit Änderung“.** „Ruhig“ wird daneben ausgewiesen. Zusätzlich wird der Fehler der vorhergesagten Spitze nach dem Ende einer Heizphase ausgewiesen: Schnell aufheizen ohne Überschwingen heißt, das Ventil so zu schließen, dass die Nachwärme den Raum genau aufs Soll trägt.
- **Stufe 2, Regelergebnis** („lohnt sich“), im Vergleich zum heutigen Regler:
  - Anheizzeit: vom Soll-Sprung nach oben bis zur ersten Fühlermeldung am Soll.
  - Überschwingen: höchste Meldung über dem Soll nach dem Aufheizen und Zeitanteil über dem Soll, soweit er auf das eigene Heizen zurückgeht (Sonne und Kochen getrennt).
  - Halten und Pendeln: Zeitanteil am Soll nach dem ersten Erreichen; Wechsel zwischen „zu kalt“ und „Überschwingen“ je Stunde.
  - Ventil: Bewegungen je Tag und je Heizphase (ideal zwei: öffnen und schließen), Nachstell-Schritte bei offenem Ventil, Öffnungen unter 10 %.
  - „Soll zur Uhrzeit erreicht“ ist keine eigene Kennzahl; ein spätes Erreichen zeigt sich in der Anheizzeit und im Zeitanteil am Soll.
- **Reihenfolge:** Zuerst die Kennzahlen der Stufe 2 für den heutigen Regler aus dem Verlauf (Vergleichsbasis, beschreibend). Danach, vor jeder neuen Modellrechnung, werden die Regel für „lohnt sich“ und die Zahl der Testtage festgelegt (ein Urteil über wenige Prozentpunkte braucht grob 7 bis 20 Testtage je Raum).
- **Stand 07.12., Vergleichsbasis** (`heizung-mpc regelguete`, Modul `bewertung/regelguete.py`; 1,8 Tage seit dem Haltepuls, also nur Anhaltswerte; Reihenfolge WZ / SZ / KU / AZ):
  - Am Soll in der Haltezeit: 46 / 60 / 56 / 29 %. Überschwingen vom eigenen Heizen: 23 / 16 / 5 / 23 %. Im AZ liegen weitere 40 % der Haltezeit über dem Soll, ohne dass der Heizkörper in der Stunde davor offen war (Wärme von außen). Zu kalt: 26 / 14 / 37 / 7 %.
  - Aufheizen: Das Ventil öffnet in der Minute des Soll-Sprungs. Anheizzeit im Median 24 / 34 / 28 / 18 min. In 10 von 11 ungestörten Vorgängen, die das Soll erreichten, stieg der Raum danach 0,2 bis 0,4 K darüber.
  - Ventil: 93 / 67 / 66 / 36 Bewegungen je Tag in 31 / 23 / 20 / 10 Heizphasen, also rund 3 statt 2 je Heizphase; die Heizphasen dauern im Median 1 bis 2 min. Keine Öffnung unter 10 %.
- **Einschätzung des Modells für dieses Ziel (07.12.):** Eine Öffnung und eine Dauer vorab zu berechnen verlangt, den Temperaturhub eines Pulses auf weniger als eine Fühlerstufe genau vorherzusagen. In den Nachwärme-Prüffällen (Arbeitszimmer) lag die Vorhersage ab Pulsbeginn bei rund 0,5 K Abweichung – besser als das heutige Modell (0,73 K) und als „bleibt wie jetzt“ (0,84 K), aber zu ungenau. Dieselbe Öffnung trägt an verschiedenen Tagen verschieden viel Wärme ein, und die Spitze kommt im Modell 10 bis 20 min zu spät. Gemessen für alle Heizphasen: nächster Punkt.
- **Stand 08.12., Pulsantwort** (`heizung-mpc pulsantwort`, Modul `bewertung/pulsantwort.py`; aktive Rezepte, je Raum und Tag ohne den Tag trainiert, 237 ungestörte Heizereignisse vom 28.11. bis 07.12.; Reihenfolge WZ / SZ / KU / AZ):
  - Lange Pulse (mindestens 5 min offen, also Aufheizen), Vorhersage ab Pulsbeginn mit bekannten Ventilbefehlen: mittlerer Betrag des Spitzenfehlers 0,51 / 0,18 / 0,27 / 0,41 K. In derselben Fühlerstufe liegen 9 / 31 / 24 / 18 % der Vorhersagen, höchstens eine Stufe daneben 30 / 84 / 68 / 61 %. In WZ und AZ sagt das Modell im Mittel zu wenig Anstieg vorher (−0,19 / −0,17 K); die Spitze kommt im Modell 11 bis 30 min zu spät.
  - Ab Pulsende (nur die Nachwärme): 0,25 / 0,14 / 0,17 / 0,18 K; das heutige Modell 0,50 / 0,40 / 0,21 / 0,35 K, „bleibt wie jetzt“ 0,60 / 0,45 / 0,32 / 0,45 K. Etwa die Hälfte des Fehlers ab Pulsbeginn entsteht also während des Heizens: Unsicher ist vor allem, wie viel Wärme ein Puls einträgt.
  - Kurze Pulse (Halten): rund 0,1 K in WZ, SZ und KU, 95 bis 100 % höchstens eine Stufe daneben; im AZ nur 5 Fälle.
  - Schon in den Messdaten streut der Hub je Öffnung und Minute in WZ und AZ um mehr als das Fünffache (10. bis 90. Perzentil), im SZ deutlich weniger. WZ und AZ sind die Räume mit Steigleitungen und mit kleinen Öffnungen nahe am Totbereich; welche Ursache überwiegt, trennt diese Auswertung nicht. Mit der Größe der Öffnung hängt der Fehler nur schwach zusammen.
  - Der Fehler eines Pulses sagt den des nächsten nur im WZ etwas voraus (Korrelation +0,5); im AZ ist sie negativ, in SZ und KU nahe 0. „Aus dem letzten Puls lernen“ ist also keine allgemeine Lösung.
  - **Folgerung:** Im SZ ist das Modell nahe an dem, was eine vorab berechnete Öffnung und Dauer braucht, in der KU eingeschränkt, in WZ und AZ nicht. Dort ist es besser als das heutige Modell, aber ein Puls landet nur in 30 bzw. 61 % der Fälle höchstens eine Stufe neben der Vorhersage.

### Literatur-Plan (Schritte 0 bis 4) – Regeln festgelegt am 07.12., vor dem Rechnen
Alles wird im Labor gerechnet (`heizung-lab run …`), Berichte liegen dort unter „Berichte“. Quellen: `docs/literatur.md`. Aktiviert wird nichts ohne das OK des Nutzers.
- **Schritt 0, Diagnose der aktiven Modelle** (`heizung-mpc diagnose`): Residuen je Phase (Ventil offen, Nachwärme, Ventil zu, Sonne, Nacht, Pause und Anlauf der Hausheizung, nach Kochen) gegen die Referenz aus Simulationen des Modells; Profil-Likelihood je Raum, auch für den Totbereich und die abgeleiteten Größen, 2D-Profil Verlust × Steigleitung; Informationsgehalt.
- **Hausheizprofil** (`rezept-pruefung`): Profil-Likelihood der vier Zeiten bei neu geschätztem Rest; Gegenprobe ohne Modell aus den Fühlermeldungen bei geschlossenem Ventil.
- **Schritt 1, MAP** (`map-pruefung`): log L + log Prior, Grenzen nur für physikalisch Unmögliches. Priors: Verlust = gemeinsamer Maßstab × Außenwände (Küche mit Zuschlag), ein gemeinsamer Sonnenfaktor × relative Fensterfläche, eine Steigleitung für WZ und AZ, Abkühlzeit des Heizkörpers 20–60 min, schwache Priors für den Rest. Heizkörperexponent 1,3 als feste Variante. 20 Latin-Hypercube-Starts je Raum. Annahmen (Zuschlag, Breiten, gleiche Raumvolumina) stehen im Bericht.
- **Schritt 2, Strukturauswahl** (`struktur-pruefung`): Start beim kleinsten Modell (nur Luft). Je Runde alle Erweiterungen um einen Baustein. Übernommen wird der Baustein mit dem kleinsten p, der alle drei Bedingungen erfüllt: (1) p < 0,05 im Test auf 2·Δ(log L + log Prior); (2) bessere Residuen: Der Abstand von Autokorrelation(1) und Streuung der Residuen zur Spanne aus Simulationen des Modells selbst (je Phase, summiert) sinkt oder ist 0 (ein Test auf „weiß“ ist bei diesem Fühler ungültig); (3) Walk-Forward nicht schlechter als das aktuelle Modell nach der Regel oben (60 min). Schluss, wenn kein Baustein mehr alle Bedingungen erfüllt. Danach gemeinsam: Steigleitung als ein Wert, gemeinsamer Sonnenfaktor, zuletzt Rauschgrenzen (übernommen, wenn log L nicht signifikant sinkt und der Walk-Forward nicht schlechter wird).
- **Schritt 3, Schätzkriterium:** für die gewählte Struktur Ein-Schritt gegen Nachtraining auf 30/60 min und auf 60/120 min, im Walk-Forward.
- **Schritt 4, Anregungsexperiment:** nur Dokument (privat) und Simulation (`anregung`); in Home Assistant wird nichts geändert.
- **Untere Schranke:** Jeder Walk-Forward-Bericht weist neben „Ventilbefehle bekannt“ die Annahmen „Ventil bleibt wie beim Start“ und „Ventil zu“ aus, und die Küche getrennt nach Kochen.
- **Stand 07.12. (Testtage 04.–06.12., nichts aktiviert):**
  - Hausheizprofil: Pausenende identifizierbar (03:34, 95-%-Bereich 03:24–03:41), Rampe nur nach oben begrenzt (bester Wert 22 min, unter etwa 50 min); die bisherigen Werte im Rezept (03:12, 133 min) liegen außerhalb. Im Walk-Forward erfüllt das neue Profil die Regel in allen vier Räumen (gepoolt mit Änderung −0,010 K). Die Gegenprobe aus den Fühlermeldungen kann beide Profile nicht unterscheiden. Ins Rezept erst nach dem OK des Nutzers.
  - Untere Schranke: Ohne Kenntnis der künftigen Ventilbefehle ist das Modell „mit Änderung“ schlechter als „Temperatur bleibt“ (60 min: 0,39–0,42 K gegen 0,36 K); in ruhigen Phasen bleibt der Vorsprung. Küche ohne Kochen und ohne Heizen: 100 % innerhalb ±0,2 K; ihr Problem ist das Heizen, nicht das Kochen.
  - Schritt 0: In allen Räumen ist der Raum nach dem Heizen wärmer als vorhergesagt (Wärme kommt später an); in Ruhe ist das Prozessrauschen zu groß angesetzt. Verlust, Wandgrößen und Totzeit sind identifizierbar; Sonne nicht; Steigleitung im WZ nur nach unten, im AZ nicht; Totbereich im WZ (10 %) und AZ (15 %) klar verlangt.
  - Schritt 1 (MAP): 2 statt 12 Größen an einer Grenze, deutlich höhere Likelihood, 15–17 von 20 Latin-Hypercube-Starts beim selben Optimum; im Walk-Forward aber kein Unterschied zu „Basis“. Die Zahl der Außenwände erklärt die Verluste nur grob. Heizkörperexponent 1,3: besser nach Likelihood in WZ und SZ, im Walk-Forward kein klarer Gewinn.
  - Schritt 2: Die Regel mit drei Bedingungen endet bei zu kleinen Modellen (schlechter als „Basis“); mit drei Testtagen ist die Walk-Forward-Bedingung je Baustein nicht tragfähig. Die klassische Auswahl nur mit dem Test ergibt die Struktur von „Basis“ plus Totbereich (WZ, AZ) und Nachbarkopplung (WZ, KU), im Walk-Forward gleichauf mit „Basis“. Wandverlust und konstante Zusatzwärme werden nie gewählt.
  - Schritt 3: Nachtraining auf 30/60 min schlägt die reine Ein-Schritt-Schätzung (mit Änderung etwa −0,05 K); 60/120 min bringt nichts zusätzlich.
  - Schritt 4: In der Simulation macht das Experiment mit pseudozufälligen Sollwerten (18–21 °C) die Parameter kaum schärfer, weil der Normalbetrieb mit Nachtabsenkung die Räume schon stärker bewegt. Wirksamer wäre ein Ventilstufen-Test (Schreibbetrieb, nur nach Freigabe). Ein Rohrfühler kommt nicht (Entscheidung des Nutzers, 07.12.).

### Rechenzeit – Stand 07.12. (auf `main` seit 07.12. abends, Prod rechnet damit)
Vor weiteren Modellrechnungen wurde das Rechnen beschleunigt. Vorgabe: mindestens 40 % weniger Wanduhr in jedem von vier Referenzläufen bei gleichen Ergebnissen (Parameter höchstens 0,1 % verschieden, log L praktisch gleich, Walk-Forward-Kennzahlen auf drei Nachkommastellen gleich).
- **Gemessen** im Labor (6 Kerne, 4 Prozesse, niedrigste Priorität) auf einem eingefrorenen Datenstand, jeweils Wanduhr vorher → nachher: Nachtraining aller Räume 152 s → 20 s; Walk-Forward „Basis“ (Testtage 04.–06.12.) 173 s → 20 s; voller Modellbau 649 s → 122 s; Profil-Likelihood des Pausenendes (20 Rasterpunkte) 724 s → 134 s. CPU-Zeit sinkt auf 5–15 %, die RAM-Spitze bleibt gleich oder sinkt leicht.
- **Ergebnisse:** in allen vier Läufen Bit für Bit gleich (`heizung-mpc messen vergleich`), ebenso die Tabellen `vorhersagen`/`bewertungen` von `bewerten`. Kein Optimierer, kein Abbruchkriterium und kein Startwert wurde geändert.
- **Prod:** Die nächtliche Kette ohne den Abruf aus Home Assistant (Bereinigung, Bewertung, Nachtraining) brauchte im Labor 163 s, jetzt 29 s, bei gleicher RAM-Spitze (rund 300 MB); sie bleibt ein Prozess mit einem Rechenfaden. Nach einem Deploy, der den Kern ändert, übersetzt numba ihn einmal neu (etwa 6 s).
- **Hebel:** (1) Kern mit fester Zustandszahl (`modell/kern.py`): dieselbe Rechnung, der Übersetzer rollt die kleinen Schleifen aus; (2) die Vorhersagen der Endabstimmung nutzen die Übergänge je Minute aus dem Filterlauf; (3) a(t), Ventilverlauf, Stellgröße und Stützstellen der Diskretisierung werden nur neu gerechnet, wenn sich ihre Parameter ändern; (4) Rechenprozesse und geladene Raumdaten bleiben über die Stufen eines Laufs bestehen; (5) ein BLAS-Thread je Prozess (die Hilfs-Threads drehten leer und bremsten parallele Prozesse). Gemessen, wenn je ein Hebel fehlt: ohne den festen Kern 137 / 122 / 457 s (Nachtraining / Walk-Forward / Modellbau), ohne die BLAS-Begrenzung 21 / 39 / 166 / 146 s, ohne das Behalten von Prozessen und Daten 20 / 20 / 158 / 215 s (vierter Wert: Profil-Likelihood).
- **Absicherung bei künftigen Umbauten:** `tests/test_kern.py` hält den festen Kern Bit für Bit am allgemeinen Kern und prüft für jeden Parameter einzeln, dass die wiederverwendeten Zwischenergebnisse ihm folgen. Im Labor: die Referenzläufe vor und nach der Änderung auf demselben Datenstand (`messen …`, siehe `deploy/README.md`).
- **Nicht gebaut** (nicht nötig für das Ziel): Warmstarts, früher Abbruch von Mehrfachstarts, analytische Ableitungen, Nachtraining der Räume in mehreren Prozessen. Sie würden den Weg des Optimierers ändern oder in Prod mehr RAM brauchen.
- **Mehrere Rechenfäden in einem Prozess** (im Labor nachgemessen, synthetische Daten): nicht langsamer als einer und bitgleich; eine Schätzung mit Wänden und Totzeit braucht mit 4 Fäden rund ein Viertel weniger Wanduhr.

### Aufräumen der Struktur – Stand 07.12.
Reines Umstellen, die Rechnung ist unverändert.
- **Umbau:** Rezept und Training stehen in `modell/rezept.py` (vorher im Walk-Forward), die abgeleiteten Größen in `modell/kenngroessen.py`, das Verteilen von Aufträgen auf Prozesse als `verteile` in `modell/parallel.py`. Aufwärts-Importe sind aufgelöst, unbenutzter Code ist gelöscht. Laden und Schreiben von `config/aktive_modelle.toml` kennen jetzt alle Felder eines Rezepts; die Datei selbst ist unverändert.
- **Geprüft** im Labor gegen den Stand davor, eingefrorener Datenstand: Nachtraining, `bewerten`, Walk-Forward, voller Modellbau und Profil-Likelihood Bit für Bit gleich (auch die Tabellen `vorhersagen`/`bewertungen`), Laufzeiten unverändert.
- **Schnelles Netz für Umbauten:** `scripts/kennwerte.py` rechnet auf synthetischen Daten (ohne Datenbank, wenige Sekunden) rund 530 Kennwerte des Kerns und kurzer Schätzungen. `schreibe` vor und nach einer Änderung auf demselben Rechner, `vergleiche` muss „bitgleich“ melden. `tests/test_kennwerte.py` hält dieselben Kennwerte in der CI gegen Sollwerte.
- **Windows gegen Linux** (gemessen auf demselben Commit): Der Kern stimmt auf 6e-15 überein. Nachtraining und Rezepte enden in flachen Richtungen an anderen Parametern (einzelne bis Faktor 2), der Endpunkt ist aber gleich gut (log L auf 0,01, RMS der 30/60-min-Vorhersage auf 3e-4 relativ). Der Test prüft dort deshalb die Güte des Endpunkts und die Kalibrierung, nicht die einzelnen Parameter. Welche Parameter auf den echten Daten schlecht bestimmt sind, zeigt die Profil-Likelihood (Schritt 0).
- **Falle numba-Zwischenspeicher:** Nach dem Verschieben oder Löschen von `@njit`-Funktionen kann ein alter Zwischenspeicher in einem Arbeitsordner zu Laufzeitfehlern führen („descr is NULL“). Abhilfe: die Dateien `*.nbi`/`*.nbc` unter `src/**/__pycache__` löschen. Im Labor und in der CI trat das nicht auf.
- **Abgebrochene Läufe:** Ein hart beendeter Prozess ließ seinen Eintrag in `laeufe` auf „läuft“ stehen. Der nächste Lauf schließt solche Einträge jetzt als Fehler ab (`db.lauf`).

## 5. Oberfläche
- Vorschlag: NiceGUI (läuft auf FastAPI, Live-Kurven möglich, dieselbe App kann später als Dienst laufen). Alternativen kurz abwägen und dem Nutzer vorschlagen.
- Ansichten: Daten je Raum und Tag, Modellparameter, Vorhersage-Test, Vergleich mit dem heutigen Modell; später Live-Zustand und geplante Pulse.
- Kern (Daten, Modell, Schätzung, Test, später MPC) ohne Abhängigkeit von der Oberfläche. Die Oberfläche kommt als eigenes Unterpaket `ui/` dazu und ruft nur Paketfunktionen auf (Einstiegspunkte siehe README, „Aufbau des Codes“).
- Oberfläche nur im Heimnetz bzw. lokal erreichbar, kein öffentliches Hosting.
- Stand: NiceGUI + Plotly mit Anmeldung (scrypt-Hash in der DB, signiertes Sitzungs-Cookie, Sperre nach Fehlversuchen); Seiten Übersicht und Tag ansehen fertig, als Nächstes Vorhersage, Bewertung, Modell.
- Später auf dem Heimserver im Heimnetz erreichbar oder als Panel in Home Assistant, dann nur mit HTTPS (Reverse-Proxy) und `UI_COOKIE_SECURE=true`.

## 6. Schattenbetrieb (nur nach Freigabe des Nutzers)
- Dienst liest alle 2–5 min den Zustand aus HA, schätzt den Raumzustand, plant Pulse über die nächsten Stunden (zunächst durch Simulieren von Kandidaten-Pulsfolgen, Ziel: Fühler bleibt auf Soll, nie darüber), schreibt nichts nach HA, protokolliert nur.
- Vergleich mit dem, was der Blueprint tatsächlich tut.
- Im Schattenbetrieb mitprotokollieren, ob ein geplanter Puls ohne Eingriff überhaupt heizen würde (Fühler ≤ Soll − 0,2 K), damit die Planung realistisch bleibt.
- Betrieb später in einem LXC auf dem Heimserver des Nutzers.

## 7. Übernahme Wohnzimmer (nur nach Freigabe des Nutzers)
- Schreiben nur mit Schalter pro Raum; Wächter: bleibt das Lebenszeichen des Dienstes aus, regelt der Blueprint wieder.
- **Geplante Pulse müssen zuverlässig heizen:** Der TRVZB heizt nur, wenn der externe Wert ≤ Soll − 0,2 K ist (Schaltschwelle). Ist der Raum am Soll, greift ein geplanter Puls sonst nicht. Der Dienst muss das Thermostat deshalb während des Pulses zum Heizen bringen – wie beim Haltepuls des Blueprints: externer Wert = Raum − 0,3 K für die Dauer des Pulses, danach wieder der echte Raumwert. Ventilöffnung und Pulsdauer setzt der Dienst; nach dem Puls prüfen, dass `hvac_action` wieder `idle` ist.
- Danach Raum für Raum.

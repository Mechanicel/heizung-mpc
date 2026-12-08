# Heizungs-MPC

Einweisung für Claude Code. Bitte zu Beginn jeder Sitzung lesen, dazu `PLAN.md`.

**Dieses Repo ist öffentlich.** Persönlicher Kontext (Adresse der HA-Instanz, Netz, Wohnung, Personen, Notizen, heutiger Regler) liegt im lokalen Ordner `privat/`, der nicht ins Repo kommt:

@privat/KONTEXT.md

## Worum es geht
- Der Nutzer (Informatiker, Softwareentwickler) hat in seiner Mietwohnung vier geregelte Räume: Wohnzimmer (WZ), Schlafzimmer (SZ), Küche (KU), Arbeitszimmer (AZ).
- Hardware: SONOFF TRVZB (Heizkörperthermostate) und SONOFF SNZB-02D (Raumfühler) über Zigbee2MQTT in Home Assistant (HA).
- Heute regelt ein selbst gebauter HA-Blueprint „Raumheizung (TRVZB)“: PI-Regler, Restwärme-Modell des Heizkörpers, mehrere Lernverfahren, vorausschauender Haltepuls. Er läuft und bleibt in Betrieb.
- **Ziel dieses Projekts:** ein physikalisches Raummodell aus den HA-Daten schätzen und prüfen, ob es den Raumfühler besser vorhersagt als das heutige Modell. Wenn ja: ein MPC-Dienst in Python, erst im Schattenbetrieb, dann Übernahme Raum für Raum (zuerst WZ), mit dem Blueprint als Rückfallebene. Mit Oberfläche (Kurven, Parameter, Vorhersage-Test, später Live-Ansicht).
- **Ziele des Nutzers für die Regelung:** kein Überschwingen („lieber etwas drunter“), Halteziel = Soll, glatte Kurven in allen Räumen, wenige Ventilbewegungen. Geheizt wird ab der Uhrzeit, zu der in Home Assistant ein höheres Soll gilt (kein Vorheizen); dann so schnell wie möglich aufs Soll, nicht darüber, und dort halten ohne Pendeln. Dazu eine berechnete Ventilöffnung für eine berechnete Dauer, dann schließen: kein Nachstellen in Schritten, nie unter 10 % Öffnung, möglichst wenige Motorbewegungen. Die Kennzahlen dazu stehen in `PLAN.md` („Zielkennzahl“). Er will jede Änderung verstehen.

## Feste Regeln
1. **Öffentliches Repo – keine persönlichen Daten:** Nichts aus `privat/` in versionierte Dateien, Commit-Nachrichten, Issues, Tests oder Abbildungen übernehmen. Insbesondere nie: HA-Adresse oder Domain, IP-Adressen, Namen von Personen, Wohnort oder Straße, Handy-/Personen-/Tracker-Entitäten (`person.*`, `notify.*`, `device_tracker.*`), Anwesenheits- und Zeitpläne, echte Verlaufsdaten. Als persönliche Daten gelten auch die Minutenreihe des Störgrößen-Zustands („Störfaktor“, unbekannte Zusatzwärme je Raum) und jedes daraus gelernte Profil – sie verraten, wann jemand zuhause ist: nur in der Datenbank und unter `privat/`, keine Abbildungen, Beispielwerte oder Auszüge im Repo. Raum-Entitäten der Heizung (z. B. `climate.thermostat_wohnzimmer`) sind in Ordnung. Tests mit synthetischen Daten. Vor jedem Push prüfen (siehe `PLAN.md`, Schritt 0).
2. **Home Assistant nur lesen.** Keine Service-Aufrufe, keine Helfer, Automationen, Blueprints oder Thermostate ändern – bis der Nutzer den Schreibbetrieb ausdrücklich freigibt. Auch dann nur über einen Schalter pro Raum, Standard aus. Achtung: Das Token gehört zu einem Benutzer ohne Admin-Rechte, kann über die API aber trotzdem Dienste aufrufen – die Lese-Regel ist also Disziplin, nicht technisch erzwungen.
3. Der Blueprint bleibt Rückfallebene. Eine spätere Übernahme braucht einen Wächter (Lebenszeichen des Dienstes); fehlt es, regelt der Blueprint.
4. **Token:** nur aus `.env` (`HA_URL`, `HA_TOKEN`) laden. Niemals ausgeben, loggen, in Dateien schreiben oder committen. `.env` und `privat/` (inkl. `privat/data/`) stehen in `.gitignore`.
5. Antworten auf Deutsch. Vor größeren Änderungen kurz erklären, was und warum; der Nutzer entscheidet. Fachbegriffe erklären, wenn sie neu sind.
6. Git: Der Nutzer möchte, dass du das Repo anlegst und pushst. Vor dem Anlegen des GitHub-Repos und vor jedem Push kurz zeigen, was hineingeht.
7. Virtuelle Umgebung **nicht** im Projektordner anlegen (der liegt in OneDrive, das würde Tausende Dateien synchronisieren), z. B. unter `%USERPROFILE%\.venvs\` bzw. mit `UV_PROJECT_ENVIRONMENT`.
8. Rohdaten unverändert aufheben (Tabelle `rohwerte` in der Datenbank, zusätzlich als Parquet-Archiv unter `privat/data/raw/`), alles Weitere reproduzierbar daraus ableiten. Berichte und Plots liegen unter `privat/data/`.

## Physik und Eigenheiten, die das Modell kennen muss
- **Raumfühler SNZB-02D:** meldet nur bei Änderung, in 0,2-K-Stufen; Lücken bis ~2,7 h ohne Meldung sind normal. Zwischen zwei Meldungen liegt die echte Temperatur grob im Band ±0,1…0,2 K um den letzten Wert → als Band behandeln, nicht als exakten Wert.
- **Kalibrierung:** KU und AZ hatten vom 01.12. ~13:50 bis 05.12.2026 17:17 Kalibrierung −0,1 (ungerades Raster x,1/x,3), sonst 0 (gerades Raster wie WZ/SZ). Eine Änderung wirkt erst ab der nächsten Fühlermeldung danach (KU 17:23:53).
- **TRVZB:** bekommt den Raumfühler als externen Wert (`number.thermostat_<raum>_external_temperature_input`) und heizt nur, wenn dieser ≤ Soll − 0,2 ist (Schaltschwelle −0,2), unabhängig von der Ventilöffnung. Ob wirklich geheizt wird, zeigt `hvac_action` (heating/idle) am `climate.thermostat_<raum>`. Ventilöffnung: `number.thermostat_<raum>_valve_opening_degree`. Beim Haltepuls (seit 05.12. 17:42) schickt der Blueprint absichtlich Raum − 0,3 K, damit das Thermostat heizt.
- **Thermostat aus:** Bei offenem Fenster stellt der Blueprint `hvac_mode` auf `off`. Das Soll zeigt dann die Frostschutz-Temperatur des TRVZB (7 °C), `hvac_action` kann im Modus off trotzdem noch „heating“ melden → „aus“ über `hvac_mode` erkennen, Heizen nur bei Modus heat werten.
- `sensor.thermostat_<raum>_local_temperature` spiegelt nur den externen Wert und taugt nicht als Ersatz für die Heizkörpertemperatur.
- `unavailable`/`unknown` (z. B. Zigbee2MQTT- oder Router-Neustart) sind Lücken: nicht vorwärts füllen, fehlendes Ventil nicht als 0 werten.
- **Hausheizung** (Zentralheizung des Hauses, nicht steuerbar, Vorlauftemperatur unbekannt): Nachtpause etwa 23–4 Uhr (nur Startwert, im Modell mitschätzen), warmes Wasser kommt real ~03:35–04:40; morgens langsamer Anlauf (Küche heizte 04./05.12. 95–136 min fast ohne Wirkung).
- **Fremdwärme:** ungedämmte Steigleitungen nur im WZ und im AZ, in beiden je zwei Rohre (Vorlauf und Rücklauf); SZ und KU haben keine (`k_steig` dort fest 0). Erwartung: ähnliches `k_steig` in WZ und AZ (Unterschied nur durch die Raumgröße). Dazu Wärme aus den Nachbarwohnungen über die Hausheizung (∝ a(t), alle Räume, als eigener gemeinsamer Term). AZ morgens/abends deutlich. Sonne (WZ), Kochen (KU, Feuchte-Sprung), Personen/Laptops (AZ).
- **Wände:** SZ, WZ und AZ haben an den Außenwänden eine leichte Innenverschalung, die KU hat blanke Außenwände. Erwartung (keine festen Werte): In SZ, WZ, AZ koppelt die Luft zuerst an eine leichte, schnelle Schicht, die massive Wand dahinter ist eher entkoppelt; in der KU koppelt die Luft direkt an die große, kalte Wandmasse (stärkere Kopplung, Wand → außen wichtiger, langsamere Wand-Zeitkonstante).
- **Lüften:** Luft fällt 0,8–1,6 K, Wände bleiben warm, Raum erholt sich in ~20 min um 0,4–1,4 K von selbst. Zeit mit offenem Fenster nicht in den Fit (Luftwechsel unbekannt) oder als Eingang mit eigenem Verlustwert; die ~30 min nach dem Schließen im Fit behalten (beste Stelle für die Kopplung Luft ↔ Wände). Fenster: SZ/KU `binary_sensor.fenstersensor_<raum>_contact`. WZ und AZ haben keinen eigenen Kontakt; `binary_sensor.alle_fenster_offen` schaltet nur, wenn SZ, KU und Bad gleichzeitig offen sind → zusätzlich „Lüften vermutet“ aus schnellem Temperaturabfall ohne Heizen.
- **Sonne:** als Modell-Eingang sin(Sonnenhöhe)·(1 − Bewölkung) mit eigenem Faktor je Raum (HA speichert die Sonnenhöhe nicht im Verlauf → selbst berechnen).
- **Aus dem Fit herausnehmen** (Daten verfälscht):
  - WZ 02.12. 11:18–20:16 (Ventilstift klemmte, Heizkörper warm bei Ventil 0; evtl. schon früher – nach dem ersten Fit Residuen 28.11.–02.12. bei Ventil 0 prüfen), WZ 05.12. 12:18–15:00 (Ventil undicht bis Kalibrierung ~14:05, danach Abkühlen).
  - 01.12. 02:49–08:17 Router-/Zigbee-Ausfall (Fühler stumm, Thermostate ohne Sollwerte).
  - Thermostat-Neustarts/Kalibrierungen: 02.12. 14:48–14:57 und 20:10–20:22 (WZ), 03.12. 18:31–18:37 (alle).
  - Zeiten in lokaler Zeit (Europe/Berlin); HA liefert UTC.
- **Bisherige Schätzungen** (Startwerte und Vergleich, Einheiten des heutigen Modells): Ladezeit Heizkörper 1–3 min, Abkühlzeit WZ 15 / SZ 30 / KU 10 / AZ 20 min; Wärmeverlust tagsüber WZ L = 0,309 + 0,078·(T − 17) K/h, SZ L = 0,169 + 0,059·(T − 17) K/h; Reaktionszeit Puls → nächste Fühlerstufe Median 8–10 min; nachts (ohne Hausheizung) kühlen die Räume deutlich schneller ab als tagsüber.

## Das heutige Modell (Vergleichsbasis)
- **Restwärme** R (0–100 %), eigene HA-Automation, jede Minute: u = Ventilöffnung, wenn `hvac_action` = heating, sonst 0 (zwischen 23 und 4 Uhr immer 0). R += (u − R)·(1 − e^(−1/τ)), τ = Ladezeit, wenn u > R, sonst Abkühlzeit. Steht als `input_number.<raum>_heizkorper_restwarme` im Verlauf.
- **Erwartete Nachwärme** = k·R/100 − vk·(T − 17) (k = `input_number.<raum>_nachheiz_faktor`, vk = `input_number.<raum>_verlust_korrektur`).
- **Schätzung** te zwischen Fühlermeldungen, Spitze = te + Nachwärme, Haltepuls bei Fühler = Soll, wenn Spitze − L·10 min < Soll.
- Der Vorhersage-Test muss das neue Modell gegen dieses Modell antreten lassen (gleiche Zeitpunkte, gleiche Ventilbefehle).
- Quelltext des Blueprints und die Notizen dazu: `privat/` (siehe `privat/KONTEXT.md`).

## Code-Aufbau
- Paket `src/heizung_mpc/` mit Unterpaketen `daten/` (HA lesen, Export, Parquet-Archiv, Aufbereitung), `db/` (PostgreSQL: Rohwerte, Minutenraster, Modelle, Vorhersagen), `modell/` (Kalman-Kern, Strukturen, Schätzung, Modellbau in Stufen, Blueprint-Nachbildung) und `bewertung/` (Vorhersagetest, Bericht). Übersicht je Datei: README, „Aufbau des Codes“.
- Abhängigkeiten nur in eine Richtung: `konfig`/`entitaeten` ← `db` ← `daten`/`modell` ← `bewertung` ← `ablauf`/`cli`/`ui`. Die Oberfläche (`ui/`, optionales Extra) ruft nur Paketfunktionen auf; reine Abfragen für sie stehen in `abfragen.py`. Kern und Schätzung (`modell/raummodell`, `kalman`, `schaetzung`, `mehrschritt`) kennen die Datenbank nicht; nur `modell/raumdaten` (Laden) und `modell/modellbau` (Zwischenstände) greifen auf `db` zu.
- Befehle und Tests immer mit `UV_PROJECT_ENVIRONMENT=%USERPROFILE%\.venvs\heizung-mpc` ausführen (sonst legt `uv run` eine `.venv` im Projektordner an, siehe Regel 7).
- Refaktorierungen gegen die Vergleichsbasis prüfen: `heizung-mpc bewerten` muss dieselben Werte in `vorhersagen`/`bewertungen` liefern.

## Daten
- Ablage: PostgreSQL (Docker, siehe README) mit den Tabellen `entitaeten`, `rohwerte`, `export_stand`, `minuten`, `modelle`, `vorhersagen`, `bewertungen`, `laeufe`, `einstellungen`, `stoerfaktor`. Schema nur über neue Alembic-Migrationen ändern (`migrations/`), bestehende nicht anfassen.
- Der HA-Recorder behält den Verlauf 365 Tage → Verlauf ab Inbetriebnahme 26.11.2026 ~18:30 vorhanden, sinnvoll ab 28.11.
- REST: `GET {HA_URL}/api/history/period/<start>?end_time=<ende>&filter_entity_id=a,b,c` mit `Authorization: Bearer <token>`. Für `climate.*` die Attribute behalten (`hvac_action`, `temperature` = Soll, `current_temperature`); für reine Zahlen `minimal_response&no_attributes`. Tageweise holen.
- Alternative: WebSocket `history/history_during_period`.
- Welche Entitäten: `privat/reference/ENTITAETEN.md`. Im Code als Konfiguration ablegen, die nur Raum-Entitäten enthält.

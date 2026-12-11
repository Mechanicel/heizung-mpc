# Heizungs-MPC

Raummodell und modellprädiktive Regelung (MPC) für Heizkörper mit SONOFF TRVZB und SNZB-02D in Home Assistant (Zigbee2MQTT). Die Daten kommen aus dem Verlauf von Home Assistant; ein bestehender HA-Blueprint regelt weiter und bleibt Rückfallebene.

- Einweisung für Claude Code: `CLAUDE.md`
- Vorgehen in Schritten: `PLAN.md`
- Persönlicher Kontext, Notizen und HA-Konfiguration liegen lokal in `privat/` und sind nicht Teil des Repos.

## Loslegen
1. In Home Assistant einen eigenen Benutzer ohne Admin-Rechte anlegen, damit anmelden und unter Profil → Sicherheit → Langlebige Zugriffstoken ein Token erstellen.
2. `.env.example` nach `.env` kopieren, `HA_URL` und `HA_TOKEN` eintragen. `.env` wird nicht committet.
3. Im Projektordner `claude` starten.

## Entwicklung
Die virtuelle Umgebung liegt bewusst außerhalb des Projektordners (der Ordner kann in einem Cloud-Sync liegen):

```powershell
$env:UV_PROJECT_ENVIRONMENT = "$env:USERPROFILE\.venvs\heizung-mpc"
uv sync
uv run pytest
uv run heizung-mpc check   # Verbindungstest: "API running."
```

## Daten holen, aufbereiten, bewerten
Alle Daten liegen in der PostgreSQL-Datenbank (siehe unten); Home Assistant wird nur gelesen.
Konfiguration und Berichte liegen unter `privat/` (nicht im Repo).

```powershell
uv run heizung-mpc aktualisieren   # export → aufbereiten → bewerten (täglicher Ablauf)

uv run heizung-mpc export          # nur Neues aus HA holen (inkrementell, ohne Doppelte)
uv run heizung-mpc standort        # Standort für die Sonnenhöhe nach privat/config/standort.toml
uv run heizung-mpc aufbereiten     # Minutenraster je Raum, nur der neue Zeitraum (--voll: alles,
                                   # --ab 2026-12-09T21:32: alles ab diesem Zeitpunkt)
uv run heizung-mpc fit             # Raummodell schätzen (dauert ~20 min), danach bewerten
uv run heizung-mpc bewerten        # Vorhersagetest mit den aktiven Modellen; neue Tage kommen
                                   # automatisch als Testtage dazu (--kalibrieren: Intervalle neu)
```

Rohdaten werden zusätzlich tageweise als Parquet archiviert (`PARQUET_ARCHIV=true` in `.env`);
`uv run heizung-mpc db-import` liest ein solches Archiv idempotent in die Datenbank.
Harte Ausschlüsse (Zeiträume, die nicht in den Modell-Fit dürfen) stehen in
`privat/config/ausschluesse.toml`; Format siehe `config/ausschluesse.beispiel.toml`. Nach einer
Änderung dort: `uv run heizung-mpc aufbereiten --voll`.
Raumeigene Fensterkontakte, die später dazukommen, stehen in `privat/config/fenster.toml`
(Format: `config/fenster.beispiel.toml`); sie werden dann mit abgerufen und ersetzen für den
Raum ab ihrer ersten Meldung den bisherigen Fenster-Eingang.

## Aufbau des Codes
Datenfluss: Home Assistant → `rohwerte` → `minuten` (1-Minuten-Raster je Raum) → Raummodell
(`modelle`) → Vorhersagetest (`vorhersagen`, `bewertungen`). Jeder schreibende Schritt läuft als
Datenlauf mit Sperre und Protokoll (Tabelle `laeufe`).

```
src/heizung_mpc/
  cli.py            Kommandozeile (ein Befehl = eine Funktion)
  ablauf.py         „Daten aktualisieren“: export → aufbereiten → bewerten (auch für die Oberfläche)
  konfig.py         .env, Zeitzone, Ablageorte (privat/data, privat/config)
  entitaeten.py     welche HA-Entitäten geholt werden (nur Heizung, Fenster, Wetter, Sonne)
  jsonwerte.py      Zahlen sicher nach JSON (NaN/inf) und zurück
  plots.py          Tagesplots und Testtag-Plots
  abfragen.py       Abfragen für die Oberfläche (ohne UI-Abhängigkeit)
  stoerfaktor.py    Störfaktor je Raum und Minute: Ablage, Auswertungen (persönliche Daten)
  aktive_modelle.py Rezepte aus config/aktive_modelle.toml, tägliches Nachtraining
  modelltabelle.py  Vergleichstabelle der Parameter aller Räume
  bericht_identifizierbarkeit.py  Bericht zu Residuen, Profil-Likelihood, Informationsgehalt
  rezeptpruefung.py    Labor: neues Rezept prüfen (Hausheizprofil, Walk-Forward-Varianten)
  mappruefung.py       Labor: MAP mit Gebäude-Priors, mehrere Startpunkte
  heizkoerperpruefung.py  Labor: Heizkörper-Priors nach Größe (Basis 2, B1, B2), Bewertung
  stoerprofilpruefung.py  Labor: Baustein „Störprofil“ (Zusatzwärme je Uhrzeit) prüfen
  folgepulspruefung.py    Labor: Folgepulse – Abkühlzeit des Heizkörpers (frei, Prior 60–90 min),
                          Zustand des Filters bei der Entscheidung, Fühlerstufen, Minutenraster
  fremdwaermepruefung.py  Labor: Ventilkennlinie (Sättigung, gemeinsames γ) und Fremdwärme
                       von innen (Tagesprofil, Störzustand) prüfen, eigene Pulse nachrechnen
  kandidaten.py        Labor: Bausteine je Raum kombinieren, Auswahl je Raum, laufende
                       Bewertung, Aktivschalten im Labor (Bericht: kandidatenbericht.py)
  totbereichnachlauf.py  Labor: Totbereich nach einer Kalibrierung neu schätzen
  strukturpruefung.py  Labor: Strukturauswahl nach Regel, Vergleich der Schätzkriterien
  anregung.py          Labor: Simulation eines Anregungsexperiments
  messung.py           Labor: Referenzläufe (Laufzeit, CPU, RAM) auf eingefrorenem Datenstand,
                       Vergleich zweier Messungen (Regressionstest)
  daten/            Daten holen und aufbereiten
    ha.py             Nur-Lese-Client für die HA-REST-API
    export.py         Verlauf inkrementell nach `rohwerte`
    archiv.py         optionales Parquet-Archiv (schreiben, importieren, prüfen)
    aufbereitung.py   Minutenraster mit Markierungen (Lüften, Kochen, Ausschlüsse, fit_ok)
    ventil.py         Ventilzustände: Kalibrierungen, Leck-Regel; Öffnungsanteil je Minute aus
                      Schaltzeitpunkten (dieselbe Rechnung für Raster und Planer)
    sonne.py          Sonnenhöhe
    bericht.py        Plausibilitätsbericht über die Rohdaten
  db/               PostgreSQL
    __init__.py       Engine, Datenlauf (Sperre + Protokoll), COPY, Migrationen
    rohwerte.py       Entitäten-Katalog, Rohwerte, Export-Stand, Minutenraster
    modelle.py        Modell-Zwischenstände, Endmodelle, Vorhersagen, Bewertungen
    datenstand.py     eingefrorener Datenstand als Parquet (für Messläufe)
  modell/           Raummodell
    kalman.py         Bausteine des Kalman-Filters (numba)
    raummodell.py     Strukturen (L, LH, LHW …), Parameter, Hausheizung, allgemeiner
                      numba-Kern (beliebig viele Zustände, nichtlinearer Heizkörper)
    kern.py           dieselbe Rechnung mit fester Zustandszahl (1–6), zeilenweise in SIMD:
                      der schnelle Kern für das lineare Modell, Bit für Bit gleich
                      (tests/test_kern.py)
    parallel.py       Threads und Rechenprozesse; `verteile` rechnet Aufträge in
                      mehreren Prozessen, `rechenpool` behält die Prozesse über die
                      Stufen eines Laufs
    raumdaten.py      Eingänge/Messungen eines Raums, Trainings- und Testzeiträume
    schaetzung.py     Modell, Maximum-Likelihood-Fit, LR-Test, Vorwärtsauswahl
    mehrschritt.py    Endabstimmung auf die 30/60-min-Vorhersage, Kalibrierung der Intervalle
    rezept.py         Rezept eines Raummodells (Struktur, Startwerte, was fest bleibt) und
                      sein Training; gemeinsam für Nachtraining, Walk-Forward und Labor
    modellbau.py      Stufen A–E für alle Räume (parallel), Endmodelle
    nacht.py          Verluste aus den Nächten (Versuch, standardmäßig aus)
    diagnose.py       Residuen mit simulierter Referenz, Informationsgehalt
    kenngroessen.py   abgeleitete Größen eines Modells (Verluste, Zeitkonstanten)
    stoergroesse.py   Störgrößen-Zustand je Minute: gefiltert und geglättet
    profil.py         Profil-Likelihood je Raum (Identifizierbarkeit)
    diagnoselauf.py   Diagnose der aktiven Modelle → Datenbank
    hausprofil.py     Prüfung des gemeinsamen Hausheizprofils (Profil-Likelihood, Gegenprobe
                      aus den Fühlermeldungen)
    prior.py          Vorwissen aus den Gebäudedaten für die MAP-Schätzung
    map_schaetzung.py MAP-Schätzung aller Räume mit gemeinsamen Größen, Latin-Hypercube-Starts
    blueprint.py      Nachbildung des heutigen Modells als Vergleich
  bewertung/        Vorhersagetest
    vorhersagetest.py Modell gegen „bleibt wie jetzt“ und Blueprint, Kennzahlen
    bewerten.py       Test aller Räume → Datenbank, Bericht, Plots
    walkforward.py    rollierendes Testen, gepaarter Vergleich (Regel in PLAN.md)
    nachwaerme.py     Nachwärme-Prüffälle (Vorhersage ab Pulsbeginn und Pulsende)
    vorpruefung.py    Vorprüfungen ohne Modell (Verzug, Hub je Öffnung, Nachbarräume)
    obergrenze.py     Obergrenze der Stufe-1-Quote: exakt stimmendes Modell, echter Fühler
    pulsantwort.py    Spitze nach jeder Heizphase: Vorhersage ab Pulsbeginn gegen die
                      Messung (Training je Tag ohne den Tag)
    regelguete.py     Regelgüte aus dem Minutenraster: Aufheizen, Halten, Überschwingen,
                      Ventilbewegungen (Vergleichsbasis für den heutigen Regler)
    eigene_pulse.py   Pulse des Modell-Reglers: Vorhersage aus seinem Protokoll gegen die
                      Messung, je Raum, Öffnung, Dauer und Lage zum Soll
    bericht.py        Markdown-Bericht zu Modellbau und Vorhersagetest
  ui/               Oberfläche (NiceGUI + Plotly, optionales Extra „ui“)
    app.py            Seiten, Anmeldung, „Daten aktualisieren“
    anmeldung.py      Passwort-Hash (scrypt), Sitzungs-Cookie, Sperre nach Fehlversuchen
    abbildungen.py    Plotly-Diagramme
    stoerfaktor_seite.py  Seite „Störfaktor“ (nur mit Passwort und vorhandenen Werten)
```

Einstiegspunkte für eine Oberfläche (ruft nur Paketfunktionen auf):
`ablauf.aktualisieren`, `bewertung.bewerten.bewerten`, `db.rohwerte.lade_minuten` /
`lade_roh`, `db.modelle.lade_final` / `lade_stufen` / `lade_protokoll`.

## Oberfläche
Nur lokal erreichbar (Standard `127.0.0.1:8080`, siehe `UI_HOST`/`UI_PORT` in `.env`), mit
Anmeldung. Braucht die Datenbank und `UI_SESSION_SECRET` in `.env`.

```powershell
.\start-ui.ps1                             # startet die Oberfläche (setzt UV_PROJECT_ENVIRONMENT,
                                           # damit keine .venv im Projektordner entsteht)
# oder von Hand: uv sync --extra ui, dann uv run heizung-mpc ui
# danach http://127.0.0.1:8080 öffnen
uv run heizung-mpc passwort-zuruecksetzen  # neues Passwort (meldet alle Sitzungen ab)
uv run heizung-mpc passwort-zuruecksetzen --loeschen   # beim nächsten Aufruf neu festlegen
```

Beim ersten Aufruf wird ein Passwort festgelegt (mindestens 10 Zeichen); gespeichert wird nur
ein scrypt-Hash in der Datenbank. Nach 5 Fehlversuchen ist die Anmeldung 5 Minuten gesperrt.

- **Übersicht:** je Raum Temperatur, Soll, Ventil, Fenster, Stand der Daten; optional live aus
  Home Assistant (nur lesend); Knopf „Daten aktualisieren“ (export → aufbereiten → bewerten).
- **Tag ansehen:** Raum und Datum wählen; Kurven mit Zoom, Markierungen per Legende ein/aus.
- **Bewertung:** Kennzahlen je Raum × Zeitraum (Training, Testtage) × ruhig / mit Änderung mit
  Anzahl n, Kriterien ✔/✘ und der Verlauf der ±0,2-Quote über die Testtage – die Grundlage für
  die Entscheidung, ob sich das MPC lohnt. Auswahl: realistisch / bekannte Eingänge, 30 / 60 min.
- **Vorhersage:** Raum, Datum und Uhrzeit wählen; Vorhersage mit 95-%-Intervall gegen das, was
  kam, dazu Blueprint, „bleibt wie jetzt“, Ventil und Heizphasen im selben Zeitfenster.
- **Modell:** Parameter je Raum in verständlichen Größen (Ladezeit, Totzeit, Verlust bei 17 °C,
  Wände, Sonne …) mit Markierung „am Rand“, Pause und Tagesgang der Hausheizung, Modellbau.

## Datenbank (PostgreSQL per Docker)
Zugangsdaten in `.env` eintragen (`POSTGRES_*`, siehe `.env.example`). Die Daten liegen in
einem benannten Docker-Volume, nicht im Projektordner. Der Port ist nur lokal (127.0.0.1)
erreichbar.

```powershell
docker compose up -d              # starten
docker compose ps                 # Stand (Healthcheck „healthy“)
uv run heizung-mpc db-migrieren   # Schema anlegen bzw. aktualisieren (Alembic)
uv run heizung-mpc db-status      # Zeilen je Tabelle, letzte Läufe
docker compose down               # stoppen (Daten bleiben im Volume)
```

Sicherung und Wiederherstellung (Werte aus `.env` einsetzen):

```powershell
docker compose exec db pg_dump -U <POSTGRES_USER> -d <POSTGRES_DB> -Fc -f /tmp/heizung.dump
docker compose cp db:/tmp/heizung.dump .\heizung.dump
# Wiederherstellen (überschreibt die Tabellen):
docker compose cp .\heizung.dump db:/tmp/heizung.dump
docker compose exec db pg_restore -U <POSTGRES_USER> -d <POSTGRES_DB> --clean --if-exists /tmp/heizung.dump
```

Tests mit Datenbank starten automatisch ein eigenes Wegwerf-Postgres (testcontainers,
braucht Docker) – nie gegen die echte Datenbank. Nur Tests ohne DB: `uv run pytest -m "not db"`.

## Prod-Instanz

Einrichtung, Dienste und Deploy auf einem eigenen Server: siehe `deploy/README.md`.

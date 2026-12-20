# Heizungs-MPC

Raummodell und modellprädiktive Regelung (MPC) für Heizkörper mit SONOFF TRVZB und SNZB-02D in Home Assistant (Zigbee2MQTT). Die Daten kommen aus dem Verlauf von Home Assistant. Ein Dienst (`heizung-mpc regler`) steuert die Räume mit dem Modell direkt; ein bestehender HA-Blueprint ist die Rückfallebene und übernimmt, wenn der Schalter eines Raums aus ist, der Dienst ausfällt oder ein Abbruch-Kriterium greift.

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
Alle Daten liegen in der PostgreSQL-Datenbank (siehe unten); diese Befehle lesen Home Assistant
nur. Konfiguration und Berichte liegen unter `privat/` (nicht im Repo).

```powershell
uv run heizung-mpc aktualisieren   # export → aufbereiten → bewerten (täglicher Ablauf)

uv run heizung-mpc export          # nur Neues aus HA holen (inkrementell, ohne Doppelte)
uv run heizung-mpc standort        # Standort für die Sonnenhöhe nach privat/config/standort.toml
uv run heizung-mpc aufbereiten     # Minutenraster je Raum, nur der neue Zeitraum (--voll: alles,
                                   # --ab 2026-12-09T21:32: alles ab diesem Zeitpunkt)
uv run heizung-mpc nachtraining    # aktive Rezepte (config/aktive_modelle.toml) neu schätzen
uv run heizung-mpc bewerten        # Vorhersagetest mit den aktiven Modellen; neue Tage kommen
                                   # automatisch als Testtage dazu (--kalibrieren: Intervalle neu)
uv run heizung-mpc fit             # nur Entwicklung und Labor: Modellbau in Stufen (wenige
                                   # Minuten), Ergebnis als Versuch, danach bewerten
```

Rohdaten werden zusätzlich tageweise als Parquet archiviert (`PARQUET_ARCHIV=true` in `.env`);
`uv run heizung-mpc db-import` liest ein solches Archiv idempotent in die Datenbank.
Harte Ausschlüsse (Zeiträume, die nicht in den Modell-Fit dürfen) stehen in
`privat/config/ausschluesse.toml`; Format siehe `config/ausschluesse.beispiel.toml`. Nach einer
Änderung dort: `uv run heizung-mpc aufbereiten --voll`.
Raumeigene Fensterkontakte, die später dazukommen, stehen in `privat/config/fenster.toml`
(Format: `config/fenster.beispiel.toml`); sie werden dann mit abgerufen und ersetzen für den
Raum ab ihrer ersten Meldung den bisherigen Fenster-Eingang.

## Regler (direkte Steuerung mit dem Modell)
Der Dienst plant jede Minute je Raum mit dem aktiven Modell einen Heizpuls (Ventilöffnung und
Dauer) und löst ihn über ein Skript in Home Assistant aus – nur in Räumen, deren Schalter
„Modell steuert“ an ist. Was er in Home Assistant aufrufen darf, steht abschließend in
`regler/schreiben.py`; die Namen der Helfer kommen aus `privat/config/regler.toml` (Format:
`config/regler.beispiel.toml`). Ohne diese Datei plant er nur zur Probe und schreibt nichts.
Regeln, Abbruch-Kriterien und alle Entscheidungen dazu: `PLAN.md`, „Direkte Steuerung mit dem
Modell“.

```powershell
uv run heizung-mpc regler --probe --runden 5   # nur planen und protokollieren, nichts auslösen
uv run heizung-mpc regler                      # der Dienst (auf dem Server eine systemd-Unit)
uv run heizung-mpc regler-probe --tage 3       # Planer im geschlossenen Kreis (Strecke = Modell)
uv run heizung-mpc regelguete                  # Regelgüte: Modell-Regler neben dem Blueprint
uv run heizung-mpc eigene-pulse                # Pulse des Reglers: Vorhersage gegen Messung
```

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
  ansicht/          was die neue Oberfläche zeigt, ohne Oberfläche (daher prüfbar)
    worte.py          Wörter und Zahlen; ein Wort hat eine Bedeutung („passt“ = ± 0,1 K)
    stoerungen.py     Störungen und wann sie verschwinden
    raum.py           ein Raum zu einem Zeitpunkt: Vorhersage und Urteil mit dem Planer
    zeitleiste.py     Bereich „Räume“ als Diagrammdaten
    jetzt.py          Bereich „Jetzt“
    modell.py         Bereich „Modell“: Änderungen, Auffälliges, Parameter, Bewertung
    betrieb.py        Bereich „Betrieb“: Nachtraining, Läufe, Deploy
    diagramm.py       Bausteine der Diagrammdaten (Treppen, Bänder, Pulse, Achsen)
    daten.py          Raumdaten aller Räume, einmal je Datenstand geladen
  regler/           direkte Steuerung mit dem Modell
    dienst.py         der Dienst: jede Minute Daten holen, je Raum planen, Puls auslösen, einen
                      laufenden Puls nachstellen (Ende verschieben, „ohne Wirkung“ schließen),
                      Abbruch-Kriterien prüfen, alles protokollieren
    planer.py         Wahl des Heizpulses (Öffnung, Dauer) aus der Vorhersage des aktiven
                      Modells; rein rechnerisch. `beurteile` prüft einen vorgegebenen Puls
                      mit denselben Regeln („Puls durchrechnen“), `fuehre` rechnet die beste
                      Restdauer eines laufenden Pulses
    sperre.py         Warten nach einem Puls bis zur Spitze (Dienst und Oberfläche)
    abbruch.py        Abbruch-Kriterien (Raum zurück an den Blueprint) und der Hinweis
                      „Steigt ohne Puls“
    schreiben.py      die einzigen Aufrufe, die in Home Assistant etwas ändern (Erlaubnisliste)
    namen.py          Namen der Helfer und des Puls-Skripts aus der privaten Konfiguration
    einmessen.py      neuen Raum einmessen: feste Pulstabelle statt Planer, eigener Befehl
    probe.py          Probe des Planers im geschlossenen Kreis (Strecke = aktives Modell)
  ui/               Oberfläche (NiceGUI + Plotly, optionales Extra „ui“)
    neu/              neue Oberfläche unter `/neu`: Jetzt, Räume, Modell, Betrieb, im Labor
                      zusätzlich „Labor“ (`diagramm.js` zeichnet, `stil.css` enthält die Farben)
    app.py            bisherige Seiten, Anmeldung, „Daten aktualisieren“
    anmeldung.py      Passwort-Hash (scrypt), Sitzungs-Cookie, Sperre nach Fehlversuchen
    abbildungen.py    Plotly-Diagramme
    regler_seite.py   Seite „Regler“: Stand der direkten Steuerung je Raum
    kandidaten_seite.py   Seite „Kandidaten“ (nur Labor): laufende Bewertung der Kombinationen
    labor_auswertungen.py  Berichte und Identifizierbarkeit (nur Entwicklung und Labor)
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

**Neue Oberfläche (`/neu`, parallel zu den bisherigen Seiten):** vier Bereiche für Handy und PC, nur
lesend. Was sie zeigt und welche alte Anzeige wohin gewandert ist, steht in
[docs/ui-bestand.md](docs/ui-bestand.md). Ohne Datenbank ansehen, mit erfundenen Daten:

```powershell
python scripts/ui_demo.py 8099            # wie im Labor; mit „prod“ oder „stoerung“ als 2. Argument
```

Die Schrift Barlow (SIL Open Font License, Text in `ui/neu/schrift/OFL.txt`) wird mitgeliefert, als
lateinischer Teilsatz von Google Fonts; die Oberfläche fragt nie einen fremden Server. Zeichen, die
ihr fehlen (√, ≤, →, griechische Buchstaben), kommen aus der Ausweichschrift in `stil.css`.

**Bisherige Seiten:**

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
- **Regler:** je Raum der Stand des letzten Takts (wer steuert, Schalter, Fühler, Soll,
  Entscheidung, nächster möglicher Puls), der letzte Puls mit Vorhersage gegen Messung, die
  letzte Rückschaltung und die Zähler von heute.
- **Weitere Seiten:** Identifizierbarkeit (Residuen, Profil-Likelihood), Berichte, Deploy
  (Protokoll des Pull-Deploys); nur im Labor Kandidaten; mit Passwort Störfaktor.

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

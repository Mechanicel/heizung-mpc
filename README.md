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
uv run heizung-mpc aufbereiten     # Minutenraster je Raum, nur der neue Zeitraum (--voll: alles)
uv run heizung-mpc fit             # Raummodell schätzen (dauert ~20 min), danach bewerten
uv run heizung-mpc bewerten        # Vorhersagetest mit den aktiven Modellen; neue Tage kommen
                                   # automatisch als Testtage dazu (--kalibrieren: Intervalle neu)
```

Rohdaten werden zusätzlich tageweise als Parquet archiviert (`PARQUET_ARCHIV=true` in `.env`);
`uv run heizung-mpc db-import` liest ein solches Archiv idempotent in die Datenbank.
Harte Ausschlüsse (Zeiträume, die nicht in den Modell-Fit dürfen) stehen in
`privat/config/ausschluesse.toml`; Format siehe `config/ausschluesse.beispiel.toml`. Nach einer
Änderung dort: `uv run heizung-mpc aufbereiten --voll`.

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

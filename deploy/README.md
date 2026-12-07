# Prod-Instanz einrichten

Die Prod-Instanz läuft auf einem eigenen Linux-Server (z. B. ein LXC) mit eigener Datenbank.
Sie holt den Verlauf selbst aus Home Assistant (nur lesend), bereinigt die Daten, bewertet die
aktiven Modelle und trainiert sie nachts nach. Versuche laufen nur in der Entwicklung
(`APP_MODE=dev`).

Adressen, Domains und Zugangsdaten stehen nicht in diesem Repo.

## Was läuft

| Unit | Wann | Was |
|---|---|---|
| `heizung-ui.service` | dauerhaft | Oberfläche auf `UI_HOST:UI_PORT` (hinter HTTPS-Reverse-Proxy) |
| `heizung-taeglich.timer` | täglich 04:30 | `aktualisieren` (Abruf aus HA, Bereinigung, Erkennung, Bewertung), danach `nachtraining` |
| `heizung-deploy.timer` | alle 5 min | `deploy/pull_deploy.sh`: neuer Commit auf `main` mit grüner CI wird eingespielt |

Alle Rechenjobs laufen mit niedriger Priorität (`Nice`, `CPUWeight`, `IOWeight`).

## Neu aufsetzen, Schritt für Schritt

1. **Grundsystem** (als root): Updates, Zeitzone, ein Benutzer mit sudo, Docker mit Compose,
   git, curl, [uv](https://docs.astral.sh/uv/).
2. **Repos klonen** (als dieser Benutzer, ins Home-Verzeichnis):
   ```bash
   git clone https://github.com/<besitzer>/heizung-mpc.git
   git clone git@github.com:<besitzer>/heizung-mpc-privat.git   # Deploy Key, nur lesen
   ```
   Das private Repo enthält nur die privaten Einstellungen (`ausschluesse.toml`,
   `standort.toml`, `blueprint.toml`, `gebaeude.toml`).
3. **`.env` anlegen** aus `.env.example`:
   - `APP_MODE=prod`
   - `HA_URL` = interne Adresse von Home Assistant, `HA_TOKEN` = eigener Token für Prod
   - `POSTGRES_PASSWORD` und `UI_SESSION_SECRET` als lange Zufallswerte, direkt in die Datei
     erzeugen (nicht anzeigen), z. B.:
     ```bash
     printf 'POSTGRES_PASSWORD=%s\n' "$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')" >> .env
     printf 'UI_SESSION_SECRET=%s\n' "$(python3 -c 'import secrets; print(secrets.token_hex(32))')" >> .env
     ```
   - `UI_HOST=0.0.0.0`, `UI_COOKIE_SECURE=true`, `UI_HINTER_PROXY=true`
   - `KONFIG_DIR` = Ordner des privaten Repos, `DATA_DIR` = Ordner für Berichte und Plots
   - `PARQUET_ARCHIV=false` (die Rohdaten liegen in der Datenbank)
   - `DEPLOY_PROTOKOLL` = Pfad des Deploy-Protokolls
   - `chmod 600 .env`
4. **Datenbank starten:**
   ```bash
   docker compose --env-file .env -f deploy/docker-compose.yml up -d
   ```
5. **Programm einrichten:**
   ```bash
   uv sync --extra ui --no-dev
   uv run heizung-mpc db-migrieren      # Schema per Alembic
   uv run heizung-mpc check             # Verbindung zu Home Assistant
   ```
6. **Erst-Import und erstes Training:**
   ```bash
   uv run heizung-mpc aktualisieren     # holt den ganzen Verlauf (dauert), bereinigt
   uv run heizung-mpc nachtraining      # trainiert die aktiven Modelle
   uv run heizung-mpc aktualisieren     # bewertet mit den neuen Modellen
   ```
7. **Units installieren und aktivieren:**
   ```bash
   ./deploy/install.sh
   sudo systemctl enable --now heizung-ui.service heizung-taeglich.timer heizung-deploy.timer
   ```
   `install.sh` erlaubt dem Benutzer genau einen sudo-Befehl ohne Passwort: den Neustart
   der Oberfläche.
8. **Reverse-Proxy** auf `Server:8080` zeigen lassen (HTTPS, Websockets, Zugriff nur aus dem
   Heimnetz). Beim ersten Aufruf wird das Passwort der Oberfläche festgelegt.

## SSH und Rechte

- Anmeldung nur per Schlüssel als normaler Benutzer; Root-Login und Passwort-Login sind im
  sshd abgeschaltet (`/etc/ssh/sshd_config.d/`). Reihenfolge beim Einrichten: erst den
  Schlüssel für den Benutzer hinterlegen und in einer zweiten Sitzung samt sudo testen, dann
  abschalten und erneut testen.
- Docker läuft nur über sudo (der Benutzer ist nicht in der Gruppe `docker`).
- Die `.env` gehört dem Benutzer und ist nur für ihn lesbar (`chmod 600`).

## Deploy

Der Server zieht selbst (kein Runner im Heimnetz): alle 5 Minuten `git fetch` auf `main` ohne
Zugangsdaten. Ein neuer Commit wird nur eingespielt, wenn alle Check-Runs der CI auf GitHub
abgeschlossen und erfolgreich sind (öffentliche API, höchstens eine Abfrage je Lauf).
Ablauf: `uv sync` → `heizung-mpc db-migrieren` (Alembic) → Neustart der Oberfläche →
Rauchtest (`/healthz` antwortet, Datenbank erreichbar). Schlägt etwas fehl, wird der letzte
funktionierende Commit wieder eingespielt und der Fehler protokolliert. Ein abgelehnter
Commit wird nicht erneut versucht; erst der nächste Commit zählt wieder. Während des
täglichen Rechenlaufs wird nicht deployt.

Das Protokoll (`DEPLOY_PROTOKOLL`) zeigt die Oberfläche unter „Deploy“.

Geänderte systemd-Units (`deploy/systemd/`) werden nicht automatisch installiert, weil das
Root-Rechte braucht. Das Protokoll weist darauf hin; dann einmal `./deploy/install.sh`
ausführen.

## Aktive Modelle

`config/aktive_modelle.toml` legt je Raum Struktur und Variante fest. „Aktivieren“ heißt:
diese Datei ändern und committen. Nach dem Deploy übernimmt das nächste `nachtraining` das
neue Rezept; die Parameter schätzt die Instanz aus ihren eigenen Daten.

## Logs und Zustand

```bash
systemctl list-timers 'heizung-*'            # nächste Läufe
journalctl -u heizung-taeglich.service -n 100
journalctl -u heizung-ui.service -f
journalctl -u heizung-deploy.service -n 50
uv run heizung-mpc db-status                 # Schema-Version, Zeilen, letzte Läufe
```

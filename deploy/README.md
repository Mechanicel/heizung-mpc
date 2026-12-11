# Prod-Instanz einrichten

Die Prod-Instanz läuft auf einem eigenen Linux-Server (z. B. ein LXC) mit eigener Datenbank.
Sie holt den Verlauf selbst aus Home Assistant (nur lesend), bereinigt die Daten, bewertet die
aktiven Modelle und trainiert sie nachts nach. Der Regler-Dienst steuert damit die Räume
direkt: Er ist der einzige Teil, der in Home Assistant etwas auslöst, und nur über die
Erlaubnisliste (`regler/schreiben.py`). Versuche laufen nur in der Entwicklung
(`APP_MODE=dev`).

Adressen, Domains und Zugangsdaten stehen nicht in diesem Repo.

## Was läuft

| Unit | Wann | Was |
|---|---|---|
| `heizung-ui.service` | dauerhaft | Oberfläche auf `UI_HOST:UI_PORT` (hinter HTTPS-Reverse-Proxy) |
| `heizung-regler.service` | dauerhaft | `regler`: jede Minute Daten holen, je Raum planen, Puls auslösen, Abbruch-Kriterien prüfen (PLAN.md „Direkte Steuerung mit dem Modell“) |
| `heizung-taeglich.timer` | täglich 04:30 | `aktualisieren` (Abruf aus HA, Bereinigung, Erkennung, Bewertung, Berichte zu Regelgüte und eigenen Pulsen), danach `nachtraining` |
| `heizung-deploy.timer` | alle 5 min | `deploy/pull_deploy.sh`: neuer Commit auf `main` mit grüner CI wird eingespielt |
| `heizung-lab-ui.service`, `heizung-lab-daten.timer` (05:15), `heizung-lab-kandidaten.timer` (05:45) | Labor | siehe „Labor“ |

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
   `standort.toml`, `blueprint.toml`, `gebaeude.toml`, `regler.toml` mit den Namen der Helfer
   für den Regler, wahlweise `fenster.toml` mit raumeigenen Fensterkontakten; Formate siehe
   `config/*.beispiel.toml`).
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
4. **Datenbank starten.** Der Superuser `postgres` gehört keiner Instanz; sein Passwort
   steht in einer Datei, die nur root liest. Danach Rolle und Datenbank der Instanz anlegen
   (kein Superuser, Zugriff nur auf die eigene Datenbank):
   ```bash
   sudo install -d -m 700 /etc/heizung-mpc
   printf 'PG_ADMIN_PASSWORD=%s\n' "$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')" \
     | sudo tee /etc/heizung-mpc/pg.env >/dev/null && sudo chmod 600 /etc/heizung-mpc/pg.env
   sudo docker compose --env-file /etc/heizung-mpc/pg.env -f deploy/docker-compose.yml up -d
   ./deploy/db/rolle_anlegen.sh .env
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
   Den Regler (`heizung-regler.service`) erst aktivieren, wenn die Helfer, das Puls-Skript und
   der Wächter in Home Assistant eingerichtet sind und ihre Namen in `regler.toml` im privaten
   Repo stehen (Format: `config/regler.beispiel.toml`). Ohne diese Datei plant der Dienst nur
   zur Probe und schreibt nichts.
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

Der Regler wird beim Deploy nicht neu gestartet: Er läuft mit dem Code weiter, mit dem er
gestartet wurde. Nach einer Änderung am Regler, am Modell oder am Rechenkern deshalb von Hand
`sudo systemctl restart heizung-regler.service`. Ein laufender Puls ist davon nicht betroffen
(das Skript in Home Assistant schließt selbst), die Sperre bis zur vorhergesagten Spitze liest
der Dienst aus seinem Protokoll. Nach einer Änderung am Rechenkern übersetzt numba ihn in der
ersten Runde neu (rund 12 s statt 2 s).

Das Protokoll (`DEPLOY_PROTOKOLL`) zeigt die Oberfläche unter „Deploy“.

Geänderte systemd-Units (`deploy/systemd/`, `deploy/lab/systemd/`) installiert das Deploy
selbst (`deploy/install.sh`, braucht sudo ohne Passwort für den Benutzer).

## Labor (zweite Instanz für große Läufe)

Modellbau, Walk-Forward, Profil-Likelihood und Versuche laufen im Labor, nicht in Prod:
eigener Checkout `~/heizung-lab`, eigene `.env` (`APP_MODE=dev`), eigene Datenbank und Rolle
im selben Postgres. Die Rollen sind getrennt: Das Labor kann nicht auf die Prod-Datenbank
zugreifen und umgekehrt. Das Labor holt keine Daten aus Home Assistant: Rohdaten,
bereinigte Daten und das Protokoll des Reglers (für die Auswertung der eigenen Pulse) werden
täglich um 05:15 (nach dem Prod-Lauf) von Prod ins Labor kopiert – nur in diese Richtung.

Für die Live-Anzeige der Oberfläche kann die `.env` des Labors `HA_URL` und einen eigenen
`HA_TOKEN` bekommen (nur lesend; `einrichten.sh` legt sie ohne an). Dabei gilt:

- Die Oberfläche liest die `.env` nur beim Start: nach einer Änderung
  `sudo systemctl restart heizung-lab-ui.service`.
- Home Assistant sperrt eine Adresse nach wiederholten Fehlversuchen (`ip_bans.yaml`). Labor
  und Prod haben dieselbe Adresse: Ein falscher oder abgeschnittener Token im Labor sperrt
  auch Prod aus (HTTP 403 trotz gültigem Token). Prüfen mit `heizung-mpc check`. Aufheben: in
  Home Assistant den Eintrag aus `ip_bans.yaml` löschen und Home Assistant neu starten;
  vorher den Token berichtigen und die Oberfläche neu starten.
- Lehnt Home Assistant ab (HTTP 401 oder 403), hält die Oberfläche den Live-Abruf an und
  sagt, was zu tun ist; sie fragt erst wieder, wenn der Schalter neu eingeschaltet wird.

```bash
./deploy/lab/einrichten.sh           # einmalig (wiederholbar)
heizung-lab daten                    # Daten jetzt kopieren
heizung-lab run lab/thema fit --neu  # Lauf auf einem Commit/Branch starten
heizung-lab status                   # Zustand, Laufzeit, RAM-Spitze
heizung-lab logs                     # Ausgabe des Laufs
```

- Ein Lauf ist eine transiente systemd-Unit (überlebt das Ende der SSH-Sitzung) mit
  niedrigerer Priorität als alle Prod-Units (`Nice=19`, `CPUWeight=10`, `IOWeight=10`).
- Es läuft immer nur ein Lauf; der Checkout steht dabei auf genau dem genannten Commit.
  Jeder Bericht nennt den Commit.
- Grenzen: höchstens `LAB_MAX_PROZESSE` parallele Prozesse (Standard 4), RAM gedrosselt ab
  `LAB_RAM_HOCH` (2,0 GB) und begrenzt auf `LAB_RAM_MAX` (2,6 GB). Gemessen am 11.12.2026: Der
  vollständige Modellbau mit 4 Prozessen braucht in der Spitze 1,3 GB und rund 1,5 min (4 GB
  RAM, 6 Kerne mit niedriger Priorität; am 07.12. vor der ersten Beschleunigung 11 min, danach
  2 min).
- Code-Weg: Entwicklung lokal, Push auf einen Branch `lab/<thema>` (öffentlich, die CI läuft
  mit), Rechnen im Labor auf diesem Commit. Prod deployt nur von `main`.
- Berichte liegen unter `~/heizung-lab/privat/data/` und sind in der Lab-Oberfläche unter
  „Berichte“ lesbar (Port 8081, eigenes Login).
- Laufende Kandidaten-Bewertung: `heizung-lab-kandidaten.timer` startet täglich um 05:45
  `deploy/lab/kandidaten_nacht.sh`. Das Skript wartet auf die Datenkopie und einen freien
  Platz und startet dann als gewöhnlichen Lab-Lauf auf `main`
  `kandidaten --schritte nacht aktivieren bericht`: Walk-Forward aller geschätzten Kombinationen
  je Raum gegen das aktive Modell (gerechnet wird nur der neue Testtag; Seite „Kandidaten“
  der Lab-Oberfläche) und Aktivschalten der je Raum gewählten Kombination – der einfachsten
  der Spitzengruppe (PLAN.md „Bausteine je Raum“, Regel 5) – nur im Labor, über eine eigene
  Rezeptdatei im Datenordner. `config/aktive_modelle.toml` und Prod bleiben unberührt. Die
  Kombinationen müssen im Labor einmal geschätzt sein (`kandidaten --schritte map`). Im
  selben Lauf folgt `stoerprofil --schritte walkforward profil bericht` (PLAN.md „Störprofil“).
- „B2“, „Basis 2“ und „B1“ nicht neu schätzen: Ihre Schätzung liest Struktur und Zusatzgrößen
  aus `config/aktive_modelle.toml`, und dort stehen inzwischen die gewählten Kombinationen. E1
  und die Kombinationen bauen auf der gespeicherten Schätzung von „B2“ auf und lassen sich
  jederzeit neu schätzen (`kandidaten --schritte map --varianten E1 …`).
- Alte Läufe bleiben als beendete Units in systemd stehen (für `heizung-lab status`).
  Aufräumen, ohne einen laufenden Lauf zu treffen:
  ```bash
  systemctl list-units --no-legend --state=exited 'heizung-lab-lauf-*' | awk '{print $1}' \
    | xargs -r sudo systemctl stop
  sudo systemctl reset-failed 'heizung-lab-lauf-*'
  ```

### Messläufe (Laufzeit und gleiche Ergebnisse)

Vor und nach einem Umbau am Rechnen lassen sich Referenzläufe auf denselben Daten
vergleichen. Der Datenstand wird einmal eingefroren (Parquet neben den Berichten), weil die
Labor-Datenbank täglich neu befüllt wird:

```bash
heizung-lab run <commit> messen einfrieren --datenstand ref   # einmalig
heizung-lab run <commit> messen training --datenstand ref     # auch: walkforward, profil,
                                                              # nachtraining, modellbau, bewerten
heizung-lab run <commit> messen vergleich --dateien <a.json> <b.json>
```

- Jeder Lauf schreibt Wanduhr, CPU-Zeit, RAM-Spitze der Unit und die Ergebnisse als JSON nach
  `<daten>/messung/`. Läufe immer auf einen Commit-Hash legen, nicht auf einen Branch-Namen.
- `training`, `walkforward` und `profil` rechnen nur auf dem eingefrorenen Datenstand und
  ändern nichts in der Labor-Datenbank. `training` trainiert alle Räume wie der nächtliche
  Lauf in Prod (ein Prozess, ein Rechenfaden) und weist die Zeit in den übersetzten Kernen
  aus. `nachtraining`, `modellbau` und `bewerten` schreiben in die Labor-Datenbank
  (`nachtraining` setzt dort die aktiven Modelle) – nur starten, wenn das niemanden stört.
- `messen vergleich` meldet jeden Parameter, der um mehr als 0,1 % abweicht, jede
  log-Likelihood über 0,001 und jede Walk-Forward-Kennzahl, die sich in der dritten
  Nachkommastelle unterscheidet. Erwartet wird bei reinem Umstellen: alles bitgleich.
- Nach einer Änderung an `modell/kern.py` oder `modell/raummodell.py` übersetzt numba beim
  ersten Lauf neu (einige Sekunden) – in Läufen mit mehreren Prozessen jeder Prozess für sich.
  Für Zeitmessungen deshalb denselben Lauf zweimal hintereinander starten (`kette … + …`) und
  den zweiten nehmen.
- Profil eines Laufs: `heizung-lab run <commit> py scripts/mit_pyspy.py <ziel.txt> <befehl …>`
  (braucht `uv tool install py-spy`), Auswertung mit `scripts/pyspy_auswerten.py`.

## Aktive Modelle

`config/aktive_modelle.toml` legt je Raum Struktur und Variante fest. „Aktivieren“ heißt:
diese Datei ändern und committen. Nach dem Deploy übernimmt das nächste `nachtraining` das
neue Rezept; die Parameter schätzt die Instanz aus ihren eigenen Daten. Das Labor wählt nachts
frei unter seinen Kandidaten, Prod folgt nicht automatisch: Der nächtliche Lauf des Labors
nennt je Raum in einer Zeile, ob und wie weit seine Wahl vom Rezept in Prod abweicht.

Sicherung beim Nachtraining: Bei unverändertem Rezept wird das neu geschätzte Modell nur
aktiv, wenn es den Vortag (60 min, Starts mit Änderung) höchstens 0,02 K schlechter vorhersagt
als das bisherige. Sonst bleibt das bisherige aktiv; Grund und Parametersprünge über Faktor 2
stehen beim Lauf (`heizung-mpc db-status`) und als Warnung auf der Übersicht.
`heizung-mpc nachtraining --ohne-sicherung` erzwingt die Übernahme (nur nach Freigabe).

## Logs und Zustand

```bash
systemctl list-timers 'heizung-*'            # nächste Läufe
journalctl -u heizung-regler.service -n 50   # Pulse, Rückschaltungen, Hinweise, Rechenzeit
journalctl -u heizung-taeglich.service -n 100
journalctl -u heizung-ui.service -f
journalctl -u heizung-deploy.service -n 50
uv run heizung-mpc db-status                 # Schema-Version, Zeilen, letzte Läufe
```

Von Hand, wenn nötig (beides stört den Regler nicht):

```bash
sudo systemctl start heizung-taeglich.service   # die nächtliche Kette jetzt (rund 1 min)
uv run heizung-mpc aufbereiten --voll           # Minutenraster ganz neu aus den Rohwerten
                                                # (hält die Datensperre einige Sekunden)
```

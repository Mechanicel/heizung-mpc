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

## Daten holen und aufbereiten
Alle Daten und die lokale Konfiguration liegen unter `privat/` (nicht im Repo).

```powershell
uv run heizung-mpc export        # Verlauf tageweise nach privat/data/raw/ (nur fehlende Tage)
uv run heizung-mpc standort      # Standort für die Sonnenhöhe nach privat/config/standort.toml
uv run heizung-mpc aufbereiten   # 1-Minuten-Tabellen je Raum + Übersichtsplots je Tag
```

Harte Ausschlüsse (Zeiträume, die nicht in den Modell-Fit dürfen) stehen in
`privat/config/ausschluesse.toml`; Format siehe `config/ausschluesse.beispiel.toml`.

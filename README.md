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

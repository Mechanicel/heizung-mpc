"""Seite „Regler“: direkte Steuerung mit dem Modell je Raum – wer steuert, letzter Stand des
Planers, letzter Puls mit Vorhersage gegen Messung, letzte Rückschaltung.

Die Seite liest nur das Protokoll des Reglers und das Minutenraster; sie schaltet nichts.
Sichtbar, sobald der Regler etwas protokolliert hat.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import pandas as pd
from nicegui import ui
from sqlalchemy import Engine

from .. import abfragen
from ..entitaeten import RAEUME, RAUMNAMEN

PFAD = "/regler"


def sichtbar(eng: Engine) -> bool:
    try:
        return abfragen.regler_stand(eng) is not None
    except Exception:  # noqa: BLE001 – Datenbank ohne die Tabelle: Seite ausblenden
        return False


def _z(v, stellen: int = 2, einheit: str = "") -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    return f"{v:.{stellen}f}".replace(".", ",") + einheit


def raum_text(stand: dict) -> list[str]:
    """Zeilen zu einem Raum (ohne Oberfläche, damit prüfbar)."""
    zeilen = []
    letzter = stand.get("letzter")
    if letzter:
        wer = "Modell" if letzter["steuert"] else "Blueprint (der Regler plant nur zur Probe)"
        zeilen.append(f"Es steuert: {wer}. Letzter Eintrag {letzter['ts']:%d.%m. %H:%M}: "
                      f"{letzter['art']}" + (f" – {letzter['daten'].get('grund')}"
                                             if letzter["daten"].get("grund") else ""))
    puls = stand.get("puls")
    if puls:
        d = puls["daten"]
        gemessen = stand.get("gemessen_max")
        zeilen.append(
            f"Letzter {'Puls' if puls['steuert'] else 'geplanter Puls (Probe)'} "
            f"{puls['ts']:%d.%m. %H:%M}: {d.get('oeffnung')} % für {d.get('dauer_s')} s bei "
            f"{_z(d.get('temperatur'))} °C, Soll {_z(d.get('soll'), 1)} °C. Vorhersage: Spitze "
            f"{_z(d.get('spitze'))} °C nach {d.get('spitze_min')} min, obere Grenze "
            f"{_z(d.get('oben'))} °C" + (f"; gemessen seither höchstens {_z(gemessen, 1)} °C"
                                        if gemessen is not None else "") + ".")
    zurueck = stand.get("zurueck")
    if zurueck:
        zeilen.append(f"Letzte Rückschaltung {zurueck['ts']:%d.%m. %H:%M}: "
                      f"{zurueck['daten'].get('grund', '')}")
    heute = stand.get("heute") or {}
    if heute:
        zeilen.append(f"Heute: {heute.get('pulse', 0)} Pulse des Modells, "
                      f"{heute.get('probe', 0)} nur geplant, {heute.get('fehler', 0)} Fehler.")
    return zeilen


def einrichten(eng: Engine, kopf: Callable[[str], None]) -> None:
    @ui.page(PFAD)
    def regler_seite() -> None:
        kopf(PFAD)
        stand = abfragen.regler_stand(eng)
        if stand is None:
            ui.label("Der Regler hat noch nichts protokolliert.").classes("p-6 text-slate-600")
            return
        with ui.column().classes("p-6 gap-4 w-full"):
            ui.label("Regler: direkte Steuerung mit dem Modell").classes("text-xl font-semibold")
            ui.label("Ein Raum wird nur gesteuert, wenn sein Schalter „Modell steuert“ in Home "
                     "Assistant an ist; ein- und ausgeschaltet wird dort. Abbruch-Kriterien: "
                     "mehr als 0,4 K über Soll nach eigenem Heizen, mehr als 2 h mehr als 0,4 K "
                     "unter Soll, Raumfühler 60 min stumm – dann geht der Raum zurück an den "
                     "Blueprint.").classes("text-slate-600 text-sm")
            for k in RAEUME:
                s = stand.get(k)
                if not s:
                    continue
                with ui.card().classes("w-full"):
                    ui.label(RAUMNAMEN[k]).classes("text-lg font-semibold")
                    for zeile in raum_text(s):
                        ui.label(zeile)
                    verlauf = s.get("verlauf")
                    if isinstance(verlauf, pd.DataFrame) and len(verlauf):
                        ui.plotly({
                            "data": [
                                {"x": [str(t) for t in verlauf.index],
                                 "y": verlauf["vorhersage"].tolist(), "name": "Vorhersage",
                                 "mode": "lines"},
                                {"x": [str(t) for t in verlauf.index],
                                 "y": verlauf["gemessen"].tolist(), "name": "Fühler",
                                 "mode": "lines", "line": {"shape": "hv"}}],
                            "layout": {"height": 260, "margin": {"l": 40, "r": 10, "t": 10,
                                                                "b": 30},
                                       "yaxis": {"title": "°C"}}}).classes("w-full")

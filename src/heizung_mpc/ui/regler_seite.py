"""Seite „Regler“: direkte Steuerung mit dem Modell je Raum – Stand des letzten Takts (wer
steuert, Schalter, Fühler, Soll, Entscheidung, nächster möglicher Puls), letzter Puls mit
Vorhersage gegen Messung, letzte Rückschaltung, Zähler von heute.

Der Stand kommt aus dem „letzten Takt“, den der Dienst jede Minute überschreibt; das Protokoll
in der Datenbank hält nur Änderungen fest. Die Seite schaltet nichts und erneuert sich selbst.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import pandas as pd
from nicegui import ui
from sqlalchemy import Engine

from .. import abfragen
from ..entitaeten import RAEUME, RAUMNAMEN
from ..konfig import TZ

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


ART_TEXT = {"puls": "Puls gesendet", "probe": "Probe-Puls (nur geplant, Blueprint steuert)",
            "kein_puls": "kein Puls", "warten": "wartet", "zurueck": "Raum zurückgegeben",
            "fehler": "Fehler"}
TAKT_ALT_MIN = 3  # älter: Der Dienst hat den Raum nicht mehr gelesen


def _uhr(wert, sekunden: bool = False) -> str:
    if not wert:
        return "–"
    t = pd.Timestamp(wert)
    t = t.tz_localize("UTC") if t.tzinfo is None else t
    return f"{t.tz_convert(TZ):%H:%M:%S}" if sekunden else f"{t.tz_convert(TZ):%d.%m. %H:%M}"


def takt_text(takt: dict | None, runde: dict | None, jetzt: pd.Timestamp | None = None
              ) -> list[str]:
    """Der Stand des letzten Takts in Worten."""
    if not takt:
        return []
    jetzt = jetzt if jetzt is not None else pd.Timestamp.now(tz=TZ)
    alter = (jetzt - pd.Timestamp(takt["zeit"])).total_seconds() / 60
    schalter = {"on": "an", "off": "aus"}.get(takt.get("schalter"), "nicht lesbar")
    wer = "Modell" if takt.get("steuert") else "Blueprint (der Regler plant nur zur Probe)"
    zeilen = []
    if alter > TAKT_ALT_MIN:
        zeilen.append(f"ACHTUNG: Der Dienst hat diesen Raum seit {alter:.0f} min nicht mehr "
                      "gelesen. Der Stand unten ist alt; steuert das Modell, greift nach 5 min "
                      "der Wächter in Home Assistant.")
    zeilen.append(
        f"Es steuert: {wer}. Schalter in Home Assistant: {schalter} seit "
        f"{_uhr(takt.get('schalter_seit'))}, vom Dienst gelesen um "
        f"{_uhr(takt['zeit'], True)}.")
    art = ART_TEXT.get(takt.get("art"), str(takt.get("art")))
    zeilen.append(f"Letzte Entscheidung {_uhr(takt['zeit'], True)}: {art}"
                  + (f" – {takt['grund']}" if takt.get("grund") else "") + ".")
    werte = (f"Fühler {_z(takt.get('fuehler'), 1)} °C, Soll {_z(takt.get('soll'), 1)} °C, "
             f"vom Modell geschätzt {_z(takt.get('temperatur'))} °C")
    if takt.get("hoechster") is not None:
        werte += (f"; Vorhersage der nächsten 90 min: höchstens {_z(takt.get('hoechster'))} °C, "
                  f"mindestens {_z(takt.get('tiefster'))} °C")
    zeilen.append(werte + ".")
    puls = "Puls läuft gerade" if takt.get("puls_laeuft") else "kein Puls läuft"
    frei = takt.get("naechster_puls_ab")
    if frei and pd.Timestamp(frei) > pd.Timestamp(takt["zeit"]):
        puls += f"; nächster Puls frühestens {_uhr(frei, True)}"
    elif not takt.get("puls_laeuft"):
        puls += "; ein Puls ist ab sofort möglich"
    zeilen.append(f"Ventil {_z(takt.get('ventil'), 0)} %, Thermostat "
                  f"{takt.get('hvac_action') or '–'}, {puls}.")
    if runde and runde.get("daten_frisch") is False:
        zeilen.append("Hinweis: In der letzten Runde lief ein anderer Datenlauf; geplant "
                      f"wurde mit den vorhandenen Daten ({_z(takt.get('daten_alter_min'), 0)} "
                      "min alt).")
    if runde and runde.get("lebenszeichen") is False:
        zeilen.append("ACHTUNG: Das Lebenszeichen konnte in der letzten Runde nicht gedrückt "
                      "werden.")
    return zeilen


def zaehler_text(heute: dict, takt: dict | None, jetzt: pd.Timestamp | None = None) -> str:
    """Zähler von heute (lokale Zeit): Pulse, Probe-Pulse, Entscheidungen ohne Puls nach
    Grund, Fehler, Rückschaltungen."""
    jetzt = jetzt if jetzt is not None else pd.Timestamp.now(tz=TZ)
    text = (f"Heute: {heute.get('pulse', 0)} Pulse gesendet, {heute.get('probe', 0)} "
            f"Probe-Pulse (Blueprint steuert), {heute.get('fehler', 0)} Fehler, "
            f"{heute.get('zurueck', 0)} Rückschaltungen.")
    zaehler = (takt or {}).get("zaehler") or {}
    if (takt or {}).get("zaehler_tag") == f"{jetzt:%Y-%m-%d}":
        ohne = {k.split(": ", 1)[1]: n for k, n in zaehler.items()
                if k.startswith(("kein_puls: ", "warten: "))}
        if ohne:
            text += " Takte ohne Puls: " + "; ".join(
                f"{n}× {g}" for g, n in sorted(ohne.items(), key=lambda x: -x[1])) + "."
    return text


def raum_text(stand: dict, jetzt: pd.Timestamp | None = None) -> list[str]:
    """Zeilen zu einem Raum (ohne Oberfläche, damit prüfbar)."""
    zeilen = takt_text(stand.get("takt"), stand.get("runde"), jetzt)
    letzter = stand.get("letzter")
    if letzter and not zeilen:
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
        zeilen.append(zaehler_text(heute, stand.get("takt"), jetzt))
    return zeilen


def einrichten(eng: Engine, kopf: Callable[[str], None]) -> None:
    @ui.page(PFAD)
    def regler_seite() -> None:
        kopf(PFAD)
        if abfragen.regler_stand(eng) is None:
            ui.label("Der Regler hat noch nichts protokolliert.").classes("p-6 text-slate-600")
            return

        @ui.refreshable
        def inhalt() -> None:
            _inhalt(abfragen.regler_stand(eng) or {})

        inhalt()
        ui.timer(30, inhalt.refresh)


def _inhalt(stand: dict) -> None:
    """Der Inhalt der Seite; wird alle 30 s neu aufgebaut."""
    with ui.column().classes("p-6 gap-4 w-full"):
        ui.label("Regler: direkte Steuerung mit dem Modell").classes("text-xl font-semibold")
        ui.label("Ein Raum wird nur gesteuert, wenn sein Schalter „Modell steuert“ in Home "
                 "Assistant an ist; ein- und ausgeschaltet wird dort. Abbruch-Kriterien: "
                 "mehr als 0,4 K über Soll nach eigenem Heizen, mehr als 2 h mehr als 0,4 K "
                 "unter Soll, Raumfühler 180 min stumm – dann geht der Raum zurück an den "
                 "Blueprint.").classes("text-slate-600 text-sm")
        for k in RAEUME:
            s = stand.get(k)
            if not s:
                continue
            with ui.card().classes("w-full"):
                ui.label(RAUMNAMEN[k]).classes("text-lg font-semibold")
                for zeile in raum_text(s):
                    ui.label(zeile).classes(
                        "text-red-700 font-semibold" if zeile.startswith("ACHTUNG") else "")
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

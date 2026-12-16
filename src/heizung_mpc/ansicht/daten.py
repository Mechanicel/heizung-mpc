"""Raumdaten für die Oberfläche: alle Räume einmal je Datenstand laden und behalten.

Das Laden dauert eine bis zwei Sekunden, und jeder Raum braucht auch die Fühler der anderen.
Deshalb lädt immer nur ein Faden, dann gleich alle Räume, und alle Seiten teilen sich das
Ergebnis, bis neue Minuten da sind.
"""

from __future__ import annotations

import threading

import pandas as pd
from sqlalchemy import Engine

from .. import abfragen
from ..db import rohwerte
from ..entitaeten import RAEUME
from ..modell.raumdaten import RaumDaten, lade_raumdaten, zwischenspeicher

_SPERRE = threading.Lock()
_STAND: dict = {"schluessel": None, "raeume": {}}


def raumdaten(eng: Engine) -> dict[str, RaumDaten]:
    """Raumdaten je Raum (nicht verändern); Räume ohne Daten fehlen."""
    with _SPERRE:
        schluessel = (id(eng), rohwerte.export_ende(eng), abfragen.letzter_zeitpunkt(eng))
        if _STAND["schluessel"] != schluessel:
            raeume = {}
            with zwischenspeicher():
                for k in RAEUME:
                    try:
                        raeume[k] = lade_raumdaten(k, eng=eng)
                    except RuntimeError:  # noch keine aufbereiteten Daten
                        continue
            _STAND["raeume"], _STAND["schluessel"] = raeume, schluessel
        return dict(_STAND["raeume"])


def sollreihe(df: pd.DataFrame) -> pd.Series:
    """Gültiges Soll je Minute: Bei ausgeschaltetem Thermostat (Fenster offen) zeigt das
    Gerät den Frostschutz – dann gilt das Soll von davor weiter."""
    aus = df["thermostat_aus"].fillna(False).astype(bool)
    return df["soll"].where(~aus).ffill()


def letzter_wert(werte) -> float | None:
    """Letzter vorhandener Wert einer Reihe."""
    w = pd.Series(werte).dropna()
    return float(w.iloc[-1]) if len(w) else None

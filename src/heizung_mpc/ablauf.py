"""Gesamtablauf „Daten aktualisieren“: export → aufbereiten → bewerten.

Jeder Schritt ist ein eigener Datenlauf (Sperre, Protokoll in `laeufe`). Dieselbe Funktion
nutzt später die Oberfläche (Knopf „Daten aktualisieren“); `ausgabe` meldet den Fortschritt.
"""

from __future__ import annotations

from .entitaeten import RAEUME


def aktualisieren(eng, ha, ausgabe=print, raeume: list[str] | None = None) -> dict:
    from .bewertung.bewerten import bewerten
    from .daten.aufbereitung import bereite_auf
    from .daten.export import exportiere_db

    raeume = raeume or list(RAEUME)
    ausgabe("1/3 Export aus Home Assistant (nur lesend)")
    exp = exportiere_db(ha, eng, ausgabe=ausgabe)
    ausgabe("2/3 Aufbereiten")
    minuten = bereite_auf(eng, ausgabe=ausgabe)
    ausgabe("3/3 Bewerten mit den aktiven Modellen")
    bewerten(eng, raeume, ausgabe=ausgabe)
    return {"export": exp, "minuten": minuten}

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
    from .db import modelle as dbm

    mit_modell = [k for k in raeume if dbm.lade_final(eng, k) is not None]
    if mit_modell:
        ausgabe("3/3 Bewerten mit den aktiven Modellen")
        bewerten(eng, mit_modell, ausgabe=ausgabe)
    else:
        ausgabe("3/3 Bewerten übersprungen: noch kein aktives Modell (erst `nachtraining`)")
    return {"export": exp, "minuten": minuten}

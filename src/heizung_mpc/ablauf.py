"""Gesamtablauf „Daten aktualisieren“: export → aufbereiten → bewerten → Regelgüte.

Jeder Schritt ist ein eigener Datenlauf (Sperre, Protokoll in `laeufe`). Abruf und
Aufbereitung halten die Sperre „datenlauf“ nur kurz und warten bis zu `SPERRE_WARTEN_S` auf
sie (der Regler holt sie jede Minute für etwa eine Sekunde); die Bewertung läuft unter der
eigenen Sperre „auswertung“ und hält den Abruf des Reglers nicht auf. Dieselbe Funktion
nutzt später die Oberfläche (Knopf „Daten aktualisieren“); `ausgabe` meldet den Fortschritt.
"""

from __future__ import annotations

from .entitaeten import RAEUME

SPERRE_WARTEN_S = 90.0


def aktualisieren(eng, ha, ausgabe=print, raeume: list[str] | None = None) -> dict:
    from .bewertung.bewerten import bewerten
    from .daten.aufbereitung import bereite_auf
    from .daten.export import exportiere_db

    raeume = raeume or list(RAEUME)
    ausgabe("1/3 Export aus Home Assistant (nur lesend)")
    exp = exportiere_db(ha, eng, ausgabe=ausgabe, warten=SPERRE_WARTEN_S)
    ausgabe("2/3 Aufbereiten")
    minuten = bereite_auf(eng, ausgabe=ausgabe, warten=SPERRE_WARTEN_S)
    from .db import modelle as dbm

    mit_modell = [k for k in raeume if dbm.lade_final(eng, k) is not None]
    if mit_modell:
        ausgabe("3/3 Bewerten mit den aktiven Modellen")
        bewerten(eng, mit_modell, ausgabe=ausgabe)
    else:
        ausgabe("3/3 Bewerten übersprungen: noch kein aktives Modell (erst `nachtraining`)")
    # Regelgüte (liest nur): Bericht mit den Kennzahlen des Modell-Reglers neben dem Blueprint
    from .bewertung import regelguete

    try:
        ausgabe(f"Regelgüte: {regelguete.lauf(eng, raeume, ausgabe=ausgabe)}")
    except Exception as e:  # noqa: BLE001 – der Bericht darf den Ablauf nicht aufhalten
        ausgabe(f"Regelgüte nicht gerechnet: {type(e).__name__}: {e}")
    # Eigene Pulse (liest nur): Vorhersage des Reglers gegen die Messung, jeden Morgen
    # fortgeschrieben – je Raum, Öffnung, einzeln gegen Folgepuls und je Tag
    from .bewertung import eigene_pulse

    try:
        ausgabe(f"Eigene Pulse: {eigene_pulse.lauf(eng, raeume, ausgabe=ausgabe)}")
    except Exception as e:  # noqa: BLE001 – der Bericht darf den Ablauf nicht aufhalten
        ausgabe(f"Eigene Pulse nicht gerechnet: {type(e).__name__}: {e}")
    return {"export": exp, "minuten": minuten}

"""Warten nach einem Puls: wann der Dienst gar nicht erst plant.

Nach einem Puls wird erst neu geplant, wenn die vorhergesagte Spitze vorbei ist (kein neuer
Puls; einen noch laufenden stellt der Dienst nach, `dienst._fuehre`). Ein deutlich höheres Soll
hebt das Warten auf, sobald kein Puls mehr läuft: Das ist
ein neuer Auftrag, und die Wärme des alten Pulses kennt das Modell. Der Dienst
(`regler.dienst`) und das Urteil der Oberfläche („Puls durchrechnen“) nutzen dieselben
Funktionen.
"""

from __future__ import annotations

import math

import pandas as pd

SOLL_SPRUNG = 0.25  # K: ab so viel mehr Soll als beim letzten Puls fällt dessen Sperre weg


def sperre_bis(start: pd.Timestamp, spitze_min: float | None) -> pd.Timestamp:
    """Ende des Wartens nach einem Puls: Beginn + Minuten bis zur vorhergesagten Spitze."""
    return start + pd.Timedelta(minutes=max(int(spitze_min or 0), 1))


def soll_hebt_auf(gesperrt_bis: pd.Timestamp | None, jetzt: pd.Timestamp, puls_laeuft: bool,
                  soll: float, soll_bei_puls: float | None) -> bool:
    """Fällt das Warten weg, weil das Soll seit dem Puls gestiegen ist?"""
    return (not puls_laeuft and gesperrt_bis is not None and jetzt < gesperrt_bis
            and soll_bei_puls is not None and math.isfinite(soll)
            and soll > soll_bei_puls + SOLL_SPRUNG)


def wartegrund(jetzt: pd.Timestamp, gesperrt_bis: pd.Timestamp | None,
               puls_laeuft: bool) -> str:
    """Warum gerade nicht geplant wird (leer: Es wird geplant)."""
    if puls_laeuft:
        return "Puls läuft"
    if gesperrt_bis is not None and jetzt < gesperrt_bis:
        return f"wartet auf die vorhergesagte Spitze (bis {gesperrt_bis:%H:%M})"
    return ""

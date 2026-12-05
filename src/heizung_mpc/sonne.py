"""Sonnenhöhe aus Zeit und Standort (NOAA-Näherung, Genauigkeit etwa 0,5°).

Home Assistant speichert die Sonnenhöhe (`sun.sun`, Attribut `elevation`) nicht im
Verlauf, deshalb wird sie hier berechnet.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sonnenhoehe(zeiten: pd.DatetimeIndex, breite: float, laenge: float) -> np.ndarray:
    """Sonnenhöhe in Grad über dem Horizont für zeitzonenbehaftete Zeitpunkte."""
    t = zeiten.tz_convert("UTC")
    # Julianisches Jahrhundert seit J2000
    jd = t.to_julian_date().to_numpy()
    jc = (jd - 2451545.0) / 36525.0

    l0 = np.mod(280.46646 + jc * (36000.76983 + jc * 0.0003032), 360.0)  # mittlere Länge
    m = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)  # mittlere Anomalie
    e = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)  # Exzentrizität
    mr = np.radians(m)
    c = (
        np.sin(mr) * (1.914602 - jc * (0.004817 + 0.000014 * jc))
        + np.sin(2 * mr) * (0.019993 - 0.000101 * jc)
        + np.sin(3 * mr) * 0.000289
    )
    wahre_laenge = l0 + c
    omega = 125.04 - 1934.136 * jc
    scheinbare_laenge = wahre_laenge - 0.00569 - 0.00478 * np.sin(np.radians(omega))
    eps0 = 23 + (26 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60) / 60
    eps = eps0 + 0.00256 * np.cos(np.radians(omega))
    dekl = np.arcsin(np.sin(np.radians(eps)) * np.sin(np.radians(scheinbare_laenge)))

    y = np.tan(np.radians(eps / 2)) ** 2
    l0r = np.radians(l0)
    zeitgleichung = 4 * np.degrees(
        y * np.sin(2 * l0r)
        - 2 * e * np.sin(mr)
        + 4 * e * y * np.sin(mr) * np.cos(2 * l0r)
        - 0.5 * y * y * np.sin(4 * l0r)
        - 1.25 * e * e * np.sin(2 * mr)
    )  # Minuten

    minuten_utc = (t.hour * 60 + t.minute + t.second / 60).to_numpy()
    wahre_sonnenzeit = np.mod(minuten_utc + zeitgleichung + 4 * laenge, 1440.0)
    stundenwinkel = np.radians(wahre_sonnenzeit / 4 - 180)

    br = np.radians(breite)
    cos_zenit = np.sin(br) * np.sin(dekl) + np.cos(br) * np.cos(dekl) * np.cos(stundenwinkel)
    return 90.0 - np.degrees(np.arccos(np.clip(cos_zenit, -1, 1)))

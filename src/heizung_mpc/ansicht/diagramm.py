"""Diagrammdaten für das Bauteil `ui/neu/diagramm.js`: reine Daten (JSON), keine Oberfläche.

Ein Diagramm besteht aus untereinanderliegenden Feldern auf einer gemeinsamen x-Achse; jedes
Feld hat genau eine y-Achse. Zeiten sind Millisekunden seit 1970 (UTC).
Elemente: `linie` (auch als Treppe), `band`, `spanne` (senkrechte Fläche), `balken`, `streifen`
(waagerechte Abschnitte mit Text). Was beim Ablesen erscheint, steht in `ablesen`.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..konfig import TZ

RAUMFARBE = {"WZ": "var(--wz)", "SZ": "var(--sz)", "KU": "var(--ku)", "AZ": "var(--az)",
             "BD": "var(--bd)"}


def ms(zeit: pd.Timestamp) -> int:
    return round(zeit.timestamp() * 1000)


def _rund(v, stellen: int = 3):
    return None if v is None or pd.isna(v) or not math.isfinite(float(v)) else round(
        float(v), stellen)


def treppe(reihe: pd.Series) -> list[list]:
    """[[ms, Wert]] nur an den Stellen, an denen sich der Wert ändert (Lücken als None); der
    letzte Punkt steht am Ende der letzten Minute."""
    if not len(reihe):
        return []
    w = reihe.to_numpy(dtype=float)
    anders = np.r_[True, ~((w[1:] == w[:-1]) | (np.isnan(w[1:]) & np.isnan(w[:-1])))]
    punkte = [[ms(reihe.index[i]), _rund(w[i])] for i in np.flatnonzero(anders)]
    punkte.append([ms(reihe.index[-1]) + 60_000, _rund(w[-1])])
    return punkte


def linie(zeiten: pd.DatetimeIndex, werte) -> list[list]:
    return [[ms(t), _rund(v)] for t, v in zip(zeiten, werte, strict=True)]


def band(zeiten: pd.DatetimeIndex, mitte, halb) -> list[list]:
    return [[ms(t), _rund(m - h), _rund(m + h)] for t, m, h in zip(zeiten, mitte, halb, strict=True)]


def spannen(maske: pd.Series) -> list[list[int]]:
    """Zusammenhängende wahre Abschnitte als [[von, bis]] in ms (Ende = Ende der Minute)."""
    m = maske.fillna(False).to_numpy(dtype=bool)
    if not m.any():
        return []
    d = np.diff(np.r_[0, m.astype(int), 0])
    return [[ms(maske.index[a]), ms(maske.index[b - 1]) + 60_000]
            for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True)]


def pulse(oeffnung: pd.Series, anteil: pd.Series | None = None) -> list[list]:
    """Heizphasen als [[von, bis, Öffnung in %]] aus der wirksamen Stellung je Minute
    (`regelguete.stellung`); mit dem Öffnungsanteil sekundengenau: Ein Puls von 85 s ist 85 s
    breit, auch wenn er mitten in einer Minute beginnt."""
    u = np.nan_to_num(oeffnung.to_numpy(dtype=float))
    n = len(u)
    t = np.ones(n) if anteil is None else np.where(
        np.isnan(anteil.to_numpy(dtype=float)), 1.0, anteil.to_numpy(dtype=float))
    erg, i = [], 0
    while i < n:
        if u[i] <= 0:
            i += 1
            continue
        j = i
        while j + 1 < n and abs(u[j + 1] - u[i]) < 0.5:
            j += 1
        von, bis = ms(oeffnung.index[i]), ms(oeffnung.index[j]) + 60_000
        if j > i:
            # angebrochene Minute am Anfang: offen war ihr Ende; am Ende: ihr Anfang
            von += round((1 - min(t[i], 1.0)) * 60_000)
            bis -= round((1 - min(t[j], 1.0)) * 60_000)
        else:
            bis = von + round(min(t[i], 1.0) * 60_000)
        erg.append([von, bis, _rund(u[i], 1)])
        i = j + 1
    return erg


def achse(werte, schritt_max: int = 6, mindestens: float = 2.0) -> tuple[float, float, list]:
    """Runde Grenzen und Teilstriche einer Temperaturachse: ganze Grad (bei großer Spanne alle 2
    oder 5), höchstens `schritt_max` Striche."""
    w = np.asarray([x for x in werte if x is not None and np.isfinite(x)], dtype=float)
    if not len(w):
        return 16.0, 22.0, [16, 18, 20, 22]
    lo, hi = math.floor(w.min() - 0.05), math.ceil(w.max() + 0.05)
    while hi - lo < mindestens:
        lo, hi = (lo - 1, hi) if w.min() - lo < hi - w.max() else (lo, hi + 1)
    for s in (1, 2, 5, 10, 20):
        striche = [x for x in range(math.ceil(lo / s) * s, math.floor(hi / s) * s + 1, s)]
        if len(striche) <= schritt_max:
            return float(lo), float(hi), striche
    return float(lo), float(hi), [lo, hi]


def stundenstriche(von: pd.Timestamp, bis: pd.Timestamp, hoechstens: int = 8) -> list[list]:
    """[[ms, Text]] zu vollen Stunden, gleichmäßig verteilt."""
    von, bis = von.tz_convert(TZ), bis.tz_convert(TZ)
    stunden = pd.date_range(von.ceil("h"), bis.floor("h"), freq="h")
    for s in (1, 2, 3, 4, 6, 12, 24):
        auswahl = [t for t in stunden if t.hour % s == 0]
        if len(auswahl) <= hoechstens:
            return [[ms(t), str(t.hour)] for t in auswahl]
    return []

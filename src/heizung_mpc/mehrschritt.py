"""Endabstimmung auf die Vorhersage 30–60 min voraus und Kalibrierung der Intervalle.

Die Struktur wird per Maximum-Likelihood (Ein-Schritt-Innovationen, LR-Test) gewählt.
Für die Regelung zählt aber die Vorhersage über 30–60 min. Deshalb werden die
Parameter des gewählten Modells danach so nachgestellt, dass die Summe der quadrierten
Fehler der 30- und 60-min-Vorhersagen auf den Trainingstagen minimal wird
(Startpunkte alle 15 min, Zustand jeweils aus dem Kalman-Filter).

Danach werden die Intervalle an den Trainingsdaten kalibriert: Faktor c je Horizont,
sodass 95 % der Trainingsfehler innerhalb ±c·σ_Modell liegen.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import raummodell as rm
from .schaetzung import FTOL, VAR_STUFE, VORLAUF, Modell, RaumDaten

HORIZONTE = np.array([30, 60], dtype=np.int64)


def startpunkte(d: RaumDaten, von: pd.Timestamp, bis: pd.Timestamp, schritt: int = 10,
                hmax: int = 60) -> np.ndarray:
    """Startindizes alle `schritt` Minuten, an denen der ganze Vorhersageweg im Fit liegt
    (Eingänge bekannt, keine offenen Fenster) und Fühlerwerte für die Ziele vorliegen."""
    kand = np.flatnonzero(d.maske(von, bis))[::schritt]
    ok_lauf = pd.Series(d.fit_ok).rolling(hmax + 1).min().shift(-hmax).to_numpy()
    n = len(d.u)
    return np.array([i for i in kand if i + hmax < n and ok_lauf[i] == 1
                     and not np.isnan(d.fuehler[i + 30]) and not np.isnan(d.fuehler[i + hmax])],
                    dtype=np.int64)


def vorhersage(m: Modell, d: RaumDaten, starts: np.ndarray, mit_varianz: bool):
    """Mittel und Varianz der Luft bei 30 und 60 min für jeden Start."""
    (_ll, _n, xs, _ps, _i, _s), a_arr = m.lauf(d, np.zeros(len(d.u), bool), True)
    a0, a1, b = m.kern()
    s = m.struktur
    u = m.u(d)
    q = rm.rauschen(s, m.werte)
    nz = len(s.zustaende)
    if mit_varianz:
        ps = rm.kalman_kovarianzen(a0, a1, b, s.luft, m.werte["gamma"], u, a_arr, d.t_aussen,
                                   d.sonne, d.y, d.sigma, np.full(nz, d.t0),
                                   rm.anfangs_kovarianz(s), q)
    else:
        ps = np.zeros((1, nz, nz))
    return rm.vorhersagen_mehrere(a0, a1, b, s.luft, m.werte["gamma"], u, a_arr, d.t_aussen,
                                  d.sonne, starts, xs, ps, q, HORIZONTE, mit_varianz)


def mehrschritt_fit(d: RaumDaten, struktur: str, werte: dict[str, float], fest: tuple[str, ...],
                    train: tuple[pd.Timestamp, pd.Timestamp], ausgabe=print) -> dict[str, float]:
    s = rm.STRUKTUREN[struktur]
    dd = d.ausschnitt(train[0] - VORLAUF, train[1])
    st = startpunkte(dd, *train, schritt=15)
    ziel = np.column_stack([dd.fuehler[st + h] for h in HORIZONTE])
    frei = [n for n in s.parameter if n not in fest]

    def modell(z: np.ndarray) -> Modell:
        w = dict(werte)
        for n, zi in zip(frei, z, strict=True):
            w[n] = rm.wert_aus_z(n, float(zi))
        return Modell(s, w)

    def verlust(z: np.ndarray) -> float:
        mu, _ = vorhersage(modell(z), dd, st, False)
        v = float(np.nansum((mu - ziel) ** 2))
        return v if np.isfinite(v) else 1e12

    z = np.clip([rm.z_aus_wert(n, werte[n]) for n in frei], 0.0, 1.0)
    grenzen = [(0.0, 1.0)] * len(z)
    t0 = time.perf_counter()
    f0 = verlust(z)
    f = f0
    for _ in range(3):
        res = minimize(verlust, z, method="L-BFGS-B", bounds=grenzen,
                       options={"maxiter": 2000, "eps": 1e-6, "ftol": FTOL})
        pol = minimize(verlust, res.x, method="Powell", bounds=grenzen,
                       options={"maxfev": 2000, "xtol": 1e-4, "ftol": FTOL})
        z_neu, f_neu = (pol.x, pol.fun) if pol.fun < res.fun else (res.x, res.fun)
        if f - f_neu < 1e-3 * max(f, 1e-9):
            if f_neu < f:
                z, f = z_neu, f_neu
            break
        z, f = z_neu, f_neu
    ausgabe(f"  {d.kuerzel} {struktur}: 30/60-min-Fehlerquadratsumme {f0:.2f} → {f:.2f} "
            f"({len(st)} Starts, RMS {np.sqrt(f / (2 * len(st))):.3f} K, "
            f"{time.perf_counter() - t0:.0f} s)")
    return modell(z).werte


def kalibriere(m: Modell, d: RaumDaten, train: tuple[pd.Timestamp, pd.Timestamp]) -> list[float]:
    """Faktor c je Horizont: 95 % der Trainingsfehler liegen in ±c·√(Var_Modell + Var_Stufe)."""
    st = startpunkte(d, *train, schritt=10)
    mu, var = vorhersage(m, d, st, True)
    ziel = np.column_stack([d.fuehler[st + h] for h in HORIZONTE])
    sd = np.sqrt(var + VAR_STUFE)
    return [float(np.nanquantile(np.abs(mu[:, k] - ziel[:, k]) / sd[:, k], 0.95))
            for k in range(len(HORIZONTE))]

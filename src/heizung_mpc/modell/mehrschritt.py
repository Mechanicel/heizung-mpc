"""Endabstimmung auf die Vorhersage 30–60 min voraus und Kalibrierung der Intervalle.

Die Struktur wird per Maximum-Likelihood (Ein-Schritt-Innovationen, LR-Test) gewählt.
Für die Regelung zählt aber die Vorhersage über 30–60 min. Deshalb werden die
Parameter des gewählten Modells danach so nachgestellt, dass die Summe der quadrierten
Fehler der 30- und 60-min-Vorhersagen auf den Trainingstagen minimal wird
(Startpunkte alle 15 min, Zustand jeweils aus dem Kalman-Filter).

Danach werden die Intervalle an den Trainingsdaten kalibriert: Faktor c je Horizont und
Situation (ruhig / mit Änderung), sodass 95 % der Trainingsfehler innerhalb ±c·σ_Modell
liegen. Die Situation ist bei der Vorhersage bekannt (geplante Pulse, Uhrzeit, Lüften in
der Vergangenheit).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import raummodell as rm
from .parallel import vorwaerts_gradient
from .raumdaten import VAR_STUFE, VORLAUF, RaumDaten, Zeitraum
from .schaetzung import FTOL, HORIZONTE, HORIZONTE_TEST, Modell, Parametrisierung, raum_fest


def startpunkte(d: RaumDaten, von: pd.Timestamp, bis: pd.Timestamp, schritt: int = 10,
                hmax: int = 60, realistisch: bool = False) -> np.ndarray:
    """Startindizes alle `schritt` Minuten mit Fühlerwerten für die Ziele.

    realistisch=False („bekannte Eingänge“): der ganze Vorhersageweg liegt im Fit – kein
      Fenster, Kochen oder Ausfall in der nächsten Stunde. Gut für den Modellvergleich,
      aber zu optimistisch für den Betrieb, weil das vorher niemand weiß.
    realistisch=True: nur was zum Start bekannt ist – Daten am Start in Ordnung; ausgelassen
      werden nur technisch kaputte Zeiten (harte Ausschlüsse, Fühler ohne Lebenszeichen).
    """
    kand = np.flatnonzero(d.maske(von, bis))[::schritt]
    n = len(d.u)
    if realistisch:
        df = d.df
        kaputt = (df["ausschluss"].to_numpy(bool) | ~df["fuehler_lebt"].to_numpy(bool)).astype(float)
        kaputt_lauf = pd.Series(kaputt).rolling(hmax + 1).max().shift(-hmax).to_numpy()
        ok = [i for i in kand if i + hmax < n and d.fit_ok[i] and kaputt_lauf[i] == 0]
    else:
        ok_lauf = pd.Series(d.fit_ok).rolling(hmax + 1).min().shift(-hmax).to_numpy()
        ok = [i for i in kand if i + hmax < n and ok_lauf[i] == 1]
    return np.array([i for i in ok if not np.isnan(d.fuehler[i + 30])
                     and not np.isnan(d.fuehler[i + hmax])], dtype=np.int64)


def situationen(d: RaumDaten, starts: np.ndarray) -> pd.DataFrame:
    """Einteilung nur mit Information, die zum Start bekannt ist:
    - Puls: Heizbefehl von 30 min vor dem Start bis zum Ziel (im MPC-Betrieb geplant)
    - morgens: Start 03:30–09:00 (Uhrzeit)
    - nach Lüften: Fenster offen, Thermostat aus oder ein Abfall ≥ 0,6 K in 10 min ohne
      Heizen – jeweils in der Stunde bis zum Start, nur aus Werten bis zum Start
      (nicht die rückblickende Markierung `lueften_vermutet`, die spätere Werte nutzt)."""
    df = d.df
    f = df["fuehler_korr"]
    heizt = df["heizt"].fillna(False).astype(float)
    abfall = ((f.rolling(11, min_periods=2).max() - f >= 0.6 - 1e-6)
              & (heizt.rolling(11, min_periods=1).max() == 0)).to_numpy(dtype=bool)
    lueft = (df["fenster_offen"].fillna(False).to_numpy(dtype=bool)
             | df["thermostat_aus"].fillna(False).to_numpy(dtype=bool) | abfall)
    stunde = (d.index.hour + d.index.minute / 60).to_numpy()
    puls = np.array([(d.u[max(s - 30, 0): s + 61] > 0).any() for s in starts], dtype=bool)
    nach = np.array([lueft[max(s - 60, 0): s + 1].any() for s in starts], dtype=bool)
    morgens = (stunde[starts] >= 3.5) & (stunde[starts] < 9.0)
    aend = puls | nach | morgens
    return pd.DataFrame({"Puls": puls, "morgens": morgens, "nach Lüften": nach,
                         "Änderung": aend, "ruhig": ~aend, "alle": True})


def mehrschritt_fit(d: RaumDaten, struktur: str, werte: dict[str, float], fest: tuple[str, ...],
                    train: Zeitraum, zusatz: tuple[str, ...] = (),
                    ausgabe=print, horizonte: np.ndarray | None = None,
                    strafe=None) -> tuple[dict[str, float], dict[str, float]]:
    """Parameter auf die Mehrschritt-Vorhersage nachstellen (Summe der quadrierten Fehler
    über `horizonte`, Standard 30/60 min). Mit `strafe` (−log Prior) wird
    SSE + 2·s²·strafe minimiert; s² = mittlerer quadrierter Fehler am Start. Das entspricht
    einer Normalverteilung der Fehler mit fester Streuung plus Prior (MAP)."""
    horizonte = HORIZONTE if horizonte is None else np.asarray(horizonte)
    hmax = int(horizonte.max())
    s = rm.STRUKTUREN[struktur]
    festwerte = raum_fest(d.kuerzel)  # z. B. keine Steigleitung in SZ und KU
    werte = werte | festwerte
    fest = (*fest, *festwerte)
    dd = d.ausschnitt(train[0] - VORLAUF, train[1])
    st = startpunkte(dd, *train, schritt=15, hmax=hmax)
    ziel = np.column_stack([dd.fuehler[st + h] for h in horizonte])
    par = Parametrisierung(werte, [n for n in (*s.parameter, *zusatz) if n not in fest])
    gewicht = [0.0]  # 2·s² für den Prior, nach der ersten Auswertung gesetzt

    def sse(z: np.ndarray) -> float:
        mu, _ = Modell(s, par.werte_aus(z)).vorhersage(dd, st, False, horizonte)
        return float(np.nansum((mu - ziel) ** 2))

    def verlust(z: np.ndarray) -> float:
        v = sse(z)
        if strafe is not None:
            v += gewicht[0] * strafe(par.werte_aus(z))
        return v if np.isfinite(v) else 1e12

    z = par.z0()
    grenzen = par.grenzen
    t0 = time.perf_counter()
    f0 = sse(z)
    gewicht[0] = 2.0 * f0 / max(int(np.isfinite(ziel).sum()), 1)
    f = verlust(z)
    def verlust_und_gradient(zz: np.ndarray) -> tuple[float, np.ndarray]:
        v0 = verlust(zz)
        return v0, vorwaerts_gradient(verlust, zz, v0, grenzen)

    for _ in range(3):
        res = minimize(verlust_und_gradient, z, jac=True, method="L-BFGS-B", bounds=grenzen,
                       options={"maxiter": 2000, "ftol": FTOL})
        pol = minimize(verlust, res.x, method="Powell", bounds=grenzen,
                       options={"maxfev": 2000, "xtol": 1e-4, "ftol": FTOL})
        z_neu, f_neu = (pol.x, pol.fun) if pol.fun < res.fun else (res.x, res.fun)
        if f - f_neu < 1e-3 * max(f, 1e-9):
            if f_neu < f:
                z, f = z_neu, f_neu
            break
        z, f = z_neu, f_neu
    nz = max(int(np.isfinite(ziel).sum()), 1)
    info = {"rms_vorher": float(np.sqrt(f0 / nz)), "rms_nachher": float(np.sqrt(sse(z) / nz)),
            "starts": len(st)}
    ausgabe(f"  {d.kuerzel} {struktur}: RMS der {'/'.join(str(int(h)) for h in horizonte)}"
            "-min-Vorhersage im Training "
            f"{info['rms_vorher']:.3f} → {info['rms_nachher']:.3f} K ({len(st)} Starts, "
            f"{time.perf_counter() - t0:.0f} s)")
    return par.werte_aus(z), info


def kalibriere(m: Modell, d: RaumDaten, train: Zeitraum) -> dict[str, list[float]]:
    """Faktor c je Horizont und Situation: 95 % der Trainingsfehler liegen in
    ±c·√(Var_Modell + Var_Stufe). Auf der realistischen Auswahl der Starts (auch wenn
    danach ein Fenster aufgeht), damit die Intervalle im Betrieb nicht zu schmal sind."""
    st = startpunkte(d, *train, schritt=10, realistisch=True)
    mu, var = m.vorhersage(d, st, True, HORIZONTE_TEST)
    ziel = ziele(d, st, HORIZONTE_TEST)
    z = np.abs(mu - ziel) / np.sqrt(var + VAR_STUFE)
    sit = situationen(d, st)
    erg = {}
    for klasse in ("alle", "ruhig", "Änderung"):
        sel = sit[klasse].to_numpy()
        erg[klasse] = [float(np.nanquantile(z[sel, k], 0.95)) if sel.sum() >= 20
                       else float(np.nanquantile(z[:, k], 0.95))
                       for k in range(len(HORIZONTE_TEST))]
    return erg


def ziele(d: RaumDaten, starts: np.ndarray, horizonte: np.ndarray) -> np.ndarray:
    """Fühlerwert je Start und Horizont; NaN, wo der Horizont über das Datenende reicht."""
    f = np.concatenate([d.fuehler, np.full(int(horizonte.max()) + 1, np.nan)])
    return np.column_stack([f[starts + int(h)] for h in horizonte])


def faktoren(c: dict[str, list[float]], klasse: str, n: int) -> np.ndarray:
    """Kalibrierfaktoren einer Situation für n Horizonte; ältere Modelle kennen nur 30/60 min,
    dann gilt für längere Horizonte der letzte Faktor."""
    werte = list(c[klasse])
    return np.asarray(werte + [werte[-1]] * (n - len(werte)))[:n]

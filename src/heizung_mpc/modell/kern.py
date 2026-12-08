"""Rechenkern mit fester Zahl der Zustände (1 bis 6) für das lineare Raummodell.

Die allgemeinen Kerne in `raummodell` (`_kalman_kern`, `vorhersagen_mehrere`) rechnen mit
Schleifen über die Zahl der Zustände, die erst zur Laufzeit feststeht. Hier steht dieselbe
Rechnung noch einmal, aber die Zustandszahl `nz` ist beim Übersetzen bekannt (numba behandelt
die Variable der umschließenden Funktion als Konstante). Der Übersetzer rollt die kleinen
Schleifen dann aus; der Filterlauf wird dadurch etwa fünfmal schneller.

Es sind dieselben Summen in derselben Reihenfolge wie in `kalman.py`/`raummodell.py`: Die
Ergebnisse sind Bit für Bit gleich (geprüft in tests/test_kern.py). Wer dort die Rechnung
ändert, muss sie hier genauso ändern, sonst schlägt der Test fehl.

Nicht abgedeckt (dafür bleiben die allgemeinen Kerne): der nichtlineare Heizkörper
(`hk_exp` ≠ 1), mehr als sechs Zustände und Vorhersagen mit eigener Stellgröße oder mit
Nachbarkopplung.

Dieses Modul ruft bewusst keine übersetzten Funktionen aus anderen Dateien auf: numba merkt
sich übersetzten Code je Datei und bemerkt Änderungen in einer anderen Datei nicht.
"""

from __future__ import annotations

from functools import cache

import numpy as np
from numba import njit

LOG_2PI = float(np.log(2 * np.pi))
# Heizkörper, Luft, Wand, dazu wahlweise Wasserspeicher, Fühler und Störgröße
MAX_ZUSTAENDE = 6


def _baue(nz: int):
    """Filterlauf und Vorhersage für genau `nz` Zustände."""

    @njit(cache=True, nogil=True)
    def filterlauf(a0, a1, b, ia, v, a_st, t_aussen, sonne, t_nb, y, sigma, ll_maske, x0, p0,
                   qdiag, f_cache, g_cache, ok, mit_x, xs, ps, mit_innov, innov, svar, mit_fd,
                   fk, dk):
        """Kalman-Filter über alle Minuten, wie `raummodell._kalman_kern` (lineares Modell).

        1. Stützstellen: F = e^A, G = ∫₀¹ e^(A s) ds an den Rasterpunkten von v, die dieser
           Verlauf braucht und die in `f_cache`/`g_cache` noch fehlen (`ok`), exakt gerechnet
           wie `kalman.diskretisiere`.
        2. Filter: je Minute F, G linear zwischen den Stützstellen (nur wenn sich v ändert),
           Vorhersage, Messupdate (Joseph-Form), Beitrag zur log-Likelihood.
        Rückgabe: (log L, Anzahl Messungen); Verläufe in den übergebenen Feldern."""
        n = v.shape[0]
        stuetz = ok.shape[0] - 1  # Intervalle für v ∈ [0, 1]

        # ---- 1. fehlende Stützstellen
        a = np.empty((nz, nz))
        x_s = np.empty((nz, nz))
        ef = np.empty((nz, nz))  # Summe der Reihe, Block oben links (→ F)
        eg = np.empty((nz, nz))  # Block oben rechts (→ G)
        t = np.empty((nz, nz))  # aktueller Reihenterm
        tn = np.empty((nz, nz))
        un = np.empty((nz, nz))
        v_alt = np.nan
        for m in range(n - 1):  # die letzte Minute hat keinen Übergang mehr
            if v[m] == v_alt:
                continue
            v_alt = v[m]
            pos = min(max(v[m], 0.0), 1.0) * stuetz
            i0 = min(int(pos), stuetz - 1)
            for i in (i0, i0 + 1):
                if ok[i]:
                    continue
                anteil = i / stuetz
                norm = 0.0
                for r in range(nz):
                    s = 0.0
                    for j in range(nz):
                        a[r, j] = a0[r, j] + anteil * a1[r, j]
                        s += abs(a[r, j])
                    s += 1.0  # Eintrag der Einheitsmatrix im oberen rechten Block
                    norm = max(norm, s)
                k = 0
                while norm > 0.5:
                    norm /= 2.0
                    k += 1
                skal = 2.0**k
                c = 1.0 / skal
                for r in range(nz):
                    for j in range(nz):
                        x_s[r, j] = a[r, j] / skal
                        ef[r, j] = 1.0 if r == j else 0.0
                        eg[r, j] = 0.0
                        t[r, j] = 1.0 if r == j else 0.0
                for glied in range(1, 17):
                    for r in range(nz):
                        for j in range(nz):
                            s = 0.0
                            for q_ in range(nz):
                                s += t[r, q_] * x_s[q_, j]
                            tn[r, j] = s / glied
                            un[r, j] = (0.0 + t[r, j] * c) / glied
                    for r in range(nz):
                        for j in range(nz):
                            ef[r, j] = ef[r, j] + tn[r, j]
                            eg[r, j] = eg[r, j] + un[r, j]
                            t[r, j] = tn[r, j]
                for _ in range(k):
                    for r in range(nz):
                        for j in range(nz):
                            s = 0.0
                            g_ = 0.0
                            for q_ in range(nz):
                                s += ef[r, q_] * ef[q_, j]
                                g_ += ef[r, q_] * eg[q_, j]
                            tn[r, j] = s
                            un[r, j] = g_ + eg[r, j]
                    for r in range(nz):
                        for j in range(nz):
                            ef[r, j] = tn[r, j]
                            eg[r, j] = un[r, j]
                for r in range(nz):
                    for j in range(nz):
                        f_cache[i, r, j] = ef[r, j]
                        g_cache[i, r, j] = eg[r, j]
                ok[i] = True

        # ---- 2. Filter
        q = np.zeros((nz, nz))
        h = np.zeros(nz)
        h[ia] = 1.0
        x = np.empty(nz)
        p = np.empty((nz, nz))
        for r in range(nz):
            q[r, r] = qdiag[r] * qdiag[r]
            x[r] = x0[r]
            for c_ in range(nz):
                p[r, c_] = p0[r, c_]
        f = np.empty((nz, nz))
        g = np.empty((nz, nz))
        ein = np.empty(6)
        ein[3] = 1.0
        d = np.empty(nz)
        xt = np.empty(nz)
        ph = np.empty(nz)
        kv = np.empty(nz)
        t1 = np.empty((nz, nz))
        t2 = np.empty((nz, nz))
        ikh = np.empty((nz, nz))
        v_alt = np.nan
        ll = 0.0
        n_mess = 0
        for i in range(n):
            if i > 0:
                vi = v[i - 1]
                if vi != v_alt:  # F, G zwischen den Stützstellen (wie raummodell._fg_in)
                    pos = min(max(vi, 0.0), 1.0) * stuetz
                    i0 = min(int(pos), stuetz - 1)
                    w = pos - i0
                    for r in range(nz):
                        for c_ in range(nz):
                            f[r, c_] = (1.0 - w) * f_cache[i0, r, c_] + w * f_cache[i0 + 1, r, c_]
                            g[r, c_] = (1.0 - w) * g_cache[i0, r, c_] + w * g_cache[i0 + 1, r, c_]
                    v_alt = vi
                ein[0] = t_aussen[i - 1]
                ein[1] = sonne[i - 1]
                ein[2] = a_st[i - 1]
                ein[4] = vi
                ein[5] = t_nb[i - 1]
                # Vorhersage: x ← F x + G·(B·ein), P ← F P Fᵀ + Q (wie kalman.vorhersage_in)
                for r in range(nz):
                    s = 0.0
                    for e_ in range(6):
                        s += b[r, e_] * ein[e_]
                    xt[r] = s
                for r in range(nz):
                    s = 0.0
                    for c_ in range(nz):
                        s += g[r, c_] * xt[c_]
                    d[r] = s
                for r in range(nz):
                    s = 0.0
                    for c_ in range(nz):
                        s += f[r, c_] * x[c_]
                    xt[r] = s + d[r]
                for r in range(nz):
                    x[r] = xt[r]
                for r in range(nz):
                    for c_ in range(nz):
                        s = 0.0
                        for z in range(nz):
                            s += f[r, z] * p[z, c_]
                        t1[r, c_] = s
                for r in range(nz):
                    for c_ in range(nz):
                        s = 0.0
                        for z in range(nz):
                            s += t1[r, z] * f[c_, z]
                        p[r, c_] = s + q[r, c_]
                if mit_fd:
                    for r in range(nz):
                        dk[i - 1, r] = d[r]
                        for c_ in range(nz):
                            fk[i - 1, r, c_] = f[r, c_]
            if not np.isnan(y[i]):
                # Messupdate in Joseph-Form (wie kalman.aktualisiere_in)
                rausch = sigma[i]
                for r in range(nz):
                    s = 0.0
                    for c_ in range(nz):
                        s += p[r, c_] * h[c_]
                    ph[r] = s
                s = 0.0
                hx = 0.0
                for c_ in range(nz):
                    s += h[c_] * ph[c_]
                    hx += h[c_] * x[c_]
                s = s + rausch * rausch
                e = y[i] - hx
                for r in range(nz):
                    kv[r] = ph[r] / s
                    x[r] = x[r] + kv[r] * e
                for r in range(nz):
                    for c_ in range(nz):
                        ikh[r, c_] = (1.0 if r == c_ else 0.0) - kv[r] * h[c_]
                for r in range(nz):
                    for c_ in range(nz):
                        z_ = 0.0
                        for z in range(nz):
                            z_ += ikh[r, z] * p[z, c_]
                        t1[r, c_] = z_
                for r in range(nz):
                    for c_ in range(nz):
                        z_ = 0.0
                        for z in range(nz):
                            z_ += t1[r, z] * ikh[c_, z]
                        t2[r, c_] = z_ + (kv[r] * kv[c_]) * (rausch * rausch)
                for r in range(nz):
                    for c_ in range(nz):
                        p[r, c_] = t2[r, c_]
                if ll_maske[i]:
                    ll += -0.5 * (LOG_2PI + np.log(s) + e * e / s)
                    n_mess += 1
                if mit_innov:
                    innov[i] = e
                    svar[i] = s
            if mit_x:
                for r in range(nz):
                    xs[i, r] = x[r]
                    for c_ in range(nz):
                        ps[i, r, c_] = p[r, c_]
        return ll, n_mess

    @njit(cache=True, nogil=True)
    def vorhersagen(fk, dk, ia, starts, xs, ps, qdiag, horizonte, mit_varianz):
        """Vorhersage der Luft für mehrere Horizonte ab jedem Start mit den Übergängen je
        Minute aus dem Filterlauf, wie `raummodell.vorhersagen_fd`."""
        n = xs.shape[0]
        nh = horizonte.shape[0]
        hmax = horizonte[nh - 1]
        q = np.zeros((nz, nz))
        for r in range(nz):
            q[r, r] = qdiag[r] * qdiag[r]
        mittel = np.full((starts.shape[0], nh), np.nan)
        varianz = np.full((starts.shape[0], nh), np.nan)
        x = np.empty(nz)
        xt = np.empty(nz)
        p = np.zeros((nz, nz))
        t1 = np.empty((nz, nz))
        for j in range(starts.shape[0]):
            s0 = starts[j]
            for r in range(nz):
                x[r] = xs[s0, r]
                for c_ in range(nz):
                    p[r, c_] = ps[s0, r, c_] if mit_varianz else 0.0
            hi = 0
            for k in range(1, hmax + 1):
                i = s0 + k - 1
                if i >= n - 1:
                    break
                for r in range(nz):
                    s = 0.0
                    for c_ in range(nz):
                        s += fk[i, r, c_] * x[c_]
                    xt[r] = s + dk[i, r]
                for r in range(nz):
                    x[r] = xt[r]
                if mit_varianz:
                    for r in range(nz):
                        for c_ in range(nz):
                            s = 0.0
                            for z in range(nz):
                                s += fk[i, r, z] * p[z, c_]
                            t1[r, c_] = s
                    for r in range(nz):
                        for c_ in range(nz):
                            s = 0.0
                            for z in range(nz):
                                s += t1[r, z] * fk[i, c_, z]
                            p[r, c_] = s + q[r, c_]
                if k == horizonte[hi]:
                    mittel[j, hi] = x[ia]
                    varianz[j, hi] = p[ia, ia]
                    hi += 1
                    if hi >= nh:
                        break
        return mittel, varianz

    return filterlauf, vorhersagen


@cache
def kerne(nz: int):
    """(filterlauf, vorhersagen) für `nz` Zustände; übersetzt wird beim ersten Aufruf."""
    if not 1 <= nz <= MAX_ZUSTAENDE:
        raise ValueError(f"Kein fester Kern für {nz} Zustände")
    return _baue(nz)

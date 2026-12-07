"""Bausteine für Kalman-Filter (numba), modellunabhängig.

Ein lineares Modell liefert je Schritt F (Übergang) und d (Eingangsanteil):
    x⁻ = F x + d,   P⁻ = F P Fᵀ + Q
Für einen späteren EKF (z. B. Heizkörperleistung ~ ΔT^1,3) ersetzt man nur die
Vorhersage: x⁻ = f(x, Eingänge), F = ∂f/∂x am aktuellen x. `aktualisiere` und die
Likelihood bleiben gleich.

Messung: skalare Beobachtung y = H x + v, v ~ N(0, r²).
"""

from __future__ import annotations

import numpy as np
from numba import njit

LOG_2PI = float(np.log(2 * np.pi))


@njit(cache=True, nogil=True)
def mm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matrixprodukt für kleine Matrizen (schneller als BLAS-Aufruf in numba)."""
    n, k = a.shape
    m = b.shape[1]
    c = np.zeros((n, m))
    for i in range(n):
        for j in range(m):
            s = 0.0
            for t in range(k):
                s += a[i, t] * b[t, j]
            c[i, j] = s
    return c


@njit(cache=True, nogil=True)
def mv(a: np.ndarray, x: np.ndarray) -> np.ndarray:
    n, k = a.shape
    y = np.zeros(n)
    for i in range(n):
        s = 0.0
        for t in range(k):
            s += a[i, t] * x[t]
        y[i] = s
    return y


@njit(cache=True, nogil=True)
def expm(m: np.ndarray) -> np.ndarray:
    """Matrix-Exponential (Skalieren und Quadrieren mit Taylorreihe 16. Ordnung).

    Für die kleinen Matrizen hier (≤ 6×6) auf Maschinengenauigkeit.
    """
    n = m.shape[0]
    norm = 0.0
    for i in range(n):
        s = 0.0
        for j in range(n):
            s += abs(m[i, j])
        norm = max(norm, s)
    k = 0
    while norm > 0.5:
        norm /= 2.0
        k += 1
    x = m / (2.0**k)
    e = np.eye(n)
    term = np.eye(n)
    for i in range(1, 17):
        term = mm(term, x) / i
        e = e + term
    for _ in range(k):
        e = mm(e, e)
    return e


@njit(cache=True, nogil=True)
def diskretisiere(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exakte Diskretisierung über eine Zeiteinheit bei konstantem Eingang c:
    x(1) = F x(0) + G c  mit  F = e^A,  G = ∫₀¹ e^(A s) ds.

    Rechnet e^M für M = [[A, I], [0, 0]] (= [[F, G], [0, I]]) wie `expm`, nutzt aber die
    Blockstruktur: nur die n×n-Blöcke werden gerechnet, in derselben Reihenfolge der
    Summanden – das Ergebnis ist identisch zu `expm` der 2n×2n-Matrix, bei einem Viertel
    der Multiplikationen.
    """
    n = a.shape[0]
    norm = 0.0
    for i in range(n):
        s = 0.0
        for j in range(n):
            s += abs(a[i, j])
        s += 1.0  # Eintrag der Einheitsmatrix im oberen rechten Block
        norm = max(norm, s)
    k = 0
    while norm > 0.5:
        norm /= 2.0
        k += 1
    skal = 2.0**k
    x = a / skal
    c = 1.0 / skal
    ef = np.eye(n)  # Summe der Reihe, Block oben links (→ F)
    eg = np.zeros((n, n))  # Block oben rechts (→ G)
    t = np.eye(n)  # aktueller Reihenterm, oben links
    tn = np.empty((n, n))
    un = np.empty((n, n))
    for i in range(1, 17):
        for r in range(n):
            for j in range(n):
                s = 0.0
                for q in range(n):
                    s += t[r, q] * x[q, j]
                tn[r, j] = s / i
                un[r, j] = (0.0 + t[r, j] * c) / i
        for r in range(n):
            for j in range(n):
                ef[r, j] = ef[r, j] + tn[r, j]
                eg[r, j] = eg[r, j] + un[r, j]
                t[r, j] = tn[r, j]
    for _ in range(k):
        for r in range(n):
            for j in range(n):
                s = 0.0
                g = 0.0
                for q in range(n):
                    s += ef[r, q] * ef[q, j]
                    g += ef[r, q] * eg[q, j]
                tn[r, j] = s
                un[r, j] = g + eg[r, j]
        for r in range(n):
            for j in range(n):
                ef[r, j] = tn[r, j]
                eg[r, j] = un[r, j]
    return ef, eg


@njit(cache=True, nogil=True)
def vorhersage_in(x, p, f, g, b, ein, q, d, xt, t1, mit_p):
    """Vorhersageschritt an Ort und Stelle: x ← F x + G·(B·ein), P ← F P Fᵀ + Q.
    Dieselben Summen in derselben Reihenfolge wie `vorhersage_linear` (identische Zahlen),
    aber ohne neue Arrays je Minute. `d`, `xt`, `t1` sind Arbeitsfelder."""
    n = x.shape[0]
    m = ein.shape[0]
    for i in range(n):
        s = 0.0
        for t in range(m):
            s += b[i, t] * ein[t]
        xt[i] = s
    for i in range(n):
        s = 0.0
        for t in range(n):
            s += g[i, t] * xt[t]
        d[i] = s
    for i in range(n):
        s = 0.0
        for t in range(n):
            s += f[i, t] * x[t]
        xt[i] = s + d[i]
    for i in range(n):
        x[i] = xt[i]
    if mit_p:
        for i in range(n):
            for j in range(n):
                s = 0.0
                for t in range(n):
                    s += f[i, t] * p[t, j]
                t1[i, j] = s
        for i in range(n):
            for j in range(n):
                s = 0.0
                for t in range(n):
                    s += t1[i, t] * f[j, t]
                p[i, j] = s + q[i, j]


@njit(cache=True, nogil=True)
def aktualisiere_in(x, p, h, y, r, ph, kv, ikh, t1, t2):
    """Messupdate an Ort und Stelle (Joseph-Form), identische Zahlen wie `aktualisiere`.
    Gibt (Innovation, Innovationsvarianz) zurück."""
    n = x.shape[0]
    for i in range(n):
        s = 0.0
        for t in range(n):
            s += p[i, t] * h[t]
        ph[i] = s
    s = 0.0
    hx = 0.0
    for t in range(n):
        s += h[t] * ph[t]
        hx += h[t] * x[t]
    s = s + r * r
    e = y - hx
    for i in range(n):
        kv[i] = ph[i] / s
        x[i] = x[i] + kv[i] * e
    for i in range(n):
        for j in range(n):
            ikh[i, j] = (1.0 if i == j else 0.0) - kv[i] * h[j]
    for i in range(n):
        for j in range(n):
            a = 0.0
            for t in range(n):
                a += ikh[i, t] * p[t, j]
            t1[i, j] = a
    for i in range(n):
        for j in range(n):
            a = 0.0
            for t in range(n):
                a += t1[i, t] * ikh[j, t]
            t2[i, j] = a + (kv[i] * kv[j]) * (r * r)
    for i in range(n):
        for j in range(n):
            p[i, j] = t2[i, j]
    return e, s


@njit(cache=True, nogil=True)
def vorhersage_linear(
    x: np.ndarray, p: np.ndarray, f: np.ndarray, d: np.ndarray, q: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    return mv(f, x) + d, mm(mm(f, p), f.T.copy()) + q


@njit(cache=True, nogil=True)
def aktualisiere(
    x: np.ndarray, p: np.ndarray, h: np.ndarray, y: float, r: float
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Messupdate. Gibt (x, P, Innovation, Innovationsvarianz) zurück."""
    ph = mv(p, h)
    s = np.dot(h, ph) + r * r
    e = y - np.dot(h, x)
    k = ph / s
    x_neu = x + k * e
    # Joseph-Form für numerische Stabilität
    n = x.shape[0]
    i_kh = np.eye(n) - np.outer(k, h)
    p_neu = mm(mm(i_kh, p), i_kh.T.copy()) + np.outer(k, k) * (r * r)
    return x_neu, p_neu, e, s


@njit(cache=True, nogil=True)
def log_likelihood_beitrag(e: float, s: float) -> float:
    return -0.5 * (LOG_2PI + np.log(s) + e * e / s)

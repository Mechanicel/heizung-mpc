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
    """
    n = a.shape[0]
    m = np.zeros((2 * n, 2 * n))
    m[:n, :n] = a
    m[:n, n:] = np.eye(n)
    e = expm(m)
    return e[:n, :n].copy(), e[:n, n:].copy()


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

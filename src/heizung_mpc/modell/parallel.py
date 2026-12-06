"""Parallele Auswertung unabhängiger Filterläufe.

Threads genügen, weil der numba-Kern (`nogil=True`) die Python-Sperre freigibt. Alle
Ergebnisse sind identisch zur sequentiellen Rechnung: gleiche Formeln, gleiche Reihenfolge
beim Aufsummieren.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np

THREADS = 1  # je Arbeitsprozess gesetzt: Kerne / Prozesse


def kerne() -> int:
    return os.cpu_count() or 1


def setze_threads(n: int) -> None:
    global THREADS
    THREADS = max(1, int(n))


def abbilden(f: Callable, punkte: Iterable, threads: int | None = None) -> list:
    """`f` auf alle Punkte anwenden (Reihenfolge der Ergebnisse bleibt erhalten)."""
    punkte = list(punkte)
    n = THREADS if threads is None else threads
    if n <= 1 or len(punkte) <= 1:
        return [f(p) for p in punkte]
    with ThreadPoolExecutor(max_workers=min(n, len(punkte))) as pool:
        return list(pool.map(f, punkte))


def vorwaerts_gradient(f: Callable[[np.ndarray], float], z: np.ndarray, f0: float,
                       grenzen: Sequence[tuple[float, float]], h: float = 1e-6) -> np.ndarray:
    """Vorwärts-Differenzenquotient (an der oberen Grenze rückwärts) – dieselbe Rechnung wie
    scipys 2-Punkt-Näherung in L-BFGS-B, nur mit parallelen Auswertungen."""
    z = np.asarray(z, dtype=float)
    punkte, schritte = [], []
    for i in range(len(z)):
        s = h if z[i] + h <= grenzen[i][1] else -h
        zi = z.copy()
        zi[i] = z[i] + s
        punkte.append(zi)
        schritte.append(zi[i] - z[i])  # tatsächlicher Schritt (Rundung)
    werte = abbilden(f, punkte)
    return np.array([(fi - f0) / s for fi, s in zip(werte, schritte, strict=True)])

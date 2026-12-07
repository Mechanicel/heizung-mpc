"""Parallele Auswertung unabhängiger Filterläufe.

Innerhalb eines Prozesses genügen Threads, weil der numba-Kern (`nogil=True`) die
Python-Sperre freigibt. Unabhängige Aufträge (Räume, Testtage) laufen in eigenen Prozessen
(`prozesse`). Alle Ergebnisse sind identisch zur sequentiellen Rechnung: gleiche Formeln,
gleiche Reihenfolge beim Aufsummieren.
"""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np

THREADS = 1  # je Arbeitsprozess gesetzt: Kerne / Prozesse


def kerne() -> int:
    return os.cpu_count() or 1


def setze_threads(n: int) -> None:
    global THREADS
    THREADS = max(1, int(n))


# ---------------------------------------------------------------- Rechenprozesse

# Innerhalb von `rechenpool()` bleiben die Rechenprozesse zwischen den Aufrufen bestehen:
# (Pool, Zahl der Prozesse, Threads je Prozess) oder None. Außerhalb startet jeder Aufruf
# eigene Prozesse und beendet sie wieder.
_bereich: dict | None = None


def _arbeiter_start(threads: int) -> None:
    """Läuft einmal in jedem neuen Rechenprozess."""
    from . import raumdaten

    setze_threads(threads)
    raumdaten.zwischenspeicher_ein()  # der Prozess lebt nur für einen Lauf


def arbeiter_zustand(_: object = None) -> dict:
    """Zustand des Prozesses, in dem dies läuft (für Tests und zur Diagnose)."""
    from . import raumdaten

    return {"pid": os.getpid(), "threads": THREADS,
            "zwischenspeicher": raumdaten._ZWISCHEN is not None,
            "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS")}


def _neuer_pool(n: int, threads: int) -> ProcessPoolExecutor:
    # „spawn“ wie unter Windows: Mit „fork“ (Standard unter Linux) erben die Prozesse die
    # offene Datenbankverbindung des Elternprozesses und stören sich gegenseitig.
    return ProcessPoolExecutor(max_workers=n, initializer=_arbeiter_start, initargs=(threads,),
                               mp_context=multiprocessing.get_context("spawn"))


@contextmanager
def rechenpool() -> Iterator[None]:
    """Für die Dauer des Blocks die Rechenprozesse und die geladenen Raumdaten behalten.

    Ein Lauf mit vielen Stufen (Modellbau, Profil-Likelihood) verteilt Dutzende Male Aufträge
    auf Prozesse. Ohne diesen Block startet jeder Aufruf neue Prozesse, die Python, numba und
    die Raumdaten erst wieder laden müssen (einige Sekunden je Aufruf). Die Ergebnisse sind
    dieselben. Nur für Läufe, deren Arbeiter keinen Zustand im Prozess hinterlassen
    (z. B. umgeschaltete Grenzen)."""
    global _bereich
    from . import raumdaten

    if _bereich is not None:  # verschachtelt: der äußere Block gilt
        yield
        return
    _bereich = {"pool": None, "n": 0, "threads": 0}
    try:
        with raumdaten.zwischenspeicher():
            yield
    finally:
        pool, _bereich = _bereich["pool"], None
        if pool is not None:
            pool.shutdown()


@contextmanager
def prozesse(n: int, threads: int) -> Iterator[ProcessPoolExecutor]:
    """Pool mit mindestens `n` Rechenprozessen. In einem `rechenpool()`-Block der gemeinsame
    (er wächst bei Bedarf und bleibt nach dem Block hier bestehen), sonst ein eigener, der am
    Ende beendet wird."""
    if _bereich is None:
        with _neuer_pool(n, threads) as pool:
            yield pool
        return
    if _bereich["pool"] is None or _bereich["n"] < n:
        if _bereich["pool"] is not None:
            _bereich["pool"].shutdown()
        _bereich.update(pool=_neuer_pool(n, threads), n=n, threads=threads)
    try:
        yield _bereich["pool"]
    except BaseException:  # nach einem Fehler (z. B. abgestürzter Prozess) neu beginnen
        _bereich["pool"].shutdown(cancel_futures=True)
        _bereich.update(pool=None, n=0)
        raise


def verteile(fn: Callable[..., dict], auftraege: list[tuple], anzahl: int,
             ausgabe: Callable[[str], None]) -> list[dict]:
    """Aufträge in `anzahl` Prozessen rechnen (Ergebnisse in der Reihenfolge der Aufträge).

    In jedem Prozess teilen sich die übrigen Kerne die unabhängigen Filterläufe (Ableitungen,
    Hesse-Matrix) per Threads. Jeder Auftrag ist ein Tupel der Argumente für `fn`; `fn` muss
    auf Modulebene stehen (wird an die Prozesse übergeben) und ein dict liefern. Zeilen unter
    dem Schlüssel "protokoll" gehen danach in der Reihenfolge der Aufträge an `ausgabe`."""
    n = min(anzahl, len(auftraege), int(os.environ.get("HEIZUNG_MAX_PROZESSE", "0")) or 10**6)
    if n <= 1:
        setze_threads(kerne())  # ein Prozess: alle Kerne für die Threads
        erg = [fn(*a) for a in auftraege]
    else:
        threads = int(os.environ.get("HEIZUNG_THREADS", "0")) or max(1, kerne() // n)
        with prozesse(n, threads) as pool:
            erg = list(pool.map(fn, *zip(*auftraege, strict=True)))
    for r in erg:
        for z in r.get("protokoll", []):
            ausgabe(z)
    return erg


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

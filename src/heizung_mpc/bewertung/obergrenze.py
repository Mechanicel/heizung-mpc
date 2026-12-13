"""Obergrenze der Stufe-1-Quote: Was erreicht ein Modell, das exakt stimmt?

Das Modell erzeugt mit den echten Eingängen und seinem Prozessrauschen einen Temperaturverlauf;
der Fühler meldet wie der echte (0,2-K-Raster, Meldung nur bei Änderung, dasselbe Messmodell,
siehe `modell.diagnose.simulierte_daten`). Dasselbe Modell sagt dann auf vorgegebenen
Startpunkten vorher. Der Anteil der Vorhersagen, die höchstens eine Fühlerstufe daneben liegen,
ist die Quote, die sich mit diesem Fühler und diesem Rauschen bestenfalls erreichen lässt.

Einschränkung: Die Ventilbefehle sind die echten; sie reagieren nicht auf den erzeugten Verlauf.
"""

from __future__ import annotations

import itertools

import numpy as np

from ..modell import diagnose as dg
from ..modell.raumdaten import RaumDaten
from ..modell.schaetzung import Modell

RAUSCHGROESSEN = ("q_h", "q_a", "q_w", "q_vor")
STUFE = 0.3  # „höchstens eine Stufe daneben“: Fehler unter 0,3 K (wie `vorhersagetest`)


def mit_rauschen(m: Modell, faktor: float) -> Modell:
    """Dasselbe Modell mit `faktor`-facher Standardabweichung des Prozessrauschens."""
    if faktor == 1.0:
        return m
    return Modell(m.struktur, m.werte | {n: m.werte[n] * faktor for n in RAUSCHGROESSEN
                                         if n in m.werte})


def quoten(d: RaumDaten, m: Modell, starts: np.ndarray, wiederholungen: int = 30,
           h: int = 60, seed: int = 0) -> list[dict[str, float]]:
    """Je Wiederholung: Quote „höchstens eine Stufe daneben“ und mittlere Abweichung der
    Vorhersage nach `h` Minuten auf den Startpunkten `starts` (Positionen in `d`)."""
    starts = np.asarray(starts, dtype=np.int64)
    starts = starts[starts + h < len(d.u)]
    erg = []
    for i in range(wiederholungen):
        ds = dg.simulierte_daten(d, m, seed + i)
        mu, _ = m.vorhersage(ds, starts, False, np.array([h], dtype=np.int64))
        fehler = np.abs(mu[:, 0] - ds.fuehler[starts + h])
        fehler = fehler[np.isfinite(fehler)]
        erg.append({"quote": float((fehler < STUFE).mean()) if len(fehler) else float("nan"),
                    "abweichung": float(fehler.mean()) if len(fehler) else float("nan"),
                    "n": len(fehler)})
    return erg


def zusammenfassung(laeufe: list[dict[str, float]]) -> dict[str, float]:
    """Mittel und 90-%-Spanne der Quote und der Abweichung über die Wiederholungen."""
    q = np.array([x["quote"] for x in laeufe], dtype=float)
    a = np.array([x["abweichung"] for x in laeufe], dtype=float)
    return {"quote": float(np.nanmean(q)), "quote_von": float(np.nanquantile(q, 0.05)),
            "quote_bis": float(np.nanquantile(q, 0.95)), "abweichung": float(np.nanmean(a)),
            "abweichung_von": float(np.nanquantile(a, 0.05)),
            "abweichung_bis": float(np.nanquantile(a, 0.95)),
            "n": int(laeufe[0]["n"]) if laeufe else 0, "wiederholungen": len(laeufe)}


def rauschanteil(faktoren: list[float], werte: list[float], ziel: float) -> float | None:
    """Bei welchem Rauschanteil erreicht die Kurve `werte` (je Faktor, mit dem Rauschen
    fallend oder steigend) den Wert `ziel`? Linear zwischen den gerechneten Punkten. None,
    wenn das Ziel außerhalb der Kurve liegt; bei mehreren Schnittpunkten der mit dem
    kleinsten Anteil."""
    punkte = sorted(zip(faktoren, werte, strict=True))
    for (f0, w0), (f1, w1) in itertools.pairwise(punkte):
        if not (np.isfinite(w0) and np.isfinite(w1)):
            continue
        if min(w0, w1) - 1e-12 <= ziel <= max(w0, w1) + 1e-12:
            return float(f0 if w1 == w0 else f0 + (ziel - w0) / (w1 - w0) * (f1 - f0))
    return None

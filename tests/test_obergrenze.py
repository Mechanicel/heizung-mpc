"""Obergrenze der Stufe-1-Quote: ein exakt stimmendes Modell auf erzeugten Daten."""

import numpy as np
import pandas as pd

from heizung_mpc.bewertung import obergrenze as og
from heizung_mpc.modell import raummodell as rm
from heizung_mpc.modell.raumdaten import RaumDaten, messungen
from heizung_mpc.modell.schaetzung import Modell

N = 1500


def _daten() -> RaumDaten:
    idx = pd.date_range("2030-01-07 00:00", periods=N, freq="min", tz="Europe/Berlin")
    u = np.zeros(N)
    for a in range(120, N - 200, 240):
        u[a:a + 25] = 0.4
    fuehler = pd.Series(np.full(N, 19.0), index=idx)
    ok = pd.Series(True, index=idx)
    y, sigma, richtung = messungen(fuehler, ok, True)
    return RaumDaten("WZ", idx, u, np.full(N, 3.0), np.zeros(N),
                     (np.arange(N) % 1440).astype(float), y, sigma, np.ones(N, bool),
                     fuehler.to_numpy(), pd.DataFrame(index=idx), richtung)


def test_weniger_rauschen_hebt_die_quote() -> None:
    d = _daten()
    m = Modell(rm.STRUKTUREN["LHW"], rm.startwerte() | {"q_a": 0.02})
    starts = np.arange(300, N - 100, 20)
    laut = og.zusammenfassung(og.quoten(d, m, starts, wiederholungen=6))
    leise = og.zusammenfassung(og.quoten(d, og.mit_rauschen(m, 0.25), starts, wiederholungen=6))
    assert laut["n"] == len(starts) and laut["wiederholungen"] == 6
    assert 0.0 <= laut["quote_von"] <= laut["quote"] <= laut["quote_bis"] <= 1.0
    assert leise["quote"] > laut["quote"] and leise["abweichung"] < laut["abweichung"]
    # dieselbe Ziehung liefert dieselben Zahlen
    assert og.quoten(d, m, starts, 2) == og.quoten(d, m, starts, 2)


def test_mit_rauschen_aendert_nur_die_rauschgroessen() -> None:
    m = Modell(rm.STRUKTUREN["LHW"], rm.startwerte())
    assert og.mit_rauschen(m, 1.0) is m
    halb = og.mit_rauschen(m, 0.5)
    for n, v in m.werte.items():
        assert halb.werte[n] == (v * 0.5 if n in og.RAUSCHGROESSEN else v)
    # Startpunkte, deren Ziel hinter dem Datenende liegt, entfallen
    d = _daten()
    assert og.quoten(d, m, np.array([N - 10, 400]), 1)[0]["n"] == 1

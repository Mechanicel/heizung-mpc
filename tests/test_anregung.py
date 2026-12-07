"""Simulation des Anregungsexperiments (synthetisch, ohne DB)."""

import numpy as np
import pandas as pd

from heizung_mpc import anregung
from heizung_mpc.modell import raummodell as rm
from heizung_mpc.modell.raumdaten import RaumDaten
from heizung_mpc.modell.schaetzung import Modell


def test_sollwerte_des_experiments_halten_die_vorgaben() -> None:
    s = anregung.soll_experiment(7 * 1440, 30, seed=1)
    assert s.min() >= 18.0 and s.max() <= 21.0
    assert np.abs(np.diff(s)).max() <= 1.0 + 1e-9
    wechsel = np.flatnonzero(np.diff(s) != 0)
    assert len(wechsel) > 40 and np.diff(wechsel).min() >= 60
    assert not np.array_equal(s, anregung.soll_experiment(7 * 1440, 60, seed=2))


def test_geschlossener_kreis_folgt_dem_soll() -> None:
    idx = pd.date_range("2030-01-01", periods=2 * 1440, freq="min", tz="Europe/Berlin")
    n = len(idx)
    mt = (idx.hour * 60 + idx.minute).to_numpy(float)
    d = RaumDaten("WZ", idx, np.zeros(n), np.full(n, 2.0), np.zeros(n), mt, np.full(n, np.nan),
                  np.full(n, 0.07), np.ones(n, bool), np.full(n, 19.0), pd.DataFrame(index=idx),
                  np.zeros(n), np.full(n, 19.0))
    m = Modell(rm.STRUKTUREN["LHWT"], rm.startwerte() | {"totzeit": 2.0, "p_start": 23.5,
                                                         "p_ende": 3.5})
    soll = np.where(mt >= 12 * 60, 20.0, 19.0)
    sim = anregung.simuliere(d, m, soll, seed=3)
    assert 0.02 < (sim.u > 0).mean() < 0.9  # es wird geheizt, aber nicht dauernd
    tags = (mt >= 14 * 60) & (mt < 22 * 60)
    assert abs(sim.fuehler[tags].mean() - 20.0) < 0.6  # der Raum folgt dem höheren Soll
    assert np.isfinite(sim.y).sum() > 20 and set(np.round(sim.fuehler * 5) % 1) == {0.0}

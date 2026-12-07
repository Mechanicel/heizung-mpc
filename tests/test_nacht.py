"""Nachtmaske (Stufe N): synthetische Daten, ohne DB."""

import numpy as np
import pandas as pd

from heizung_mpc.modell import nacht
from heizung_mpc.modell.raumdaten import RaumDaten


def _daten(tage: int, ventil_in_nacht: set[int]) -> RaumDaten:
    idx = pd.date_range("2026-12-01", periods=tage * 1440, freq="min", tz="Europe/Berlin")
    n = len(idx)
    u = np.zeros(n)
    for t in ventil_in_nacht:  # Ventil um 01:00 in der Nacht vor Tag t offen
        u[(t * 1440 + 60):(t * 1440 + 70)] = 0.5
    return RaumDaten("WZ", idx, u, np.zeros(n), np.zeros(n),
                     (idx.hour * 60 + idx.minute).to_numpy(float), np.full(n, np.nan),
                     np.full(n, np.nan), np.ones(n, bool), np.full(n, 20.0),
                     pd.DataFrame(index=idx))


def test_nachtmaske_fenster_und_ausschluss() -> None:
    d = _daten(4, {2})
    m = nacht.nachtmaske(d)
    mt = d.minute_tag
    assert not m[(mt < nacht.NACHT_START) | (mt >= nacht.NACHT_ENDE)].any()  # nur das Fenster
    # Tag 0 hat keine Vornacht im Datensatz (23:00 fehlt), aber 00:30–03:10 ist gültig
    nr = nacht.nacht_nummer(d.index)
    assert m[nr == nr[2 * 1440 + 100]].sum() == 0  # Nacht mit offenem Ventil: ausgeschlossen
    assert m[nr == nr[3 * 1440 + 100]].sum() == nacht.NACHT_ENDE - nacht.NACHT_START

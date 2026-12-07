"""Undicht-Erkennung (synthetisch, ohne DB)."""

import numpy as np
import pandas as pd

from heizung_mpc.daten import ventil as v


def _df(n: int = 600) -> pd.DataFrame:
    idx = pd.date_range("2026-12-01 08:00", periods=n, freq="min", tz="Europe/Berlin")
    return pd.DataFrame({"ventil": 0.0, "heizt": False, "fenster_offen": False,
                         "fuehler_korr": 17.0, "soll": 17.0, "thermostat_aus": False,
                         "fuehler_lebt": True, "feuchte_spanne": 2.0, "sonne": 0.0,
                         "fit_ok": True}, index=idx)


def test_undicht_wird_erkannt_und_endet_an_der_kalibrierung() -> None:
    df = _df()
    df.iloc[200:400, df.columns.get_loc("fuehler_korr")] = np.round(
        (17.0 + np.arange(200) * 0.01) / 0.2) * 0.2  # steigt bei Ventil 0 um 2 K
    df.iloc[400:, df.columns.get_loc("fuehler_korr")] = 19.0
    kal = pd.DataFrame({"spannung_mv": [2400.0, 2900.0]},
                       index=[df.index[0] - pd.Timedelta(days=1), df.index[380]])
    ph = v.undicht_phasen(df, "WZ", kal)
    assert len(ph) == 1 and ph.iloc[0]["ende_durch"] == "Kalibrierung"
    assert ph.iloc[0]["bis"] == df.index[380] and ph.iloc[0]["anstieg_k"] >= 1.0
    assert list(v.spannung_verlauf(kal, df.index[[0, 379, 380]])) == [2400.0, 2400.0, 2900.0]


def test_kein_alarm_beim_heizen_fenster_oder_kochen() -> None:
    df = _df()
    df.iloc[200:400, df.columns.get_loc("fuehler_korr")] = 18.0 + np.arange(200) * 0.01
    for spalte, wert in (("ventil", 30.0), ("fenster_offen", True)):
        d = df.copy()
        d[spalte] = wert
        assert len(v.undicht_phasen(d, "WZ", pd.DataFrame())) == 0
    d = df.copy()
    d["feuchte_spanne"] = 9.0
    assert len(v.undicht_phasen(d, "KU", pd.DataFrame())) == 0  # Küche: Kochen
    assert len(v.undicht_phasen(df, "KU", pd.DataFrame())) == 1

"""Auswertungen des Störfaktors auf erfundenen Reihen (ohne Datenbank)."""

import numpy as np
import pandas as pd
import pytest

from heizung_mpc import stoerfaktor as sf
from heizung_mpc.ui.abbildungen import stoer_kurven_figur, stoer_raster_figur, stoer_tag_figur


def _index(tage: int = 2) -> pd.DatetimeIndex:
    return pd.date_range("2030-01-07", periods=1440 * tage, freq="min", tz="Europe/Berlin")


def test_raster_uhrzeit_mal_datum() -> None:
    idx = _index()
    reihe = pd.Series(0.0, index=idx)
    reihe.iloc[600:630] = 1.0  # erster Tag, 10:00 bis 10:30
    tab = sf.raster(reihe)
    assert tab.shape == (2, 48) and list(tab.index) == ["2030-01-07", "2030-01-08"]
    assert tab.loc["2030-01-07", "10:00"] == 1.0 and tab.loc["2030-01-07", "10:30"] == 0.0
    assert tab.loc["2030-01-08", "10:00"] == 0.0


def test_je_wochentag_zaehlt_die_tage() -> None:
    idx = _index(8)  # Montag bis zum Montag darauf
    reihe = pd.Series(np.where(idx.hour == 7, 0.5, 0.0), index=idx)
    tab = sf.je_wochentag(reihe)
    assert list(tab.index) == list(sf.WOCHENTAGE)
    assert tab.loc["Mo", "Tage"] == 2 and tab.loc["Di", "Tage"] == 1
    assert tab.loc["Mi", 7] == 0.5 and tab.loc["Mi", 8] == 0.0


def test_zusammenhang_und_raumvergleich() -> None:
    idx = _index()
    rng = np.random.default_rng(1)
    haus = pd.Series(np.sin(np.arange(len(idx)) / 200.0), index=idx)
    a = haus + rng.normal(0, 0.05, len(idx))
    z = sf.zusammenhang(a, {"a(t)": haus, "nichts": pd.Series(1.0, index=idx)})
    assert z["a(t)"] > 0.95 and np.isnan(z["nichts"])
    breit = pd.DataFrame({"WZ": 0.0, "SZ": 0.0, "KU": 0.0, "AZ": 0.0}, index=idx)
    breit.iloc[:288, :] = 0.5  # 10 % der Zeit in allen vier Räumen erhöht
    breit.iloc[288:576, 0] = 0.5  # weitere 10 % nur im WZ
    rv = sf.raumvergleich(breit)
    assert rv["anteil_mind_3"] == pytest.approx(0.1)
    assert rv["anteil_genau_1"] == pytest.approx(0.1)
    assert rv["anteil_je_anzahl"][0] == pytest.approx(0.8)
    assert rv["korrelation"].loc["SZ", "KU"] == pytest.approx(1.0)


def test_watt_ist_eine_grobe_untere_grenze() -> None:
    # 1 K/h in 30 m³ Luft: 1/3600 × 1,2 × 1005 × 30 ≈ 10 W
    assert sf.watt(1.0, 30.0) == pytest.approx(10.05)
    assert sf.watt(1.0, 30.0, faktor=3.0) == pytest.approx(30.15)


def test_abbildungen_lassen_sich_bauen() -> None:
    idx = _index(1)
    s = pd.DataFrame({"gefiltert": 0.1, "sd_gefiltert": 0.2, "geglaettet": 0.0,
                      "sd_geglaettet": 0.1, "a": 1.0}, index=idx)
    df = pd.DataFrame({"fuehler_korr": 20.0, "soll": 20.0, "ventil": 0.0, "sonne": 0.0,
                       "aussen": 3.0, "feuchte": 50.0,
                       "heizt": pd.array([False] * len(idx), dtype="boolean"),
                       "thermostat_aus": pd.array([False] * len(idx), dtype="boolean"),
                       "fenster_offen": pd.array([False] * len(idx), dtype="boolean")},
                      index=idx)
    df.iloc[100:130, df.columns.get_loc("fenster_offen")] = True
    fig = stoer_tag_figur(s, df, "WZ", idx[0].date())
    assert len(fig.data) >= 10
    assert len(stoer_tag_figur(s.iloc[:0], df.iloc[:0], "WZ", idx[0].date()).data) == 0
    assert stoer_raster_figur(sf.raster(s["geglaettet"]), "x").data[0].zmid == 0.0
    assert len(stoer_kurven_figur(np.arange(3), {"WZ": np.zeros(3)}, "x").data) == 1

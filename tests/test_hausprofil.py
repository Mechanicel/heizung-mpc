"""Gegenprobe des Hausheizprofils aus den Fühlermeldungen (synthetisch, ohne DB)."""

import numpy as np
import pandas as pd

from heizung_mpc.modell import hausprofil as hp
from heizung_mpc.modell.raumdaten import RaumDaten


def _daten(tage: int = 3) -> RaumDaten:
    """Raum kühlt nachts mit 0,15 K/h ab und steigt ab 03:40 mit 0,4 K/h; tagsüber wird von
    07:00 bis 22:00 geheizt. Fühler auf 0,2 K gerundet."""
    idx = pd.date_range("2030-01-01", periods=tage * 1440, freq="min", tz="Europe/Berlin")
    mt = (idx.hour * 60 + idx.minute).to_numpy(float)
    t = np.empty(len(idx))
    wert = 19.03
    for i, m in enumerate(mt):
        if m < 220:
            wert -= 0.15 / 60
        elif m < 420:
            wert += 0.4 / 60
        elif m >= 1320:
            wert -= 0.15 / 60
        else:
            wert += (19.6 - wert) * 0.02
        t[i] = wert
    f = np.round(t / 0.2) * 0.2
    u = np.where((mt >= 420) & (mt < 1320), 0.5, 0.0)
    df = pd.DataFrame({"fenster_offen": False}, index=idx)
    return RaumDaten("WZ", idx, u, np.full(len(idx), 2.0), np.zeros(len(idx)), mt, f,
                     np.full(len(idx), 0.07), np.ones(len(idx), bool), f, df)


def test_morgen_ereignisse_finden_den_anlauf() -> None:
    d = _daten()
    mo = hp.morgen_ereignisse(d)
    assert len(mo) == 3
    # Anstieg beginnt 03:40: erste steigende Meldung danach, höchstens 0,2 K / 0,4 K/h später
    assert ((mo["auf1"] > 220 / 60) & (mo["auf1"] <= 220 / 60 + 0.5 + 0.02)).all()
    assert (mo["ab_letzte"] < 220 / 60).all() and (mo["ab_spaet"] <= 1).all()
    # 0,2 K bei 0,4 K/h = 30 min zwischen zwei Meldungen
    np.testing.assert_allclose(mo["auf2"] - mo["auf1"], 0.5, atol=0.04)
    assert (mo["ruhe_bis"] <= 7.01).all()  # ab 07:00 wird geheizt


def test_mittlere_kurve_zeigt_den_knick() -> None:
    d = _daten(4)
    assert len(hp.ruhe_fenster(d, 1.0, 5.0)) == 4
    assert len(hp.ruhe_fenster(d, 12.0, 2.0)) == 0  # tagsüber wird geheizt
    ku = hp.mittlere_kurven(d, {}, 1.0, 5.0)
    st = hp.steigungen(ku["uhr"], ku["daten"], ku["start"], fenster_h=1.0)
    vor = st[st["uhr"] < 3.0]["steigung"].mean()
    nach = st[st["uhr"] >= 4.0]["steigung"].mean()
    assert -0.25 < vor < -0.05 and 0.3 < nach < 0.5


def test_ruhe_schliesst_heizen_und_fenster_aus() -> None:
    d = _daten(2)
    ru = hp.ruhe(d)
    mt = d.minute_tag
    assert not ru[(mt >= 420) & (mt < 1320 + 59)].any()  # Heizen und 60 min danach
    assert ru[(mt >= 60) & (mt < 400)][-300:].all()
    d.df.loc[d.index[1500:1510], "fenster_offen"] = True  # Tag 2, 01:00
    assert not hp.ruhe(d)[1500:1569].any()


def test_stufenrate_zeigt_vorzeichenwechsel() -> None:
    r = hp.stufenrate(_daten(4))
    nachts = r[(r["uhr"] >= 0.5) & (r["uhr"] < 3.0)]["rate"]
    morgens = r[(r["uhr"] >= 4.5) & (r["uhr"] < 6.5)]["rate"]
    assert (nachts <= 0).all() and nachts.mean() < -0.1 and (morgens > 0.2).all()
    assert np.isnan(r[r["uhr"] == 12.0]["rate"]).all()  # tagsüber keine Ruhe


def test_bereich_95() -> None:
    b = hp.bereich_95([1.0, 2.0, 3.0, 4.0, 5.0], [10.0, 2.0, 0.0, 1.0, 9.0])
    assert b["klasse"] == "identifizierbar" and 1.0 < b["von"] < 2.0 and 4.0 < b["bis"] < 5.0
    b = hp.bereich_95([1.0, 2.0, 3.0], [1.0, 0.0, 9.0])
    assert b["von"] is None and "einseitig" in b["klasse"]
    assert "flach" in hp.bereich_95([1.0, 2.0, 3.0], [1.0, 0.0, 2.0])["klasse"]


def test_gitter_enthaelt_schaetzwert() -> None:
    assert 3.56 in hp.gitter("p_ende", 3.56) and min(hp.gitter("p_ende", 2.3)) >= 2.0
    g = hp.gitter("tau_an", 23.0)
    assert 23.0 in g and g[0] >= 5.0 and g[-1] <= 300.0

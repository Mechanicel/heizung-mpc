"""Vorprüfungen ohne Modell auf erfundenen Daten."""

import numpy as np
import pandas as pd
import pytest

from heizung_mpc.bewertung import vorpruefung as vp
from heizung_mpc.modell.raumdaten import RaumDaten


def _daten(tage: int = 3) -> RaumDaten:
    """Je Tag um 08:00 ein Heizen von 10 min: Tag 0 und 2 mit 40 %, Tag 1 mit 20 % Öffnung.
    Der Fühler steigt 6 min (40 %) bzw. 14 min (20 %) nach dem Öffnen um eine Stufe und danach
    weiter. Um 08:00 springt das Soll an Tag 0 nach oben."""
    n = 1440 * tage
    idx = pd.date_range("2026-12-01", periods=n, freq="min", tz="Europe/Berlin")
    u, f, soll = np.zeros(n), np.full(n, 18.0), np.full(n, 18.0)
    for tag in range(tage):
        a = tag * 1440 + 480
        klein = tag == 1
        u[a:a + 10] = 0.2 if klein else 0.4
        verzug = 14 if klein else 6
        f[a + verzug:a + verzug + 20] = 18.2
        f[a + verzug + 20:a + 200] = 18.4
    soll[480:] = 19.0
    df = pd.DataFrame({"soll": soll}, index=idx)
    return RaumDaten("WZ", idx, u, np.full(n, 5.0) + np.repeat(np.arange(tage), 1440), np.zeros(n),
                     (np.arange(n) % 1440).astype(float), f, np.full(n, 0.07), np.ones(n, bool),
                     f, df)


def test_heizereignisse_verzug_hub_und_ausloeser() -> None:
    d = _daten()
    e = vp.heizereignisse(d, {"u0": 0.1}, p_ende=3.5)
    assert len(e) == 3 and not e["gestoert"].any()
    assert e["verzug_min"].tolist() == [6.0, 14.0, 6.0]
    assert e["hub"].tolist() == pytest.approx([0.4, 0.4, 0.4])
    # wirksam nach dem Totbereich: (0,4 − 0,1) / 0,9 bzw. (0,2 − 0,1) / 0,9
    assert e["wirksam"].tolist() == pytest.approx([100 / 3, 100 / 9, 100 / 3])
    assert e["staerke"].iloc[0] == pytest.approx(10 * 100 / 3)
    assert e["nach_soll_sprung"].tolist() == [True, False, False]
    assert e["seit_pausenende"].iloc[0] == pytest.approx(4.5)
    assert e["aussen"].tolist() == [5.0, 6.0, 7.0]


def test_gestoertes_ereignis_bekommt_keine_kennzahlen() -> None:
    d = _daten()
    d.fit_ok[1440 + 500:1440 + 520] = False  # am zweiten Tag gelüftet
    e = vp.heizereignisse(d, {}, p_ende=3.5)
    assert e["gestoert"].tolist() == [False, True, False]
    assert np.isnan(e["verzug_min"].iloc[1]) and np.isnan(e["hub"].iloc[1])


def test_bootstrap_ueber_tage() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=400)
    t = pd.DataFrame({"tag": np.repeat([f"t{i}" for i in range(20)], 20), "x": x,
                      "y": x + rng.normal(0, 0.3, 400), "z": rng.normal(size=400)})
    wert, lo, hi, tage = vp.bootstrap(t, vp.rang_korrelation("x", "y"), ziehungen=300)
    assert tage == 20 and lo < wert < hi and lo > 0.8
    wert, lo, hi, _ = vp.bootstrap(t, vp.rang_korrelation("x", "z"), ziehungen=300)
    assert lo < 0 < hi
    # zu wenige Tage: kein Intervall
    assert np.isnan(vp.bootstrap(t[t["tag"].isin(["t0", "t1"])],
                                 vp.rang_korrelation("x", "y"))[1])


def test_verlauf_nach_dem_heizen_getrennt_nach_ausloeser() -> None:
    d = _daten()
    v = vp.nach_heizen(d, {"Fühler": d.fuehler}, vor=10, nach=60)
    assert v["Soll-Sprung"]["n"] == 1 and v["Puls des Reglers"]["n"] == 2
    zeit = v["zeit"]
    assert v["Soll-Sprung"]["Fühler"][zeit.index(30)] == pytest.approx(0.4)
    assert v["Puls des Reglers"]["Fühler"][zeit.index(-5)] == pytest.approx(0.0)


def test_h5_entfaellt_bei_enger_aussentemperatur() -> None:
    e = vp.heizereignisse(_daten(6), {}, p_ende=3.5)
    ja, text = vp.h5_urteil(e, {"min": 4.0, "max": 6.0, "tage": 6})
    assert not ja and "entfällt" in text

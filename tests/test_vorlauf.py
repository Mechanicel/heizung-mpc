"""Vorlauftemperatur als Zustand (Strukturen …v): gleiche Physik wie bisher, solange der Vorlauf
auf seinem Mittel steht; der Filter lernt eine andere Vorlauftemperatur aus den Pulsen
(synthetische Daten)."""

import numpy as np
import pandas as pd
import pytest

from heizung_mpc import heizkoerperpruefung as hp
from heizung_mpc import kandidaten as kd
from heizung_mpc.modell import diagnose as dg
from heizung_mpc.modell import raummodell as rm
from heizung_mpc.modell.raumdaten import RaumDaten, messungen
from heizung_mpc.modell.schaetzung import Modell

N = 1000


def _werte(**zusatz: float) -> dict[str, float]:
    return rm.startwerte() | {"tau_wk": 4.0, "r_x": 0.6, "tau_s": 2.0, "q_d": 4e-4,
                              "tau_d": 180.0, "q_vor": 0.37, "tau_vor": 720.0} | zusatz


def test_strukturen_mit_vorlauf_sind_angemeldet() -> None:
    s = rm.STRUKTUREN["LHWTsv"]
    assert s.zustaende == ("h", "a", "w", "s", "v") and s.vorgaenger == "LHWTs"
    assert s.parameter[-2:] == ("q_vor", "tau_vor") and s.mess == 3
    assert rm.struktur_name("LHWTs", vorlauf=True) == "LHWTsv"
    assert rm.struktur_name("LHWTv", fuehler=True) == "LHWTsv"  # der Anhang v bleibt am Ende
    assert rm.struktur_name("LHWTsv") == "LHWTsv" and rm.struktur_name("LHW") == "LHW"
    # der feste Kern rechnet bis sechs Zustände: mit sechs gibt es keinen Vorlauf-Zustand mehr
    assert "LHWT2sv" in rm.STRUKTUREN and "LHWT2sdrv" not in rm.STRUKTUREN
    assert {"q_vor", "tau_vor"} <= set(rm.OPTIONAL) and "q_vor" not in rm.startwerte()
    w = _werte(q_vor=0.5)
    assert rm.rauschen(s, w)[-1] == 0.5 and rm.anfangszustand(s, 19.0)[-1] == rm.T_VOR
    assert rm.anfangs_kovarianz(s)[-1, -1] == rm.VAR_VOR0


@pytest.mark.parametrize("basis", ["LHW", "LHWT", "LHWTs", "LHWT2", "LHWT2s", "LHWTdr"])
def test_gleiche_physik_solange_der_vorlauf_auf_dem_mittel_steht(basis: str) -> None:
    """Steht der Vorlauf-Zustand auf T_VOR, ändern sich alle anderen Zustände genau wie im
    Modell mit fester Vorlauftemperatur, und der Vorlauf selbst bleibt stehen."""
    w = _werte()
    alt, neu = rm.STRUKTUREN[basis], rm.STRUKTUREN[basis + "v"]
    a0, a1, b = rm.matrizen(alt, w)
    c0, c1, d = rm.matrizen(neu, w)
    n = len(alt.zustaende)
    rng = np.random.default_rng(3)
    for _ in range(20):
        x = 15.0 + 30.0 * rng.random(n)
        v = float(rng.random())
        ein = np.array([3.0 * rng.random(), rng.random(), rng.random(), 1.0, v, 18.0])
        soll = (a0 + v * a1) @ x + b @ ein
        ist = (c0 + v * c1) @ np.r_[x, rm.T_VOR] + d @ ein
        np.testing.assert_allclose(ist[:n], soll, rtol=0, atol=1e-12)
        assert abs(ist[n]) < 1e-12
    # heißerer Vorlauf: Der geladene Speicher bekommt entsprechend mehr, sonst ändert sich nichts
    x, v = np.full(n, 20.0), 0.6
    ein = np.array([2.0, 0.0, 1.0, 1.0, v, 18.0])
    mehr = ((c0 + v * c1) @ np.r_[x, rm.T_VOR + 10.0] - (c0 + v * c1) @ np.r_[x, rm.T_VOR])
    lade = neu.zustaende.index("x") if "x" in neu.zustaende else neu.zustaende.index("h")
    assert mehr[lade] == pytest.approx(v * 10.0 / w["tau_lade"])
    assert np.allclose(np.delete(mehr[:n], lade), 0.0)
    # und er kehrt mit tau_vor zum Mittel zurück
    assert mehr[n] == pytest.approx(-10.0 / w["tau_vor"])


def _daten() -> RaumDaten:
    """Tagsüber, 1000 min: alle 70 min ein Haltepuls, dazu zwei lange Pulse (Minute 300 und 700)."""
    idx = pd.date_range("2030-01-07 05:30", periods=N, freq="min", tz="Europe/Berlin")
    u = np.zeros(N)
    for start in range(40, N - 20, 70):
        u[start:start + 3] = 0.4
    u[300:322] = u[700:716] = 0.8
    f = np.full(N, 18.0)
    df = pd.DataFrame({
        "fuehler_korr": f, "fenster_offen": pd.array(np.zeros(N, bool), dtype="boolean"),
        "ausschluss": False, "lueften_vermutet": False, "kochen": False, "fuehler_lebt": True,
        "modus": pd.array(["heat"] * N, dtype="string"), "ventil": u * 100.0,
        "heizt": pd.array(u > 0, dtype="boolean")}, index=idx)
    ok = pd.Series(np.ones(N, bool), index=idx)
    y, sigma, richtung = messungen(df["fuehler_korr"], ok, True)
    return RaumDaten("WZ", idx, u, np.full(N, 3.0), np.zeros(N),
                     (idx.hour * 60 + idx.minute).to_numpy().astype(float), y, sigma,
                     ok.to_numpy(), f, df, richtung)


def test_filter_lernt_die_vorlauftemperatur_aus_den_pulsen(monkeypatch) -> None:
    """Die Strecke heizt mit 62 °C Vorlauf, beide Modelle gehen von 50 °C aus. Das Modell mit
    Vorlauf-Zustand merkt es beim ersten langen Puls und sagt den zweiten besser vorher."""
    w = _werte(tau_lade=4.0, tau_hk=30.0, r_h=0.12, tau_la=600.0, tau_lw=40.0, r_w=6.0,
               totzeit=2.0, q_h=0.05, q_a=0.02, q_w=0.02)
    fest, lernt = rm.STRUKTUREN["LHWT"], rm.STRUKTUREN["LHWTv"]
    ohne_rauschen = w | {"q_h": 0.0, "q_a": 0.0, "q_w": 0.0}
    monkeypatch.setattr(rm, "T_VOR", 62.0)  # nur für die Strecke
    d = dg.simulierte_daten(_daten(), Modell(fest, ohne_rauschen), 0)
    monkeypatch.undo()
    assert rm.T_VOR == 50.0 and np.nanmax(d.fuehler) - d.fuehler[0] > 1.5
    keine = np.zeros(N, bool)
    m_fest, m_lernt = Modell(fest, w), Modell(lernt, w)
    (_ll, _n, xs, ps, _i, _sv), _a = m_lernt.lauf(d, keine, True)
    iv = lernt.zustaende.index("v")
    # vor dem ersten langen Puls weiß der Filter wenig, danach liegt er deutlich über 50 °C
    assert xs[330, iv] > 56.0 and xs[330, iv] > xs[290, iv] + 2.0
    assert ps[330, iv, iv] < 0.5 * ps[290, iv, iv]
    # zweiter langer Puls, vorhergesagt ab kurz davor mit den echten Ventilbefehlen
    start, hor = np.array([695], dtype=np.int64), np.array([30, 45, 60], dtype=np.int64)
    ist = d.fuehler[695 + hor]
    f_fest = np.abs(m_fest.vorhersage(d, start, False, hor)[0][0] - ist).mean()
    f_lernt = np.abs(m_lernt.vorhersage(d, start, False, hor)[0][0] - ist).mean()
    assert f_lernt < 0.6 * f_fest and f_lernt < 0.25
    # ohne Vorlauf-Zustand landet die zusätzliche Wärme in der Wand-Schätzung: Sie liegt nach
    # dem langen Puls deutlich höher als im Modell, das den Vorlauf mitlernt
    iw = fest.zustaende.index("w")
    xs_fest = m_fest.lauf(d, keine, True)[0][2]
    assert xs_fest[330, iw] > xs[330, iw] + 0.3


def test_baustein_v1_in_den_kombinationen() -> None:
    for name in ("E1+V1", "E1+H0b+V1", "E1+E3+H0bg+V1", "E1+E3u+H0bg+V1", "E1+E3b+V1"):
        assert name in kd.KOMBINATIONEN
    b = hp.BAUSTEINE["E1+E3u+H0b+V1"]
    assert b.vorlauf and b.fuehler and not b.wasser and b.basis == "E1"
    assert b.start["q_vor"] == 0.37 and set(b.neue) >= {"q_vor", "tau_vor", "tau_s"}
    assert hp.BAUSTEINE["E1+E3u+H0bg+V1"].basis == "E1+E3u+H0b+V1"
    # ohne Wasserspeicher und ohne die Formen, die es mit gemeinsamer Zeitkonstante nicht gibt
    assert "E1+H1+V1" not in kd.KOMBINATIONEN and "E1+E3r+H0bg+V1" not in kd.KOMBINATIONEN
    assert not hp.BAUSTEINE["E1+E3+H0bg"].vorlauf
    assert kd.zaehlt("E1+V1", "SZ") and kd.zaehlt("E1+E3u+H0bg+V1", "WZ")
    # V2: derselbe Zustand, Rauschen und Rückkehrzeit fest vorgegeben statt geschätzt
    v2 = hp.BAUSTEINE["E1+E3u+H0b+V2"]
    assert v2.vorlauf and v2.fest == {"q_vor": 0.37, "tau_vor": 720.0}
    assert "q_vor" not in v2.neue and "q_vor" not in v2.start
    assert hp.BAUSTEINE["E1+E3u+H0bg+V2"].basis == "E1+E3u+H0b+V2"
    assert not hp.BAUSTEINE["E1+E3u+H0b+V1"].fest

"""Priors für die MAP-Schätzung (ohne DB, ohne private Konfiguration)."""

import math

import pytest

from heizung_mpc.modell import map_schaetzung as ms
from heizung_mpc.modell import prior
from heizung_mpc.modell import raummodell as rm


def test_prior_ist_am_median_null_und_waechst_symmetrisch_im_log() -> None:
    p = prior.Prior("tau_hk", 30.0, math.log(2.0), "Test")
    assert p.minus_log(30.0) == 0.0
    assert p.minus_log(60.0) == pytest.approx(0.5) == p.minus_log(15.0)
    assert p.minus_log(-1.0) > 1e5
    q = prior.Prior("g_sonne", 0.0, 0.01, "Test", um_null=True)
    assert q.minus_log(0.0) == 0.0 and q.minus_log(0.02) == pytest.approx(2.0)


def test_verlust_prior_folgt_den_aussenwaenden() -> None:
    w = rm.startwerte()
    ku = {"aussenwaende": 2.0, "innenverschalung": False}
    sz = {"aussenwaende": 2.0, "innenverschalung": True}
    assert prior.wandgewicht(ku) == pytest.approx(2.0 * prior.ZUSCHLAG_OHNE_VERSCHALUNG)
    assert prior.wandgewicht(sz) == 2.0
    # LHW: nur der direkte Verlust; LHW+: zusätzlich über die Wand
    k1, k2 = prior.k_verlust("LHW", w), prior.k_verlust("LHW+", w)
    assert k1 == pytest.approx(1 / w["tau_la"]) and k2 > k1
    skala = prior.skala_aus_raeumen({"SZ": "LHW", "KU": "LHW"}, {"SZ": w, "KU": w},
                                    {"SZ": sz, "KU": ku})
    pr = {p.groesse: p for p in prior.priors_raum("LHW", sz, skala)}
    assert pr["k_verlust"].mitte == pytest.approx(skala * 2.0)
    assert pr["tau_hk"].mitte == pytest.approx(math.sqrt(20 * 60))
    st = prior.strafe("LHW", list(pr.values()))
    assert st(w | {"tau_hk": 34.64}) < st(w | {"tau_hk": 5.0})
    assert "k_verlust" not in {p.groesse for p in prior.priors_raum("LHW", None, None)}


def test_weite_grenzen_nur_auf_wunsch() -> None:
    eng = rm.grenzen("q_w")
    rm.setze_weite_grenzen(True)
    try:
        assert rm.grenzen("q_w")[1] > eng[1]
        assert rm.wert_aus_z("q_w", 1.0) == pytest.approx(rm.GRENZEN_WEIT["q_w"][1])
        assert rm.z_aus_wert("tau_la", rm.wert_aus_z("tau_la", 0.3)) == pytest.approx(0.3)
    finally:
        rm.setze_weite_grenzen(False)
    assert rm.grenzen("q_w") == eng


def test_gemeinsame_werte_nur_fuer_ihre_raeume() -> None:
    gem = {"g_sonne": 0.01, "k_steig": 0.02}
    g = ms.gemeinsam_standard(["WZ", "SZ", "KU", "AZ"])
    assert g["k_steig"] == ["WZ", "AZ"]
    assert ms.gem_fuer("SZ", gem, g) == {"g_sonne": 0.01}
    assert ms.gem_fuer("WZ", gem, g) == gem
    assert ms.gem_fuer("WZ", gem, {"g_sonne": ["SZ"]}) == {}


def test_lhs_punkte_liegen_im_plausiblen_bereich() -> None:
    pkt = ms.lhs_punkte("LHW", ("fuehler_versatz",), {"p_start": 23.0}, "SZ", 8, seed=1)
    assert len(pkt) == 8 and "k_steig" not in pkt[0] and "p_start" not in pkt[0]
    info = {p.name: p for p in rm.PARAMETER}
    for w in pkt:
        assert all(info[n].lo <= v <= info[n].hi for n, v in w.items())
    assert len({round(w["tau_la"], 6) for w in pkt}) == 8


def test_streuung_der_starts() -> None:
    starts = [{"ll": 10.0, "log_prior": -1.0, "frei": ["tau_la", "gamma"], "am_rand": [],
               "werte": {"tau_la": 1000.0, "gamma": 0.5}},
              {"ll": 9.8, "log_prior": -1.0, "frei": ["tau_la", "gamma"], "am_rand": [],
               "werte": {"tau_la": 2000.0, "gamma": 0.6}},
              {"ll": 2.0, "log_prior": -1.0, "frei": ["tau_la", "gamma"], "am_rand": [],
               "werte": {"tau_la": 50.0, "gamma": 1.0}}]
    a = ms.lhs_streuung(starts)
    assert a["n_gut"] == 2 and a["streuung"]["tau_la"]["faktor"] == pytest.approx(2.0)
    assert a["abstand"][0] == 0.0 and a["abstand"][-1] == pytest.approx(8.0)

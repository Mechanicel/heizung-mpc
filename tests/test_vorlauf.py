"""Vorlauftemperatur als Zustand (Strukturen …v): gleiche Physik wie bisher, solange der Vorlauf
auf seinem Mittel steht; der Filter lernt eine andere Vorlauftemperatur aus den Pulsen
(synthetische Daten)."""

import dataclasses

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


# ---------------------------------------------------------------- Heizkurve (s_vor)


def test_heizkurve_vorlauf_folgt_der_aussentemperatur() -> None:
    """Mit `s_vor` kehrt der Vorlauf zu T_VOR + s_vor · (Bezug − außen) zurück. Die
    Außentemperatur kommt über Eingang 5; alles andere im Modell bleibt, wie es ist."""
    s = rm.STRUKTUREN["LHWTsv"]
    w = _werte(tau_vor=180.0, s_vor=1.5)
    a0, a1, b = rm.matrizen(s, w)
    o0, o1, ob = rm.matrizen(s, _werte(tau_vor=180.0))
    iv = s.zustaende.index("v")
    assert np.array_equal(a0, o0) and np.array_equal(a1, o1)
    assert np.array_equal(np.delete(b, iv, axis=0), np.delete(ob, iv, axis=0))
    # Eingang 0 trägt beim Lüften eine veränderte Außentemperatur: nicht für den Vorlauf
    assert b[iv, 0] == 0.0 and b[iv, 5] == pytest.approx(-1.5 / 180.0)
    x = np.r_[np.full(len(s.zustaende) - 1, 19.0), rm.T_VOR]

    def aenderung(aussen: float) -> float:
        ein = np.array([aussen, 0.0, 1.0, 1.0, 0.5, aussen])
        return float(((a0 + 0.5 * a1) @ x + b @ ein)[iv])

    assert abs(aenderung(rm.T_AUSSEN_BEZUG)) < 1e-12  # beim Bezug: Vorlauf bleibt auf T_VOR
    assert aenderung(rm.T_AUSSEN_BEZUG - 4.0) == pytest.approx(1.5 * 4.0 / 180.0)
    assert aenderung(rm.T_AUSSEN_BEZUG + 4.0) == pytest.approx(-1.5 * 4.0 / 180.0)
    # die Nachbarkopplung nutzt denselben Eingang: beides zusammen gibt es nicht
    with pytest.raises(ValueError, match="s_vor"):
        rm.matrizen(s, w | {"k_nb": 0.002})
    assert "s_vor" in rm.OPTIONAL and "s_vor" not in rm.startwerte()
    assert rm.grenzen("s_vor")[0] < 0.0 < rm.grenzen("s_vor")[1]


def _kalt(aussen: float, fenster: tuple[int, int] | None = None) -> RaumDaten:
    d = _daten()
    df = d.df
    if fenster:
        offen = np.zeros(N, bool)
        offen[fenster[0]:fenster[1]] = True
        df = df.assign(fenster_offen=pd.array(offen, dtype="boolean"))
    return dataclasses.replace(d, t_aussen=np.full(N, aussen), df=df)


def test_heizkurve_eingang_ist_die_unveraenderte_aussentemperatur() -> None:
    """Der Vorlauf läuft auf den Wert der Heizkurve und bleibt dort, auch wenn gelüftet wird
    (über Eingang 0 würde ein Lüften den Vorlauf um viele Kelvin verstellen)."""
    s = rm.STRUKTUREN["LHWTv"]
    w = _werte(tau_vor=180.0, q_vor=1e-3, s_vor=1.5, k_fenster=0.02)
    d = _kalt(-1.0, fenster=(500, 506))
    m = Modell(s, w)
    assert m.heizkurve() and m.nachbarn(d) is d.t_aussen
    assert not Modell(s, _werte()).heizkurve()
    assert Modell(s, _werte()).nachbarn(d) is not d.t_aussen
    assert not Modell(rm.STRUKTUREN["LHWT"], w).heizkurve()  # ohne Vorlauf-Zustand wirkungslos
    assert np.abs(m.t_aussen(d)[500:506] - d.t_aussen[500:506]).min() > 50.0  # Lüften-Eingang
    xs = m.lauf(d, np.zeros(N, bool), True)[0][2]
    iv = s.zustaende.index("v")
    ziel = rm.T_VOR + 1.5 * (rm.T_AUSSEN_BEZUG + 1.0)
    # kein Sprung beim Lüften: Über Eingang 0 wären es rund 10 K je Minute; was bleibt, ist
    # die Korrektur des Filters aus den Meldungen (hier 0,2 K)
    assert np.abs(np.diff(xs[495:515, iv])).max() < 0.5
    assert abs(xs[-1, iv] - ziel) < 0.3


def test_heizkurve_kaelter_draussen_heizt_staerker_und_die_schaetzung_sieht_es() -> None:
    """Strecke mit Heizkurve bei −5 °C: Derselbe Puls bringt mehr als mit festem Vorlauf, und
    die Likelihood zieht das Modell mit Heizkurve dem ohne vor."""
    s = rm.STRUKTUREN["LHWTv"]
    w = _werte(tau_lade=4.0, tau_hk=30.0, r_h=0.12, tau_la=600.0, tau_lw=40.0, r_w=6.0,
               totzeit=2.0, q_h=0.05, q_a=0.02, q_w=0.02, tau_vor=180.0, q_vor=1e-3)
    still = {"q_h": 0.0, "q_a": 0.0, "q_w": 0.0, "q_vor": 0.0}
    kalt = _kalt(-5.0)
    mit = dg.simulierte_daten(kalt, Modell(s, w | still | {"s_vor": 2.0}), 0)
    ohne = dg.simulierte_daten(kalt, Modell(s, w | still | {"s_vor": 0.0}), 0)
    # langer Puls ab Minute 700: Vorlauf dann rund 16 K über T_VOR
    hub = lambda d: np.nanmax(d.fuehler[700:760]) - d.fuehler[699]
    assert hub(mit) > hub(ohne) + 0.4
    # beim Bezug ändert die Heizkurve nichts
    bezug = _kalt(rm.T_AUSSEN_BEZUG)
    gleich = [dg.simulierte_daten(bezug, Modell(s, w | still | {"s_vor": sv}), 0).fuehler
              for sv in (0.0, 2.0)]
    np.testing.assert_array_equal(gleich[0], gleich[1])
    alle = np.ones(N, bool)
    ll = {sv: Modell(s, w | {"s_vor": sv}).log_likelihood(mit, alle) for sv in (0.0, 2.0)}
    assert ll[2.0] > ll[0.0] + 5.0


def test_baustein_heizkurve_in_den_kombinationen() -> None:
    for name in ("E1+A1r", "E1+A1", "E1+E3b+A1r", "E1+E3b+A1", "E1+H0b+A1r", "E1+H0bg+A1r",
                 "E1+H0bg+A1", "E1+E3u+H0b+A1r", "E1+E3u+H0bg+A1r", "E1+E3u+H0bg+A1"):
        assert name in kd.KOMBINATIONEN, name
    je_raum = hp.BAUSTEINE["E1+E3u+H0b+A1r"]
    assert je_raum.vorlauf and je_raum.fuehler and je_raum.basis == "E1"
    assert je_raum.zusatz == ("k_fenster", "s_vor") and "s_vor" in je_raum.neue
    assert je_raum.fest == {"q_vor": kd.Q_HEIZKURVE, "tau_vor": kd.TAU_HEIZKURVE}
    assert "s_vor" not in je_raum.gemeinsam
    # gemeinsame Größen bauen auf der Schätzung je Raum auf
    assert hp.BAUSTEINE["E1+E3u+H0bg+A1r"].basis == "E1+E3u+H0b+A1r"
    gemeinsam = hp.BAUSTEINE["E1+E3u+H0bg+A1"]
    assert gemeinsam.basis == "E1+E3u+H0b+A1r" and set(gemeinsam.gemeinsam) == {"tau_s", "s_vor"}
    assert hp.BAUSTEINE["E1+A1"].basis == "E1+A1r" and hp.BAUSTEINE["E1+A1r"].basis == "E1"
    assert hp.BAUSTEINE["E1+E3b+A1"].basis == "E1+E3b+A1r"
    # die bisherigen Kombinationen bleiben, wie sie waren
    assert hp.BAUSTEINE["E1+E3u+H0bg"].basis == "E1+E3u+H0b"
    assert not hp.BAUSTEINE["E1+E3u+H0bg"].vorlauf and not hp.BAUSTEINE["E1+E3u+H0b+V1"].fest
    assert kd.zaehlt("E1+E3u+H0bg+A1", "WZ") and not kd.zaehlt("E1+E3u+H0bg+A1", "SZ")


# ---------------------------------------------------------------- Morgen-Schub (a_schub)


def test_morgen_schub_hebt_nur_den_weg_ueber_das_ventil() -> None:
    """Nach dem Ende der Nachtpause ist a(t) für das Ventil um a_schub erhöht und klingt mit
    tau_schub ab; Steigleitung und Nachbarwärme rechnen ohne Schub."""
    w = _werte(p_ende=4.0)
    minute = np.array([4 * 60.0, 4 * 60.0 + 90.0, 12 * 60.0, 3 * 60.0 + 59.0])
    faktor = rm.morgen_schub(minute, w | {"a_schub": 0.5, "tau_schub": 90.0})
    assert faktor[0] == pytest.approx(1.5) and faktor[1] == pytest.approx(1.0 + 0.5 / np.e)
    assert faktor[2] < 1.01 and faktor[3] < 1.0001  # mittags und kurz vor dem Pausenende
    assert (rm.morgen_schub(minute, w | {"a_schub": 0.0, "tau_schub": 90.0}) == 1.0).all()
    assert rm.morgen_schub(minute, w | {"a_schub": -3.0, "tau_schub": 90.0}).min() == 0.0
    assert {"a_schub", "tau_schub"} <= set(rm.OPTIONAL) and "a_schub" not in rm.startwerte()
    d = _daten()  # beginnt 05:30, also im abklingenden Schub
    s = rm.STRUKTUREN["LHWT"]
    ohne, mit = Modell(s, w), Modell(s, w | {"a_schub": 0.5, "tau_schub": 90.0})
    assert not ohne.morgen_schub() and mit.morgen_schub()
    a0, a1 = ohne.a_verlauf(d), mit.a_verlauf(d)
    np.testing.assert_allclose(a1, a0 * rm.morgen_schub(d.minute_tag, mit.werte))
    assert a1[0] > 1.15 * a0[0] and a1[-1] < 1.01 * a0[-1]
    np.testing.assert_array_equal(mit.a_steig(d, a1), ohne.a_steig(d, a0))
    # derselbe Puls bringt morgens mehr, mittags dasselbe
    hor = np.array([30, 45], dtype=np.int64)
    frueh, spaet = np.array([35], dtype=np.int64), np.array([595], dtype=np.int64)
    assert (mit.vorhersage(d, frueh, False, hor)[0] > ohne.vorhersage(d, frueh, False, hor)[0]
            + 0.005).all()
    np.testing.assert_allclose(mit.vorhersage(d, spaet, False, hor)[0],
                               ohne.vorhersage(d, spaet, False, hor)[0], atol=0.02)


def test_baustein_morgen_schub_in_den_kombinationen() -> None:
    for name in ("E1+M1r", "E1+M1", "E1+E3b+M1r", "E1+E3b+M1", "E1+H0b+M1r", "E1+H0bg+M1r",
                 "E1+H0bg+M1", "E1+E3u+H0b+M1r", "E1+E3u+H0bg+M1r", "E1+E3u+H0bg+M1"):
        assert name in kd.KOMBINATIONEN, name
    je_raum = hp.BAUSTEINE["E1+E3u+H0b+M1r"]
    assert je_raum.basis == "E1" and not je_raum.vorlauf and not je_raum.fest
    assert je_raum.zusatz == ("k_fenster", "a_schub", "tau_schub")
    gemeinsam = hp.BAUSTEINE["E1+E3u+H0bg+M1"]
    assert gemeinsam.basis == "E1+E3u+H0b+M1r"
    assert set(gemeinsam.gemeinsam) == {"tau_s", "a_schub", "tau_schub"}
    assert hp.BAUSTEINE["E1+M1"].basis == "E1+M1r"


# ---------------------------------------------------------------- Morgen-Form (a_mo1 …)


def test_morgen_form_freie_form_nur_am_morgen() -> None:
    """Die Morgen-Form hebt a(t) für das Ventil stückweise linear zwischen 03:30 und 09:30 Uhr
    (Werte bei 04:30 bis 08:30); davor und danach bleibt alles gleich, die Steigleitung
    rechnet ohne sie."""
    w = _werte(p_ende=4.0)
    form = dict(zip(rm.MORGEN, (0.0, 0.2, 0.6, 0.4, -0.2), strict=True))
    minute = np.array([3 * 60.0, 3.5 * 60, 5.5 * 60, 6.0 * 60, 6.5 * 60, 8.5 * 60, 9.0 * 60,
                       9.5 * 60, 15 * 60.0])
    np.testing.assert_allclose(rm.morgen_form(minute, w | form),
                               [1.0, 1.0, 1.2, 1.4, 1.6, 0.8, 0.9, 1.0, 1.0])
    assert rm.morgen_form(minute, w | dict.fromkeys(rm.MORGEN, -5.0)).min() == 0.0
    assert (rm.morgen_form(minute, w | dict.fromkeys(rm.MORGEN, 0.0)) == 1.0).all()
    assert set(rm.MORGEN) <= set(rm.OPTIONAL) and rm.MORGEN[0] not in rm.startwerte()
    # zusammen mit dem Schub: beide Faktoren multipliziert; ohne beide: 1
    beide = w | form | {"a_schub": 0.5, "tau_schub": 90.0}
    np.testing.assert_allclose(rm.morgen_faktor(minute, beide),
                               rm.morgen_form(minute, beide) * rm.morgen_schub(minute, beide))
    assert (rm.morgen_faktor(minute, w) == 1.0).all()
    d = _daten()  # beginnt 05:30
    s = rm.STRUKTUREN["LHWT"]
    ohne, mit = Modell(s, w), Modell(s, w | form)
    assert not ohne.morgen_schub() and mit.morgen_schub()
    a0, a1 = ohne.a_verlauf(d), mit.a_verlauf(d)
    np.testing.assert_allclose(a1, a0 * rm.morgen_form(d.minute_tag, mit.werte))
    assert a1[60] == pytest.approx(1.6 * a0[60]) and a1[-1] == pytest.approx(a0[-1])
    np.testing.assert_array_equal(mit.a_steig(d, a1), ohne.a_steig(d, a0))
    # andere Werte der Form → anderer Verlauf (kein alter Stand aus der Ablage)
    anders = Modell(s, w | form | {rm.MORGEN[2]: 0.0})
    assert anders.a_verlauf(d)[60] < a1[60]
    hor = np.array([30, 45], dtype=np.int64)
    frueh, spaet = np.array([35], dtype=np.int64), np.array([595], dtype=np.int64)
    assert (mit.vorhersage(d, frueh, False, hor)[0] > ohne.vorhersage(d, frueh, False, hor)[0]
            + 0.005).all()
    np.testing.assert_allclose(mit.vorhersage(d, spaet, False, hor)[0],
                               ohne.vorhersage(d, spaet, False, hor)[0], atol=0.02)


def test_baustein_morgen_form_in_den_kombinationen() -> None:
    for name in ("E1+M2r", "E1+M2", "E1+E3b+M2r", "E1+E3b+M2", "E1+H0b+M2r", "E1+H0bg+M2r",
                 "E1+H0bg+M2", "E1+E3u+H0b+M2r", "E1+E3u+H0bg+M2r", "E1+E3u+H0bg+M2"):
        assert name in kd.KOMBINATIONEN, name
    je_raum = hp.BAUSTEINE["E1+E3u+H0b+M2r"]
    assert je_raum.basis == "E1" and not je_raum.vorlauf and not je_raum.fest
    assert je_raum.zusatz == ("k_fenster", *rm.MORGEN)
    gemeinsam = hp.BAUSTEINE["E1+E3u+H0bg+M2"]
    assert gemeinsam.basis == "E1+E3u+H0b+M2r"
    assert set(gemeinsam.gemeinsam) == {"tau_s", *rm.MORGEN}
    assert hp.BAUSTEINE["E1+M2"].basis == "E1+M2r"


# ---------------------------------------------------------------- Heizkörper in Reihe (…3)


def test_heizkoerper_in_reihe_strukturen_und_matrizen() -> None:
    """Drei Abschnitte in Reihe: gleiche Größen wie der durchmischte Heizkörper. Sind alle
    Abschnitte gleich warm, ändert sich die Luft genau wie dort; die Wärme im Heizkörper
    insgesamt wächst wie dort, solange der Auslauf noch kalt ist."""
    s3, s1 = rm.STRUKTUREN["LHWT3s"], rm.STRUKTUREN["LHWTs"]
    assert s3.zustaende == ("h", "a", "w", "h2", "h3", "s") and s3.parameter == s1.parameter
    assert s3.vorgaenger == "LHWTs" and s3.mess == 5 and s3.luft == 1
    assert rm.struktur_name("LHWTs", reihe=True) == "LHWT3s"
    assert rm.struktur_name("LHWT3", fuehler=True) == "LHWT3s"
    assert rm.struktur_name("LHW", reihe=True) == "LHW3" and rm.struktur_name("LHWT3s") == "LHWT3s"
    w = _werte(tau_lade=6.0, tau_hk=40.0, r_h=0.2)
    a0, a1, b = rm.matrizen(s1, w)
    c0, c1, d = rm.matrizen(s3, w)
    kette = [s3.zustaende.index(z) for z in ("h", "h2", "h3")]
    rest1 = [s1.zustaende.index(z) for z in ("a", "w", "s")]
    rest3 = [s3.zustaende.index(z) for z in ("a", "w", "s")]
    v = 0.7
    ein = np.array([2.0, 0.1, 0.8, 1.0, v, 18.0])
    # alle Abschnitte auf derselben Temperatur: Luft, Wand, Fühler wie im Modell mit einem
    x1 = np.array([32.0, 19.0, 18.5, 18.9])  # h, a, w, s
    x3 = np.array([32.0, 19.0, 18.5, 32.0, 32.0, 18.9])
    dx1 = (a0 + v * a1) @ x1 + b @ ein
    dx3 = (c0 + v * c1) @ x3 + d @ ein
    np.testing.assert_allclose(dx3[rest3], dx1[rest1], rtol=0, atol=1e-12)
    # … und die mittlere Heizkörpertemperatur ändert sich wie dort
    assert dx3[kette].mean() == pytest.approx(dx1[0], abs=1e-12)
    # Front: Nur der erste Abschnitt bekommt Vorlauf, die folgenden das Wasser des vorigen
    kalt = np.array([18.0, 18.0, 18.0, 18.0, 18.0, 18.0])
    lade = (c0 + v * c1) @ kalt + d @ ein
    assert lade[kette[0]] == pytest.approx(3 * v * (rm.T_VOR - 18.0) / 6.0)
    assert lade[kette[1]] == pytest.approx(0.0, abs=1e-12) and lade[kette[2]] == 0.0
    assert rm.rauschen(s3, w)[kette[2]] == w["q_h"] and rm.anfangs_kovarianz(s3)[3, 3] == 25.0
    # die bisherigen Strukturen rechnen unverändert (ein Abschnitt)
    assert rm.matrizen(s1, w)[1][0, 0] == -1.0 / 6.0
    assert rm.matrizen(s1, w)[2][0, 4] == pytest.approx(rm.T_VOR / 6.0, rel=1e-15)


def test_heizkoerper_in_reihe_laedt_erst_gleichmaessig_dann_gar_nicht() -> None:
    """Dauerhaft offenes Ventil ohne Abgabe an die Luft: Die Wärme im Heizkörper wächst erst
    gleichmäßig mit der Zeit und ist nach einer Füllzeit bei gut drei Vierteln; der durchmischte
    Heizkörper flacht von Anfang an ab und ist nach derselben Zeit erst bei 63 %."""
    from scipy.linalg import expm

    w = _werte(tau_lade=6.0, tau_hk=1e9, r_h=0.2)
    anteil = {}
    for name in ("LHWT", "LHWT3"):
        s = rm.STRUKTUREN[name]
        a0, a1, b = rm.matrizen(s, w)
        n = len(s.zustaende)
        kette = [s.zustaende.index(z) for z in ("h", "h2", "h3") if z in s.zustaende]
        ein = np.array([18.0, 0.0, 0.0, 1.0, 1.0, 18.0])
        voll = np.zeros((n + 1, n + 1))  # Zustand und konstanter Eingang in einer Matrix
        voll[:n, :n] = a0 + a1
        voll[:n, n] = b @ ein
        x0 = np.r_[np.full(n, 18.0), 1.0]
        anteil[name] = [float(((expm(voll * t) @ x0)[kette].mean() - 18.0) / (rm.T_VOR - 18.0))
                        for t in (1.5, 3.0, 6.0, 12.0)]
    einer, reihe = anteil["LHWT"], anteil["LHWT3"]
    assert einer[2] == pytest.approx(1 - np.exp(-1.0), abs=1e-6)
    assert reihe[0] == pytest.approx(0.25, abs=0.03) and reihe[1] == pytest.approx(0.5, abs=0.06)
    assert reihe[2] > 0.75 > einer[2] and reihe[3] > 0.95
    assert reihe[1] > einer[1] + 0.05


def test_baustein_heizkoerper_in_reihe() -> None:
    for name in ("E1+R3", "E1+E3b+R3", "E1+H0b+R3", "E1+H0bg+R3", "E1+E3u+H0b+R3",
                 "E1+E3u+H0bg+R3"):
        assert name in kd.KOMBINATIONEN, name
    b = hp.BAUSTEINE["E1+E3u+H0bg+R3"]
    assert b.reihe and b.fuehler and not b.vorlauf and b.basis == "E1+E3u+H0b+R3"
    assert hp.BAUSTEINE["E1+R3"].basis == "E1" and not hp.BAUSTEINE["E1+R3"].neue
    assert not hp.BAUSTEINE["E1+E3u+H0bg"].reihe


# ---------------------------------------------------------------- Strang als Zustand (k_sv)


def test_strang_kopplung_waermt_die_luft_nur_bei_abweichung_vom_mittel() -> None:
    s = rm.STRUKTUREN["LHWTsv"]
    w = _werte()
    a0, a1, b = rm.matrizen(s, w)
    c0, c1, d = rm.matrizen(s, w | {"k_sv": 0.0005})
    ia, iv = s.luft, s.zustaende.index("v")
    np.testing.assert_array_equal(a1, c1)
    ein = np.array([2.0, 0.0, 1.0, 1.0, 0.0, 18.0])
    x = np.array([18.0, 18.0, 18.0, 18.0, rm.T_VOR])
    # Vorlauf auf dem Mittel: nichts ändert sich gegenüber dem Modell ohne Kopplung
    np.testing.assert_allclose(c0 @ x + d @ ein, a0 @ x + b @ ein, rtol=0, atol=1e-12)
    # 10 K über dem Mittel: die Luft bekommt 0,0005 · 10 K/min dazu, sonst nichts
    x[iv] += 10.0
    mehr = (c0 @ x + d @ ein) - (a0 @ x + b @ ein)
    assert mehr[ia] == pytest.approx(0.005) and np.allclose(np.delete(mehr, ia), 0.0)
    assert "k_sv" in rm.OPTIONAL and "k_sv" not in rm.startwerte()


def test_strang_zustand_wird_aus_dem_gang_des_raums_gelesen(monkeypatch) -> None:
    """Strecke: Der Strang ist heißer als im Mittel (62 statt 50 °C), geheizt wird fast nicht.
    Mit Kopplung merkt der Filter es schon am Gang des Raums und liegt vor dem langen Puls
    über 50 °C; ohne Kopplung weiß er bis dahin nichts."""
    w = _werte(tau_lade=4.0, tau_hk=30.0, r_h=0.12, tau_la=600.0, tau_lw=40.0, r_w=6.0,
               totzeit=2.0, q_h=0.05, q_a=0.02, q_w=0.02, q_vor=0.2, tau_vor=720.0)
    s = rm.STRUKTUREN["LHWTv"]
    daten = _daten()
    u = np.zeros(N)
    u[700:716] = 0.8  # nur ein langer Puls, spät
    df = daten.df.assign(ventil=u * 100.0, heizt=pd.array(u > 0, dtype="boolean"))
    daten = dataclasses.replace(daten, u=u, df=df)
    still = {"q_h": 0.0, "q_a": 0.0, "q_w": 0.0, "q_vor": 0.0, "tau_vor": 1e9}
    # Strecke: Modell mit festem Vorlauf 62 °C; die Wärme des heißeren Strangs auf die Luft
    # (12 K über dem Mittel mal k_sv) kommt dort als konstante Zusatzwärme dazu
    monkeypatch.setattr(rm, "T_VOR", 62.0)
    d = dg.simulierte_daten(daten, Modell(rm.STRUKTUREN["LHWT"],
                                          w | still | {"k_fest": 0.002 * 12.0}), 0)
    monkeypatch.undo()
    assert rm.T_VOR == 50.0
    keine = np.zeros(N, bool)
    iv = s.zustaende.index("v")
    mit = Modell(s, w | {"k_sv": 0.002}).lauf(d, keine, True)[0][2]
    ohne = Modell(s, w).lauf(d, keine, True)[0][2]
    assert mit[690, iv] > 55.0 and abs(ohne[690, iv] - rm.T_VOR) < 2.0

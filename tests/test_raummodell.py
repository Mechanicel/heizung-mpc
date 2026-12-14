"""Tests des Modellkerns mit synthetischen Daten."""

import numpy as np
import pandas as pd
from numba import njit
from scipy.linalg import expm as scipy_expm

from heizung_mpc.modell import raummodell as rm
from heizung_mpc.modell.kalman import diskretisiere, expm
from heizung_mpc.modell.raumdaten import SIGMA_MELDUNG, SIGMA_STUFE, messungen


def test_expm_wie_scipy() -> None:
    rng = np.random.default_rng(1)
    for skala in (0.01, 1.0, 5.0):
        m = rng.normal(size=(6, 6)) * skala
        assert np.allclose(expm(m), scipy_expm(m), rtol=1e-10, atol=1e-12)


def test_diskretisierung_exakt_fuer_konstanten_eingang() -> None:
    a = np.array([[-2.0, 0.5, 0], [0.1, -0.3, 0.1], [0, 0.01, -0.02]])
    c = np.array([1.0, 0.2, 0.0])
    f, g = diskretisiere(a)
    x0 = np.array([20.0, 18.0, 17.0])
    # analytisch: x(1) = e^A x0 + A^-1 (e^A − I) c
    soll = scipy_expm(a) @ x0 + np.linalg.solve(a, (scipy_expm(a) - np.eye(3)) @ c)
    assert np.allclose(f @ x0 + g @ c, soll, atol=1e-12)


def test_hausheizung_pause_und_anlauf() -> None:
    minuten = np.arange(3 * 1440, dtype=float) % 1440
    a = rm.hausheizung_verlauf(minuten, 23.0, 4.0, 20.0, 60.0)
    assert a[12 * 60] > 0.999  # mittags volle Lieferung
    assert a[1440 + 3 * 60] < 0.01  # nachts aus
    morgens = a[1440 + 4 * 60 + 60]  # eine Stunde nach Pausenende
    assert 0.55 < morgens < 0.7  # 1 − e^(−1)


def _lauf_args(struktur, w, n):
    s = rm.STRUKTUREN[struktur]
    a0, a1, b = rm.matrizen(s, w)
    return s, a0, a1, b


def test_gleichgewicht_ohne_heizen() -> None:
    """Ohne Heizen, Sonne und Steigleitung läuft alles auf die Außentemperatur."""
    w = rm.startwerte() | {"k_steig": 0.0, "g_sonne": 0.0, "tau_la": 200.0,
                           "tau_wa": 500.0, "tau_lw": 20.0, "r_w": 5.0}
    n = 30000
    for name in ("L", "LH", "LHW", "LHW+", "LHWr"):
        s, a0, a1, b = _lauf_args(name, w, n)
        x0 = np.full(len(s.zustaende), 20.0)
        traj = rm.simuliere(a0, a1, b, 0.5, np.zeros(n), np.ones(n), np.ones(n), np.full(n, 2.0),
                            np.zeros(n), np.full(n, 17.0), 0, x0, n - 2)
        if name == "LHW":  # Wände nur Speicher: Gleichgewicht trotzdem außen
            assert abs(traj[-1, s.luft] - 2.0) < 0.05
        else:
            assert np.allclose(traj[-1], 2.0, atol=1e-2), name


def test_l_heizt_mit_p_heiz() -> None:
    """L-Modell: in der ersten Minute steigt die Luft um ≈ p_heiz·u^γ."""
    n = 5
    w = rm.startwerte() | {"k_steig": 0.0, "g_sonne": 0.0, "tau_la": 1e5, "p_heiz": 0.04,
                           "gamma": 0.5}
    _s, a0, a1, b = _lauf_args("L", w, n)
    traj = rm.simuliere(a0, a1, b, 0.5, np.full(n, 0.25), np.ones(n), np.ones(n), np.full(n, 18.0),
                        np.zeros(n), np.full(n, 17.0), 0, np.full(1, 18.0), 1)
    assert abs((traj[1, 0] - 18.0) - 0.04 * 0.25**0.5) < 1e-6


def test_likelihood_besser_bei_wahren_parametern() -> None:
    rng = np.random.default_rng(3)
    n = 3 * 1440
    minuten = np.arange(n, dtype=float) % 1440
    w = rm.startwerte() | {"tau_la": 1500.0}
    a = rm.hausheizung_verlauf(minuten, w["p_start"], w["p_ende"], w["tau_ab"], w["tau_an"])
    u = np.where((minuten % 120) < 6, 0.3, 0.0)
    t_aussen = np.full(n, 1.0)
    sonne = np.zeros(n)
    s, a0, a1, b = _lauf_args("LH", w, n)
    traj = rm.simuliere(a0, a1, b, w["gamma"], u, a, a, t_aussen, sonne, np.full(n, 17.0), 0,
                        np.full(2, 18.0), n - 1)
    gemeldet = np.round((traj[:, 1] + rng.normal(0, 0.01, n)) / 0.2) * 0.2
    y, sig = messungen(pd.Series(gemeldet), pd.Series(np.ones(n, bool)))
    assert set(np.unique(sig[~np.isnan(sig)])) <= {SIGMA_MELDUNG, SIGMA_STUFE}

    def ll(ww):
        a0_, a1_, b_ = rm.matrizen(s, ww)
        return rm.kalman_lauf(a0_, a1_, b_, s.luft, ww["gamma"], u, a, a, t_aussen, sonne,
                              np.full(n, 17.0), y, sig,
                              np.ones(n, bool), np.full(2, 18.0), np.eye(2),
                              rm.rauschen(s, ww), False)[0]

    gut = ll(w)
    assert gut > ll(w | {"tau_la": 400.0})
    assert gut > ll(w | {"tau_lade": 8.0, "tau_hk": 50.0})


def test_lr_test() -> None:
    from heizung_mpc.modell.schaetzung import FitErgebnis, lr_test

    def fe(name, ll, n):
        return FitErgebnis("WZ", name, {}, [f"p{i}" for i in range(n)], ll, 500, {},
                           pd.DataFrame(), [], True, 0.0)

    t = lr_test(fe("L", 100.0, 9), fe("LH", 110.0, 12))
    assert t.df == 3 and abs(t.lr - 20.0) < 1e-12 and t.angenommen
    assert not lr_test(fe("L", 100.0, 9), fe("LH", 101.0, 12)).angenommen


def test_messungen_nur_bei_neuen_werten() -> None:
    f = pd.Series([17.0] * 70 + [17.2] * 5)
    ok = pd.Series([True] * 75)
    y, sig = messungen(f, ok)
    idx = np.flatnonzero(~np.isnan(y))
    assert list(idx) == [0, 30, 60, 70]
    assert sig[70] == SIGMA_MELDUNG and sig[30] == SIGMA_STUFE


def test_nachbarkopplung_zieht_zur_nachbartemperatur() -> None:
    """Ohne Verlust nach außen, Heizen und Sonne läuft die Luft auf die Nachbartemperatur."""
    w = rm.startwerte() | {"k_steig": 0.0, "g_sonne": 0.0, "tau_la": 1e5, "k_nb": 0.01}
    n = 3000
    _s, a0, a1, b = _lauf_args("L", w, n)
    traj = rm.simuliere(a0, a1, b, 0.5, np.zeros(n), np.ones(n), np.ones(n), np.full(n, 0.0),
                        np.zeros(n), np.full(n, 17.0), 0, np.full(1, 20.0), n - 2)
    assert abs(traj[-1, 0] - 17.0) < 0.1


def test_verlaengern_fuer_die_zukunft() -> None:
    from heizung_mpc.modell.raumdaten import RaumDaten

    idx = pd.date_range("2030-01-01 22:00", periods=30, freq="min", tz="Europe/Berlin")
    n = len(idx)
    df = pd.DataFrame(index=idx)
    d = RaumDaten("WZ", idx, np.full(n, 0.3), np.full(n, 2.0), np.full(n, 0.1),
                  (idx.hour * 60 + idx.minute).to_numpy(float), np.full(n, 17.0),
                  np.full(n, 0.07), np.ones(n, bool), np.full(n, 17.0), df,
                  np.zeros(n), np.full(n, 16.0))
    e = d.verlaengere(20)
    assert len(e.u) == n + 20 and e.index[-1] == idx[-1] + pd.Timedelta(minutes=20)
    assert (e.u[n:] == 0).all() and (e.sonne[n:] == 0).all()      # kein Heizen, keine Sonne
    assert (e.t_aussen[n:] == 2.0).all() and (e.nachbarn()[n:] == 16.0).all()
    assert np.isnan(e.y[n:]).all() and e.minute_tag[n] == (idx[-1].hour * 60 + 30) % 1440
    assert len(d.u) == n  # Original bleibt unverändert


def test_nachbarwohnungen_heizen_wie_die_steigleitung() -> None:
    """k_nw und k_steig wirken beide ∝ a(t) auf die Luft (Summe), nur getrennt benannt."""
    n = 5
    basis = rm.startwerte() | {"g_sonne": 0.0, "tau_la": 1e5, "p_heiz": 0.01, "gamma": 1.0}
    for extra, soll in (({"k_nw": 0.004}, 0.004), ({"k_steig": 0.003}, 0.003),
                        ({"k_nw": 0.004, "k_steig": 0.003}, 0.007)):
        _s, a0, a1, b = _lauf_args("L", basis | {"k_steig": 0.0} | extra, n)
        traj = rm.simuliere(a0, a1, b, 1.0, np.zeros(n), np.ones(n), np.ones(n),
                            np.full(n, 18.0), np.zeros(n), np.full(n, 17.0), 0,
                            np.full(1, 18.0), 1)
        assert abs((traj[1, 0] - 18.0) - soll) < 1e-6
    assert rm.startwerte()["k_nw"] == 0.0  # ohne Angabe wirkt der Term nicht


def test_raum_fest_ohne_steigleitung() -> None:
    from heizung_mpc.modell.schaetzung import raum_fest

    assert raum_fest("SZ") == {"k_steig": 0.0} and raum_fest("KU") == {"k_steig": 0.0}
    assert raum_fest("WZ") == {} and raum_fest("AZ") == {}


def test_vorhersage_mit_angenommener_ventil_zukunft() -> None:
    """„halten“ und „zu“ stimmen mit dem tatsächlichen Verlauf überein, wenn dieser genau so
    weiterging; sonst liegt „zu“ darunter. Mit Totzeit wirken Befehle vor dem Start nach."""
    from heizung_mpc.modell.raumdaten import RaumDaten
    from heizung_mpc.modell.schaetzung import Modell

    idx = pd.date_range("2030-01-01 10:00", periods=400, freq="min", tz="Europe/Berlin")
    n = len(idx)
    u = np.zeros(n)
    u[100:] = 0.6  # ab Minute 100 offen und bleibt offen
    u[40:50] = 0.4  # kurzer Puls davor
    y = np.full(n, np.nan)
    y[::20] = 18.0
    d = RaumDaten("WZ", idx, u, np.full(n, 2.0), np.zeros(n),
                  (idx.hour * 60 + idx.minute).to_numpy(float), y, np.full(n, 0.07),
                  np.ones(n, bool), np.full(n, 18.0), pd.DataFrame(index=idx), np.zeros(n),
                  np.full(n, 18.0))
    w = rm.startwerte() | {"totzeit": 3.4, "u0": 0.1}
    m = Modell(rm.STRUKTUREN["LHWT"], w)
    h = np.array([30, 60, 120])
    starts = np.array([20, 49, 60, 150, 200])
    echt, _ = m.vorhersage(d, starts, False, h)
    halten, _ = m.vorhersage(d, starts, False, h, zukunft="halten")
    zu, _ = m.vorhersage(d, starts, False, h, zukunft="zu")
    # Start 150/200: Ventil offen und bleibt offen → „halten“ = tatsächlich, „zu“ kälter
    np.testing.assert_allclose(halten[3:], echt[3:], rtol=0, atol=1e-10)
    assert (zu[3:] < echt[3:] - 0.05).all()
    # Start 60: Ventil zu, bleibt 40 min zu → bei 30 min gleich; danach heizt nur die Wahrheit
    np.testing.assert_allclose(zu[2, 0], echt[2, 0], rtol=0, atol=1e-10)
    np.testing.assert_allclose(halten[2], zu[2], rtol=0, atol=1e-10)
    assert echt[2, 2] > zu[2, 2] + 0.05
    # Start 49 (letzte Pulsminute): „zu“ = tatsächlich bis Minute 100, „halten“ heizt weiter
    np.testing.assert_allclose(zu[1, 0], echt[1, 0], rtol=0, atol=1e-10)
    assert halten[1, 0] > echt[1, 0] + 0.05


def test_heizkoerper_exponent_aendert_nur_die_nachwaerme() -> None:
    """n = 1 rechnet wie bisher; mit n = 1,3 kühlt ein heißer Heizkörper schneller, ein lauer
    langsamer ab. Im Gleichgewicht ohne Heizen ändert sich nichts."""
    from heizung_mpc.modell.raumdaten import RaumDaten
    from heizung_mpc.modell.schaetzung import Modell

    idx = pd.date_range("2030-01-01 10:00", periods=500, freq="min", tz="Europe/Berlin")
    n = len(idx)
    u = np.zeros(n)
    u[100:130] = 0.8
    y = np.full(n, np.nan)
    y[:100:20] = 18.0
    d = RaumDaten("WZ", idx, u, np.full(n, 2.0), np.zeros(n),
                  (idx.hour * 60 + idx.minute).to_numpy(float), y, np.full(n, 0.07),
                  np.ones(n, bool), np.full(n, 18.0), pd.DataFrame(index=idx), np.zeros(n),
                  np.full(n, 18.0))
    w = rm.startwerte() | {"tau_hk": 30.0, "r_h": 0.1}
    s = rm.STRUKTUREN["LHW"]
    h = np.arange(10, 381, 10)
    lin, _ = Modell(s, w).vorhersage(d, np.array([95]), False, h)
    eins, _ = Modell(s, w | {"hk_exp": 1.0}).vorhersage(d, np.array([95]), False, h)
    nl, _ = Modell(s, w | {"hk_exp": 1.3}).vorhersage(d, np.array([95]), False, h)
    np.testing.assert_array_equal(lin, eins)
    assert np.abs(nl - lin).max() > 0.02  # die Nachwärme verläuft anders
    assert np.isfinite(nl).all()
    # vor dem Puls (Start 20, Heizkörper kalt): praktisch gleich
    lin0, _ = Modell(s, w).vorhersage(d, np.array([20]), False, np.array([30, 60]))
    nl0, _ = Modell(s, w | {"hk_exp": 1.3}).vorhersage(d, np.array([20]), False, np.array([30, 60]))
    np.testing.assert_allclose(nl0, lin0, atol=0.02)
    # Likelihood bleibt endlich und unterscheidet sich
    maske = np.ones(n, bool)
    assert np.isfinite(Modell(s, w | {"hk_exp": 1.3}).log_likelihood(d, maske))


def test_heizkoerper_exponent_wirkt_auch_mit_traegem_fuehler() -> None:
    """Mit trägem Fühler (Strukturen …s) ist der gemessene Zustand nicht die Luft. Der
    Exponent hängt an Heizkörper − Luft: Er muss dort genauso wirken wie ohne Fühler-Zustand
    (vorher nahm der Kern den Fühler statt der Luft, und der Exponent blieb wirkungslos)."""
    from heizung_mpc.modell.raumdaten import RaumDaten
    from heizung_mpc.modell.schaetzung import Modell

    idx = pd.date_range("2030-01-01 10:00", periods=500, freq="min", tz="Europe/Berlin")
    n = len(idx)
    u = np.zeros(n)
    u[100:130] = 0.8
    y = np.full(n, np.nan)
    y[:100:20] = 18.0
    d = RaumDaten("WZ", idx, u, np.full(n, 2.0), np.zeros(n),
                  (idx.hour * 60 + idx.minute).to_numpy(float), y, np.full(n, 0.07),
                  np.ones(n, bool), np.full(n, 18.0), pd.DataFrame(index=idx), np.zeros(n),
                  np.full(n, 18.0))
    w = rm.startwerte() | {"tau_hk": 30.0, "r_h": 0.1, "tau_s": 2.0}
    ohne, mit = rm.STRUKTUREN["LHW"], rm.STRUKTUREN["LHWs"]
    h = np.arange(10, 381, 10)
    start = np.array([95])
    lin, _ = Modell(mit, w).vorhersage(d, start, False, h)
    nl, _ = Modell(mit, w | {"hk_exp": 1.3}).vorhersage(d, start, False, h)
    assert np.abs(nl - lin).max() > 0.02 and np.isfinite(nl).all()
    # der Unterschied durch den Exponenten ist mit und ohne Fühler-Zustand derselbe (der
    # Fühler folgt der Luft nur um 2 min verzögert)
    lin0, _ = Modell(ohne, w).vorhersage(d, start, False, h)
    nl0, _ = Modell(ohne, w | {"hk_exp": 1.3}).vorhersage(d, start, False, h)
    np.testing.assert_allclose(nl - lin, nl0 - lin0, atol=0.03)
    # Filter und Likelihood rechnen ebenfalls mit der Luft
    maske = np.ones(n, bool)
    ll_lin = Modell(mit, w).log_likelihood(d, maske)
    ll_nl = Modell(mit, w | {"hk_exp": 1.3}).log_likelihood(d, maske)
    assert np.isfinite(ll_nl) and ll_nl != ll_lin


def test_heizkoerper_exponent_ablage_aendert_keine_zahl() -> None:
    """Bei geschlossenem Ventil kommen F, G aus einer Ablage je Stufe von m. Gegenprobe: der
    freie Lauf Minute für Minute ohne Ablage gerechnet ergibt dieselbe Vorhersage."""
    from heizung_mpc.modell.kalman import diskretisiere
    from heizung_mpc.modell.raumdaten import RaumDaten
    from heizung_mpc.modell.schaetzung import Modell

    idx = pd.date_range("2030-01-01 10:00", periods=500, freq="min", tz="Europe/Berlin")
    n = len(idx)
    u = np.zeros(n)
    u[100:130] = 0.8
    u[200:204] = 0.4
    y = np.full(n, np.nan)
    y[:100:20] = 18.0
    d = RaumDaten("WZ", idx, u, np.full(n, 2.0), np.zeros(n),
                  (idx.hour * 60 + idx.minute).to_numpy(float), y, np.full(n, 0.07),
                  np.ones(n, bool), np.full(n, 18.0), pd.DataFrame(index=idx), np.zeros(n),
                  np.full(n, 18.0))
    s = rm.STRUKTUREN["LHWs"]
    w = rm.startwerte() | {"tau_hk": 30.0, "r_h": 0.1, "tau_s": 2.0, "hk_exp": 1.3}
    m = Modell(s, w)
    start, hmax = 95, 300
    mu, _ = m.vorhersage(d, np.array([start]), False, np.arange(1, hmax + 1))
    (_ll, _n, xs, _ps, _i, _sv), a_arr = m.lauf(d, np.zeros(n, bool), True)
    a0, a1, b = m.kern()
    v = rm.stellgroesse(w["gamma"], m.u(d), a_arr)
    a_st, ta, il, ih = m.a_steig(d, a_arr), m.t_aussen(d), s.luft, 0
    x = xs[start].copy()
    soll = []
    for k in range(hmax):
        i = start + k
        dt = max(abs(x[ih] - x[il]), rm.DT_MIN)
        faktor = np.round((dt / rm.DT_REF) ** 0.3 * rm.M_STUFEN) / rm.M_STUFEN
        a = a0 + v[i] * a1
        k_hl, k_lh = a0[ih, il], a0[il, ih]
        a[ih, ih] -= (faktor - 1.0) * k_hl
        a[ih, il] += (faktor - 1.0) * k_hl
        a[il, ih] += (faktor - 1.0) * k_lh
        a[il, il] -= (faktor - 1.0) * k_lh
        f, g = diskretisiere(a)
        ein = np.array([ta[i], d.sonne[i], a_st[i], 1.0, v[i], m.nachbarn(d)[start]])
        x = f @ x + g @ (b @ ein)
        soll.append(x[s.mess])
    np.testing.assert_allclose(mu[0], np.array(soll), rtol=0, atol=1e-9)
    assert (np.array(soll)[40:] != np.array(soll)[39:-1]).all()  # der Lauf steht nicht still


@njit
def _a_ohne_abkuerzung(minute_tag, p_start, p_ende, tau_ab, tau_an, c1, s1, c2, s2):
    """a(t) genau nach der Beschreibung von `hausheizung_verlauf`: jede Minute mit allen
    Winkel- und Exponentialfunktionen."""
    n = minute_tag.shape[0]
    a_arr = np.empty(n)
    s = p_start * 60.0
    e = p_ende * 60.0 + 1440.0
    a = 1.0
    for i in range(n):
        m0 = minute_tag[i]
        phi = 0.0
        for verschiebung in (-1440.0, 0.0, 1440.0):
            lo = max(m0 + verschiebung, s)
            hi = min(m0 + verschiebung + 1.0, e)
            if hi > lo:
                phi += hi - lo
        phi = min(phi, 1.0)
        om = 2.0 * np.pi * m0 / 1440.0
        fak = 1.0 + c1 * np.cos(om) + s1 * np.sin(om) + c2 * np.cos(2 * om) + s2 * np.sin(2 * om)
        a_arr[i] = a * max(fak, 0.0)
        a = a * np.exp(-phi / tau_ab)
        a = 1.0 - (1.0 - a) * np.exp(-(1.0 - phi) / tau_an)
    return a_arr


def test_hausheizung_abkuerzungen_aendern_keine_zahl() -> None:
    """`hausheizung_verlauf` nimmt die Winkelfunktionen ganzer Minuten aus einer Tabelle und
    spart die Exponentialfunktion für Minuten ganz in oder ganz außerhalb der Pause. Das
    Ergebnis muss Bit für Bit die Rechnung ohne Abkürzungen sein – mit und ohne Tagesgang,
    mit Pausengrenzen auf und zwischen Minutengrenzen, für ganze und gebrochene Minuten."""
    rng = np.random.default_rng(5)
    ganz = (np.arange(3 * 1440) + 437.0) % 1440
    for versuch in range(40):
        p = [float(rng.uniform(21.5, 24.5)), float(rng.uniform(2.0, 5.5)),
             float(np.exp(rng.uniform(np.log(5), np.log(300)))),
             float(np.exp(rng.uniform(np.log(3), np.log(300))))]
        if versuch % 5 == 0:
            p[:2] = [23.0, 4.0]
        tg = [0.0] * 4 if versuch % 3 == 0 else [float(x) for x in rng.uniform(-0.6, 0.6, 4)]
        for minute in (ganz, np.mod(ganz - float(rng.uniform(-90, 120)), 1440.0)):
            soll = _a_ohne_abkuerzung(minute, *p, *tg)
            ist = rm.hausheizung_verlauf(minute, *p, *tg)
            np.testing.assert_array_equal(ist, soll)
            assert 0.0 <= soll.min() and soll.max() < 3.5  # Tagesgang bis 1 + 4·0,6

"""Bekanntes im Modell: Kalibrier-Stoß, Lüften, Totbereich je Abschnitt (synthetische Daten)."""

import numpy as np
import pandas as pd
import pytest

from heizung_mpc.modell import prior
from heizung_mpc.modell import raummodell as rm
from heizung_mpc.modell.raumdaten import RaumDaten, messungen
from heizung_mpc.modell.schaetzung import Modell

N = 600
GRUND = "Kalibrier-Fenster des Ventils (bis 2 h nach der Neukalibrierung)"


def _daten() -> RaumDaten:
    """Zehn Stunden, Fühlermeldung alle 10 min. Minuten 200–219 Fenster offen, 300–419
    Kalibrier-Fenster, 450–469 aus anderem Grund ausgeschlossen; Kalibrierung bei Minute 310."""
    idx = pd.date_range("2030-01-07 06:00", periods=N, freq="min", tz="Europe/Berlin")
    fuehler = np.round((19.0 + 0.4 * np.sin(np.arange(N) / 90.0)) * 5) / 5
    offen = np.zeros(N, bool)
    offen[200:220] = True
    ausschluss = np.zeros(N, bool)
    ausschluss[300:420] = ausschluss[450:470] = True
    grund = pd.Series(pd.NA, index=idx, dtype="string")
    grund.iloc[300:420] = GRUND
    grund.iloc[450:470] = "Ventil undicht; " + GRUND
    fit_ok = ~ausschluss & ~offen
    df = pd.DataFrame({
        "fuehler_korr": fuehler, "fenster_offen": pd.array(offen, dtype="boolean"),
        "ausschluss": ausschluss, "ausschluss_grund": grund, "lueften_vermutet": False,
        "kochen": False, "fuehler_lebt": True, "modus": pd.array(["heat"] * N, dtype="string"),
        "ventil": 0.0, "heizt": pd.array([False] * N, dtype="boolean")}, index=idx)
    y, sigma, richtung = messungen(df["fuehler_korr"], pd.Series(fit_ok, index=idx), True)
    abschnitt = (np.arange(N) >= 310).astype(np.int64)
    u = np.zeros(N)
    u[100:110] = 0.3
    return RaumDaten("WZ", idx, u, np.full(N, 4.0), np.zeros(N),
                     (360.0 + np.arange(N)) % 1440, y, sigma, fit_ok, fuehler, df, richtung,
                     None, abschnitt)


def test_kalibrier_stoss_liegt_vor_dem_zeitpunkt() -> None:
    u = np.zeros(20)
    u[2] = 0.3
    mit = rm.kalibrier_stoss(u, np.array([10]), 3.5)
    assert mit[7:10].tolist() == [1.0, 1.0, 1.0] and mit[6] == 0.5 and mit[10] == 0.0
    assert mit[2] == 0.3 and u[7] == 0.0  # das Original bleibt unverändert
    assert rm.kalibrier_stoss(u, np.array([10]), 0.0) is u
    assert rm.kalibrier_stoss(u, np.empty(0, dtype=np.int64), 5.0) is u


def test_messungen_nur_wo_allein_das_ereignis_ausschliesst() -> None:
    d = _daten()
    y0, _s, _r = d.messung()
    assert np.isnan(y0[200:220]).all() and np.isnan(y0[300:420]).all()
    yf = d.messung(fenster=True)[0]
    assert np.isfinite(yf[200:220]).any() and np.isnan(yf[300:420]).all()
    yk = d.messung(kalibrierung=True)[0]
    assert np.isfinite(yk[300:420]).any() and np.isnan(yk[200:220]).all()
    assert np.isnan(yk[450:470]).all()  # Leck und Kalibrierung zusammen: bleibt ausgeschlossen
    beide = d.messung(fenster=True, kalibrierung=True)[0]
    assert np.isfinite(beide[200:220]).any() and np.isfinite(beide[300:420]).any()
    # außerhalb der Ereignisse und ihrer Nachwirkung auf die Stufen-Messungen: dieselben Meldungen
    assert np.array_equal(np.isfinite(y0[:190]), np.isfinite(beide[:190]))


def test_fenster_antrieb_nimmt_die_temperatur_vor_dem_oeffnen() -> None:
    d = _daten()
    a = d.fenster_antrieb()
    assert (a[:200] == 0).all() and (a[220:] == 0).all()
    assert a[200:220] == pytest.approx(d.fuehler[199] - 4.0)  # konstant über das Lüften
    assert d.kalibrier_minuten().tolist() == [310]


def test_lueften_wirkt_als_zusaetzlicher_verlust() -> None:
    d = _daten()
    w = rm.startwerte() | {"tau_la": 500.0}
    s = rm.STRUKTUREN["LHW"]
    ohne, mit = Modell(s, w), Modell(s, w | {"k_fenster": 0.004})
    assert ohne.t_aussen(d) is d.t_aussen
    ta = mit.t_aussen(d)
    # k_la·(T_eff − T_a) = k_la·(T_außen − T_a) − k_fenster·Antrieb
    assert (ta[200:220] - 4.0) / 500.0 == pytest.approx(-0.004 * d.fenster_antrieb()[200:220])
    assert (ta[:200] == 4.0).all()
    # die Luft fällt beim Lüften im Modell stärker, und die Messungen dieser Minuten zählen
    starts = np.array([199], dtype=np.int64)
    hor = np.array([20], dtype=np.int64)
    assert mit.vorhersage(d, starts, False, hor)[0][0, 0] < ohne.vorhersage(
        d, starts, False, hor)[0][0, 0] - 0.5
    assert np.isfinite(mit.y(d)[200:220]).any() and np.isnan(ohne.y(d)[200:220]).all()
    assert mit.sigma(d) is not d.sigma and ohne.sigma(d) is d.sigma


def test_kalibrier_stoss_heizt_im_modell() -> None:
    d = _daten()
    s = rm.STRUKTUREN["LHW"]
    w = rm.startwerte()
    ohne, mit = Modell(s, w), Modell(s, w | {"kal_dauer": 6.0})
    assert mit.u(d)[304:310].tolist() == [1.0] * 6 and ohne.u(d)[304:310].max() == 0.0
    starts = np.array([300], dtype=np.int64)
    hor = np.array([40], dtype=np.int64)
    assert mit.vorhersage(d, starts, False, hor)[0][0, 0] > ohne.vorhersage(
        d, starts, False, hor)[0][0, 0] + 0.1
    assert np.isfinite(mit.y(d)[300:420]).any()


def test_totbereich_je_abschnitt_im_map_weg() -> None:
    d = _daten()
    d.u[400:410] = 0.3  # auch im zweiten Abschnitt offen – dort aber ausgeschlossen
    train = (d.index[0], d.index[-1])
    assert prior.totbereich_abschnitte(d, train) == ["u0_d0"]
    start, zusatz, neu, strafe = prior.totbereich_zusatz("b", d, train, {"u0": 0.0}, ("x",))
    assert zusatz == ("x", "u0", "u0_d0") and neu == ["u0_d0"]
    assert start["u0"] == 0.05 and start["u0_d0"] == 0.0
    assert strafe({"u0_d0": rm.PRIOR_SD_U0}) == pytest.approx(0.5)
    start, zusatz, neu, strafe = prior.totbereich_zusatz("0", d, train, {}, ())
    assert zusatz == ("u0",) and neu == [] and strafe({"u0": 0.05}) == pytest.approx(0.5)
    assert prior.totbereich_zusatz("", d, train, {"a": 1.0}, ("x",)) == ({"a": 1.0}, ("x",), [],
                                                                         None)


# ---------------------------------------------------------------- Heizkörper-Dynamik


def test_s_kurve() -> None:
    u = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(rm.s_kurve(u, 1.0, 1.0), u)  # n = m = 1: unverändert
    s = rm.s_kurve(u, 3.0, 1.0)
    assert s[0] == 0.0 and s[-1] == pytest.approx(1.0) and s[2] == pytest.approx(0.5)
    assert s[1] < 0.25 and s[3] > 0.75 and (np.diff(s) > 0).all()  # steiler, monoton
    assert rm.s_kurve(np.array([0.5]), 2.0, 4.0)[0] == pytest.approx(0.2)  # Lage verschoben


def test_totzeit_nach_durchfluss() -> None:
    u = np.zeros(80)
    u[10:30] = 0.5
    # ohne Zuschlag wie die feste Totzeit, auch mit gebrochenen Minuten
    np.testing.assert_allclose(rm.verzoegert_fluss(u, 2.5, 0.0), rm.verzoegert(u, 2.5))
    # Öffnung 0,5: Zuschlag × (1/0,5 − 1) = 4 min zusätzlich beim Öffnen, nicht beim Schließen
    v = rm.verzoegert_fluss(u, 2.0, 4.0)
    assert v[15] == 0.0 and v[16] == 0.5 and v[31] == 0.5 and v[32] == 0.0
    assert v.sum() == pytest.approx(u.sum() - 4 * 0.5)  # die Heizphase wird um 4 min kürzer
    # kleine Öffnung, kurzer Puls: Das Schließen kommt vor dem Öffnen an – nichts bleibt
    kurz = np.zeros(80)
    kurz[10:13] = 0.1
    assert rm.verzoegert_fluss(kurz, 1.0, 2.0).max() == 0.0
    assert rm.verzoegert_fluss(np.zeros(5), 3.0, 1.0).max() == 0.0


def test_strahlung_verteilt_dieselbe_waerme_auf_luft_und_wand() -> None:
    s = rm.STRUKTUREN["LHW"]
    w = rm.startwerte()
    ih, ia, iw = (s.zustaende.index(z) for z in "haw")
    a_ohne = rm.matrizen(s, w)[0]
    a_mit = rm.matrizen(s, w | {"f_str": 0.3})[0]
    k_lh = w["r_h"] / w["tau_hk"]
    assert a_ohne[ia, ih] == pytest.approx(k_lh) and a_mit[ia, ih] == pytest.approx(0.7 * k_lh)
    # Wärme = Rate × Kapazität; die Wand hat die r_w-fache Kapazität der Luft
    assert a_mit[ia, ih] + w["r_w"] * (a_mit[iw, ih] - a_ohne[iw, ih]) == pytest.approx(k_lh)
    np.testing.assert_array_equal(a_ohne[ih], a_mit[ih])  # der Heizkörper selbst kühlt gleich


def test_wasserspeicher_und_fuehler_als_zustaende() -> None:
    s = rm.STRUKTUREN["LHWT2s"]
    assert s.zustaende == ("h", "a", "w", "x", "s") and s.mess == 4 and s.luft == 1
    assert rm.STRUKTUREN["LHWT"].mess == rm.STRUKTUREN["LHWT"].luft
    w = rm.startwerte() | {"tau_wk": 4.0, "r_x": 0.5, "tau_s": 6.0}
    a0, a1, b = rm.matrizen(s, w)
    ih, ia, _iw, ix, i_s = range(5)
    assert a1[ix, ix] == -1 / w["tau_lade"] and a1[ih, ih] == 0.0  # das Ventil lädt das Wasser
    assert b[ix, 4] == pytest.approx(rm.T_VOR / w["tau_lade"]) and b[ih, 4] == 0.0
    assert a0[ix, ih] == pytest.approx(0.25) and a0[ih, ix] == pytest.approx(0.125)
    assert a0[i_s, ia] == pytest.approx(1 / 6) and a0[i_s, i_s] == pytest.approx(-1 / 6)
    # im Gleichgewicht ohne Heizen und ohne Verluste nach außen stehen alle Zeilen auf 0
    np.testing.assert_allclose(a0[[ih, ix, i_s]].sum(axis=1), 0.0, atol=1e-15)
    assert rm.rauschen(s, w | {"q_h": 0.05})[[ix, i_s]].tolist() == [0.05, 0.0]
    assert rm.anfangszustand(rm.STRUKTUREN["LHWT2sd"], 19.0).tolist() == [19.0] * 5 + [0.0]
    assert rm.struktur_name("LHWTdr", wasser=True, fuehler=True) == "LHWT2sdr"


def test_traeger_fuehler_meldet_spaeter() -> None:
    d = _daten()
    d.u[100:140] = 0.6
    w = rm.startwerte()
    direkt = Modell(rm.STRUKTUREN["LHW"], w)
    traege = Modell(rm.STRUKTUREN["LHWs"], w | {"tau_s": 15.0})
    starts = np.array([99], dtype=np.int64)
    hor = np.array([20, 200], dtype=np.int64)
    a, b = direkt.vorhersage(d, starts, False, hor)[0][0], traege.vorhersage(
        d, starts, False, hor)[0][0]
    assert b[0] < a[0] - 0.02  # beim Aufheizen hinkt die Meldung hinterher
    assert abs(b[1] - a[1]) < abs(b[0] - a[0])  # später gleicht es sich an


# ---------------------------------------------------------------- Lüften, das dem Zustand folgt


def _ohne_ventil() -> RaumDaten:
    import dataclasses

    return dataclasses.replace(_daten(), u=np.zeros(N))


def _einfach(m: Modell, d: RaumDaten, bis: int | None = None):
    """Kalman-Filter Minute für Minute mit den Matrizen des Fensterzustands (Ventil zu):
    Vergleichsrechnung ohne den abschnittsweisen Lauf. Rückgabe: (log L, Zustände, Übergang)."""
    from heizung_mpc.modell.kalman import diskretisiere

    s = m.struktur
    a0, _a1, b = m.kern()
    a0_o, b_o = rm.matrizen_offen(s, m.werte, a0, b)
    zu, auf = (*diskretisiere(a0), b), (*diskretisiere(a0_o), b_o)
    offen = d.fenster_offen()
    a_arr = m.a_verlauf(d)
    a_st, nb, y, sigma = m.a_steig(d, a_arr), d.nachbarn(), m.y(d), m.sigma(d)
    q = np.diag(rm.rauschen(s, m.werte) ** 2)
    x, p = rm.anfangszustand(s, d.t0), rm.anfangs_kovarianz(s)
    ia, nz = s.mess, len(s.zustaende)
    ll, xs = 0.0, np.empty((len(d.u), nz))

    def schritt(x, i):
        f, g, bb = auf if offen[i] else zu
        ein = np.array([d.t_aussen[i], d.sonne[i], a_st[i], 1.0, 0.0, nb[i]])
        return f, f @ x + g @ (bb @ ein)

    for i in range(len(d.u)):
        if i > 0:
            f, x = schritt(x, i - 1)
            p = f @ p @ f.T + q
        if np.isfinite(y[i]) and (bis is None or i <= bis):
            svar = p[ia, ia] + sigma[i] ** 2
            e = y[i] - x[ia]
            k = p[:, ia] / svar
            x = x + k * e
            ikh = np.eye(nz) - np.outer(k, np.eye(nz)[ia])
            p = ikh @ p @ ikh.T + np.outer(k, k) * sigma[i] ** 2
            ll += -0.5 * (np.log(2 * np.pi) + np.log(svar) + e * e / svar)
        xs[i] = x
    return ll, xs, schritt


@pytest.mark.parametrize("anteil", [None, 0.4])
def test_lueften_nach_zustand_gegen_die_einfache_rechnung(anteil: float | None) -> None:
    d = _ohne_ventil()
    w = rm.startwerte() | {"k_fenster": 0.02, "lueften_zustand": 1.0}
    m = Modell(rm.STRUKTUREN["LHW"], w | ({} if anteil is None else {"f_lw": anteil}))
    assert m.t_aussen(d) is d.t_aussen  # kein Eingang aus der Temperatur beim Öffnen
    ll_ref, xs_ref, _ = _einfach(m, d)
    maske = np.ones(N, dtype=bool)
    (ll, _n, xs, _ps, innov, _svar), _a = m.lauf(d, maske, True)
    assert ll == pytest.approx(ll_ref, rel=1e-9) and np.allclose(xs, xs_ref, rtol=0, atol=1e-8)
    assert np.isfinite(innov[200:220]).any()  # die Minuten mit offenem Fenster zählen
    assert m.log_likelihood(d, maske) == pytest.approx(ll_ref, rel=1e-9)
    # derselbe Datensatz noch einmal (Zwischenergebnisse) und mit anderen Werten
    assert m.log_likelihood(d, maske) == pytest.approx(ll_ref, rel=1e-9)
    m2 = Modell(m.struktur, m.werte | {"k_fenster": 0.03})
    assert m2.log_likelihood(d, maske) == pytest.approx(_einfach(m2, d)[0], rel=1e-9)
    # Vorhersage ab Minute 190 über das Lüften hinweg: Filter bis zum Start, dann frei
    start, hor = 190, np.array([5, 20, 45, 60], dtype=np.int64)
    _ll, xs_bis, _ = _einfach(m, d, bis=start)
    mu, var = m.vorhersage(d, np.array([start], dtype=np.int64), True, hor)
    assert np.allclose(mu[0], xs_bis[start + hor, m.struktur.mess], rtol=0, atol=1e-8)
    assert (var[0] > 0).all()


def test_lueften_nach_zustand_kuehlt_luft_und_mit_anteil_die_wand() -> None:
    d = _ohne_ventil()
    s = rm.STRUKTUREN["LHW"]
    w = rm.startwerte()
    starts, hor = np.array([199], dtype=np.int64), np.array([20], dtype=np.int64)
    ohne = Modell(s, w).vorhersage(d, starts, False, hor)[0][0, 0]
    e3b = Modell(s, w | {"k_fenster": 0.02, "lueften_zustand": 1.0})
    e3c = Modell(s, e3b.werte | {"f_lw": 0.5})
    luft_b = e3b.vorhersage(d, starts, False, hor)[0][0, 0]
    luft_c = e3c.vorhersage(d, starts, False, hor)[0][0, 0]
    assert luft_b < ohne - 1.0 and luft_b < luft_c < ohne  # ein Teil trifft die Wand
    iw = s.zustaende.index("w")
    nie = np.zeros(N, dtype=bool)
    wand = lambda m: m.lauf(_ohne_messungen(d), nie, True)[0][2][225, iw]
    assert wand(e3c) < wand(e3b) - 0.05


def _ohne_messungen(d: RaumDaten) -> RaumDaten:
    import dataclasses

    df = d.df.assign(fit_ok=False, ausschluss=True)
    return dataclasses.replace(d, y=np.full(N, np.nan), fit_ok=np.zeros(N, bool), df=df)


def test_lueften_nach_zustand_in_der_simulation() -> None:
    from heizung_mpc.modell import diagnose as dg

    d = _ohne_ventil()
    m = Modell(rm.STRUKTUREN["LHW"], rm.startwerte() | {
        "k_fenster": 0.02, "lueften_zustand": 1.0, "f_lw": 0.3})
    a0, a1, b = m.kern()
    q = rm.rauschen(m.struktur, m.werte)
    luft = dg._simuliere_mit_fenster(d, m, a0, a1, b, m.a_verlauf(d), q,
                                     np.zeros((N, len(q))))
    # ohne Rauschen und ohne Messungen ist das der freie Lauf des Filters
    frei = m.lauf(_ohne_messungen(d), np.zeros(N, dtype=bool), True)[0][2]
    assert np.allclose(luft, frei[:, m.struktur.mess], rtol=0, atol=1e-8)
    assert luft[220] < luft[199] - 1.0  # beim Lüften fällt die Luft
    ds = dg.simulierte_daten(d, m, seed=3)
    assert np.isfinite(ds.fuehler).all() and not np.array_equal(ds.fuehler, d.fuehler)


def test_abschnitte_gleicher_art() -> None:
    art = np.zeros(10, dtype=bool)
    art[3:5] = True
    # Übergänge 3 und 4 sind „offen“; der letzte Eintrag beschreibt keinen Übergang mehr
    assert rm.abschnitte_gleicher_art(art) == [(0, 3), (3, 5), (5, 9)]
    art[9] = True
    assert rm.abschnitte_gleicher_art(art) == [(0, 3), (3, 5), (5, 9)]
    assert rm.abschnitte_gleicher_art(np.zeros(6, dtype=bool)) == [(0, 5)]
    art[:] = True
    assert rm.abschnitte_gleicher_art(art) == [(0, 9)]

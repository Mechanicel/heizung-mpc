"""Der feste Kern (`modell/kern.py`) rechnet Bit für Bit wie die allgemeinen Kerne in
`raummodell.py`, und die Wiederverwendung von Zwischenergebnissen ändert keine Zahl."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from numba import njit

from heizung_mpc.modell import kern
from heizung_mpc.modell import raummodell as rm
from heizung_mpc.modell.raumdaten import RaumDaten
from heizung_mpc.modell.schaetzung import HORIZONTE_TEST, Modell

N = 900
STRUKTUR_JE_NZ = {1: "L", 2: "LHT", 3: "LHWT", 4: "LHWTdr", 5: "LHWT2s", 6: "LHWT2sdr"}


def _eingaenge(seed: int) -> dict:
    """Ein Verlauf mit Heizphasen, gebrochenen Ventilwerten, Messlücken und Rampen in a(t)."""
    rng = np.random.default_rng(seed)
    minute_tag = (np.arange(N) + 3 * 60.0) % 1440
    u = np.zeros(N)
    for start in range(40, N - 80, 130):
        u[start:start + int(rng.integers(8, 45))] = float(rng.choice([0.15, 0.3, 0.55, 1.0]))
    y = np.full(N, np.nan)
    wo = rng.random(N) < 0.08
    y[wo] = np.round((18.5 + rng.normal(0, 0.4, N))[wo] * 5) / 5
    y[0] = 18.4
    sigma = np.where(rng.random(N) < 0.5, 0.07, 0.12)
    maske = np.ones(N, bool)
    maske[:60] = False
    return {"minute_tag": minute_tag, "u": u, "y": y, "sigma": sigma, "maske": maske,
            "t_aussen": 3.0 + np.cumsum(rng.normal(0, 0.02, N)),
            "sonne": np.clip(np.sin(np.arange(N) / 200.0), 0, None) * 0.6,
            "t_nb": 18.0 + np.cumsum(rng.normal(0, 0.01, N))}


def _werte(seed: int, **zusatz: float) -> dict[str, float]:
    """Startwerte, zufällig verschoben (wie Zwischenschritte einer Optimierung)."""
    rng = np.random.default_rng(100 + seed)
    w = rm.startwerte() | {"p_ende": 4.3, "tau_an": 45.0, "q_d": 4e-4, "tau_d": 180.0,
                           "tau_wk": 4.0, "r_x": 0.6, "tau_s": 6.0, "q_vor": 0.4,
                           "tau_wm": 150.0, "r_m": 12.0,
                           "tau_vor": 500.0}
    for n in ("tau_lade", "tau_hk", "r_h", "tau_la", "tau_lw", "r_w", "gamma", "q_h", "q_a",
              "q_w", "g_sonne", "k_steig", "totzeit", "p_heiz"):
        z = float(np.clip(rm.z_aus_wert(n, w[n]) + rng.normal(0, 0.08), 0.02, 0.98))
        w[n] = rm.wert_aus_z(n, z)
    return w | zusatz


def _allgemein(nz: int, w: dict, e: dict, k_nb: float = 0.0):
    """Filterlauf mit dem allgemeinen Kern; dazu alles, was der feste Kern als Eingang braucht."""
    s = rm.STRUKTUREN[STRUKTUR_JE_NZ[nz]]
    w = w | {"k_nb": k_nb}
    a0, a1, b = rm.matrizen(s, w)
    a_arr = rm.hausheizung(e["minute_tag"], w)
    u = rm.verzoegert(e["u"], w["totzeit"]) if "totzeit" in s.parameter else e["u"]
    x0, p0, q = np.full(nz, 18.4), rm.anfangs_kovarianz(s), rm.rauschen(s, w)
    erg = rm.kalman_lauf(a0, a1, b, s.luft, w["gamma"], u, a_arr, a_arr, e["t_aussen"],
                         e["sonne"], e["t_nb"], e["y"], e["sigma"], e["maske"], x0, p0, q, True)
    return s, w, (a0, a1, b), a_arr, u, (x0, p0, q), erg


KEINE = np.empty(0, dtype=np.int64)  # keine Vorhersagen im Filterlauf
LEER = np.empty((0, 0))


def _fest(nz: int, s, w, mat, a_arr, u, start, e, cache=None, starts=KEINE, horizonte=KEINE,
          offen=None, q_offen=None):
    """Filterlauf mit dem festen Kern. `starts`, `horizonte`: Vorhersagen im selben Durchgang.
    `offen` = (Art je Minute, A₀, B, Außentemperatur, Stützstellen) des zweiten Satzes von
    Matrizen; `q_offen`: Prozessrauschen in den Minuten der zweiten Art (Standard: wie sonst).
    Rückgabe: (Ergebnis wie `rm.kalman_lauf`, fk, dk, mittel, varianz)."""
    a0, a1, b = mat
    x0, p0, q = start
    q_offen = q if q_offen is None else q_offen
    cache = kern.neuer_cache(nz, rm.STUETZ) if cache is None else cache
    art, a0_o, b_o, ta_o, cache_o = ((np.zeros(N, bool), a0, b, e["t_aussen"], cache)
                                     if offen is None else offen)
    xs, ps = np.full((N, nz), np.nan), np.full((N, nz, nz), np.nan)
    innov, svar = np.full(N, np.nan), np.full(N, np.nan)
    fk, dk = np.full((N, nz, nz), np.nan), np.full((N, nz), np.nan)
    mittel = np.full((len(starts), len(horizonte)), np.nan)
    varianz = np.full((len(starts), len(horizonte)), np.nan)
    filterlauf, _ = kern.kerne(nz)
    ll, n_mess = filterlauf(a0, a1, b, a0_o, b_o, art, s.luft,
                            rm.stellgroesse(w["gamma"], u, a_arr), a_arr, e["t_aussen"], ta_o,
                            e["sonne"], e["t_nb"], e["y"], e["sigma"], e["maske"], x0, p0, q,
                            q_offen, cache[0], cache[1], cache[2], cache_o[0], cache_o[1],
                            cache_o[2], True, xs, ps, True, innov, svar, True, fk, dk,
                            starts, horizonte, mittel, varianz)
    return (ll, n_mess, xs, ps, innov, svar), fk, dk, mittel, varianz


def _gleich(a, b) -> None:
    for x, y in zip(a, b, strict=True):
        if isinstance(x, np.ndarray):
            np.testing.assert_array_equal(x, y)  # NaN an derselben Stelle gilt als gleich
        else:
            assert x == y


@pytest.mark.parametrize("nz", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_filterlauf_bitgleich_zum_allgemeinen_kern(nz: int, seed: int) -> None:
    e = _eingaenge(seed)
    s, w, mat, a_arr, u, start, soll = _allgemein(nz, _werte(seed), e)
    ist, *_ = _fest(nz, s, w, mat, a_arr, u, start, e)
    assert soll[1] > 20 and np.isfinite(soll[0])
    _gleich(soll, ist)


@pytest.mark.parametrize("nz", [1, 2, 3, 4, 5, 6])
def test_filterlauf_mit_nachbarkopplung_bitgleich(nz: int) -> None:
    e = _eingaenge(5)
    s, w, mat, a_arr, u, start, soll = _allgemein(nz, _werte(5), e, k_nb=0.004)
    ist, *_ = _fest(nz, s, w, mat, a_arr, u, start, e)
    _gleich(soll, ist)


@pytest.mark.parametrize("nz", [1, 2, 3, 4, 5, 6])
def test_stuetzstellen_aus_frueherem_lauf_aendern_nichts(nz: int) -> None:
    """Derselbe Cache, erst mit anderer Ventilkennlinie gefüllt (andere Stützstellen), dann
    für den eigentlichen Lauf weiterverwendet: gleiche Zahlen wie mit frischem Cache."""
    e = _eingaenge(3)
    s, w, mat, a_arr, u, start, soll = _allgemein(nz, _werte(3), e)
    cache = kern.neuer_cache(nz, rm.STUETZ)
    _fest(nz, s, w | {"gamma": 0.9 * w["gamma"]}, mat, a_arr, u, start, e, cache)
    gefuellt = int(cache[2].sum())
    ist, *_ = _fest(nz, s, w, mat, a_arr, u, start, e, cache)
    assert gefuellt > 0 and int(cache[2].sum()) >= gefuellt
    _gleich(soll, ist)


@pytest.mark.parametrize("nz", [1, 2, 3, 4, 5, 6])
def test_stuetzstellen_wie_diskretisiere(nz: int) -> None:
    """Jede gerechnete Stützstelle ist Bit für Bit das Ergebnis von `kalman.diskretisiere`
    (dort Schleifen und Division, hier Zeilen in SIMD und Multiplikation mit Korrektur)."""
    from heizung_mpc.modell.kalman import diskretisiere

    e = _eingaenge(4)
    s, w, mat, a_arr, u, start, _soll = _allgemein(nz, _werte(4), e)
    cache = kern.neuer_cache(nz, rm.STUETZ)
    _fest(nz, s, w, mat, a_arr, u, start, e, cache)
    belegt = np.flatnonzero(cache[2])
    assert len(belegt) > 10
    for i in belegt:
        f, g = diskretisiere(mat[0] + (i / rm.STUETZ) * mat[1])
        np.testing.assert_array_equal(kern.stuetzstelle(nz, cache[0], i), f)
        np.testing.assert_array_equal(kern.stuetzstelle(nz, cache[1], i), g)


@njit
def _teile(x: np.ndarray, teiler: float) -> np.ndarray:
    """(0 + x·1) / teiler mit dem Baustein des Kerns, je vier Zahlen auf einmal."""
    ziel = np.empty_like(x)
    for i in range(0, x.shape[0], 4):
        kern._skal(ziel, i, x, i, 1.0, teiler, 1.0 / teiler, 4)
    return ziel


def test_division_durch_kleine_ganze_zahlen_ist_korrekt_gerundet() -> None:
    """Der Kern teilt die Reihenglieder ohne Divisionsbefehl (`_Bau.geteilt`). Das Ergebnis
    muss für jeden Teiler 1 … 16 dieselben Bits haben wie die Division – auch dort, wo der
    Quotient knapp neben einer Rundungsgrenze liegt, und für ±0."""
    rng = np.random.default_rng(1)
    n = 200_000
    zufall = (np.ldexp(rng.uniform(1.0, 2.0, n), rng.integers(-250, 250, n))
              * rng.choice([-1.0, 1.0], n))
    fest = np.array([0.0, -0.0, 1.0, -1.0, 3.0, 1e-200, -1e200, 0.1])
    for d in range(1, 17):
        # Quotienten knapp neben der Mitte zwischen zwei Gleitkommazahlen: x ≈ d·(m + ½)
        m = rng.integers(2**52, 2**53, 20_000, dtype=np.int64)
        grenze = np.array([float(d * (2 * int(k) + 1)) / 2.0 for k in m])
        x = np.concatenate([fest, zufall, grenze, np.nextafter(grenze, 0.0), -grenze])
        x = x[: len(x) // 4 * 4]
        soll = (0.0 + x * 1.0) / d
        ist = _teile(x, float(d))
        np.testing.assert_array_equal(soll, ist)
        np.testing.assert_array_equal(np.signbit(soll), np.signbit(ist))


@pytest.mark.parametrize("nz", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("mit_varianz", [False, True])
def test_vorhersagen_bitgleich_zum_allgemeinen_kern(nz: int, mit_varianz: bool) -> None:
    e = _eingaenge(7)
    s, w, mat, a_arr, u, start, soll = _allgemein(nz, _werte(7), e)
    a0, a1, b = mat
    _ll, _n, xs, ps, _i, _s = soll
    starts = np.arange(30, N, 13, dtype=np.int64)  # die letzten reichen über das Datenende
    horizonte = np.array([30, 60, 120], dtype=np.int64)
    mu, var = rm.vorhersagen_mehrere(a0, a1, b, s.luft, w["gamma"], u, a_arr, a_arr,
                                     e["t_aussen"], e["sonne"], e["t_nb"], starts, xs, ps,
                                     start[2], horizonte, mit_varianz, np.empty((0, 0)))
    ist, fk, dk, mittel, varianz = _fest(nz, s, w, mat, a_arr, u, start, e, starts=starts,
                                         horizonte=horizonte)
    _, vorhersagen = kern.kerne(nz)
    mu2, var2 = vorhersagen(fk, dk, s.luft, starts, ist[2], ist[3], start[2], horizonte,
                            mit_varianz)
    assert np.isnan(mu[-1]).any() and np.isfinite(mu[0]).all()
    np.testing.assert_array_equal(mu, mu2)
    np.testing.assert_array_equal(var, var2)
    if not mit_varianz:  # derselbe Mittelwert kommt auch direkt aus dem Filterlauf
        np.testing.assert_array_equal(mu, mittel)
        np.testing.assert_array_equal(var, varianz)


@pytest.mark.parametrize("nz", [2, 3, 4, 5])
@pytest.mark.parametrize("muster", ["mitte", "rand"])
def test_abschnitte_in_einem_aufruf_wie_einzeln(nz: int, muster: str) -> None:
    """Zwei Sätze von Matrizen (Fenster offen/zu) in einem Aufruf: dieselben Zahlen wie ein
    Aufruf je Abschnitt, der mit Zustand und Kovarianz am Ende des vorigen beginnt (dessen
    letzte Minute hat ihre Messung schon verarbeitet). Die log-Likelihood wird je Abschnitt
    aufsummiert. Auch die mitlaufenden Vorhersagen wechseln die Matrizen."""
    e = _eingaenge(9)
    s, w, mat, a_arr, u, start, _soll = _allgemein(nz, _werte(9, k_fenster=0.02, f_lw=0.3), e)
    a0, a1, b = mat
    x0, p0, q = start
    a0_o, b_o = rm.matrizen_offen(s, w, a0, b)
    art = np.zeros(N, bool)
    if muster == "mitte":
        art[200:230] = art[231:260] = art[500:501] = art[640:700] = True
    else:  # Wechsel gleich am Anfang und ganz am Ende
        art[0:5] = art[N - 3:] = True
    ta_o = e["t_aussen"] - 1.5
    starts = np.arange(100, N, 45, dtype=np.int64)
    horizonte = np.array([30, 60], dtype=np.int64)
    cache, cache_o = kern.neuer_cache(nz, rm.STUETZ), kern.neuer_cache(nz, rm.STUETZ)
    ist, fk, dk, mittel, _ = _fest(nz, s, w, mat, a_arr, u, start, e, cache, starts, horizonte,
                                   offen=(art, a0_o, b_o, ta_o, cache_o))

    v = rm.stellgroesse(w["gamma"], u, a_arr)
    xs, ps = np.full((N, nz), np.nan), np.full((N, nz, nz), np.nan)
    innov, svar = np.full(N, np.nan), np.full(N, np.nan)
    fk2, dk2 = np.full((N, nz, nz), np.nan), np.full((N, nz), np.nan)
    c_zu, c_offen = kern.neuer_cache(nz, rm.STUETZ), kern.neuer_cache(nz, rm.STUETZ)
    filterlauf, vorhersagen = kern.kerne(nz)
    ll, n_mess = 0.0, 0
    abschnitte = rm.abschnitte_gleicher_art(art)
    assert len(abschnitte) >= 3
    for von, bis in abschnitte:
        t = slice(von, bis + 1)
        y_t = e["y"][t].copy()
        if von > 0:  # die erste Minute gehört schon zum vorigen Abschnitt
            y_t[0] = np.nan
            x0, p0 = xs[von].copy(), ps[von].copy()
        m_a0, m_b, c, ta = ((a0_o, b_o, c_offen, ta_o) if art[von]
                            else (a0, b, c_zu, e["t_aussen"]))
        teil_ll, teil_n = filterlauf(
            m_a0, a1, m_b, m_a0, m_b, np.zeros(bis + 1 - von, bool), s.luft, v[t], a_arr[t],
            ta[t], ta[t], e["sonne"][t], e["t_nb"][t], y_t, e["sigma"][t], e["maske"][t],
            x0, p0, q, q, c[0], c[1], c[2], c[0], c[1], c[2], True, xs[t], ps[t], True,
            innov[t], svar[t], True, fk2[t], dk2[t], KEINE, KEINE, LEER, LEER)
        ll += teil_ll
        n_mess += teil_n
    _gleich(ist, (ll, n_mess, xs, ps, innov, svar))
    np.testing.assert_array_equal(fk, fk2)
    np.testing.assert_array_equal(dk, dk2)
    mu, _ = vorhersagen(fk2, dk2, s.luft, starts, xs, ps, q, horizonte, False)
    np.testing.assert_array_equal(mittel, mu)
    for zusammen, einzeln in ((cache, c_zu), (cache_o, c_offen)):
        assert einzeln[2].sum() > 0
        _gleich(zusammen, einzeln)


@pytest.mark.parametrize("nz", [2, 3, 4, 5])
def test_eigenes_rauschen_bei_offenem_fenster_wie_einzeln(nz: int) -> None:
    """Dieselben Matrizen, aber in den Minuten mit offenem Fenster ein anderes Prozessrauschen
    (unsicherer Luftverlust beim Lüften): ein Aufruf mit Abschnitten rechnet wie ein Aufruf
    je Abschnitt mit dem jeweiligen Rauschen. Ohne eigenes Rauschen bleibt alles, wie es war."""
    e = _eingaenge(9)
    s, w, mat, a_arr, u, start, soll = _allgemein(nz, _werte(9), e)
    a0, a1, b = mat
    x0, p0, q = start
    q_o = q.copy()
    q_o[s.luft] = np.hypot(q[s.luft], 0.8)
    art = np.zeros(N, bool)
    art[200:230] = art[231:260] = art[500:501] = art[640:700] = True
    cache = kern.neuer_cache(nz, rm.STUETZ)
    zweite = (art, a0, b, e["t_aussen"], cache)
    ist, fk, dk, *_ = _fest(nz, s, w, mat, a_arr, u, start, e, cache, offen=zweite, q_offen=q_o)

    v = rm.stellgroesse(w["gamma"], u, a_arr)
    xs, ps = np.full((N, nz), np.nan), np.full((N, nz, nz), np.nan)
    innov, svar = np.full(N, np.nan), np.full(N, np.nan)
    fk2, dk2 = np.full((N, nz, nz), np.nan), np.full((N, nz), np.nan)
    c = kern.neuer_cache(nz, rm.STUETZ)
    filterlauf, _ = kern.kerne(nz)
    ll, n_mess = 0.0, 0
    for von, bis in rm.abschnitte_gleicher_art(art):
        t = slice(von, bis + 1)
        y_t = e["y"][t].copy()
        if von > 0:  # die erste Minute gehört schon zum vorigen Abschnitt
            y_t[0] = np.nan
            x0, p0 = xs[von].copy(), ps[von].copy()
        qt = q_o if art[von] else q
        teil_ll, teil_n = filterlauf(
            a0, a1, b, a0, b, np.zeros(bis + 1 - von, bool), s.luft, v[t], a_arr[t],
            e["t_aussen"][t], e["t_aussen"][t], e["sonne"][t], e["t_nb"][t], y_t,
            e["sigma"][t], e["maske"][t], x0, p0, qt, qt, c[0], c[1], c[2], c[0], c[1], c[2],
            True, xs[t], ps[t], True, innov[t], svar[t], True, fk2[t], dk2[t],
            KEINE, KEINE, LEER, LEER)
        ll += teil_ll
        n_mess += teil_n
    _gleich(ist, (ll, n_mess, xs, ps, innov, svar))
    np.testing.assert_array_equal(fk, fk2)
    np.testing.assert_array_equal(dk, dk2)
    # das Rauschen wirkt: größere Kovarianz ab dem ersten offenen Abschnitt, davor dieselbe
    ohne, *_ = _fest(nz, s, w, mat, a_arr, u, start, e)
    np.testing.assert_array_equal(ohne[3][:201], ist[3][:201])
    assert ist[3][229, s.luft, s.luft] > ohne[3][229, s.luft, s.luft]
    # und mit zweimal demselben Rauschen ändern die Abschnitte allein keinen Zustand
    gleich, *_ = _fest(nz, s, w, mat, a_arr, u, start, e, offen=zweite)
    np.testing.assert_array_equal(gleich[2], soll[2])
    np.testing.assert_array_equal(gleich[3], soll[3])


def test_kein_fester_kern_fuer_sieben_zustaende() -> None:
    with pytest.raises(ValueError):
        kern.kerne(7)


# ---------------------------------------------------------------- über `Modell`


def _raumdaten(seed: int = 11) -> RaumDaten:
    e = _eingaenge(seed)
    idx = pd.date_range("2030-01-01 03:00", periods=N, freq="min", tz="Europe/Berlin")
    fuehler = pd.Series(e["y"]).ffill().to_numpy()
    richtung = np.sign(np.nan_to_num(np.diff(fuehler, prepend=fuehler[0]))) * ~np.isnan(e["y"])
    abschnitt = (np.arange(N) >= N // 2).astype(np.int64)
    fenster = np.zeros(N, dtype=bool)
    fenster[300:320] = fenster[610:640] = True  # zweimal gelüftet
    df = pd.DataFrame({"fenster_offen": fenster}, index=idx)
    return RaumDaten("WZ", idx, e["u"], e["t_aussen"], e["sonne"], e["minute_tag"], e["y"],
                     e["sigma"], np.ones(N, bool), fuehler, df, richtung, e["t_nb"], abschnitt)


FAELLE = {
    "L": ("L", {}),
    "LHT": ("LHT", {}),
    "LHW": ("LHW", {}),
    "LHWT": ("LHWT", {}),
    "LHWT+": ("LHWT+", {"tau_wa": 4000.0}),
    "Versatz": ("LHWT", {"fuehler_versatz": 0.06}),
    "Totbereich": ("LHWT", {"u0": 0.12}),
    "Totbereich je Abschnitt": ("LHWT", {"u0": 0.1, "u0_d0": 0.03, "u0_d1": -0.04}),
    "Steigleitung": ("LHWT", {"tau_steig": 40.0, "steig_verz": 12.0}),
    "Nachbarn": ("LHWT", {"k_nb": 0.004}),
    "Exponent": ("LHWT", {"hk_exp": 1.3}),
}


def _alles(m: Modell, d: RaumDaten) -> list:
    maske = d.maske(d.index[60], d.index[-1])
    starts = np.arange(40, N - 10, 17, dtype=np.int64)
    (ll, n_mess, xs, ps, innov, svar), a_arr = m.lauf(d, maske, True)
    erg = [ll, n_mess, xs, ps, innov, svar, a_arr, m.log_likelihood(d, maske),
           *m.lauf(d, maske, False)[0][:2]]
    for mit_varianz in (False, True):
        erg += m.vorhersage(d, starts, mit_varianz, HORIZONTE_TEST)
    for zukunft in ("halten", "zu"):
        erg += m.vorhersage(d, starts, True, HORIZONTE_TEST, zukunft=zukunft)
    return erg


@pytest.mark.parametrize("fall", list(FAELLE))
def test_modell_schneller_weg_wie_allgemeiner_weg(fall: str, monkeypatch) -> None:
    """Filter, log L und Vorhersagen über `Modell`: der feste Kern (mit wiederverwendeten
    Zwischenergebnissen) gegen den allgemeinen Kern auf einem unberührten Datensatz."""
    struktur, zusatz = FAELLE[fall]
    w = _werte(11, **zusatz)
    s = rm.STRUKTUREN[struktur]
    d = _raumdaten()
    # der Speicher von d ist schon von anderen Modellen benutzt (andere Matrizen, andere Totzeit)
    for anders in ({"tau_la": w["tau_la"] * 1.3}, {"totzeit": 5.5}, {"gamma": 0.8}):
        _alles(Modell(s, w | anders), d)
    ist = _alles(Modell(s, w), d)
    monkeypatch.setattr(kern, "MAX_ZUSTAENDE", 0)  # nur noch die allgemeinen Kerne
    soll = _alles(Modell(s, w), _raumdaten())
    _gleich(soll, ist)


# Wächter für die Schlüssel der Zwischenergebnisse: a(t), Ventilverlauf, Stellgröße, Messwerte
# und Stützstellen bleiben am Datensatz liegen, solange „ihre“ Parameter gleich bleiben. Wer
# eine dieser Rechnungen um einen Parameter erweitert und den Schlüssel in `Modell` vergisst,
# bekäme in Schätzungen lautlos veraltete Werte. Deshalb: jeden Parameter einzeln ändern und
# den benutzten Datensatz gegen einen frischen vergleichen.
ALLE_GROESSEN = [*(p.name for p in rm.PARAMETER), "hk_exp", "f_fenster", "wandverlust",
                 "lueften_erkannt", "lueften_zustand", "lueften_lang", "q_fenster",
                 "sp_a_00", "sp_w_00"]
VOLL = {"u0": 0.1, "u0_d0": 0.02, "u0_d1": -0.03, "fuehler_versatz": 0.05, "k_nw": 0.001,
        "k_fest": 0.001, "tau_steig": 40.0, "steig_verz": 10.0, "tau_wa": 4000.0,
        "a_c1": 0.05, "a_s1": -0.04, "a_c2": 0.03, "a_s2": 0.02, "f_fenster": 1.2,
        "kal_dauer": 4.5, "k_fenster": 0.004, "f_str": 0.2, "s_n": 1.6, "s_m": 1.2,
        "tz_fluss": 0.4}


def _anders(name: str, w: dict[str, float]) -> float:
    """Ein deutlich anderer, erlaubter Wert für die Größe `name`."""
    if name == "hk_exp":
        return 1.3
    if name == "f_fenster":
        return 2.0
    if name in ("wandverlust", "lueften_erkannt", "lueften_zustand", "lueften_lang"):
        return 1.0
    if name == "q_fenster":  # unsicherer Luftverlust beim Lüften in K/√min
        return 0.8
    if name.startswith("sp_"):  # Störprofil: 0,7 K/h im ersten Abschnitt des Tages
        return 0.7
    alt = w.get(name, rm.PARAMETER[rm.NAMEN.index(name)].start)
    z = rm.z_aus_wert(name, alt) if alt > 0 or not rm.PARAMETER[rm.NAMEN.index(name)].log else 0.5
    return rm.wert_aus_z(name, z + 0.07 if z < 0.9 else z - 0.07)


@pytest.mark.parametrize("struktur", ["L", "LHWT+", "LHWTdr", "LHWT2s"])
@pytest.mark.parametrize("name", ALLE_GROESSEN)
def test_zwischenergebnisse_folgen_jedem_parameter(name: str, struktur: str) -> None:
    s = rm.STRUKTUREN[struktur]
    basis = _werte(11, **VOLL)
    geaendert = basis | {name: _anders(name, basis)}
    assert geaendert[name] != basis.get(name)
    d = _raumdaten()
    _alles(Modell(s, basis), d)  # der Speicher von d gehört jetzt zum Ausgangsmodell
    ist = _alles(Modell(s, geaendert), d)
    _gleich(_alles(Modell(s, geaendert), _raumdaten()), ist)
    # und zurück: das Ausgangsmodell nach dem geänderten
    _gleich(_alles(Modell(s, basis), _raumdaten()), _alles(Modell(s, basis), d))


class _Mitschrift(dict):
    """Parameterwerte, die mitschreiben, welche Namen die Rechnung liest."""

    def __init__(self, *args) -> None:
        super().__init__(*args)
        self.gelesen: set[str] = set()

    def __getitem__(self, name):
        self.gelesen.add(name)
        return super().__getitem__(name)

    def get(self, name, ersatz=None):
        self.gelesen.add(name)
        return super().get(name, ersatz)

    def __contains__(self, name) -> bool:
        self.gelesen.add(name)
        return super().__contains__(name)


@pytest.mark.parametrize("struktur", list(rm.STRUKTUREN))
def test_waechter_kennt_jede_groesse_die_die_rechnung_liest(struktur: str) -> None:
    """Gegenstück zum Wächter oben: Liest die Rechnung (Filter, log L, Vorhersagen) eine Größe
    aus den Parameterwerten, die nicht in `ALLE_GROESSEN` steht, schlägt dieser Test fehl. Wer
    eine neue Größe einführt, muss sie dort eintragen; damit prüft der Wächter auch sie."""
    s = rm.STRUKTUREN[struktur]
    assert set(s.parameter) <= set(ALLE_GROESSEN)
    for zusatz in ({}, {"hk_exp": 1.3}, {"k_nb": 0.004}, {"wandverlust": 1.0}):
        w = _Mitschrift(_werte(11, **VOLL) | zusatz)
        _alles(Modell(s, w), _raumdaten())
        assert len(w.gelesen) >= 10
        unbekannt = w.gelesen - set(ALLE_GROESSEN)
        assert not unbekannt, f"dem Wächter unbekannte Größen: {sorted(unbekannt)}"


def test_mehrere_rechenfaeden_liefern_dieselben_bits() -> None:
    """Ableitung per Differenzenquotient und Vorhersagen mit vier Rechenfäden gegen einen:
    Nur ein Faden bekommt den Arbeitsspeicher des Datensatzes, die anderen rechnen mit
    frischen Feldern. Das Ergebnis muss dasselbe sein."""
    from heizung_mpc.modell import parallel
    from heizung_mpc.modell.parallel import vorwaerts_gradient
    from heizung_mpc.modell.schaetzung import Parametrisierung

    s = rm.STRUKTUREN["LHWT"]
    w = _werte(11, fuehler_versatz=0.05)
    d = _raumdaten()
    maske = d.maske(d.index[60], d.index[-1])
    par = Parametrisierung(w, [n for n in (*s.parameter, "fuehler_versatz")
                               if n not in rm.HAUSHEIZUNG])
    starts = np.arange(40, N - 10, 7, dtype=np.int64)

    def nll(z: np.ndarray) -> float:
        return -Modell(s, par.werte_aus(z)).log_likelihood(d, maske)

    def alles() -> list:
        z = par.z0()
        erg = [vorwaerts_gradient(nll, z, nll(z), par.grenzen)]
        for zusatz in ({}, {"k_nb": 0.004}):  # fester Kern und allgemeiner Weg
            erg += Modell(s, w | zusatz).vorhersage(d, starts, True, HORIZONTE_TEST)
        return erg

    try:
        parallel.setze_threads(1)
        einer = alles()
        parallel.setze_threads(4)
        vier = alles()
    finally:
        parallel.setze_threads(1)
    assert np.abs(einer[0]).max() > 0
    _gleich(einer, vier)


def test_gleiche_zahlen_ohne_geliehenen_speicher() -> None:
    """Ist der Arbeitsspeicher vergeben (anderer Rechenfaden), wird mit frischen Feldern
    gerechnet; das Ergebnis ist dasselbe."""
    d = _raumdaten()
    m = Modell(rm.STRUKTUREN["LHWT"], _werte(11))
    soll = _alles(m, d)
    assert d.speicher.leihen()
    try:
        ist = _alles(m, d)
    finally:
        d.speicher.zurueck()
    _gleich(soll, ist)


def test_kopie_der_daten_beginnt_mit_leerem_speicher() -> None:
    import dataclasses

    d = _raumdaten()
    m = Modell(rm.STRUKTUREN["LHWT"], _werte(11))
    m.log_likelihood(d, np.ones(N, bool))
    kopie = dataclasses.replace(d, fuehler=d.fuehler + 1.0)
    assert kopie.speicher is not d.speicher
    assert kopie.t0 == d.t0 + 1.0
    assert d.ausschnitt(d.index[10], d.index[100]).speicher is not d.speicher


def test_vorhersage_ohne_varianz_auch_bei_ungeordneten_starts() -> None:
    """Die Vorhersagen laufen nur bei streng aufsteigenden Starts im Filterlauf mit; sonst
    rechnet `Modell.vorhersage` in zwei Durchgängen. Das Ergebnis ist dasselbe."""
    d = _raumdaten()
    m = Modell(rm.STRUKTUREN["LHWT"], _werte(11))
    starts = np.arange(40, N - 10, 17, dtype=np.int64)
    mu, var = m.vorhersage(d, starts, False, HORIZONTE_TEST)
    rueckwaerts = m.vorhersage(d, starts[::-1], False, HORIZONTE_TEST)
    doppelt = m.vorhersage(d, np.repeat(starts, 2), False, HORIZONTE_TEST)
    assert np.isfinite(mu[0]).all()
    _gleich((mu[::-1], var[::-1]), rueckwaerts)
    _gleich((np.repeat(mu, 2, axis=0), np.repeat(var, 2, axis=0)), doppelt)


@pytest.mark.parametrize("zusatz", [
    {}, {"u0": 0.12}, {"u0": 0.1, "u0_d0": 0.03, "u0_d1": -0.04},
    {"u0": 0.1, "s_n": 1.6, "s_m": 1.2}, {"u0": 0.05, "u_s": 0.4},
    {"u0": 0.1, "u0_d1": 0.05, "kal_dauer": 4.5}])
@pytest.mark.parametrize("mit_anteil", [False, True])
def test_wirksame_oeffnung_nur_fuer_offene_minuten(zusatz: dict, mit_anteil: bool) -> None:
    """`u_wirksam` rechnet nur die Minuten mit offenem Ventil. Das Ergebnis ist dasselbe wie
    über alle Minuten gerechnet – auch mit Öffnungsanteil, Totbereich je Abschnitt und eigener
    Kennlinie; mit Kalibrier-Stoß wird ohnehin über alle Minuten gerechnet."""
    import dataclasses

    d = _raumdaten()
    if mit_anteil:
        anteil = np.where(d.u > 0, np.random.default_rng(3).choice([0.25, 0.5, 1.0], N), 0.0)
        d = dataclasses.replace(d, anteil=anteil)
    m = Modell(rm.STRUKTUREN["LHWT"], _werte(11, **zusatz))
    ist, soll = m.u_wirksam(d), m._u_wirksam_alle(d)
    assert (soll > 0).sum() > 50
    np.testing.assert_array_equal(ist, soll)
    np.testing.assert_array_equal(np.signbit(ist), np.signbit(soll))

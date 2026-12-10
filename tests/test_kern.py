"""Der feste Kern (`modell/kern.py`) rechnet Bit für Bit wie die allgemeinen Kerne in
`raummodell.py`, und die Wiederverwendung von Zwischenergebnissen ändert keine Zahl."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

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
                           "tau_wk": 4.0, "r_x": 0.6, "tau_s": 6.0}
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


def _fest(nz: int, s, w, mat, a_arr, u, start, e, cache=None):
    a0, a1, b = mat
    x0, p0, q = start
    cache = rm._neuer_cache(nz) if cache is None else cache
    xs, ps = np.full((N, nz), np.nan), np.full((N, nz, nz), np.nan)
    innov, svar = np.full(N, np.nan), np.full(N, np.nan)
    fk, dk = np.empty((N, nz, nz)), np.empty((N, nz))
    filterlauf, _ = kern.kerne(nz)
    ll, n_mess = filterlauf(a0, a1, b, s.luft, rm.stellgroesse(w["gamma"], u, a_arr), a_arr,
                            e["t_aussen"], e["sonne"], e["t_nb"], e["y"], e["sigma"], e["maske"],
                            x0, p0, q, cache[0], cache[1], cache[2], True, xs, ps, True, innov,
                            svar, True, fk, dk)
    return (ll, n_mess, xs, ps, innov, svar), fk, dk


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
    ist, _fk, _dk = _fest(nz, s, w, mat, a_arr, u, start, e)
    assert soll[1] > 20 and np.isfinite(soll[0])
    _gleich(soll, ist)


@pytest.mark.parametrize("nz", [1, 2, 3, 4, 5, 6])
def test_filterlauf_mit_nachbarkopplung_bitgleich(nz: int) -> None:
    e = _eingaenge(5)
    s, w, mat, a_arr, u, start, soll = _allgemein(nz, _werte(5), e, k_nb=0.004)
    ist, _fk, _dk = _fest(nz, s, w, mat, a_arr, u, start, e)
    _gleich(soll, ist)


@pytest.mark.parametrize("nz", [1, 2, 3, 4, 5, 6])
def test_stuetzstellen_aus_frueherem_lauf_aendern_nichts(nz: int) -> None:
    """Derselbe Cache, erst mit anderer Ventilkennlinie gefüllt (andere Stützstellen), dann
    für den eigentlichen Lauf weiterverwendet: gleiche Zahlen wie mit frischem Cache."""
    e = _eingaenge(3)
    s, w, mat, a_arr, u, start, soll = _allgemein(nz, _werte(3), e)
    cache = rm._neuer_cache(nz)
    _fest(nz, s, w | {"gamma": 0.9 * w["gamma"]}, mat, a_arr, u, start, e, cache)
    gefuellt = int(cache[2].sum())
    ist, _fk, _dk = _fest(nz, s, w, mat, a_arr, u, start, e, cache)
    assert gefuellt > 0 and int(cache[2].sum()) >= gefuellt
    _gleich(soll, ist)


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
    ist, fk, dk = _fest(nz, s, w, mat, a_arr, u, start, e)
    _, vorhersagen = kern.kerne(nz)
    mu2, var2 = vorhersagen(fk, dk, s.luft, starts, ist[2], ist[3], start[2], horizonte,
                            mit_varianz)
    assert np.isnan(mu[-1]).any() and np.isfinite(mu[0]).all()
    np.testing.assert_array_equal(mu, mu2)
    np.testing.assert_array_equal(var, var2)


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
                 "lueften_erkannt", "lueften_zustand", "sp_a_00", "sp_w_00"]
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
    if name in ("wandverlust", "lueften_erkannt", "lueften_zustand"):
        return 1.0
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

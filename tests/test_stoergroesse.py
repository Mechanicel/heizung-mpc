"""Störgrößen-Zustand: Glättung und Wiederfinden einer bekannten Zusatzwärme (synthetisch)."""

import numpy as np
import pandas as pd

from heizung_mpc.modell import raummodell as rm
from heizung_mpc.modell import stoergroesse as sg
from heizung_mpc.modell.raumdaten import RaumDaten
from heizung_mpc.modell.schaetzung import Modell

N = 1440


def _daten(stoerung: np.ndarray, seed: int = 3) -> tuple[RaumDaten, Modell]:
    """Ein Tag, Raum ohne Heizen (Ventil zu), Luft + Wand; die Luft bekommt `stoerung` (K/min)
    zusätzlich. Messung alle 5 min mit kleinem Rauschen (kein 0,2-K-Raster: Der Test prüft
    die Rechnung, nicht den Fühler)."""
    rng = np.random.default_rng(seed)
    s = rm.STRUKTUREN["LHWd"]
    w = rm.startwerte() | {"tau_la": 600.0, "tau_lw": 40.0, "r_w": 8.0, "k_steig": 0.0,
                           "g_sonne": 0.0, "q_h": 0.01, "q_a": 0.002, "q_w": 0.001,
                           "q_d": 5e-4}
    index = pd.date_range("2030-01-07", periods=N, freq="min", tz="Europe/Berlin")
    t_aussen = np.full(N, 5.0)
    luft, wand = np.empty(N), np.empty(N)
    luft[0] = wand[0] = 19.0
    for i in range(1, N):  # einfache Euler-Schritte reichen bei 1 min und diesen Zeiten
        la, wa = luft[i - 1], wand[i - 1]
        luft[i] = la + (-(la - 5.0) / w["tau_la"] - (la - wa) / w["tau_lw"] + stoerung[i - 1])
        wand[i] = wa + (la - wa) / (w["tau_lw"] * w["r_w"])
    mess = np.full(N, np.nan)
    mess[::5] = luft[::5] + rng.normal(0, 0.02, len(luft[::5]))
    y = np.where(np.isnan(mess), np.nan, mess)
    sigma = np.where(np.isnan(mess), np.nan, 0.03)
    d = RaumDaten(kuerzel="SZ", index=index, u=np.zeros(N), t_aussen=t_aussen,
                  sonne=np.zeros(N), minute_tag=(np.arange(N) % 1440).astype(float), y=y,
                  sigma=sigma, fit_ok=np.ones(N, bool), fuehler=mess,
                  df=pd.DataFrame(index=index))
    return d, Modell(s, w)


def test_stoergroesse_wird_wiedergefunden() -> None:
    stoerung = np.zeros(N)
    stoerung[600:900] = 1.0 / 60.0  # fünf Stunden lang 1 K/h zusätzlich
    d, m = _daten(stoerung)
    v = sg.verlauf(d, m)
    assert list(v.columns) == ["gefiltert", "sd_gefiltert", "geglaettet", "sd_geglaettet",
                               "wand"]
    # Detektor: dasselbe Modell mit festem Rauschen der Störgröße
    det = sg.detektor_modell(Modell(rm.STRUKTUREN["LHW"], m.werte))
    assert det.struktur.name == "LHWd" and det.werte["q_d"] == sg.Q_DETEKTOR
    assert sg.detektor_modell(Modell(rm.STRUKTUREN["LHWT2sdr"], m.werte | {
        "tau_d": 100.0})).struktur.name == "LHWT2sd"
    # in der Mitte der Störung liegt die geglättete Schätzung nahe 1 K/h, davor nahe 0
    assert abs(v["geglaettet"].iloc[700:850].mean() - 1.0) < 0.25
    assert abs(v["geglaettet"].iloc[200:500].mean()) < 0.25
    # die Glättung kennt die Zukunft: Sie ist sicherer als der Filter und reagiert früher
    assert (v["sd_geglaettet"].iloc[100:-100] <= v["sd_gefiltert"].iloc[100:-100] + 1e-12).all()
    assert v["geglaettet"].iloc[605] > v["gefiltert"].iloc[605]


def test_glaettung_laesst_die_letzte_minute_unveraendert_und_bleibt_symmetrisch() -> None:
    d, m = _daten(np.zeros(N))
    xs, ps, fk, dk = m.filter_mit_uebergaengen(d)
    xg, pg = sg.glaette(xs, ps, fk, dk, rm.rauschen(m.struktur, m.werte))
    np.testing.assert_array_equal(xg[-1], xs[-1])
    np.testing.assert_allclose(pg, np.swapaxes(pg, 1, 2), atol=1e-12)
    assert (np.diagonal(pg, axis1=1, axis2=2) > -1e-12).all()


def test_rueckkehr_zu_null_in_der_vorhersage() -> None:
    """…dr: Ohne Messungen klingt die Störgröße mit tau_d ab; …d: Sie bleibt stehen."""
    for struktur, erwartet in (("LHWd", 1.0), ("LHWdr", np.exp(-60 / 120.0))):
        s = rm.STRUKTUREN[struktur]
        w = rm.startwerte() | {"q_d": 1e-4, "tau_d": 120.0}
        a0, _a1, _b = rm.matrizen(s, w)
        i_d = s.zustaende.index("d")
        zeile = np.zeros(len(s.zustaende))
        zeile[i_d] = a0[i_d, i_d]
        np.testing.assert_array_equal(a0[i_d], zeile)  # d hängt nur von sich selbst ab
        assert a0[s.luft, i_d] == 1.0  # und wirkt eins zu eins auf die Luft
        assert np.exp(60 * a0[i_d, i_d]) == erwartet


def test_verlauf_um_das_heizende() -> None:
    u = np.zeros(600)
    u[100:110] = 0.3
    u[300:320] = 0.4
    reihe = np.zeros(600)
    reihe[110:] += 1.0  # springt nach dem ersten Heizen um 1
    reihe[320:] += 1.0  # und nach dem zweiten noch einmal
    zeit, mittel, n = sg.um_heizende(reihe, u, vor=20, nach=60)
    assert n == 2 and zeit[0] == -20 and zeit[-1] == 60
    assert mittel[zeit == -5][0] == 0.0 and mittel[zeit == 10][0] == 1.0
    assert sg.um_heizende(reihe, np.zeros(600))[2] == 0

"""Wand aus zwei Schichten (Strukturen …m): schnelle Schicht vor träger Mauer. Gleiche Physik
wie bisher ohne Kopplung an die Mauer; nach langem Aufheizen zieht die Wand weniger Wärme als
die eine Wand des bisherigen Modells (synthetische Daten)."""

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
                              "tau_d": 180.0, "q_vor": 0.37, "tau_vor": 720.0,
                              "tau_wm": 150.0, "r_m": 12.0} | zusatz


def test_strukturen_mit_mauer_sind_angemeldet() -> None:
    s = rm.STRUKTUREN["LHWTsm"]
    assert s.zustaende == ("h", "a", "w", "s", "m") and s.vorgaenger == "LHWTs"
    assert s.parameter[-2:] == ("tau_wm", "r_m") and s.mess == 3
    assert rm.struktur_name("LHWTs", masse=True) == "LHWTsm"
    assert rm.struktur_name("LHWTm", fuehler=True) == "LHWTsm"  # der Anhang m bleibt am Ende
    assert rm.struktur_name("LHWTm", vorlauf=True) == "LHWTvm"
    assert rm.struktur_name("LHWTsvm") == "LHWTsvm" and rm.struktur_name("LHWTs") == "LHWTs"
    # der feste Kern rechnet bis sechs Zustände
    assert "LHWTsvm" in rm.STRUKTUREN and "LHWT2sdrm" not in rm.STRUKTUREN
    assert {"tau_wm", "r_m"} <= set(rm.OPTIONAL) and "tau_wm" not in rm.startwerte()
    # die Mauer hat kein eigenes Rauschen und startet auf der Raumtemperatur
    assert rm.rauschen(s, _werte())[-1] == 0.0 and rm.anfangszustand(s, 19.0)[-1] == 19.0
    assert rm.anfangs_kovarianz(s)[-1, -1] == 4.0


@pytest.mark.parametrize("basis", ["LHW", "LHWT", "LHWTs", "LHWT2", "LHWTsv", "LHWTdr"])
def test_gleiche_physik_ohne_waermestrom_in_die_mauer(basis: str) -> None:
    """Steht die Mauer auf der Temperatur der Wandschicht, ändern sich alle anderen Zustände
    genau wie im Modell mit einer Wand, und die Mauer bleibt stehen. Die Wärme, die sonst
    zwischen Schicht und Mauer fließt, geht nicht verloren."""
    w = _werte()
    alt, neu = rm.STRUKTUREN[basis], rm.STRUKTUREN[basis + "m"]
    a0, a1, b = rm.matrizen(alt, w)
    c0, c1, d = rm.matrizen(neu, w)
    n, iw = len(alt.zustaende), alt.zustaende.index("w")
    assert not c1[n].any() and not c1[:, n].any() and not d[n].any()
    rng = np.random.default_rng(5)
    for _ in range(20):
        x = 15.0 + 30.0 * rng.random(n)
        v = float(rng.random())
        ein = np.array([3.0 * rng.random(), rng.random(), rng.random(), 1.0, v, 18.0])
        soll = (a0 + v * a1) @ x + b @ ein
        ist = (c0 + v * c1) @ np.r_[x, x[iw]] + d @ ein
        np.testing.assert_allclose(ist[:n], soll, rtol=0, atol=1e-12)
        assert abs(ist[n]) < 1e-12
        # Mauer 2 K kälter als die Schicht: nur Schicht und Mauer ändern sich, die Wärme
        # (Temperatur × Kapazität) bleibt erhalten
        kalt = (c0 + v * c1) @ np.r_[x, x[iw] - 2.0] + d @ ein
        diff = kalt - ist
        assert np.allclose(np.delete(diff[:n], iw), 0.0, atol=1e-12)
        assert diff[iw] == pytest.approx(-2.0 / (w["tau_wm"] * w["r_w"]))
        assert diff[n] == pytest.approx(2.0 / (w["tau_wm"] * w["r_m"]))
        assert w["r_w"] * diff[iw] + w["r_m"] * diff[n] == pytest.approx(0.0, abs=1e-12)


def _daten() -> RaumDaten:
    """Tagsüber, 1000 min: ein langes Aufheizen ab Minute 400, 25 min später ein Folgepuls."""
    idx = pd.date_range("2030-01-07 05:30", periods=N, freq="min", tz="Europe/Berlin")
    u = np.zeros(N)
    for start in range(40, 380, 70):
        u[start:start + 3] = 0.4
    u[400:430] = 0.85
    u[455:463] = 0.5
    f = np.full(N, 17.0)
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


def test_nach_langem_aufheizen_zieht_die_schicht_weniger_als_die_eine_wand() -> None:
    """Die Strecke hat eine schnelle Schicht vor einer trägen Mauer. Das Modell mit einer Wand
    (mittlere Zeitkonstante) sieht nach dem langen Aufheizen eine kalte Wand und erwartet
    ohne Heizen einen zu großen Abfall; der Folgepuls bringt dann mehr als vorhergesagt.
    Das Modell mit zwei Schichten sagt beides richtig vorher."""
    gemeinsam = {"tau_lade": 5.0, "tau_hk": 35.0, "r_h": 0.25, "tau_la": 450.0, "totzeit": 1.0,
                 "q_h": 0.05, "q_a": 0.05, "q_w": 0.05}
    w_zwei = _werte(**gemeinsam, tau_lw=12.0, r_w=1.2, tau_wm=120.0, r_m=20.0)
    w_eine = _werte(**gemeinsam, tau_lw=40.0, r_w=3.5)
    zwei, eine = rm.STRUKTUREN["LHWTm"], rm.STRUKTUREN["LHWT"]
    ohne_rauschen = w_zwei | {"q_h": 0.0, "q_a": 0.0, "q_w": 0.0}
    d = dg.simulierte_daten(_daten(), Modell(zwei, ohne_rauschen), 0)
    assert np.nanmax(d.fuehler[400:450]) - d.fuehler[399] > 1.5
    keine = np.zeros(N, bool)
    m_zwei, m_eine = Modell(zwei, w_zwei), Modell(eine, w_eine)
    xs_zwei = m_zwei.lauf(d, keine, True)[0][2]
    xs_eine = m_eine.lauf(d, keine, True)[0][2]
    ia, iw, im = zwei.luft, zwei.zustaende.index("w"), zwei.zustaende.index("m")
    # vor dem Folgepuls: Die Schicht ist der Luft fast gefolgt, die Mauer kaum; die eine Wand
    # des alten Modells liegt dazwischen und damit weit unter der Luft
    luft = xs_zwei[453, ia]
    schicht, wand = luft - xs_zwei[453, iw], luft - xs_eine[453, eine.zustaende.index("w")]
    assert schicht < 0.8 and wand > 1.5 * schicht
    assert luft - xs_zwei[453, im] > 1.0
    # Vorhersage ab kurz vor dem Folgepuls mit den echten Ventilbefehlen
    start, hor = np.array([453], dtype=np.int64), np.array([20, 30, 45], dtype=np.int64)
    ist = d.fuehler[453 + hor]
    mu_zwei = m_zwei.vorhersage(d, start, False, hor)[0][0]
    mu_eine = m_eine.vorhersage(d, start, False, hor)[0][0]
    assert np.abs(mu_zwei - ist).max() < 0.15
    # das alte Modell bleibt darunter: Der Raum wird wärmer als vorhergesagt
    assert (ist - mu_eine).mean() > 0.15 + np.abs(mu_zwei - ist).mean()


def test_baustein_w2_in_den_kombinationen() -> None:
    for name in ("E1+W2", "E1+H0b+W2", "E1+E3u+H0bg+W2", "E1+E3b+W2", "E1+E3u+H0bg+V1+W2"):
        assert name in kd.KOMBINATIONEN
    b = hp.BAUSTEINE["E1+E3u+H0b+W2"]
    assert b.masse and b.fuehler and not b.wasser and not b.vorlauf and b.basis == "E1"
    assert b.start["tau_wm"] == 200.0 and set(b.neue) >= {"tau_wm", "r_m", "tau_s"}
    assert hp.BAUSTEINE["E1+E3u+H0bg+W2"].basis == "E1+E3u+H0b+W2"
    assert hp.BAUSTEINE["E1+E3u+H0bg+V1+W2"].vorlauf and hp.BAUSTEINE["E1+V1+W2"].masse
    assert "E1+H1+W2" not in kd.KOMBINATIONEN and not hp.BAUSTEINE["E1+E3+H0bg"].masse
    assert kd.zaehlt("E1+W2", "SZ") and kd.zaehlt("E1+E3u+H0bg+W2", "WZ")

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

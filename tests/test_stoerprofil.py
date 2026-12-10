"""Störprofil: Eingang des Modells, Lernen aus den Trainingstagen, Rezept (synthetisch)."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from heizung_mpc.modell import raummodell as rm
from heizung_mpc.modell import stoergroesse as sg
from heizung_mpc.modell.raumdaten import RaumDaten
from heizung_mpc.modell.rezept import Rezept, mit_stoerprofil
from heizung_mpc.modell.schaetzung import Modell

TAGE = 10  # ab Montag, 07.01.2030: acht Werktage, ein Wochenende
N = TAGE * 1440
WERTE = rm.startwerte() | {"tau_la": 600.0, "tau_lw": 40.0, "r_w": 8.0, "k_steig": 0.01,
                           "g_sonne": 0.0, "q_h": 0.01, "q_a": 0.002, "q_w": 0.001}


def _daten(zusatz_k_je_h: float = 1.0, seed: int = 3) -> tuple[RaumDaten, Modell]:
    """Zehn Tage, Raum ohne Heizen: Luft + Wand, Wärme ∝ a(t) wie im Modell, dazu an
    Werktagen von 08:00 bis 12:00 `zusatz_k_je_h` unerklärte Wärme. Messung alle 5 min."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2030-01-07", periods=N, freq="min", tz="Europe/Berlin")
    minute = (index.hour * 60 + index.minute).to_numpy(dtype=float)
    m = Modell(rm.STRUKTUREN["LHW"], dict(WERTE))
    a = rm.hausheizung(minute, m.werte)
    werktag = np.asarray(index.day_of_week < 5)
    stoerung = np.where(werktag & (minute >= 480) & (minute < 720), zusatz_k_je_h / 60.0, 0.0)
    w = m.werte
    luft, wand = np.empty(N), np.empty(N)
    luft[0] = wand[0] = 19.0
    for i in range(1, N):
        la, wa = luft[i - 1], wand[i - 1]
        luft[i] = la + (-(la - 5.0) / w["tau_la"] - (la - wa) / w["tau_lw"]
                        + w["k_steig"] * a[i - 1] + stoerung[i - 1])
        wand[i] = wa + (la - wa) / (w["tau_lw"] * w["r_w"])
    mess = np.full(N, np.nan)
    mess[::5] = luft[::5] + rng.normal(0, 0.02, len(luft[::5]))
    d = RaumDaten(kuerzel="WZ", index=index, u=np.zeros(N), t_aussen=np.full(N, 5.0),
                  sonne=np.zeros(N), minute_tag=minute, y=mess.copy(),
                  sigma=np.where(np.isnan(mess), np.nan, 0.03), fit_ok=np.ones(N, bool),
                  fuehler=mess, df=pd.DataFrame(index=index))
    return d, m


def test_profil_als_eingang_kommt_in_k_je_minute_bei_der_luft_an() -> None:
    minute = np.array([0.0, 15.0, 30.0, 45.0, 615.0, 1425.0])
    w = {n: 0.0 for n in rm.stoerprofil_schluessel("a")} | {"sp_a_00": 0.6, "sp_a_20": 1.2}
    kurve = rm.stoerprofil_verlauf(minute, np.zeros(6, bool), w)
    # Mitte des ersten Abschnitts ist 00:15; davor und danach wird linear gerechnet, über
    # Mitternacht hinweg zum letzten Abschnitt des Tages
    np.testing.assert_allclose(kurve * 60.0, [0.3, 0.6, 0.3, 0.0, 1.2, 0.0], atol=1e-12)
    assert rm.stoerprofil_verlauf(minute, np.zeros(6, bool), {"k_steig": 0.01}) is None
    getrennt = ({n: 0.0 for g in ("w", "e") for n in rm.stoerprofil_schluessel(g)}
                | {"sp_w_20": 1.2, "sp_e_20": -0.6})
    wochenende = np.array([False, False, False, False, True, False])
    assert rm.stoerprofil_verlauf(minute, wochenende, getrennt)[4] * 60.0 == pytest.approx(-0.6)
    assert not rm.hat_stoerprofil({"sp_steigung": 0.1}) and rm.hat_stoerprofil(getrennt)
    # im Modell: Der Eingang ∝ a(t) wird so angehoben, dass genau das Profil ankommt
    d, m = _daten()
    a = m.a_verlauf(d)
    mit = Modell(m.struktur, m.werte | getrennt | {"k_nw": 0.005})
    ohne = Modell(m.struktur, m.werte | {"k_nw": 0.005})
    waerme = (mit.a_steig(d, a) - ohne.a_steig(d, a)) * (0.01 + 0.005) * 60.0  # K/h
    montag_1015, samstag_1015 = 615, 5 * 1440 + 615
    assert waerme[montag_1015] == pytest.approx(1.2) and waerme[samstag_1015] == pytest.approx(-0.6)
    assert waerme[montag_1015 + 600] == pytest.approx(0.0)
    # ohne Eingang ∝ a(t) lässt sich nichts einspeisen
    kein = Modell(m.struktur, m.werte | getrennt | {"k_steig": 0.0})
    np.testing.assert_array_equal(kein.a_steig(d, a), rm.steigleitung(d.minute_tag, kein.werte, a))


def test_profil_wird_aus_den_trainingstagen_gelernt() -> None:
    d, m = _daten(1.0)
    train = (d.index[0], d.index[0] + pd.Timedelta(days=TAGE))
    p = sg.lerne_profil(d, m, train, art="getrennt")
    assert set(p) == {"sp_steigung", *rm.stoerprofil_schluessel("w"),
                      *rm.stoerprofil_schluessel("e")}
    schrumpfung = 8 / (8 + sg.TAGE_HALB)  # acht Werktage
    mitte = np.mean([p[f"sp_w_{i:02d}"] for i in range(17, 23)])  # 08:30 bis 11:30
    assert schrumpfung * 0.6 < mitte < schrumpfung * 1.3
    assert abs(np.mean([p[f"sp_w_{i:02d}"] for i in range(30, 44)])) < 0.15  # nachmittags
    assert max(abs(p[n]) for n in rm.stoerprofil_schluessel("e")) < 0.2  # Wochenende
    # eine Kurve für alle Tage: derselbe Buckel, über Werktage und Wochenende gemittelt
    alle = sg.lerne_profil(d, m, train)
    assert "sp_a_00" in alle and "sp_w_00" not in alle
    assert 0.1 < np.mean([alle[f"sp_a_{i:02d}"] for i in range(17, 23)]) < mitte
    # nach dem Pausenende der Hausheizung wird nicht gelernt
    ende = int(60 * m.werte["p_ende"] // rm.STOERPROFIL_MIN) + 1
    assert alle[f"sp_a_{ende:02d}"] == 0.0 and alle[f"sp_a_{ende + 2:02d}"] == 0.0
    # gelernt wird nur aus den Trainingstagen: Ein kürzeres Training schrumpft stärker
    kurz = sg.lerne_profil(d, m, (d.index[0], d.index[0] + pd.Timedelta(days=3)),
                           art="getrennt")
    assert 0 < np.mean([kurz[f"sp_w_{i:02d}"] for i in range(17, 23)]) < mitte
    assert max(abs(kurz[n]) for n in rm.stoerprofil_schluessel("e")) == 0.0  # noch kein Samstag
    # Minuten mit bekannten Ereignissen zählen nicht
    gesperrt = d.fit_ok.copy()
    gesperrt[(d.minute_tag >= 480) & (d.minute_tag < 720)] = False
    ohne = sg.lerne_profil(dataclasses.replace(d, fit_ok=gesperrt), m, train, art="getrennt")
    assert all(ohne[f"sp_w_{i:02d}"] == 0.0 for i in range(16, 24))
    with pytest.raises(ValueError, match="nicht einspeisen"):
        sg.lerne_profil(d, Modell(m.struktur, m.werte | {"k_steig": 0.0}), train)


def test_modell_mit_profil_sagt_die_regelmaessige_waerme_vorher() -> None:
    d, m = _daten(1.0)
    train = (d.index[0], d.index[0] + pd.Timedelta(days=9))
    r = Rezept("Test+S2", "LHW", (), {}, (), 0, stoerprofil="getrennt")
    werte = mit_stoerprofil(d, r, m.werte, train)
    assert rm.hat_stoerprofil(werte) and werte["tau_la"] == m.werte["tau_la"]
    assert mit_stoerprofil(d, dataclasses.replace(r, stoerprofil=""), m.werte, train) is m.werte
    with pytest.raises(ValueError, match="Unbekannte Art"):
        mit_stoerprofil(d, dataclasses.replace(r, stoerprofil="stündlich"), m.werte, train)
    # Testtag (Mittwoch, Tag 10): Vorhersage von 07:30 für 12:00, ohne Messungen dazwischen
    start = np.array([9 * 1440 + 450])
    hor = np.array([270])
    ist = np.nanmean(d.y[start[0] + 265:start[0] + 276])
    fehler = {}
    for name, w in (("ohne", m.werte), ("mit", werte)):
        mu, _var = Modell(m.struktur, w).vorhersage(d, start, True, hor)
        fehler[name] = float(mu[0, 0] - ist)
    assert fehler["ohne"] < -0.15  # ohne Profil zu kalt vorhergesagt
    assert abs(fehler["mit"]) < abs(fehler["ohne"]) * 0.75


def test_haus_profil_laesst_waerme_aus_die_nur_manchmal_kommt() -> None:
    """Wärme an drei von zehn Tagen: Das Mittel verteilt sie auf alle Tage, der Median
    („Haus“) lässt sie weg – sie gehört zum Zustand „Mensch“."""
    d, m = _daten(0.0)
    index = d.index
    manchmal = (np.isin(np.asarray(index.day), (8, 10, 14)) & (d.minute_tag >= 480)
                & (d.minute_tag < 720))
    # dieselben Daten, an drei Tagen mit 1,5 K/h mehr von 08:00 bis 12:00
    w = m.werte
    a = rm.hausheizung(d.minute_tag, w)
    luft, wand = np.empty(N), np.empty(N)
    luft[0] = wand[0] = 19.0
    for i in range(1, N):
        la, wa = luft[i - 1], wand[i - 1]
        luft[i] = la + (-(la - 5.0) / w["tau_la"] - (la - wa) / w["tau_lw"]
                        + w["k_steig"] * a[i - 1] + (1.5 / 60.0 if manchmal[i - 1] else 0.0))
        wand[i] = wa + (la - wa) / (w["tau_lw"] * w["r_w"])
    mess = np.full(N, np.nan)
    mess[::5] = luft[::5]
    d = dataclasses.replace(d, y=mess.copy(), fuehler=mess,
                            sigma=np.where(np.isnan(mess), np.nan, 0.03))
    train = (index[0], index[0] + pd.Timedelta(days=TAGE))
    mittel = sg.lerne_profil(d, m, train, art="alle")
    haus = sg.lerne_profil(d, m, train, art="haus")
    vormittag = lambda p: float(np.mean([p[f"sp_a_{i:02d}"] for i in range(17, 23)]))
    assert vormittag(mittel) > 0.1  # 3/10 von 1,5 K/h, geschrumpft
    assert abs(vormittag(haus)) < vormittag(mittel) / 3
    with pytest.raises(ValueError, match="Unbekannte Art"):
        sg.lerne_profil(d, m, train, art="stündlich")
    # das Muster zeigt, wann die Wärme kommt: vormittags an einem Teil der Werktage
    mu = sg.muster(d, m, train)
    assert list(mu.columns) == ["wochenende", "abschnitt", "tage", "anteil", "staerke"]
    vor = mu[~mu["wochenende"] & mu["abschnitt"].between(17, 22)]
    assert (vor["tage"] == 8).all() and 0.25 <= vor["anteil"].mean() <= 0.5  # 3 von 8 Werktagen
    assert 0.8 < vor["staerke"].mean() < 2.0  # 1,5 K/h an diesen Tagen
    rest = mu[mu["abschnitt"].between(28, 44)]
    assert rest["anteil"].max() < 0.2  # nachmittags nichts
    from heizung_mpc import stoerprofilpruefung as sp

    tab = sp.muster_tabelle(mu.to_dict("records"))
    assert [z[0] for z in tab] == ["Werktag", "Wochenende"] and tab[0][1] == "8"
    assert len(tab[0]) == 14 and "(" in tab[0][2 + 5] and tab[1][2 + 5] == "0 %"  # 10–12 Uhr


def test_varianten_der_pruefung(monkeypatch) -> None:
    from heizung_mpc import stoerprofilpruefung as sp

    basis = {k: Rezept("aktiv", "LHWT", ("u0",), {"tau_la": 600.0}, ("k_nw",), 0,
                       fest=("k_steig",)) for k in ("WZ", "SZ", "KU", "AZ")}
    monkeypatch.setattr(sp, "lade_rezepte", lambda: basis)
    assert set(sp.rezepte("Basis+S1")) == {"WZ", "AZ"}  # nur die Räume mit Steigleitung
    assert {n: sp.rezepte(n)["WZ"].stoerprofil for n in sp.VARIANTEN} == {
        "Basis+S1": "alle", "Basis+S2": "getrennt", "Basis+S3": "haus", "Basis+M": "",
        "Basis+S3+M": "haus", "Basis+S2+M": "getrennt"}
    assert sp.rezepte("Basis+S3")["AZ"].struktur == "LHWT"
    mensch = sp.rezepte("Basis+S3+M")["AZ"]
    assert mensch.struktur == "LHWTdr" and mensch.start["tau_d"] == sp.TAU_MENSCH
    assert mensch.start["q_d"] == sg.Q_DETEKTOR and mensch.start["tau_la"] == 600.0
    assert mensch.fest == ("k_steig", "q_d", "tau_d")
    assert mensch.nachtraining_fest == ("k_nw", "q_d", "tau_d") and mensch.name == "Basis+S3+M"
    assert sp.MIT_PROFIL == ("Basis+S1", "Basis+S2", "Basis+S3", "Basis+S3+M", "Basis+S2+M")
    # Zerlegung: Mittel minus Median = was nur manchmal kommt
    null = {n: 0.0 for n in rm.stoerprofil_schluessel("a")}
    z = sp.zerlegung({"WZ": {"profil": null | {"sp_a_20": 0.6}}, "AZ": {"profil": null}}, {},
                     {"WZ": {"profil": null | {"sp_a_20": 0.1}}})
    assert z["manchmal"]["WZ"]["max"] == pytest.approx(0.5) and z["manchmal"]["WZ"]["max_um"] == "10:00"

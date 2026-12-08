"""Auswertungen des Störfaktors auf erfundenen Reihen (ohne Datenbank)."""

import numpy as np
import pandas as pd
import pytest

from heizung_mpc import stoerfaktor as sf
from heizung_mpc.ui.abbildungen import (
    stoer_kurven_figur,
    stoer_raster_figur,
    stoer_rueckprall_figur,
    stoer_tag_figur,
)
from heizung_mpc.ui.stoerfaktor_seite import raum_daten


def _index(tage: int = 2) -> pd.DatetimeIndex:
    return pd.date_range("2030-01-07", periods=1440 * tage, freq="min", tz="Europe/Berlin")


def test_raster_uhrzeit_mal_datum() -> None:
    idx = _index()
    reihe = pd.Series(0.0, index=idx)
    reihe.iloc[600:630] = 1.0  # erster Tag, 10:00 bis 10:30
    tab = sf.raster(reihe)
    assert tab.shape == (2, 48) and list(tab.index) == ["2030-01-07", "2030-01-08"]
    assert tab.loc["2030-01-07", "10:00"] == 1.0 and tab.loc["2030-01-07", "10:30"] == 0.0
    assert tab.loc["2030-01-08", "10:00"] == 0.0


def test_je_wochentag_zaehlt_die_tage() -> None:
    idx = _index(8)  # Montag bis zum Montag darauf
    reihe = pd.Series(np.where(idx.hour == 7, 0.5, 0.0), index=idx)
    tab = sf.je_wochentag(reihe)
    assert list(tab.index) == list(sf.WOCHENTAGE)
    assert tab.loc["Mo", "Tage"] == 2 and tab.loc["Di", "Tage"] == 1
    assert tab.loc["Mi", 7] == 0.5 and tab.loc["Mi", 8] == 0.0


def test_zusammenhang_und_raumvergleich() -> None:
    idx = _index()
    rng = np.random.default_rng(1)
    haus = pd.Series(np.sin(np.arange(len(idx)) / 200.0), index=idx)
    a = haus + rng.normal(0, 0.05, len(idx))
    z = sf.zusammenhang(a, {"a(t)": haus, "nichts": pd.Series(1.0, index=idx)})
    assert z["a(t)"] > 0.95 and np.isnan(z["nichts"])
    breit = pd.DataFrame({"WZ": 0.0, "SZ": 0.0, "KU": 0.0, "AZ": 0.0}, index=idx)
    breit.iloc[:288, :] = 0.5  # 10 % der Zeit in allen vier Räumen erhöht
    breit.iloc[288:576, 0] = 0.5  # weitere 10 % nur im WZ
    rv = sf.raumvergleich(breit)
    assert rv["anteil_mind_3"] == pytest.approx(0.1)
    assert rv["anteil_genau_1"] == pytest.approx(0.1)
    assert rv["anteil_je_anzahl"][0] == pytest.approx(0.8)
    assert rv["korrelation"].loc["SZ", "KU"] == pytest.approx(1.0)


def test_watt_ist_eine_grobe_untere_grenze() -> None:
    # 1 K/h in 30 m³ Luft: 1/3600 × 1,2 × 1005 × 30 ≈ 10 W
    assert sf.watt(1.0, 30.0) == pytest.approx(10.05)
    assert sf.watt(1.0, 30.0, faktor=3.0) == pytest.approx(30.15)


def test_abbildungen_lassen_sich_bauen() -> None:
    idx = _index(1)
    s = pd.DataFrame({"gefiltert": 0.1, "sd_gefiltert": 0.2, "geglaettet": 0.0,
                      "sd_geglaettet": 0.1, "a": 1.0}, index=idx)
    df = pd.DataFrame({"fuehler_korr": 20.0, "soll": 20.0, "ventil": 0.0, "sonne": 0.0,
                       "aussen": 3.0, "feuchte": 50.0,
                       "heizt": pd.array([False] * len(idx), dtype="boolean"),
                       "thermostat_aus": pd.array([False] * len(idx), dtype="boolean"),
                       "fenster_offen": pd.array([False] * len(idx), dtype="boolean")},
                      index=idx)
    df.iloc[100:130, df.columns.get_loc("fenster_offen")] = True
    fig = stoer_tag_figur(s, df, "WZ", idx[0].date())
    assert len(fig.data) >= 10
    assert len(stoer_tag_figur(s.iloc[:0], df.iloc[:0], "WZ", idx[0].date()).data) == 0
    assert stoer_raster_figur(sf.raster(s["geglaettet"]), "x").data[0].zmid == 0.0
    assert len(stoer_kurven_figur(np.arange(3), {"WZ": np.zeros(3)}, "x").data) == 1


def test_stoerprofil_schrumpft_und_spart_den_anlauf_aus() -> None:
    idx = _index(7)  # sieben Tage, Montag bis Sonntag
    stunde = idx.hour.to_numpy()
    reihe = pd.Series(np.where((stunde >= 18) & (stunde < 20), 1.0, 0.0), index=idx)
    tab = sf.stoerprofil(reihe, tage_halb=7.0)
    assert list(tab.index) == ["alle"] and tab.loc["alle", "Tage"] == 7
    # sieben Tage bei tage_halb = 7: das Mittel zählt zur Hälfte
    assert tab.loc["alle", "18:30"] == pytest.approx(0.5) and tab.loc["alle", "12:00"] == 0.0
    # gesperrte Minuten (Anlauf der Hausheizung) zählen nicht
    sperre = pd.Series((stunde >= 18) & (stunde < 19), index=idx)
    gesperrt = sf.stoerprofil(reihe, sperre=sperre)
    assert np.isnan(gesperrt.loc["alle", "18:00"]) and gesperrt.loc["alle", "19:00"] > 0
    # getrennt nach Werktag und Wochenende
    getrennt = sf.stoerprofil(reihe, getrennt=True)
    assert getrennt.loc["Werktag", "Tage"] == 5 and getrennt.loc["Wochenende", "Tage"] == 2
    assert getrennt.loc["Wochenende", "18:00"] == pytest.approx(2 / 9)


def test_stoerprofil_zieht_den_anteil_der_hausheizung_ab() -> None:
    idx = _index(4)
    a = pd.Series(np.where(idx.hour < 4, 0.0, 1.0), index=idx)  # nachts keine Hausheizung
    reihe = 0.6 * a  # die Störgröße läuft vollständig mit a(t)
    tab = sf.stoerprofil(reihe, a=a, tage_halb=0.0).drop(columns="Tage")
    # nach dem Abzug bleibt überall derselbe Wert (das Mittel): kein Tagesmuster mehr
    assert float(tab.to_numpy().std()) < 1e-9


def test_bekannte_ereignisse_je_art() -> None:
    idx = _index(1)[:300]
    grund = pd.Series(pd.NA, index=idx, dtype="string")
    grund.iloc[10:20] = "Kalibrier-Fenster des Ventils (bis 2 h nach der Neukalibrierung)"
    grund.iloc[30:40] = "Ventil undicht; Kalibrier-Fenster des Ventils (bis 2 h …)"
    ausschluss = np.zeros(300, bool)
    ausschluss[10:20] = ausschluss[30:40] = True
    df = pd.DataFrame({"ausschluss": ausschluss, "ausschluss_grund": grund,
                       "fenster_offen": pd.array([False] * 300, dtype="boolean"),
                       "lueften_vermutet": False, "nach_lueften": False, "kochen": False},
                      index=idx)
    df.iloc[50:55, df.columns.get_loc("fenster_offen")] = True
    df.iloc[55:85, df.columns.get_loc("nach_lueften")] = True
    df.iloc[100:120, df.columns.get_loc("kochen")] = True
    e = sf.bekannte_ereignisse(df)
    assert e["Kalibrierung"].sum() == 20 and e["Leck/Ausfall"].sum() == 10
    assert e["Lüften"].sum() == 35 and e["Kochen"].sum() == 20
    assert e["bekannt"].sum() == 10 + 10 + 35 + 20
    # ohne die Spalten: nichts bekannt
    assert not sf.bekannte_ereignisse(pd.DataFrame(index=idx))["bekannt"].any()


def test_rueckprall_flaechen() -> None:
    x = np.zeros(1200)
    x[100:160] = 1.0  # 60 min lang +1 K/h: Fläche 1 K
    x[160:220] = -0.5  # danach 60 min −0,5 K/h: Fläche 0,5 K
    x[600:610] = 2.0  # zu kurz: zählt nicht
    x[800:860] = 0.6  # ohne Rückprall
    wand = np.linspace(18.0, 19.2, 1200)
    rp = sf.rueckprall(x, wand)
    assert len(rp) == 2
    assert rp["positiv"].tolist() == pytest.approx([1.0, 0.6])
    assert rp["negativ"].tolist() == pytest.approx([0.5, 0.0])
    assert rp["verhaeltnis"].tolist() == pytest.approx([0.5, 0.0])
    assert rp["dauer_min"].tolist() == [60, 60] and rp["danach_min"].iloc[0] == 360
    assert rp["wand_aenderung"].iloc[0] == pytest.approx(59 * 1.2 / 1199)
    assert sf.rueckprall(np.zeros(100)).empty
    assert len(stoer_rueckprall_figur(rp.assign(zeit=["a", "b"])).data) == 2


def test_streuung_mit_und_ohne_ereignisse() -> None:
    idx = _index(1)
    reihe = pd.Series(0.0, index=idx)
    reihe.iloc[:144] = 2.0  # ein Zehntel der Zeit ein Leck
    bekannt = pd.Series(False, index=idx)
    bekannt.iloc[:144] = True
    s = sf.streuung(reihe, bekannt)
    assert s["streuung"] > 0.5 and s["streuung_ohne"] == 0.0 and s["minuten_ohne"] == 1296
    assert s["mittel"] == pytest.approx(0.2) and s["mittel_ohne"] == 0.0


def test_aufbereitung_der_seite_und_markierung_im_raster() -> None:
    idx = _index(1)
    alle = pd.DataFrame({"raum": "WZ", "gefiltert": 0.0, "sd_gefiltert": 0.1,
                         "geglaettet": 1.0, "sd_geglaettet": 0.1, "a": 1.0}, index=idx)
    minuten = pd.DataFrame({
        "ventil": 30.0, "soll": 20.0, "kochen": False,
        "heizt": pd.array([False] * len(idx), dtype="boolean")}, index=idx)
    minuten.iloc[600:660, minuten.columns.get_loc("kochen")] = True
    minuten.iloc[100:110, minuten.columns.get_loc("heizt")] = True
    mit, ohne = raum_daten(alle, minuten, False), raum_daten(alle, minuten, True)
    assert mit["werte"].notna().all() and ohne["werte"].isna().sum() == 60
    assert mit["u"][100:110].tolist() == [0.3] * 10 and mit["u"].sum() == pytest.approx(3.0)
    markiert = sf.raster(mit["bekannt"].astype(float)) >= 0.5
    fig = stoer_raster_figur(sf.raster(ohne["werte"]), "", markiert=markiert)
    assert len(fig.data) == 2 and list(fig.data[1].x) == ["10:00", "10:30"]

"""Regelgüte auf kleinen, von Hand gebauten Minutenrastern (synthetisch, ohne Datenbank)."""

import numpy as np
import pandas as pd
import pytest

from heizung_mpc.bewertung import regelguete as rg


def raster(n: int, soll: float = 17.0, fuehler: float = 17.0) -> pd.DataFrame:
    """n Minuten Ruhe: Soll und Fühler konstant, Ventil zu, nichts markiert."""
    index = pd.date_range("2030-01-07 00:00", periods=n, freq="min", tz="Europe/Berlin")
    return pd.DataFrame({
        "fuehler": fuehler, "soll": soll, "ventil": 0.0,
        "heizt": pd.array([False] * n, dtype="boolean"),
        "thermostat_aus": pd.array([False] * n, dtype="boolean"),
        "fenster_offen": pd.array([False] * n, dtype="boolean"),
        "lueften_vermutet": False, "nach_lueften": False, "kochen": False,
        "ausschluss": False, "fuehler_lebt": True, "hausheizung_pause_annahme": False,
    }, index=index)


def heize(df: pd.DataFrame, von: int, stellungen: list[float]) -> None:
    """Ab Minute `von` je Minute eine Öffnung fahren (Thermostat heizt)."""
    for k, wert in enumerate(stellungen):
        df.iloc[von + k, df.columns.get_loc("ventil")] = wert
        df.iloc[von + k, df.columns.get_loc("heizt")] = True


@pytest.fixture()
def aufheizen() -> pd.DataFrame:
    """Soll springt in Minute 60 von 17 auf 20; der Raum steigt alle 10 min um 0,2 K von 18,0
    auf 20,4 (Überschwingen), fällt dann auf 20,0 zurück. Ventil: 40 % für 30 min, dann zu."""
    df = raster(400, soll=17.0, fuehler=18.0)
    df.iloc[60:, df.columns.get_loc("soll")] = 20.0
    heize(df, 60, [40.0] * 30)
    for schritt in range(1, 13):  # 18,2 … 20,4 ab Minute 70, 80, …
        df.iloc[60 + 10 * schritt:, df.columns.get_loc("fuehler")] = round(18.0 + 0.2 * schritt, 1)
    df.iloc[240:, df.columns.get_loc("fuehler")] = 20.2
    df.iloc[300:, df.columns.get_loc("fuehler")] = 20.0
    return df


def test_anheizzeit_spitze_und_bewegungen(aufheizen) -> None:
    a = rg.aufheizen(aufheizen)
    assert len(a) == 1
    z = a.iloc[0]
    assert z.soll == 20.0 and z.sprung == 3.0 and z.rueckstand == pytest.approx(2.0)
    assert z.erreicht and z.anheizzeit_min == 100  # 20,0 wird in Minute 160 gemeldet
    assert z.verzug_min == 0  # das Ventil öffnet in der Minute des Sprungs
    assert z.spitze_ueber_soll == pytest.approx(0.4)
    assert z.bewegungen == 2 and z.nachstellen == 0  # auf und zu
    assert not z.gestoert


def test_haltezeit_beginnt_mit_der_ersten_meldung_am_soll(aufheizen) -> None:
    m = rg.je_minute(aufheizen)
    assert not m["halten"].iloc[:160].any()  # vor dem Sprung lag der Raum über 17: kein Halten
    assert m["halten"].iloc[160:].all()
    k = rg.kennzahlen(aufheizen)
    assert k["halte_min"] == 240
    # am Soll: Minuten 160–169 und 300–399; darüber: 170–299
    assert k["am_soll"] == pytest.approx(110 / 240)
    assert k["ueber"] == pytest.approx(130 / 240) and k["zu_kalt"] == 0.0
    assert k["aufheizen_mit_ueberschwingen"] == 1 and k["aufheizen_sauber"] == 1
    assert k["anheizrate_median"] == pytest.approx(2.0 / (100 / 60))


def test_ueberschwingen_eigen_nur_kurz_nach_dem_heizen(aufheizen) -> None:
    """Das Ventil schließt in Minute 90; die Stunde danach endet vor dem Überschwingen ab
    Minute 170 – die Wärme gilt dann als fremd. Mit längerer Nachwirkung als eigen."""
    k = rg.kennzahlen(aufheizen)
    assert k["ueber_eigen"] == 0.0 and k["ueber_fremd"] == pytest.approx(130 / 240)
    lang = rg.kennzahlen(aufheizen, rg.Regel(nachwirkung_min=120))
    assert lang["ueber_eigen"] == pytest.approx(40 / 240)  # Minuten 170–209


def test_ventil_nachstellen_und_mindest_oeffnung() -> None:
    df = raster(120)
    heize(df, 10, [30.0, 30.0, 25.0, 22.0, 22.0])  # öffnen, zweimal nachstellen, schließen
    heize(df, 60, [8.0, 8.0])  # zweite Heizphase, unter 10 %
    k = rg.kennzahlen(df)
    tage = 120 / 1440
    assert k["bewegungen_je_tag"] == pytest.approx(6 / tage)
    assert k["nachstellen_je_tag"] == pytest.approx(2 / tage)
    assert k["heizphasen_je_tag"] == pytest.approx(2 / tage)
    assert k["bewegungen_je_heizphase"] == pytest.approx(3.0)  # 4 und 2
    assert k["heizphasen_ohne_nachstellen"] == pytest.approx(0.5)
    assert k["heizphasen_unter_mindest"] == pytest.approx(0.5)


def test_oeffnung_ohne_heizen_ist_keine_bewegung() -> None:
    """Der Regler ändert die Öffnung, das Thermostat heizt aber nicht: Der Motor steht."""
    df = raster(60)
    df.iloc[10:20, df.columns.get_loc("ventil")] = 35.0
    assert rg.kennzahlen(df)["bewegungen_je_tag"] == 0.0


def test_luecke_im_ventil_zaehlt_nicht_als_schliessen() -> None:
    df = raster(60)
    heize(df, 10, [30.0] * 20)
    df.iloc[15:18, df.columns.get_loc("heizt")] = pd.NA  # Thermostat nicht erreichbar
    m = rg.je_minute(df)
    assert int(m["bewegung"].sum()) == 2  # öffnen in Minute 10, schließen in Minute 30


def test_pendeln_zaehlt_wechsel_zwischen_zu_kalt_und_ueber() -> None:
    df = raster(300, soll=20.0, fuehler=20.0)
    f = df.columns.get_loc("fuehler")
    df.iloc[30:60, f] = 20.2
    df.iloc[60:90, f] = 20.0  # über das Soll zurück: noch kein Wechsel
    df.iloc[90:120, f] = 19.8  # über → zu kalt: 1
    df.iloc[120:150, f] = 20.2  # zu kalt → über: 2
    k = rg.kennzahlen(df)
    assert k["pendeln_je_h"] == pytest.approx(2 / 5)
    assert k["stufen_je_h"] == pytest.approx(5 / 5)
    assert k["zu_kalt"] == pytest.approx(30 / 300) and k["ueber"] == pytest.approx(60 / 300)


def test_lueften_stoert_den_aufheizvorgang_und_zaehlt_nicht_zum_halten(aufheizen) -> None:
    df = aufheizen.copy()
    df.iloc[100:110, df.columns.get_loc("lueften_vermutet")] = True
    df.iloc[200:230, df.columns.get_loc("nach_lueften")] = True
    assert rg.aufheizen(df).iloc[0].gestoert
    k = rg.kennzahlen(df)
    assert k["aufheizen_gestoert"] == 1 and k["aufheizen_sauber"] == 0
    assert np.isnan(k["anheizzeit_median"])
    assert k["halte_min"] == 240 - 30


def test_rueckkehr_aus_thermostat_aus_ist_kein_aufheizvorgang() -> None:
    """Fenster auf: Thermostat aus, Soll zeigt 7 °C; danach wieder 20 °C. Kein Zeitplan."""
    df = raster(200, soll=20.0, fuehler=20.0)
    df.iloc[50:70, df.columns.get_loc("thermostat_aus")] = True
    df.iloc[50:70, df.columns.get_loc("soll")] = 7.0
    df.iloc[50:70, df.columns.get_loc("fenster_offen")] = True
    df.iloc[50:120, df.columns.get_loc("fuehler")] = 19.0
    assert rg.aufheizen(df).empty


def test_soll_nicht_erreicht_und_zu_kalt_in_der_pause() -> None:
    df = raster(300, soll=16.0, fuehler=16.0)
    df.iloc[100:, df.columns.get_loc("soll")] = 19.0  # der Raum bleibt bei 16,0
    df.iloc[200:, df.columns.get_loc("soll")] = 16.0
    df.iloc[230:, df.columns.get_loc("fuehler")] = 15.6
    df.iloc[230:260, df.columns.get_loc("hausheizung_pause_annahme")] = True
    a = rg.aufheizen(df)
    assert len(a) == 1 and not a.iloc[0].erreicht and np.isnan(a.iloc[0].anheizzeit_min)
    k = rg.kennzahlen(df)
    assert k["aufheizen_nicht_erreicht"] == 1
    assert k["halte_min"] == 200  # Minuten 0–99 und 200–299; im Abschnitt mit 19 nie am Soll
    assert k["zu_kalt"] == pytest.approx(70 / 200)
    assert k["zu_kalt_pause"] == pytest.approx(30 / 200)


def test_je_tag_und_bericht(aufheizen) -> None:
    tage = rg.je_tag(aufheizen)
    assert len(tage) == 1 and tage.iloc[0].bewegungen == 2 and tage.iloc[0].heizphasen == 1
    text = rg.bericht({"WZ": rg.kennzahlen(aufheizen)}, {"WZ": rg.aufheizen(aufheizen)},
                      {"WZ": tage}, aufheizen.index[0], aufheizen.index[-1])
    assert "## Aufheizen" in text and "100 min" in text and "| WZ |" in text


def test_kennzahlen_getrennt_nach_modell_und_blueprint() -> None:
    df = raster(2880, soll=20.0, fuehler=20.0)
    assert rg.nach_regler(df) == {} and rg.nach_regler_je_tag(df).empty  # ohne Markierung
    df["modell_steuert"] = False
    assert rg.nach_regler(df) == {}  # das Modell hat nie gesteuert
    df.iloc[1440:, df.columns.get_loc("modell_steuert")] = True  # zweiter Tag: Modell
    # Blueprint: eine Heizphase mit Nachstellen und Überschwingen, Modell: zwei kurze Pulse
    heize(df, 100, [40.0, 60.0, 60.0])
    df.iloc[110:200, df.columns.get_loc("fuehler")] = 20.4
    heize(df, 1500, [35.0, 35.0])
    heize(df, 1800, [35.0])
    df.iloc[2000:2100, df.columns.get_loc("fuehler")] = 19.8
    k = rg.nach_regler(df)
    assert set(k) == {"Modell", "Blueprint"}
    assert k["Blueprint"]["tage"] == pytest.approx(1.0) and k["Modell"]["tage"] == pytest.approx(1.0)
    assert k["Blueprint"]["heizphasen_je_tag"] == 1 and k["Blueprint"]["nachstellen_je_tag"] == 1
    assert k["Blueprint"]["bewegungen_je_tag"] == 3 and k["Blueprint"]["ueber_eigen"] > 0
    assert k["Blueprint"]["ueber_max_eigen"] == pytest.approx(0.4)
    assert k["Modell"]["heizphasen_je_tag"] == 2 and k["Modell"]["bewegungen_je_tag"] == 4
    assert k["Modell"]["ueber_eigen"] == 0 and k["Modell"]["zu_kalt"] > 0
    assert k["Modell"]["stufen_je_h"] > 0 and k["Blueprint"]["zu_kalt"] == 0
    tage = rg.nach_regler_je_tag(df)
    assert list(tage["regler"]) == ["Modell"] and tage["tag"].iloc[0].day == 8
    text = rg.bericht({}, {}, {}, df.index[0], df.index[-1], regler={"WZ": k},
                      regler_tage={"WZ": tage})
    assert "## Modell-Regler neben Blueprint" in text and "| Blueprint | 24,0 h |" in text
    assert "## Modell-Regler" not in rg.bericht({}, {}, {}, df.index[0], df.index[-1])

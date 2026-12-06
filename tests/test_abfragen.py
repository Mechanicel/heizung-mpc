"""Abfragen für die Oberfläche und Tagesabbildung (synthetische Daten)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from heizung_mpc import abfragen
from heizung_mpc.db import rohwerte
from heizung_mpc.konfig import TZ


def _minuten(tag: str, n: int = 1440) -> pd.DataFrame:
    idx = pd.date_range(f"{tag} 00:00", periods=n, freq="min", tz=TZ)
    df = pd.DataFrame(index=idx)
    for c in rohwerte.ZAHLEN:
        df[c] = np.nan
    df["fuehler_korr"] = 17.0 + 0.2 * (np.arange(n) // 120 % 3)
    df["soll"], df["ventil"], df["aussen"], df["sonne"] = 17.0, 0.0, 1.0, 0.0
    for c in rohwerte.BOOLS:
        df[c] = False
    df["fit_ok"], df["fuehler_lebt"] = True, True
    df["heizt"] = pd.array([False] * n, dtype="boolean")
    df["thermostat_aus"] = pd.array([False] * n, dtype="boolean")
    df["fenster_offen"] = pd.array([False] * n, dtype="boolean")
    df.iloc[600:610, df.columns.get_loc("fenster_offen")] = True
    df.iloc[300:305, df.columns.get_loc("heizt")] = True
    df.iloc[300:305, df.columns.get_loc("ventil")] = 30.0
    for c in rohwerte.TEXTE:
        df[c] = pd.array([None] * n, dtype="string")
    return df


def test_tag_figur() -> None:
    pytest.importorskip("plotly")
    from heizung_mpc.ui.abbildungen import phasen, tag_figur

    df = _minuten("2030-01-01")
    fig = tag_figur(df, "WZ", date(2030, 1, 1))
    namen = [t.name for t in fig.data]
    assert {"Fühler", "Soll", "Ventil %", "Fenster offen"} <= set(namen)
    assert "Kochen" not in namen  # nur Markierungen, die vorkommen
    assert phasen(df.index, df["fenster_offen"]) == [(df.index[600], df.index[610])]


@pytest.mark.db
def test_uebersicht_und_tag(test_engine) -> None:
    df = _minuten("2030-01-01")
    for raum in ("WZ", "KU"):
        rohwerte.schreibe_minuten(test_engine.connect(), raum, df, 0, df.index[0])
    u = abfragen.uebersicht(test_engine)
    assert list(u["raeume"]) == ["WZ", "KU"]
    assert u["raeume"]["WZ"]["temperatur"] == pytest.approx(df["fuehler_korr"].iloc[-1])
    assert u["raeume"]["WZ"]["soll"] == 17.0 and not u["raeume"]["WZ"]["heizt"]
    assert u["export_stand"] is None and u["modelle"] == {}
    assert abfragen.zeitraum_der_daten(test_engine) == (date(2030, 1, 1), date(2030, 1, 1))
    t = abfragen.tag(test_engine, "KU", date(2030, 1, 1))
    assert len(t) == 1440 and t["fenster_offen"].sum() == 10
    assert abfragen.tag(test_engine, "KU", date(2030, 1, 2)).empty
    assert abfragen.letzte_laeufe(test_engine).empty


def test_live_werte() -> None:
    class Ha:
        def get(self, pfad, params=None):
            return [
                {"entity_id": "sensor.temperatursensor_wohnzimmer_temperature", "state": "17.4"},
                {"entity_id": "climate.thermostat_wohnzimmer", "state": "heat",
                 "last_updated": "2030-01-01T10:00:00+00:00",
                 "attributes": {"temperature": 17, "hvac_action": "heating"}},
                {"entity_id": "number.thermostat_wohnzimmer_valve_opening_degree",
                 "state": "unavailable"},
            ]

    w = abfragen.live_werte(Ha())
    assert w["WZ"]["temperatur"] == 17.4 and w["WZ"]["soll"] == 17.0
    assert w["WZ"]["hvac_action"] == "heating" and w["WZ"]["ventil"] is None
    assert w["SZ"]["temperatur"] is None


def test_tagesgang() -> None:
    f = abfragen.tagesgang({"a_c1": 0.2, "a_s1": 0.0, "a_c2": 0.0, "a_s2": 0.0})
    assert f.loc[0.0] == pytest.approx(1.2) and f.loc[12.0] == pytest.approx(0.8)
    assert (abfragen.tagesgang({}) == 1.0).all()  # ohne Tagesgang konstant


def test_verlauf_figur_ohne_new_text() -> None:
    pytest.importorskip("plotly")
    from heizung_mpc.ui.abbildungen import verlauf_figur

    zeilen = [{"raum": r, "zeitraum": t, "situation": s, "n": 20, "Modell ±0,2": 0.7,
               "bleibt ±0,2": 0.5, "Blueprint ±0,2": 0.4}
              for r in ("WZ", "alle") for t in ("2030-01-02", "2030-01-03")
              for s in ("ruhig", "Änderung")]
    fig = verlauf_figur(pd.DataFrame(zeilen))
    texte = [a.text for a in fig.layout.annotations]
    assert "new text" not in texte and texte.count("Ziel 80 %") == 1
    assert {"Wohnzimmer", "alle Räume"} <= {t.name for t in fig.data}


@pytest.mark.db
def test_bewertung_aus_der_datenbank(test_engine) -> None:
    from sqlalchemy import text

    with test_engine.begin() as c:
        mid = c.execute(text(
            "INSERT INTO modelle (raum, stufe, struktur, werte, train_von, train_bis, aktiv) "
            "VALUES ('WZ', 'final', 'LHW', '{}', '2030-01-01 00:00+01', '2030-01-02 00:00+01', "
            "true) RETURNING id")).scalar()
        # (Start, Fehler des Modells) – Testtag 02.01. mit Fehlern 0,1 / 0,1 / 0,3 / 0,1
        for start, fehler in (("2030-01-01 10:00+01", 0.5), ("2030-01-02 10:00+01", 0.1),
                              ("2030-01-02 11:00+01", 0.1), ("2030-01-02 12:00+01", 0.3),
                              ("2030-01-02 13:00+01", 0.1)):
            c.execute(text(
                "INSERT INTO vorhersagen (modell_id, raum, start, horizont, auswahl, wert, "
                "intervall_halb, puls, morgens, nach_lueften, aenderung, blueprint, bleibt, ist) "
                "VALUES (:m, 'WZ', :s, 60, 'realistisch', 17.0 + :f, 0.3, false, false, false, "
                "false, 17.4, 17.5, 17.0)"), {"m": mid, "s": start, "f": fehler})
    v = abfragen.vorhersagen_aktiv(test_engine, "realistisch", 60)
    assert sorted(v["zeitraum"].unique()) == ["2030-01-02", "Training"]
    assert v["ruhig"].all() and not v["Änderung"].any()
    b = abfragen.bewertung(test_engine)
    t = b[(b["raum"] == "WZ") & (b["zeitraum"] == "2030-01-02") & (b["situation"] == "ruhig")]
    assert len(t) == 1 and t["n"].iloc[0] == 4 and t["Modell ±0,2"].iloc[0] == pytest.approx(0.75)
    assert set(b["raum"]) == {"WZ", "alle"} and abfragen.bewertung(test_engine, "bekannt").empty

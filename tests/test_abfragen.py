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

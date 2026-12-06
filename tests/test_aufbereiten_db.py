"""Inkrementelles Aufbereiten in der Datenbank muss dasselbe liefern wie eine vollständige."""

import json

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from heizung_mpc.daten.aufbereitung import bereite_auf
from heizung_mpc.db import rohwerte
from heizung_mpc.db.rohwerte import merge_rohwerte, setze_export_stand

pytestmark = pytest.mark.db

T0 = pd.Timestamp("2030-01-01 00:00", tz="UTC")


def _roh(eid: str, minute: float, state, attrs: dict | None = None) -> dict:
    t = T0 + pd.Timedelta(minutes=minute)
    return {"entity_id": eid, "ts": t, "last_changed": t,
            "wert_num": pd.to_numeric(pd.Series([str(state)]), errors="coerce").iloc[0],
            "wert_text": str(state), "attribute": json.dumps(attrs) if attrs else None,
            "startwert": False}


def _daten(bis_minute: int) -> pd.DataFrame:
    r = "kuche"
    zeilen = [
        _roh(f"number.temperatursensor_{r}_temperature_calibration", 0, 0),
        _roh(f"climate.thermostat_{r}", 0, "heat", {"hvac_action": "idle", "temperature": 17}),
        _roh(f"number.thermostat_{r}_valve_opening_degree", 0, 0),
        _roh("binary_sensor.fenstersensor_kuche_contact", 0, "off"),
        _roh("sensor.aussentemperatur", 0, 2.0),
        _roh(f"input_number.{r}_heizkorper_restwarme", 0, 0),
    ]
    rng = np.random.default_rng(5)
    temp = 17.0
    for m in range(3, bis_minute, 11):
        temp = round(temp + rng.choice([-0.2, 0.2]), 1)
        zeilen.append(_roh(f"sensor.temperatursensor_{r}_temperature", m, temp))
        zeilen.append(_roh(f"sensor.temperatursensor_{r}_last_seen", m,
                           (T0 + pd.Timedelta(minutes=m)).isoformat()))
        if m % 33 == 3:
            zeilen.append(_roh(f"climate.thermostat_{r}", m + 1, "heat",
                               {"hvac_action": "heating", "temperature": 17}))
            zeilen.append(_roh(f"number.thermostat_{r}_valve_opening_degree", m + 1, 30))
            zeilen.append(_roh(f"climate.thermostat_{r}", m + 4, "heat",
                               {"hvac_action": "idle", "temperature": 17}))
            zeilen.append(_roh(f"number.thermostat_{r}_valve_opening_degree", m + 4, 0))
    zeilen.append(_roh("binary_sensor.fenstersensor_kuche_contact", 700, "on"))
    zeilen.append(_roh("binary_sensor.fenstersensor_kuche_contact", 712, "off"))
    zeilen.append(_roh(f"sensor.temperatursensor_{r}_temperature", 720, 16.2))
    df = pd.DataFrame(zeilen)
    df = df[df["ts"] < T0 + pd.Timedelta(minutes=bis_minute)]
    return df.drop_duplicates(["entity_id", "ts"], keep="last")


def _lade(eng, df: pd.DataFrame, stand_minute: int) -> None:
    with eng.begin() as c:
        merge_rohwerte(c, df)
        setze_export_stand(c, sorted(df["entity_id"].unique()),
                           T0 + pd.Timedelta(minutes=stand_minute))


def test_inkrementell_gleich_voll(test_engine) -> None:
    still = lambda s: None
    _lade(test_engine, _daten(600), 600)
    bereite_auf(test_engine, ausgabe=still, aus_dateien=False)  # erste Teilmenge
    _lade(test_engine, _daten(1300), 1300)
    bereite_auf(test_engine, ausgabe=still, aus_dateien=False)  # inkrementell weiter
    inkrementell = rohwerte.lade_minuten(test_engine, "KU")
    with test_engine.connect() as c:
        n_ink = c.execute(text("SELECT count(*) FROM minuten WHERE raum = 'KU'")).scalar()

    bereite_auf(test_engine, voll=True, ausgabe=still, aus_dateien=False)  # alles neu
    voll = rohwerte.lade_minuten(test_engine, "KU")
    assert len(voll) == n_ink and len(voll) > 1200
    pd.testing.assert_frame_equal(inkrementell, voll)
    assert voll["fenster_offen"].fillna(False).any() and voll["heizt"].fillna(False).any()
    assert voll["nach_lueften"].any()  # Nachlauf nach dem Lüften erkannt


def test_ohne_neue_daten_aendert_sich_nichts(test_engine) -> None:
    still = lambda s: None
    _lade(test_engine, _daten(900), 900)
    bereite_auf(test_engine, ausgabe=still, aus_dateien=False)
    a = rohwerte.lade_minuten(test_engine, "WZ")
    bereite_auf(test_engine, ausgabe=still, aus_dateien=False)
    pd.testing.assert_frame_equal(a, rohwerte.lade_minuten(test_engine, "WZ"))

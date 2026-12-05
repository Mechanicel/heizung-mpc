"""Tests der Aufbereitung mit synthetischen Rohdaten."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from heizung_mpc.aufbereitung import (
    auf_raster,
    bereite_raum_auf,
    lade_ausschluesse,
    letzte_aenderung,
    raster,
    zeitraeume_maske,
)
from heizung_mpc.export import TZ
from heizung_mpc.sonne import sonnenhoehe

T0 = pd.Timestamp("2030-01-01 00:00", tz=TZ)


def _zeile(eid: str, minute: float, state, attrs: dict | None = None) -> dict:
    return {
        "entity_id": eid,
        "state": str(state),
        "attributes": json.dumps(attrs) if attrs is not None else None,
        "zeit": (T0 + pd.Timedelta(minutes=minute)).tz_convert("UTC"),
        "startwert": False,
    }


def test_auf_raster_nimmt_letzten_gueltigen_wert() -> None:
    g = raster(T0, T0 + pd.Timedelta(minutes=5))
    s = pd.Series([17.0, np.nan, 17.2], index=[T0, T0 + pd.Timedelta(minutes=1.5),
                                               T0 + pd.Timedelta(minutes=3)])
    r = auf_raster(s, g)
    assert list(r) == [17.0, 17.0, 17.0, 17.2, 17.2, 17.2]


def test_letzte_aenderung_ignoriert_gleiche_werte() -> None:
    g = raster(T0, T0 + pd.Timedelta(minutes=4))
    s = pd.Series([17.0, 17.0, 17.2],
                  index=[T0, T0 + pd.Timedelta(minutes=1), T0 + pd.Timedelta(minutes=3)])
    t = letzte_aenderung(s, g)
    assert t.iloc[2] == T0 and t.iloc[4] == T0 + pd.Timedelta(minutes=3)


def test_lueften_nachlauf() -> None:
    g = raster(T0, T0 + pd.Timedelta(minutes=60))
    an = pd.Series(False, index=g)
    an.iloc[10:15] = True
    m = zeitraeume_maske(g, an, 30)
    assert not m[9] and m[10] and m[44] and not m[46]


def test_raster_ueber_zeitumstellung_ohne_luecke() -> None:
    a = pd.Timestamp("2030-03-31 01:00", tz=TZ)
    g = raster(a, a + pd.Timedelta(hours=3))
    assert len(g) == 181 and (g.to_series().diff().dropna() == pd.Timedelta(minutes=1)).all()


def test_sonnenhoehe_tagundnachtgleiche_greenwich() -> None:
    t = pd.DatetimeIndex([pd.Timestamp("2030-03-20 12:07", tz="UTC"),
                          pd.Timestamp("2030-03-20 00:07", tz="UTC")])
    h = sonnenhoehe(t, 51.477, 0.0)
    assert abs(h[0] - (90 - 51.477)) < 1.0
    assert h[1] < -30


def test_ausschluesse_laden(tmp_path: Path) -> None:
    d = tmp_path / "a.toml"
    d.write_text('[[ausschluss]]\nraeume=["alle"]\nvon=2030-01-01T02:00:00\n'
                 'bis=2030-01-01T03:00:00\ngrund="Test"\n', encoding="utf-8")
    a = lade_ausschluesse(d)
    assert a[0].raeume == ("WZ", "SZ", "KU", "AZ")
    assert a[0].von == pd.Timestamp("2030-01-01 02:00", tz=TZ)


def test_raum_kalibrierung_heizen_ausschluss(tmp_path: Path) -> None:
    r = "kuche"
    roh = pd.DataFrame([
        _zeile(f"sensor.temperatursensor_{r}_temperature", 0, 16.9),
        _zeile(f"number.temperatursensor_{r}_temperature_calibration", 0, -0.1),
        _zeile(f"number.temperatursensor_{r}_temperature_calibration", 30, 0),
        _zeile(f"sensor.temperatursensor_{r}_temperature", 31, 17.0),
        _zeile(f"climate.thermostat_{r}", 0, "heat", {"hvac_action": "idle", "temperature": 17}),
        _zeile(f"climate.thermostat_{r}", 10, "heat",
               {"hvac_action": "heating", "temperature": 17}),
        _zeile(f"input_number.{r}_heizkorper_restwarme", 0, 50),
        _zeile(f"input_number.{r}_nachheiz_faktor", 0, 1.5),
        _zeile("binary_sensor.fenstersensor_kuche_contact", 40, "on"),
        _zeile("binary_sensor.fenstersensor_kuche_contact", 45, "off"),
    ])
    d = tmp_path / "a.toml"
    d.write_text('[[ausschluss]]\nraeume=["KU"]\nvon=2030-01-01T00:50:00\n'
                 'bis=2030-01-01T00:55:00\ngrund="Test"\n', encoding="utf-8")
    g = raster(T0, T0 + pd.Timedelta(minutes=60))
    df = bereite_raum_auf(roh, "KU", g, (51.477, 0.0), lade_ausschluesse(d))
    assert df["fuehler_korr"].iloc[5] == 17.0  # 16,9 gemeldet bei Kalibrierung -0,1
    assert df["fuehler_korr"].iloc[35] == 17.0
    assert not df["heizt"].iloc[5] and df["heizt"].iloc[15]
    assert df["soll"].iloc[15] == 17
    assert abs(df["nachwaerme_erwartet"].iloc[15] - 0.75) < 1e-9
    assert df["stoer_lueften"].iloc[42] and df["stoer_lueften"].iloc[60]
    assert df["ausschluss"].iloc[52] and not df["ausschluss"].iloc[56]
    assert df["ausschluss_grund"].iloc[52] == "Test"
    assert df["fuehler_alter_min"].iloc[40] == 9.0

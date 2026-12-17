"""Tests der Aufbereitung mit synthetischen Rohdaten."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from heizung_mpc.daten.aufbereitung import (
    abfall_ohne_heizen,
    auf_raster,
    bereite_raum_auf,
    lade_ausschluesse,
    letzte_aenderung,
    nachlauf_maske,
    raster,
)
from heizung_mpc.daten.sonne import sonnenhoehe
from heizung_mpc.konfig import TZ

T0 = pd.Timestamp("2030-01-01 00:00", tz=TZ)


def _zeile(eid: str, minute: float, state, attrs: dict | None = None) -> dict:
    return {
        "entity_id": eid,
        "state": str(state),
        "attributes": json.dumps(attrs) if attrs is not None else None,
        "zeit": (T0 + pd.Timedelta(minutes=minute)).tz_convert("UTC"),
        "startwert": False,
    }


def test_auf_raster_luecken_und_einstellungen() -> None:
    g = raster(T0, T0 + pd.Timedelta(minutes=5))
    s = pd.Series([17.0, np.nan, 17.2], index=[T0, T0 + pd.Timedelta(minutes=1.5),
                                               T0 + pd.Timedelta(minutes=3)])
    mess = auf_raster(s, g)  # Messwert: Lücke bis zur nächsten Meldung
    assert mess.iloc[1] == 17.0 and np.isnan(mess.iloc[2]) and mess.iloc[3] == 17.2
    einst = auf_raster(s, g, luecken=False)  # Einstellung: über Lücke weiterführen
    assert list(einst) == [17.0, 17.0, 17.0, 17.2, 17.2, 17.2]


def test_letzte_aenderung_ignoriert_gleiche_werte() -> None:
    g = raster(T0, T0 + pd.Timedelta(minutes=4))
    s = pd.Series([17.0, 17.0, 17.2],
                  index=[T0, T0 + pd.Timedelta(minutes=1), T0 + pd.Timedelta(minutes=3)])
    t = letzte_aenderung(s, g)
    assert t.iloc[2] == T0 and t.iloc[4] == T0 + pd.Timedelta(minutes=3)


def test_nach_lueften_nur_nach_dem_schliessen() -> None:
    g = raster(T0, T0 + pd.Timedelta(minutes=60))
    an = pd.Series(False, index=g)
    an.iloc[10:15] = True
    m = nachlauf_maske(g, an, 30)
    assert not m[9] and not m[12] and m[15] and m[44] and not m[46]


def test_lueften_vermutet() -> None:
    g = raster(T0, T0 + pd.Timedelta(minutes=40))
    f = pd.Series(17.0, index=g)
    f.iloc[20:] = 16.8
    f.iloc[25:] = 16.6  # 0,4 K in 5 min
    heizt = pd.Series(False, index=g)
    m = abfall_ohne_heizen(f, heizt, 0.4, 10)
    assert m[25] and m[16] and not m[10] and not m[36]
    heizt.iloc[22] = True  # Heizen mitten im Abfall
    assert not abfall_ohne_heizen(f, heizt, 0.4, 10)[25]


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
    assert a[0].raeume == ("WZ", "SZ", "KU", "AZ", "BD")
    assert a[0].von == pd.Timestamp("2030-01-01 02:00", tz=TZ)


def test_raum_aufbereitung(tmp_path: Path) -> None:
    r = "kuche"
    fz = f"sensor.temperatursensor_{r}_temperature"
    roh = pd.DataFrame([
        _zeile(fz, 0, 16.9),
        _zeile(f"number.temperatursensor_{r}_temperature_calibration", 0, -0.1),
        _zeile(f"number.temperatursensor_{r}_temperature_calibration", 30, 0),
        _zeile(fz, 33, 17.0),
        _zeile(f"climate.thermostat_{r}", 0, "heat", {"hvac_action": "idle", "temperature": 17}),
        _zeile(f"climate.thermostat_{r}", 10, "heat",
               {"hvac_action": "heating", "temperature": 17}),
        _zeile(f"climate.thermostat_{r}", 20, "unavailable", {}),
        _zeile(f"climate.thermostat_{r}", 22, "heat", {"hvac_action": "idle", "temperature": 17}),
        _zeile(f"climate.thermostat_{r}", 40, "off", {"hvac_action": "heating", "temperature": 7}),
        _zeile(f"climate.thermostat_{r}", 46, "heat", {"hvac_action": "idle", "temperature": 17}),
        _zeile(f"number.thermostat_{r}_valve_opening_degree", 0, 30),
        _zeile(f"number.thermostat_{r}_valve_opening_degree", 20, "unavailable"),
        _zeile(f"number.thermostat_{r}_valve_opening_degree", 22, 0),
        _zeile(f"input_number.{r}_heizkorper_restwarme", 0, 50),
        _zeile(f"input_number.{r}_nachheiz_faktor", 0, 1.5),
        _zeile("binary_sensor.fenstersensor_kuche_contact", 0, "off"),
        _zeile("binary_sensor.fenstersensor_kuche_contact", 40, "on"),
        _zeile("binary_sensor.fenstersensor_kuche_contact", 45, "off"),
    ])
    d = tmp_path / "a.toml"
    d.write_text('[[ausschluss]]\nraeume=["KU"]\nvon=2030-01-01T00:55:00\n'
                 'bis=2030-01-01T00:58:00\ngrund="Test"\n', encoding="utf-8")
    g = raster(T0, T0 + pd.Timedelta(minutes=60))
    df = bereite_raum_auf(roh, "KU", g, (51.477, 0.0), lade_ausschluesse(d))
    # Kalibrierung wirkt erst ab der nächsten Meldung (Minute 33), nicht ab Minute 30
    assert df["fuehler_korr"].iloc[5] == 17.0  # 16,9 gemeldet bei Kalibrierung -0,1
    assert df["fuehler_korr"].iloc[31] == 17.0
    assert df["fuehler_korr"].iloc[35] == 17.0 and df["kalibrierung"].iloc[35] == 0
    # Heizen, unavailable als Lücke, Ventil nicht 0
    assert not df["heizt"].iloc[5] and df["heizt"].iloc[15]
    assert pd.isna(df["heizt"].iloc[21]) and np.isnan(df["ventil"].iloc[21])
    assert df["ventil"].iloc[25] == 0
    # Thermostat aus über hvac_mode; hvac_action=heating im Modus off zählt nicht
    assert df["thermostat_aus"].iloc[42] and not df["heizt"].iloc[42]
    # Fenster offen nicht im Fit, die 30 min danach schon
    assert df["fenster_offen"].iloc[42] and not df["fit_ok"].iloc[42]
    assert df["nach_lueften"].iloc[50] and df["fit_ok"].iloc[50]
    assert not df["fit_ok"].iloc[21]  # Thermostat nicht verfügbar
    assert df["ausschluss"].iloc[56] and not df["fit_ok"].iloc[56]
    assert abs(df["nachwaerme_erwartet"].iloc[15] - 0.75) < 1e-9
    assert df["fuehler_alter_min"].iloc[40] == 7.0


def test_abfall_mit_erholung_nur_nach_lueften() -> None:
    from heizung_mpc.daten.aufbereitung import abfall_mit_erholung

    g = raster(T0, T0 + pd.Timedelta(minutes=80))
    heizt = pd.Series(False, index=g)
    # Lüften: 0,4 K Abfall, danach ohne Heizen wieder +0,2 K
    lueften = pd.Series(17.0, index=g)
    lueften.iloc[20:] = 16.8
    lueften.iloc[25:] = 16.6
    lueften.iloc[40:] = 16.8
    m = abfall_mit_erholung(lueften, heizt, 0.4, 10, 0.2, 30)
    assert m[25] and m[16] and not m[40]
    # nächtliches Abkühlen: gleicher Abfall, aber keine Erholung
    nacht = pd.Series(17.0, index=g)
    nacht.iloc[20:] = 16.8
    nacht.iloc[25:] = 16.6
    nacht.iloc[50:] = 16.4
    assert not abfall_mit_erholung(nacht, heizt, 0.4, 10, 0.2, 30).any()
    # Erholung nur durch Heizen zählt nicht
    heizt.iloc[30:] = True
    assert not abfall_mit_erholung(lueften, heizt, 0.4, 10, 0.2, 30).any()


def test_lebenszeichen_statt_fuehleralter() -> None:
    r = "schlafzimmer"
    fz = f"sensor.temperatursensor_{r}_temperature"
    ls = f"sensor.temperatursensor_{r}_last_seen"

    def gesehen(minute: float) -> dict:
        t = (T0 + pd.Timedelta(minutes=minute)).tz_convert("UTC").isoformat()
        return _zeile(ls, minute, t)

    roh = pd.DataFrame([
        _zeile(fz, 0, 17.0),  # danach 5 h keine neue Temperatur: stabil, gültig
        *[gesehen(m) for m in range(0, 121, 20)],  # Lebenszeichen bis Minute 120
        gesehen(300),  # dann 180 min Funkstille
        _zeile(f"climate.thermostat_{r}", 0, "heat", {"hvac_action": "idle", "temperature": 17}),
        _zeile(f"number.thermostat_{r}_valve_opening_degree", 0, 0),
    ])
    g = raster(T0, T0 + pd.Timedelta(minutes=320))
    df = bereite_raum_auf(roh, "SZ", g, None, [])
    assert df["fit_ok"].iloc[200 - 90] and df["fuehler_alter_min"].iloc[110] == 110
    assert not df["fit_ok"].iloc[250]  # > 90 min ohne Lebenszeichen
    assert df["fit_ok"].iloc[310]

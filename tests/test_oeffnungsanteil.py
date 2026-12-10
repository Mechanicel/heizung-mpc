"""Öffnungsanteil je Minute: sekundengenaue Pulse im Minutenraster und im Modell (synthetische
Daten, ohne Datenbank)."""

import json

import numpy as np
import pandas as pd
import pytest

from heizung_mpc.daten import aufbereitung as ab
from heizung_mpc.daten.ventil import offen_je_minute, puls_je_minute
from heizung_mpc.konfig import TZ
from heizung_mpc.modell import raummodell as rm
from heizung_mpc.modell.raumdaten import ventil_eingang
from heizung_mpc.modell.schaetzung import Modell

T0 = pd.Timestamp("2030-01-01 00:00", tz=TZ)  # nach dem Stichtag: Öffnungsanteil gilt


def test_offen_je_minute_rundet_nicht_und_verliert_keinen_puls() -> None:
    gitter = 60.0 * np.arange(6)
    # 40 s innerhalb der Minute 1; 150 s ab Sekunde 192 (Minuten 3, 4 und 5) mit 35 %
    zeit = np.array([0.0, 72.0, 112.0, 192.0, 342.0])
    stellung = np.array([0.0, 50.0, 0.0, 35.0, 0.0])
    anteil, offen = offen_je_minute(zeit, stellung, gitter)
    assert anteil == pytest.approx([0.0, 40 / 60, 0.0, 48 / 60, 1.0, 42 / 60])
    assert offen == pytest.approx([0.0, 50.0, 0.0, 35.0, 35.0, 35.0])
    assert 60 * anteil.sum() == pytest.approx(40 + 150)  # jede Sekunde zählt genau einmal


def test_offen_je_minute_nachstellen_luecken_und_datenende() -> None:
    gitter = 60.0 * np.arange(5)
    # Minute 0: 30 s mit 20 %, dann 30 s mit 40 % (Nachstellen): Mittel 30 %
    # Minute 2: Zustand unbekannt ab Sekunde 130; Minute 3: wieder bekannt ab Sekunde 200
    zeit = np.array([0.0, 30.0, 60.0, 130.0, 200.0])
    stellung = np.array([20.0, 40.0, 0.0, np.nan, 25.0])
    anteil, offen = offen_je_minute(zeit, stellung, gitter, ende_s=250.0)
    assert anteil[0] == pytest.approx(1.0) and offen[0] == pytest.approx(30.0)
    assert anteil[1] == 0.0 and offen[1] == 0.0
    assert np.isnan(anteil[2]) and np.isnan(offen[2])  # zeitweise unbekannt
    assert np.isnan(anteil[3])  # bis Sekunde 200 unbekannt
    # letzte Minute läuft noch: offen von Sekunde 240 bis zum Datenende 250, der Rest zählt
    # bis zum nächsten Lauf als zu
    assert anteil[4] == pytest.approx(10 / 60) and offen[4] == pytest.approx(25.0)
    # vor der ersten Meldung ist nichts bekannt; ohne Meldungen alles unbekannt
    spaet, _ = offen_je_minute(np.array([90.0]), np.array([0.0]), gitter)
    assert np.isnan(spaet[0]) and np.isnan(spaet[1]) and spaet[2] == 0.0
    assert np.isnan(offen_je_minute(np.array([]), np.array([]), gitter)[0]).all()


def test_puls_je_minute_ist_dieselbe_rechnung() -> None:
    assert puls_je_minute(0.0, 120.0) == pytest.approx([1.0, 1.0])
    assert puls_je_minute(12.0, 40.0) == pytest.approx([40 / 60])  # innerhalb einer Minute
    assert puls_je_minute(12.0, 230.0) == pytest.approx([48 / 60, 1.0, 1.0, 1.0, 2 / 60])
    assert puls_je_minute(75.0, 30.0) == pytest.approx([0.0, 0.5])
    assert puls_je_minute(10.0, 0.0) == pytest.approx([0.0])
    # wie das Raster: derselbe Puls als Meldungen ergibt dieselben Anteile
    anteil, _ = offen_je_minute(np.array([0.0, 12.0, 242.0]), np.array([0.0, 35.0, 0.0]),
                                60.0 * np.arange(5))
    assert anteil == pytest.approx(puls_je_minute(12.0, 230.0))


def _zeile(eid: str, sekunde: float, state, attrs: dict | None = None,
           beginn: pd.Timestamp = T0) -> dict:
    return {"entity_id": eid, "state": str(state),
            "attributes": json.dumps(attrs) if attrs is not None else None,
            "zeit": (beginn + pd.Timedelta(seconds=sekunde)).tz_convert("UTC"),
            "startwert": False}


def _puls_meldungen(r: str, t: float, oeffnung: int, dauer: float,
                    beginn: pd.Timestamp = T0) -> list[dict]:
    """Die Meldungen eines Pulses, wie Home Assistant sie liefert: Öffnung gesetzt, Heizen
    3 s später gemeldet, nach der Dauer Öffnung 0, Heizen endet 3 s danach."""
    klima = f"climate.thermostat_{r}"
    ventil = f"number.thermostat_{r}_valve_opening_degree"
    heizt = {"hvac_action": "heating", "temperature": 20}
    ruht = {"hvac_action": "idle", "temperature": 20}
    return [_zeile(ventil, t, oeffnung, beginn=beginn),
            _zeile(klima, t + 3, "heat", heizt, beginn),
            _zeile(ventil, t + dauer, 0, beginn=beginn),
            _zeile(klima, t + dauer + 3, "heat", ruht, beginn)]


def _roh(r: str, pulse: list[tuple[float, int, float]], beginn: pd.Timestamp = T0
         ) -> pd.DataFrame:
    return pd.DataFrame([
        _zeile(f"sensor.temperatursensor_{r}_temperature", 0, 19.0, beginn=beginn),
        _zeile(f"climate.thermostat_{r}", 0, "heat", {"hvac_action": "idle", "temperature": 20},
               beginn),
        _zeile(f"number.thermostat_{r}_valve_opening_degree", 0, 0, beginn=beginn),
        *[z for t, o, dauer in pulse for z in _puls_meldungen(r, t, o, dauer, beginn)]])


def test_raster_zeigt_auch_den_puls_innerhalb_einer_minute() -> None:
    r = "wohnzimmer"
    # 12 s nach der vollen Minute 5 ausgelöst, 45 s offen; Minute 10: 230 s
    roh = _roh(r, [(5 * 60 + 12, 35, 45), (10 * 60 + 12, 50, 230)])
    gitter = ab.raster(T0, T0 + pd.Timedelta(minutes=20))
    df = ab.bereite_raum_auf(roh, "WZ", gitter, None, [],
                             daten_ende=T0 + pd.Timedelta(minutes=20, seconds=30))
    # der Zustand zum Minutenbeginn kennt den ersten Puls nicht …
    assert not df["heizt"].iloc[4:8].fillna(False).any()
    # … der Öffnungsanteil schon: offen von der Meldung „heizt“ (3 s) bis zum Schließen
    assert df["offen_anteil"].iloc[5] == pytest.approx(42 / 60, abs=1e-4)
    assert df["offen_ventil"].iloc[5] == 35.0 and df["offen_anteil"].iloc[4] == 0.0
    zweiter = df["offen_anteil"].iloc[10:15]
    assert 60 * zweiter.sum() == pytest.approx(227.0, abs=0.01)
    assert zweiter.tolist() == pytest.approx([45 / 60, 1.0, 1.0, 1.0, 2 / 60], abs=1e-4)
    assert (df["offen_ventil"].iloc[10:15] == 50.0).all()
    # Eingang des Modells: Öffnung und Anteil, auch für den Puls innerhalb einer Minute
    u, anteil = ventil_eingang(df)
    assert u[5] == 0.35 and anteil[5] == pytest.approx(0.7) and u[4] == 0.0 == anteil[4]
    assert u[10:15].tolist() == [0.5] * 5 and 60 * anteil.sum() == pytest.approx(269.0, abs=0.02)


def test_vor_dem_stichtag_bleibt_der_zustand_zum_minutenbeginn() -> None:
    frueh = ab.GENAU_AB - pd.Timedelta(minutes=10)
    roh = _roh("wohnzimmer", [(2 * 60 + 12, 35, 100), (12 * 60 + 12, 35, 100)], beginn=frueh)
    gitter = ab.raster(frueh, frueh + pd.Timedelta(minutes=20))
    df = ab.bereite_raum_auf(roh, "WZ", gitter, None, [])
    assert df["offen_anteil"].iloc[:10].isna().all()  # vor dem Stichtag leer
    assert df["offen_anteil"].iloc[10:].notna().all()
    u, anteil = ventil_eingang(df)
    # davor: Öffnung für die ganze Minute, wenn das Thermostat zum Minutenbeginn heizt
    assert u[3] == 0.35 and anteil[3] == 1.0 and u[2] == 0.0
    # danach sekundengenau: 45 s in der Minute 12, 52 s in der Minute 13
    assert anteil[12] == pytest.approx(45 / 60, abs=1e-4)
    assert anteil[13] == pytest.approx(52 / 60, abs=1e-4)
    # ohne die Spalten (eingefrorener Datenstand von früher) gibt es keinen Anteil
    assert ventil_eingang(df.drop(columns=["offen_anteil", "offen_ventil"]))[1] is None
    assert ventil_eingang(df.assign(offen_anteil=np.nan))[1] is None


def test_unbekannter_zustand_ist_kein_geschlossenes_ventil() -> None:
    r = "wohnzimmer"
    roh = pd.concat([_roh(r, []), pd.DataFrame([
        _zeile(f"climate.thermostat_{r}", 130, "unavailable"),
        _zeile(f"climate.thermostat_{r}", 250, "heat", {"hvac_action": "idle"})])])
    gitter = ab.raster(T0, T0 + pd.Timedelta(minutes=6))
    s = ab.stellung_verlauf(roh, "WZ")
    assert s.iloc[0] == 0.0 and np.isnan(s.loc[T0 + pd.Timedelta(seconds=130)])
    anteil, _ = ab.oeffnungsanteil(roh, "WZ", gitter)
    assert anteil[:2].tolist() == [0.0, 0.0] and np.isnan(anteil[2:5]).all() and anteil[5] == 0.0


def test_modell_rechnet_die_angebrochene_minute_wie_den_halben_durchfluss() -> None:
    """Zwei halbe Minuten nacheinander wirken im Modell wie eine ganze (bei gleichem
    Durchfluss je Minute halbiert), nicht wie zwei Minuten mit halber Öffnung."""
    w = rm.startwerte() | {"gamma": 0.4, "u0": 0.1}
    m = Modell(rm.STRUKTUREN["LH"], w)
    assert rm.anteilig(np.array([0.5]), 1.0, 0.4)[0] == 0.5
    halb = m.wirksam(np.array([0.5, 0.5]), 0.1, np.array([0.5, 0.5]))
    voll = m.wirksam(np.array([0.5]), 0.1)
    assert (halb ** 0.4).sum() == pytest.approx(float(voll[0] ** 0.4))
    assert halb[0] < 0.5 * voll[0]  # die halbe Öffnung ließe bei γ < 1 mehr durch

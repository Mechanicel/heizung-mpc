"""Raumeigene Fensterkontakte aus der privaten Konfiguration (synthetische Daten)."""

import json

import pandas as pd
import pytest

from heizung_mpc import entitaeten
from heizung_mpc.daten.aufbereitung import fenster_verlauf, raster, steuert_verlauf
from heizung_mpc.konfig import TZ

T0 = pd.Timestamp("2030-01-01 00:00", tz=TZ)
A, B = "binary_sensor.fenster_wz_links_contact", "binary_sensor.fenster_wz_rechts_contact"
GEMEINSAM = entitaeten.FENSTER["WZ"]


def _zeile(eid: str, minute: float, state) -> dict:
    return {"entity_id": eid, "state": str(state), "attributes": None,
            "zeit": (T0 + pd.Timedelta(minutes=minute)).tz_convert("UTC"), "startwert": False}


def test_datei_wird_gelesen_und_geprueft(tmp_path) -> None:
    assert entitaeten.eigene_fensterkontakte(tmp_path / "fehlt.toml") == {}
    datei = tmp_path / "fenster.toml"
    datei.write_text(f'[WZ]\nkontakte = ["{A}", "{B}", "{A}"]\n[AZ]\nkontakte = []\n',
                     encoding="utf-8")
    assert entitaeten.eigene_fensterkontakte(datei) == {"WZ": (A, B)}
    datei.write_text('[Bad]\nkontakte = ["binary_sensor.x"]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Unbekannter Raum"):
        entitaeten.eigene_fensterkontakte(datei)
    datei.write_text('[WZ]\nkontakte = ["sensor.fenster_wz_temperatur"]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="nur binary_sensor"):
        entitaeten.eigene_fensterkontakte(datei)


def test_eigene_kontakte_werden_abgefragt_und_dem_raum_zugeordnet(monkeypatch) -> None:
    from heizung_mpc.db import rohwerte

    vorher = entitaeten.alle_entitaeten()
    assert entitaeten.raeume_mit_kontakt() == ("SZ", "KU", "BD")
    eigene = lambda datei=None: {"WZ": (A, B)}
    monkeypatch.setattr(entitaeten, "eigene_fensterkontakte", eigene)
    monkeypatch.setattr(rohwerte, "eigene_fensterkontakte", eigene)
    alle = entitaeten.alle_entitaeten()
    assert set(alle) - set(vorher) == {A, B} and len(alle) == len(set(alle))
    in_gruppen = {e for g in entitaeten.abfrage_gruppen() for e in g.entitaeten}
    assert in_gruppen == set(alle)
    assert entitaeten.raeume_mit_kontakt() == ("WZ", "SZ", "KU", "BD")
    katalog = rohwerte.entitaeten_katalog().set_index("entity_id")
    assert katalog.loc[A, "raum"] == "WZ" and katalog.loc[A, "rolle"] == "fenster"


def test_fenster_gilt_als_offen_wenn_ein_kontakt_offen_ist() -> None:
    g = raster(T0, T0 + pd.Timedelta(minutes=120))
    roh = pd.DataFrame([
        _zeile(GEMEINSAM, 0, "off"), _zeile(GEMEINSAM, 10, "on"), _zeile(GEMEINSAM, 15, "off"),
        _zeile(GEMEINSAM, 70, "on"), _zeile(GEMEINSAM, 75, "off"),
        # eigene Kontakte melden ab Minute 40 bzw. 42
        _zeile(A, 40, "off"), _zeile(B, 42, "off"),
        _zeile(A, 50, "on"), _zeile(A, 55, "off"),
        _zeile(B, 60, "on"), _zeile(A, 62, "on"), _zeile(B, 64, "off"), _zeile(A, 66, "off"),
        _zeile(B, 90, "unavailable"), _zeile(A, 95, "on"), _zeile(A, 97, "off"),
        _zeile(B, 110, "off"),
    ])
    ohne = fenster_verlauf(roh, "WZ", g, eigene=())
    assert ohne.iloc[12] and not ohne.iloc[20] and ohne.iloc[72]
    f = fenster_verlauf(roh, "WZ", g, eigene=(A, B))
    # vor der ersten Meldung der eigenen Kontakte gilt der bisherige Eingang
    assert f.iloc[12] and not f.iloc[20]
    # danach nicht mehr: „alle Fenster offen“ bei Minute 72 zählt nicht
    assert not f.iloc[72]
    # zwischen der ersten Meldung des einen und des anderen Kontakts: unbekannt
    assert pd.isna(f.iloc[41]) and not f.iloc[43]
    # offen, wenn mindestens einer offen ist
    assert f.iloc[52] and not f.iloc[57] and f.iloc[61] and f.iloc[63] and f.iloc[65]
    assert not f.iloc[67]
    # ein Kontakt fehlt: „zu“ ist dann unbekannt, „offen“ bleibt sicher
    assert pd.isna(f.iloc[92]) and f.iloc[96] and pd.isna(f.iloc[100]) and not f.iloc[112]
    assert str(f.dtype) == "boolean" and len(f) == len(g)
    assert json.dumps(sorted(set(roh["entity_id"]))).count("binary_sensor") == 3


def test_markierung_wer_gesteuert_hat(tmp_path) -> None:
    schalter = "input_boolean.beispiel_steuert_wohnzimmer"
    g = raster(T0, T0 + pd.Timedelta(minutes=120))
    roh = pd.DataFrame([
        _zeile(schalter, 30, "off"), _zeile(schalter, 40, "on"), _zeile(schalter, 70, "off"),
        _zeile(schalter, 80, "on"), _zeile(schalter, 90, "unavailable"),
        _zeile(schalter, 100, "on")])
    s = steuert_verlauf(roh, "WZ", g, schalter=schalter)
    assert s.dtype == bool and not s.iloc[:40].any()  # vor der ersten Meldung: Blueprint
    assert s.iloc[45] and not s.iloc[75] and s.iloc[85] and s.iloc[105]
    assert not s.iloc[95]  # unbekannt zählt als Blueprint
    assert not steuert_verlauf(roh.iloc[:0], "WZ", g, schalter=schalter).any()
    # Namen aus der privaten Konfiguration; ohne Datei gibt es keine Markierung
    assert entitaeten.regler_schalter(tmp_path / "fehlt.toml") == {}
    datei = tmp_path / "regler.toml"
    datei.write_text('schalter = "input_boolean.beispiel_steuert_{raum}"\n', encoding="utf-8")
    assert entitaeten.regler_schalter(datei)["WZ"] == schalter
    datei.write_text('schalter = "switch.irgendwas_{raum}"\n', encoding="utf-8")
    assert entitaeten.regler_schalter(datei) == {}

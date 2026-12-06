"""Import des Parquet-Archivs (synthetische Daten, Wegwerf-Datenbank)."""

import json
from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import text

from heizung_mpc.daten.archiv import importiere_parquet, pruefe_import
from heizung_mpc.db.rohwerte import entitaeten_katalog, roh_aus_parquet


def _tag(ordner: Path, tag: str, start: str, ende: str, zeilen: list[dict]) -> None:
    d = ordner / tag
    d.mkdir(parents=True)
    pd.DataFrame(zeilen, columns=["entity_id", "state", "last_changed", "last_updated",
                                  "attributes"]).astype("string").to_parquet(
        d / "zustaende.parquet", index=False)
    (d / "meta.json").write_text(json.dumps({"tag": tag, "start_utc": start, "ende_utc": ende}),
                                 encoding="utf-8")


def _archiv(tmp_path: Path) -> Path:
    fz = "sensor.temperatursensor_wohnzimmer_temperature"
    kl = "climate.thermostat_wohnzimmer"
    _tag(tmp_path, "2030-01-01", "2029-12-31T23:00:00+00:00", "2030-01-01T23:00:00+00:00", [
        {"entity_id": fz, "state": "17.0", "last_changed": "2029-12-31T23:00:00+00:00",
         "last_updated": "2029-12-31T23:00:00+00:00", "attributes": None},
        {"entity_id": fz, "state": "17.2", "last_changed": "2030-01-01T05:00:00+00:00",
         "last_updated": "2030-01-01T05:00:00+00:00", "attributes": None},
        {"entity_id": fz, "state": "unavailable", "last_changed": "2030-01-01T06:00:00+00:00",
         "last_updated": "2030-01-01T06:00:00+00:00", "attributes": None},
        {"entity_id": kl, "state": "heat", "last_changed": "2030-01-01T04:00:00+00:00",
         "last_updated": "2030-01-01T07:00:00+00:00",
         "attributes": json.dumps({"hvac_action": "heating", "temperature": 17})},
    ])
    _tag(tmp_path, "2030-01-02", "2030-01-01T23:00:00+00:00", "2030-01-02T23:00:00+00:00", [
        {"entity_id": fz, "state": "17.4", "last_changed": "2030-01-01T23:00:00+00:00",
         "last_updated": "2030-01-01T23:00:00+00:00", "attributes": None},
    ])
    return tmp_path


def test_umwandlung() -> None:
    df = pd.DataFrame({"entity_id": ["a.b", "a.b"], "state": ["17.5", "unavailable"],
                       "last_changed": ["2030-01-01T00:00:00+00:00"] * 2,
                       "last_updated": ["2030-01-01T00:00:00+00:00",
                                        "2030-01-01T01:00:00+00:00"],
                       "attributes": [None, None]})
    r = roh_aus_parquet(df, pd.Timestamp("2030-01-01T00:00:00+00:00"))
    assert list(r["wert_num"].isna()) == [False, True]
    assert list(r["startwert"]) == [True, False]


def test_katalog_rollen() -> None:
    k = entitaeten_katalog().set_index("entity_id")
    assert k.loc["sensor.temperatursensor_kuche_temperature", "rolle"] == "fuehler"
    assert k.loc["sensor.temperatursensor_kuche_temperature", "raum"] == "KU"
    assert k.loc["number.thermostat_wohnzimmer_valve_opening_degree", "rolle"] == "ventil"
    assert k.loc["climate.thermostat_arbeitszimmer", "raum"] == "AZ"
    assert pd.isna(k.loc["sensor.aussentemperatur", "raum"])


@pytest.mark.db
def test_import_idempotent_und_geprueft(test_engine, tmp_path: Path) -> None:
    raw = _archiv(tmp_path)
    erg1 = importiere_parquet(test_engine, raw, ausgabe=lambda s: None)
    erg2 = importiere_parquet(test_engine, raw, ausgabe=lambda s: None)
    assert erg1["neu"] == 5 and erg2["neu"] == 0
    assert pruefe_import(test_engine, raw).empty
    with test_engine.connect() as c:
        attr = c.execute(text("SELECT attribute->>'hvac_action' FROM rohwerte "
                              "WHERE entity_id = 'climate.thermostat_wohnzimmer'")).scalar()
        stand = c.execute(text("SELECT count(*) FROM export_stand")).scalar()
        laeufe = c.execute(text("SELECT count(*) FROM laeufe WHERE status = 'ok'")).scalar()
    assert attr == "heating" and stand > 0 and laeufe == 2

"""DB-Tests gegen eine eigene Wegwerf-Datenbank (siehe conftest.py)."""

import pandas as pd
import pytest
from sqlalchemy import inspect, text

from heizung_mpc import db

pytestmark = pytest.mark.db


def test_schema_vollstaendig(test_engine) -> None:
    tabellen = set(inspect(test_engine).get_table_names())
    assert {"rohwerte", "entitaeten", "export_stand", "minuten", "modelle", "vorhersagen",
            "bewertungen", "laeufe", "einstellungen", "alembic_version"} <= tabellen


def test_lauf_protokoll_und_sperre(test_engine) -> None:
    with db.lauf(test_engine, "test"), pytest.raises(db.LaeuftSchon, match="läuft schon"),            db.lauf(test_engine, "zweiter"):  # zweiter Lauf gleichzeitig → „läuft schon“
        pass
    with test_engine.connect() as c:
        zeilen = c.execute(text("SELECT art, status FROM laeufe ORDER BY id")).all()
    assert ("test", "ok") in [tuple(z) for z in zeilen]


def test_lauf_fehler_wird_protokolliert(test_engine) -> None:
    with pytest.raises(ValueError), db.lauf(test_engine, "kaputt"):
        raise ValueError("absichtlich")
    with test_engine.connect() as c:
        z = c.execute(text("SELECT status, meldung FROM laeufe WHERE art = 'kaputt'")).one()
    assert z.status == "fehler" and "absichtlich" in z.meldung


def test_copy_und_merge_idempotent(test_engine) -> None:
    df = pd.DataFrame({
        "entity_id": ["sensor.x", "sensor.x"],
        "ts": pd.to_datetime(["2030-01-01 10:00:00+00:00", "2030-01-01 10:05:00+00:00"]),
        "wert_num": [17.0, None], "wert_text": ["17.0", "unavailable"],
    })
    for _ in range(2):
        with test_engine.begin() as c:
            c.execute(text("CREATE TEMP TABLE st (LIKE rohwerte INCLUDING DEFAULTS) "
                           "ON COMMIT DROP"))
            db.kopiere(c, "st", df)
            c.execute(text("INSERT INTO rohwerte SELECT * FROM st ON CONFLICT DO NOTHING"))
    with test_engine.connect() as c:
        n = c.execute(text("SELECT count(*) FROM rohwerte")).scalar()
        leer = c.execute(text("SELECT wert_num FROM rohwerte WHERE wert_text = "
                              "'unavailable'")).scalar()
    assert n == 2 and leer is None


def test_einstellungen(test_engine) -> None:
    with test_engine.begin() as c:
        db.setze_einstellung(c, "x", {"a": 1})
        db.setze_einstellung(c, "x", {"a": 2})
        assert db.einstellung(c, "x") == {"a": 2}

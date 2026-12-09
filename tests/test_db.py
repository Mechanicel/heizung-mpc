"""DB-Tests gegen eine eigene Wegwerf-Datenbank (siehe conftest.py)."""

import pandas as pd
import pytest
from sqlalchemy import inspect, text

from heizung_mpc import db

pytestmark = pytest.mark.db


def test_schema_vollstaendig(test_engine) -> None:
    tabellen = set(inspect(test_engine).get_table_names())
    assert {"rohwerte", "entitaeten", "export_stand", "minuten", "modelle", "vorhersagen",
            "bewertungen", "laeufe", "einstellungen", "stoerfaktor",
            "alembic_version"} <= tabellen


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


def test_verwaister_lauf_wird_abgeschlossen(test_engine) -> None:
    """Ein hart beendeter Prozess lässt seinen Eintrag auf „läuft“ stehen; der nächste Lauf
    schließt ihn ab und behält die letzte Zwischenmeldung."""
    with test_engine.begin() as c:
        c.execute(text("INSERT INTO laeufe (art, start, status, meldung) "
                       "VALUES ('verwaist', now(), 'läuft', 'Raum 2 von 4')"))
    with db.lauf(test_engine, "danach"), test_engine.connect() as c:
        z = c.execute(text("SELECT status, ende, meldung FROM laeufe "
                           "WHERE art = 'verwaist'")).one()
        eigener = c.execute(text("SELECT status FROM laeufe WHERE art = 'danach'")).scalar()
    assert z.status == "fehler" and z.ende is not None
    assert "abgebrochen" in z.meldung and "Raum 2 von 4" in z.meldung
    assert eigener == "läuft"  # der eigene, laufende Eintrag bleibt unberührt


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


def test_neues_endmodell_ist_versuch_bis_zur_aktivierung(test_engine) -> None:
    from heizung_mpc.db import modelle as dbm

    train = (pd.Timestamp("2026-11-28", tz="UTC"), pd.Timestamp("2026-12-06", tz="UTC"))
    with db.lauf(test_engine, "modellbau", {}) as lauf:
        erstes = dbm.speichere_final(lauf.conn, lauf.id, "WZ", "LHW", {"a": 1.0}, {}, {}, train)
        zweites = dbm.speichere_final(lauf.conn, lauf.id, "WZ", "LHW", {"a": 2.0}, {}, {}, train,
                                      versuch="Test")
    assert dbm.lade_final(test_engine, "WZ")["id"] == erstes  # erstes Modell: sofort aktiv
    v = dbm.lade_final(test_engine, "WZ", versuch=True)
    assert v["id"] == zweites and v["zusatz"]["versuch"] == "Test"  # zweites: nur Versuch
    dbm.aktiviere(test_engine, zweites)
    assert dbm.lade_final(test_engine, "WZ")["id"] == zweites
    assert "versuch" not in dbm.lade_final(test_engine, "WZ")["zusatz"]
    assert dbm.lade_final(test_engine, "WZ", versuch=True) is None


def test_stoerfaktor_mehrere_varianten(test_engine) -> None:
    """Zwei Varianten nebeneinander: Ablegen ersetzt nur die eigene Variante."""
    from heizung_mpc import stoerfaktor as sf

    idx = pd.date_range("2030-01-07", periods=3, freq="min", tz="Europe/Berlin")

    def reihe(wert: float) -> dict[str, pd.DataFrame]:
        return {"WZ": pd.DataFrame({s: wert for s in sf.SPALTEN}, index=idx)}

    assert not sf.vorhanden(test_engine)
    sf.speichere(test_engine, "C2", reihe(1.0), {"aufbauend_auf": "B2"})
    sf.speichere(test_engine, "Detektor", reihe(2.0), {"detektor": True})
    sf.speichere(test_engine, "C2", reihe(3.0), {"aufbauend_auf": "B2"}, standard=False)
    assert sf.vorhanden(test_engine)
    assert sf.varianten(test_engine) == ["Detektor", "C2"]  # Standard zuerst
    assert sf.lade(test_engine)["geglaettet"].tolist() == [2.0, 2.0, 2.0]
    assert sf.lade(test_engine, variante="C2")["geglaettet"].tolist() == [3.0, 3.0, 3.0]
    assert sf.meta(test_engine)["detektor"] is True
    assert sf.meta(test_engine, "C2")["aufbauend_auf"] == "B2"


def test_nachtraining_und_bewertung_haben_eine_eigene_sperre(test_engine) -> None:
    assert db.sperre_fuer("nachtraining") == db.sperre_fuer("bewerten") == "auswertung"
    assert db.sperre_fuer("export") == db.sperre_fuer("aufbereiten") == "datenlauf"
    with db.lauf(test_engine, "nachtraining"):
        # Abruf und Aufbereitung laufen trotzdem – und schließen das Nachtraining nicht ab
        with db.lauf(test_engine, "export"):
            pass
        with db.lauf(test_engine, "aufbereiten"):
            pass
        with test_engine.connect() as c:
            status = c.execute(text("SELECT status FROM laeufe WHERE art = 'nachtraining'"
                                    )).scalar()
        assert status == "läuft"
        # zwei Auswertungen zugleich gibt es nicht
        with pytest.raises(db.LaeuftSchon, match="nachtraining"), db.lauf(test_engine,
                                                                         "bewerten"):
            pass
    with db.lauf(test_engine, "export"), db.lauf(test_engine, "bewerten"):
        pass  # umgekehrt genauso: Die Bewertung wartet nicht auf den Abruf
    with test_engine.connect() as c:
        zeilen = {tuple(z) for z in c.execute(text("SELECT art, status FROM laeufe")).all()}
    assert ("nachtraining", "ok") in zeilen and ("bewerten", "ok") in zeilen
    assert ("bewerten", "fehler") not in zeilen  # der abgewiesene Start hat nie begonnen


def test_lauf_wartet_begrenzt_auf_die_sperre(test_engine) -> None:
    import threading
    import time

    haelt = threading.Event()

    def halte() -> None:
        with db.lauf(test_engine, "import"):
            haelt.set()
            time.sleep(1.5)

    faden = threading.Thread(target=halte)
    faden.start()
    assert haelt.wait(10)
    with pytest.raises(db.LaeuftSchon), db.lauf(test_engine, "export", warten=0.2):
        pass
    with db.lauf(test_engine, "export", warten=10.0):  # wartet, bis der andere fertig ist
        pass
    faden.join()
    with test_engine.connect() as c:
        zeilen = [tuple(z) for z in c.execute(text(
            "SELECT art, status FROM laeufe ORDER BY id")).all()]
    assert zeilen == [("import", "ok"), ("export", "ok")]

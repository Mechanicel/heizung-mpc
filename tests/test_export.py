"""Export in die Datenbank mit einem simulierten Home Assistant (Wegwerf-Datenbank)."""

from datetime import date, datetime
from pathlib import Path
from urllib.parse import unquote
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import text

from heizung_mpc.daten.archiv import (
    importiere_parquet,
    pruefe_import,
    schreibe_parquet_archiv,
    zeitraum,
)
from heizung_mpc.daten.export import exportiere_db, zeilen_aus_antwort
from heizung_mpc.entitaeten import abfrage_gruppen, alle_entitaeten

UTC = ZoneInfo("UTC")
FUEHLER = "sensor.temperatursensor_wohnzimmer_temperature"
EREIGNISSE = [("2029-12-31T00:00:00+00:00", "17.0"), ("2030-01-01T05:00:00+00:00", "17.2"),
              ("2030-01-01T09:00:00+00:00", "17.4"), ("2030-01-02T03:00:00+00:00", "17.6")]


class FakeHa:
    """Simuliert die History-API für einen Fühler mit festen Ereignissen."""

    def __init__(self) -> None:
        self.fenster: list[tuple[str, str]] = []

    def get(self, pfad: str, params: dict | None = None):
        if pfad == "/api/states":
            return [{"entity_id": FUEHLER, "state": "17.4",
                     "attributes": {"unit_of_measurement": "°C"}}]
        start = unquote(pfad.rsplit("/", 1)[1])
        t0 = datetime.fromisoformat(start)
        t1 = datetime.fromisoformat(params["end_time"])
        if FUEHLER not in params["filter_entity_id"].split(","):
            return []
        self.fenster.append((start, params["end_time"]))
        vorher = [e for e in EREIGNISSE if datetime.fromisoformat(e[0]) <= t0]
        reihe = [{"entity_id": FUEHLER, "state": vorher[-1][1], "last_changed": start,
                  "last_updated": start}]
        reihe += [{"state": w, "last_changed": ts} for ts, w in EREIGNISSE
                  if t0 < datetime.fromisoformat(ts) <= t1]
        return [reihe]


def test_zeitraum_winterzeit() -> None:
    zr = zeitraum(date(2026, 12, 1))
    assert zr.start == datetime(2026, 11, 30, 23, 0, tzinfo=UTC)
    assert zr.ende == datetime(2026, 12, 1, 23, 0, tzinfo=UTC)


def test_zeitraum_sommerzeitwechsel() -> None:
    zr = zeitraum(date(2027, 3, 28))  # Tag hat nur 23 Stunden
    assert (zr.ende - zr.start).total_seconds() == 23 * 3600


def test_keine_personen_entitaeten() -> None:
    for e in alle_entitaeten():
        assert not e.startswith(("person.", "notify.", "device_tracker.", "input_datetime."))


def test_gruppen_decken_alles_ab() -> None:
    in_gruppen = {e for g in abfrage_gruppen() for e in g.entitaeten}
    assert in_gruppen == set(alle_entitaeten())
    for g in abfrage_gruppen():
        for e in g.entitaeten:
            assert (e.split(".")[0] in {"climate", "weather", "sun"}) == g.mit_attributen


def test_minimal_response_wird_aufgefuellt() -> None:
    antwort = [[
        {"entity_id": "x.y", "state": "1", "last_changed": "a", "last_updated": "a"},
        {"state": "2", "last_changed": "b"},
    ]]
    zeilen = zeilen_aus_antwort(antwort, mit_attributen=False)
    assert [z["entity_id"] for z in zeilen] == ["x.y", "x.y"]
    assert zeilen[1]["last_updated"] == "b"
    assert zeilen[1]["attributes"] is None


def _zeiten(eng) -> list[str]:
    with eng.connect() as c:
        return [f"{z.ts:%d %H:%M}{'*' if z.startwert else ''}" for z in c.execute(text(
            "SELECT ts, startwert FROM rohwerte WHERE entity_id = :e ORDER BY ts"),
            {"e": FUEHLER})]


@pytest.mark.db
def test_export_inkrementell_ohne_doppelte(test_engine, tmp_path: Path) -> None:
    ha = FakeHa()
    still = lambda s: None
    j1 = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)
    r1 = exportiere_db(ha, test_engine, jetzt=j1, von=date(2030, 1, 1), parquet=False,
                       ausgabe=still)
    assert r1["neu"] == 3  # Startwert + 2 Meldungen
    assert _zeiten(test_engine) == ["31 23:00*", "01 05:00", "01 09:00"]

    # Nachladen am nächsten Tag: Überlappung, Startwert der neuen Abfrage wird verworfen
    j2 = datetime(2030, 1, 2, 12, 0, tzinfo=UTC)
    ha.fenster.clear()
    r2 = exportiere_db(ha, test_engine, jetzt=j2, von=date(2030, 1, 1), parquet=False,
                       ausgabe=still)
    assert r2["neu"] == 1
    assert ha.fenster[0][0].startswith("2030-01-01T10:00")  # Stand 12:00 − 2 h Überlappung
    assert _zeiten(test_engine) == ["31 23:00*", "01 05:00", "01 09:00", "02 03:00"]

    # gleicher Zeitpunkt nochmal und vollständiger Neuabruf: nichts Neues
    assert exportiere_db(ha, test_engine, jetzt=j2, von=date(2030, 1, 1), parquet=False,
                         ausgabe=still)["neu"] == 0
    assert exportiere_db(ha, test_engine, jetzt=j2, von=date(2030, 1, 1), voll=True,
                         parquet=False, ausgabe=still)["neu"] == 0
    with test_engine.connect() as c:
        stand = c.execute(text("SELECT count(*) FROM export_stand")).scalar()
        einheit = c.execute(text("SELECT einheit FROM entitaeten WHERE entity_id = :e"),
                            {"e": FUEHLER}).scalar()
        laeufe = c.execute(text("SELECT count(*) FROM laeufe WHERE art = 'export' "
                                "AND status = 'ok'")).scalar()
    assert stand == len(alle_entitaeten()) and einheit == "°C" and laeufe == 4

    # Parquet-Archiv aus der Datenbank: gleiche Anzahl je Entität und Tag, Re-Import ohne Neues
    n = schreibe_parquet_archiv(test_engine, tmp_path, date(2030, 1, 1), j2, ausgabe=still)
    assert n == 2
    assert pruefe_import(test_engine, tmp_path).empty
    assert importiere_parquet(test_engine, tmp_path, ausgabe=still)["neu"] == 0

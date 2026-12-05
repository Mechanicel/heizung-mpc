"""Tests für Export und Bericht mit synthetischen Daten (kein Zugriff auf HA)."""

from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import unquote
from zoneinfo import ZoneInfo

import pandas as pd

from heizung_mpc.bericht import erstelle_bericht, lade_rohdaten
from heizung_mpc.entitaeten import abfrage_gruppen, alle_entitaeten
from heizung_mpc.export import exportiere, zeilen_aus_antwort, zeitraum

UTC = ZoneInfo("UTC")
FUEHLER = "sensor.temperatursensor_wohnzimmer_temperature"
KLIMA = "climate.thermostat_wohnzimmer"


class FakeHa:
    """Liefert für jeden Tag einen Startwert und zwei Meldungen."""

    def __init__(self) -> None:
        self.aufrufe: list[tuple[str, dict]] = []

    def get(self, pfad: str, params: dict | None = None):
        self.aufrufe.append((pfad, params or {}))
        start = unquote(pfad.rsplit("/", 1)[1])
        t0 = datetime.fromisoformat(start)
        ids = params["filter_entity_id"].split(",")
        antwort = []
        if FUEHLER in ids:
            antwort.append(
                [
                    {"entity_id": FUEHLER, "state": "17.0", "last_changed": start,
                     "last_updated": start},
                    {"state": "17.2", "last_changed": (t0 + timedelta(hours=2)).isoformat()},
                    {"state": "17.4", "last_changed": (t0 + timedelta(hours=5)).isoformat()},
                ]
            )
        if KLIMA in ids:
            antwort.append(
                [
                    {"entity_id": KLIMA, "state": "heat", "last_changed": start,
                     "last_updated": start,
                     "attributes": {"hvac_action": "idle", "temperature": 17}},
                ]
            )
        return antwort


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


def test_export_ueberspringt_vollstaendige_tage(tmp_path: Path) -> None:
    ha = FakeHa()
    exportiere(ha, von=date(2026, 11, 28), bis=date(2026, 11, 29), ziel=tmp_path, ausgabe=lambda s: None)
    n = len(ha.aufrufe)
    assert n == 2 * len(abfrage_gruppen())
    df = pd.read_parquet(tmp_path / "2026-11-28" / "zustaende.parquet")
    assert set(df["entity_id"]) == {FUEHLER, KLIMA}
    assert '"hvac_action": "idle"' in df.loc[df["entity_id"] == KLIMA, "attributes"].iloc[0]

    exportiere(ha, von=date(2026, 11, 28), bis=date(2026, 11, 29), ziel=tmp_path, ausgabe=lambda s: None)
    assert len(ha.aufrufe) == n  # nichts neu geholt


def test_bericht_ohne_startwerte(tmp_path: Path) -> None:
    exportiere(FakeHa(), von=date(2026, 11, 28), bis=date(2026, 11, 29), ziel=tmp_path, ausgabe=lambda s: None)
    df = lade_rohdaten(tmp_path)
    echt = df[~df["startwert"] & (df["entity_id"] == FUEHLER)]
    assert len(echt) == 4  # je Tag zwei echte Meldungen
    text = erstelle_bericht(tmp_path)
    assert "Export-Bericht" in text
    assert FUEHLER in text

"""Gemeinsame Test-Hilfen. DB-Tests laufen nur gegen eine eigene Wegwerf-Datenbank
(testcontainers) oder TEST_DATABASE_URL – nie gegen die echte Datenbank."""

import os

import pytest

from heizung_mpc import entitaeten

# Die Tests kennen nur die fest eingetragenen Fensterkontakte (SZ, KU). Liegt lokal eine echte
# `fenster.toml` in der privaten Konfiguration, darf sie nichts ändern – auch nicht beim Import
# (`kandidaten.MIT_KONTAKT` wird dabei festgelegt). Tests zu eigenen Kontakten geben die Datei
# oder die Kontakte selbst vor.
entitaeten.FENSTER_DATEI = "fenster.nur-im-test-nicht-vorhanden.toml"


@pytest.fixture(scope="session")
def test_db_url():
    url = os.environ.get("TEST_DATABASE_URL", "").strip()
    container = None
    if not url:
        try:
            from testcontainers.community.postgres import PostgresContainer
        except ImportError:
            try:
                from testcontainers.postgres import PostgresContainer
            except ImportError:
                pytest.skip("testcontainers nicht installiert")
        try:
            container = PostgresContainer("postgres:17", driver="psycopg")
            container.start()
        except Exception as e:  # noqa: BLE001 – Docker nicht erreichbar → überspringen
            pytest.skip(f"Keine Test-Datenbank verfügbar: {e}")
        url = container.get_connection_url()
    # Schutz: nie die echte Datenbank
    from heizung_mpc.konfig import lade_konfig

    echt = lade_konfig().datenbank_url
    if echt and echt == url:
        pytest.exit("TEST_DATABASE_URL zeigt auf die echte Datenbank – Abbruch.")
    from heizung_mpc.db import migriere

    migriere(url)
    yield url
    if container is not None:
        container.stop()


@pytest.fixture()
def test_engine(test_db_url):
    from sqlalchemy import create_engine, text

    eng = create_engine(test_db_url)
    yield eng
    with eng.begin() as c:  # Tabellen leeren, Schema bleibt
        c.execute(text("TRUNCATE bewertungen, vorhersagen, modelle, minuten, rohwerte, "
                       "export_stand, entitaeten, einstellungen, laeufe, stoerfaktor "
                       "RESTART IDENTITY CASCADE"))
    eng.dispose()

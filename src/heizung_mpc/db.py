"""Zugriff auf PostgreSQL (SQLAlchemy 2 Core + psycopg 3).

- `engine()` aus der Konfiguration (DATABASE_URL oder POSTGRES_*)
- `sperre()`: Advisory-Lock gegen gleichzeitige schreibende Läufe
- `lauf()`: Eintrag in `laeufe` mit Status ok/fehler
- `kopiere()`: schnelles COPY eines DataFrames in eine (Staging-)Tabelle

Schemaänderungen nur über Alembic-Migrationen (Ordner `migrations/`).
"""

from __future__ import annotations

import io
import json
import subprocess
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

import pandas as pd
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import Connection

from .konfig import DB, PROJEKT_ORDNER, lade_konfig


class LaeuftSchon(RuntimeError):
    pass


@lru_cache(maxsize=4)
def _engine(url: str) -> Engine:
    return create_engine(url, pool_pre_ping=True, future=True)


def engine(url: str | None = None) -> Engine:
    return _engine(url or lade_konfig(DB).datenbank_url)


@lru_cache(maxsize=1)
def code_version() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJEKT_ORDNER,
                              capture_output=True, text=True, timeout=5, check=False).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _schluessel(name: str) -> int:
    """Stabiler 63-bit-Schlüssel für pg_advisory_lock aus einem Namen."""
    return zlib.crc32(("heizung-mpc:" + name).encode())


@contextmanager
def sperre(conn: Connection, name: str = "datenlauf", warten: bool = False) -> Iterator[None]:
    """Sitzungsweite Sperre. Ohne `warten` meldet ein zweiter Start sofort „läuft schon“."""
    k = _schluessel(name)
    if warten:
        conn.execute(text("SELECT pg_advisory_lock(:k)"), {"k": k})
    else:
        ok = conn.execute(text("SELECT pg_try_advisory_lock(:k)"), {"k": k}).scalar()
        if not ok:
            laufend = conn.execute(text(
                "SELECT id, art, start FROM laeufe WHERE status = 'läuft' "
                "ORDER BY start DESC LIMIT 1")).first()
            info = f" (Lauf {laufend.id}, {laufend.art}, seit {laufend.start:%d.%m. %H:%M})" \
                if laufend else ""
            raise LaeuftSchon(f"Ein anderer Datenlauf läuft schon{info}.")
    try:
        yield
    finally:
        conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": k})


@contextmanager
def lauf(eng: Engine, art: str, parameter: dict | None = None,
         warten: bool = False) -> Iterator[tuple[Connection, int]]:
    """Datenlauf mit Sperre und Protokoll in `laeufe`. Liefert (Verbindung, lauf_id).

    Die Verbindung arbeitet im Autocommit-Modus; jede Teilaufgabe öffnet ihre eigene
    Transaktion (`with conn.begin():`), damit ein Abbruch keine halben Daten hinterlässt.
    """
    with eng.connect() as conn:
        conn = conn.execution_options(isolation_level="AUTOCOMMIT")
        with sperre(conn, warten=warten):
            lauf_id = conn.execute(text(
                "INSERT INTO laeufe (art, start, status, code_version, parameter) "
                "VALUES (:a, now(), 'läuft', :v, CAST(:p AS jsonb)) RETURNING id"),
                {"a": art, "v": code_version(), "p": json.dumps(parameter or {})}).scalar_one()
            try:
                yield conn, lauf_id
            except BaseException as e:
                conn.execute(text(
                    "UPDATE laeufe SET ende = now(), status = 'fehler', meldung = :m "
                    "WHERE id = :i"), {"m": f"{type(e).__name__}: {e}"[:2000], "i": lauf_id})
                raise
            conn.execute(text("UPDATE laeufe SET ende = now(), status = 'ok' WHERE id = :i "
                              "AND status = 'läuft'"), {"i": lauf_id})


def melde(conn: Connection, lauf_id: int, meldung: str) -> None:
    conn.execute(text("UPDATE laeufe SET meldung = :m WHERE id = :i"),
                 {"m": meldung[:2000], "i": lauf_id})


def kopiere(conn: Connection, tabelle: str, df: pd.DataFrame) -> int:
    """COPY eines DataFrames in `tabelle` (Spalten = DataFrame-Spalten). Schnell auch für
    Hunderttausende Zeilen. NaN/None werden zu NULL."""
    if df.empty:
        return 0
    puffer = io.StringIO()
    df.to_csv(puffer, index=False, header=False, na_rep="\\N", date_format="%Y-%m-%d %H:%M:%S.%f%z")
    puffer.seek(0)
    spalten = ", ".join(f'"{c}"' for c in df.columns)
    roh = conn.connection.driver_connection  # psycopg-3-Verbindung
    with roh.cursor() as cur, cur.copy(
            f"COPY {tabelle} ({spalten}) FROM STDIN WITH (FORMAT csv, NULL '\\N')") as cp:
        while chunk := puffer.read(1 << 20):
            cp.write(chunk)
    return len(df)


def einstellung(conn: Connection, schluessel: str) -> object | None:
    zeile = conn.execute(text("SELECT wert FROM einstellungen WHERE schluessel = :s"),
                         {"s": schluessel}).first()
    return None if zeile is None else zeile.wert


def setze_einstellung(conn: Connection, schluessel: str, wert: object) -> None:
    conn.execute(text(
        "INSERT INTO einstellungen (schluessel, wert, geaendert) "
        "VALUES (:s, CAST(:w AS jsonb), now()) "
        "ON CONFLICT (schluessel) DO UPDATE SET wert = EXCLUDED.wert, geaendert = now()"),
        {"s": schluessel, "w": json.dumps(wert)})


def migriere(url: str | None = None, ziel: str = "head") -> None:
    """Alembic-Migrationen auf `ziel` bringen."""
    from alembic import command
    from alembic.config import Config

    cfg = Config(str(PROJEKT_ORDNER / "alembic.ini"))
    cfg.set_main_option("script_location", str(PROJEKT_ORDNER / "migrations"))
    cfg.attributes["datenbank_url"] = url or lade_konfig(DB).datenbank_url
    command.upgrade(cfg, ziel)

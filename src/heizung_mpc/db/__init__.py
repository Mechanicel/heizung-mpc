"""Datenbank (PostgreSQL, SQLAlchemy 2 Core + psycopg 3): Grundfunktionen.

Tabellenzugriffe: `db.rohwerte` (Entitäten, Rohwerte, Export-Stand, Minutenraster) und
`db.modelle` (Modelle, Vorhersagen, Bewertungen).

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
import time
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache

import pandas as pd
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import Connection

from ..konfig import DB, PROJEKT_ORDNER, lade_konfig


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


def stand_zeile() -> str:
    """Kopfzeile für Berichte: Commit des Codes und Zeitpunkt der Erzeugung."""
    from datetime import datetime

    from ..konfig import TZ

    return (f"Code-Stand: Commit `{code_version() or 'unbekannt'}` · erzeugt am "
            f"{datetime.now(TZ):%d.%m.%Y %H:%M}")


def _schluessel(name: str) -> int:
    """Stabiler 63-bit-Schlüssel für pg_advisory_lock aus einem Namen."""
    return zlib.crc32(("heizung-mpc:" + name).encode())


# Zwei Sperren: „datenlauf“ für alles, was Rohwerte und Minutenraster schreibt (Abruf,
# Aufbereitung, Import …), „auswertung“ für Läufe, die diese Daten nur lesen und daraus
# rechnen (Nachtraining, Bewertung). So hält ein langes Nachtraining den Abruf nicht auf –
# der Regler braucht ihn jede Minute.
SPERRE_DATEN, SPERRE_AUSWERTUNG = "datenlauf", "auswertung"
ARTEN_AUSWERTUNG = ("nachtraining", "bewerten")


def sperre_fuer(art: str) -> str:
    return SPERRE_AUSWERTUNG if art in ARTEN_AUSWERTUNG else SPERRE_DATEN


def _arten_bedingung(name: str) -> str:
    """SQL-Bedingung für die Läufe, die unter der Sperre `name` laufen."""
    return ("art = ANY(:arten)" if name == SPERRE_AUSWERTUNG else "art <> ALL(:arten)")


@contextmanager
def sperre(conn: Connection, name: str = SPERRE_DATEN, warten: bool | float = False
           ) -> Iterator[None]:
    """Sitzungsweite Sperre auf der (Steuer-)Verbindung `conn`. Ohne `warten` meldet ein
    zweiter Start sofort „läuft schon“; `warten=True` wartet unbegrenzt, eine Zahl so viele
    Sekunden (dann „läuft schon“)."""
    k = _schluessel(name)
    if warten is True:
        conn.execute(text("SELECT pg_advisory_lock(:k)"), {"k": k})
        conn.commit()
    else:
        ende = time.monotonic() + float(warten or 0.0)
        while True:
            ok = conn.execute(text("SELECT pg_try_advisory_lock(:k)"), {"k": k}).scalar()
            conn.commit()
            if ok or time.monotonic() >= ende:
                break
            time.sleep(min(0.5, max(ende - time.monotonic(), 0.05)))
        laufend = None if ok else conn.execute(text(
            "SELECT id, art, start FROM laeufe WHERE status = 'läuft' AND "
            + _arten_bedingung(name) + " ORDER BY start DESC LIMIT 1"),
            {"arten": list(ARTEN_AUSWERTUNG)}).first()
        conn.commit()
        if not ok:
            info = (f" (Lauf {laufend.id}, {laufend.art}, seit {laufend.start:%d.%m. %H:%M})"
                    if laufend else "")
            raise LaeuftSchon(f"Ein anderer Datenlauf läuft schon{info}.")
    try:
        yield
    finally:
        conn.rollback()
        conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": k})
        conn.commit()


@dataclass
class Lauf:
    """Laufender Datenlauf: `conn` für die Arbeit (Transaktionen mit `with conn.begin():`),
    `id` für Verweise, `melde()` schreibt eine Zwischenmeldung ins Protokoll."""

    conn: Connection
    id: int
    _steuer: Connection

    def melde(self, meldung: str) -> None:
        self._steuer.execute(text("UPDATE laeufe SET meldung = :m WHERE id = :i"),
                             {"m": meldung[:2000], "i": self.id})
        self._steuer.commit()


@contextmanager
def lauf(eng: Engine, art: str, parameter: dict | None = None,
         warten: bool | float = False) -> Iterator[Lauf]:
    """Datenlauf mit Sperre und Protokoll in `laeufe`. Welche Sperre gilt, folgt aus der Art
    (`sperre_fuer`): Nachtraining und Bewertung teilen sich eine eigene.

    Zwei Verbindungen: die Steuerverbindung hält die Sperre und schreibt das Protokoll
    (sofort festgeschrieben), die Arbeitsverbindung macht die Datenarbeit in eigenen
    Transaktionen – ein Abbruch hinterlässt keine halben Daten.

    Ein hart beendeter Prozess (SIGTERM, SIGKILL, Speichermangel) kann seinen Eintrag nicht
    mehr abschließen. Wer die Sperre bekommt, weiß aber, dass kein anderer Lauf unter
    derselben Sperre lebt: Dessen Einträge, die noch auf „läuft“ stehen, sind dann verwaist
    und werden als Fehler abgeschlossen.
    """
    name = sperre_fuer(art)
    with eng.connect() as steuer, sperre(steuer, name, warten=warten):
        steuer.execute(text(
            "UPDATE laeufe SET ende = now(), status = 'fehler', "
            "meldung = :m || coalesce(' Letzte Meldung: ' || meldung, '') "
            "WHERE status = 'läuft' AND " + _arten_bedingung(name)),
            {"m": "abgebrochen (Prozess beendet, ohne den Lauf abzuschließen).",
             "arten": list(ARTEN_AUSWERTUNG)})
        lauf_id = steuer.execute(text(
            "INSERT INTO laeufe (art, start, status, code_version, parameter) "
            "VALUES (:a, now(), 'läuft', :v, CAST(:p AS jsonb)) RETURNING id"),
            {"a": art, "v": code_version(), "p": json.dumps(parameter or {})}).scalar_one()
        steuer.commit()
        try:
            with eng.connect() as arbeit:
                yield Lauf(arbeit, lauf_id, steuer)
                if arbeit.in_transaction():
                    arbeit.commit()
        except BaseException as e:
            steuer.rollback()
            steuer.execute(text(
                "UPDATE laeufe SET ende = now(), status = 'fehler', meldung = :m "
                "WHERE id = :i"), {"m": f"{type(e).__name__}: {e}"[:2000], "i": lauf_id})
            steuer.commit()
            raise
        steuer.execute(text("UPDATE laeufe SET ende = now(), status = 'ok' WHERE id = :i"),
                       {"i": lauf_id})
        steuer.commit()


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

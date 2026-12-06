"""Verlauf aus Home Assistant inkrementell in die Datenbank holen (nur lesend).

Je Gruppe von Entitäten wird ab `export_stand` (letzter geholter Zeitpunkt) minus einer
Überlappung bis jetzt geholt, in Tagesstücken. Jedes Stück geht per COPY in eine
Staging-Tabelle und wird mit `ON CONFLICT DO NOTHING` in `rohwerte` übernommen – der
laufende Tag kann beliebig oft nachgeladen werden, ohne Doppelte zu erzeugen.

Der von HA zum Abfragebeginn mitgelieferte Zustand wird nur beim allerersten Holen einer
Entität gespeichert (Markierung `startwert`); in späteren Läufen steht er schon in der DB.

Optional (PARQUET_ARCHIV) werden die Rohdaten zusätzlich tageweise als Parquet aus der
Datenbank geschrieben: privat/data/raw/<Tag>/zustaende.parquet + meta.json.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo

import pandas as pd
from sqlalchemy import Engine, text

from . import db
from .dbimport import (
    entitaeten_katalog,
    merge_rohwerte,
    roh_aus_parquet,
    schreibe_katalog,
    setze_export_stand,
)
from .entitaeten import Gruppe, abfrage_gruppen, alle_entitaeten
from .ha import HaClient
from .konfig import lade_konfig

TZ = ZoneInfo("Europe/Berlin")
UTC = ZoneInfo("UTC")
ERSTER_TAG = date(2026, 11, 26)
RAW_ORDNER = lade_konfig().data_dir / "raw"
# so lange nach Tagesende warten, bis ein Tag als vollständig gilt (Recorder schreibt verzögert)
SICHERHEIT = timedelta(minutes=10)
UEBERLAPPUNG = timedelta(hours=2)
SPALTEN = ["entity_id", "state", "last_changed", "last_updated", "attributes"]


@dataclass(frozen=True)
class Zeitraum:
    tag: date
    start: datetime  # UTC
    ende: datetime  # UTC


def zeitraum(tag: date) -> Zeitraum:
    """Lokaler Kalendertag als UTC-Zeitraum (berücksichtigt Sommer-/Winterzeit)."""
    start = datetime.combine(tag, time(0), tzinfo=TZ)
    ende = datetime.combine(tag + timedelta(days=1), time(0), tzinfo=TZ)
    return Zeitraum(tag, start.astimezone(UTC), ende.astimezone(UTC))


def _iso(t: datetime) -> str:
    return t.astimezone(UTC).isoformat()


def zeilen_aus_antwort(antwort: list, mit_attributen: bool) -> list[dict]:
    """History-Antwort (Liste je Entität) in flache Zeilen umwandeln.

    Bei `minimal_response` hat nur der erste Eintrag je Entität `entity_id` und
    `last_updated`; die übrigen nur `state` und `last_changed`.
    """
    zeilen: list[dict] = []
    for liste in antwort:
        if not liste:
            continue
        entity_id = liste[0]["entity_id"]
        for z in liste:
            attrs = z.get("attributes") if mit_attributen else None
            zeilen.append(
                {
                    "entity_id": entity_id,
                    "state": z.get("state"),
                    "last_changed": z.get("last_changed"),
                    "last_updated": z.get("last_updated", z.get("last_changed")),
                    "attributes": json.dumps(attrs, ensure_ascii=False, sort_keys=True)
                    if attrs is not None
                    else None,
                }
            )
    return zeilen


def hole_gruppe(ha: HaClient, zr: Zeitraum, ende: datetime, gruppe: Gruppe) -> list[dict]:
    params: dict[str, str] = {
        "end_time": _iso(ende),
        "filter_entity_id": ",".join(gruppe.entitaeten),
        "significant_changes_only": "0",
    }
    if not gruppe.mit_attributen:
        params["minimal_response"] = ""
        params["no_attributes"] = ""
    pfad = "/api/history/period/" + quote(_iso(zr.start), safe="")
    antwort = ha.get(pfad, params=params)
    return zeilen_aus_antwort(antwort, gruppe.mit_attributen)


def hole_aktuelle_zustaende(ha: HaClient, ziel: Path | None = None) -> dict[str, dict]:
    """Aktuelle Zustände der konfigurierten Entitäten (für Einheiten). Mit `ziel` zusätzlich
    als JSON ablegen."""
    gesucht = set(alle_entitaeten())
    auswahl = {s["entity_id"]: s for s in ha.get("/api/states") if s["entity_id"] in gesucht}
    if ziel is not None:
        ziel.mkdir(parents=True, exist_ok=True)
        (ziel / "zustand_aktuell.json").write_text(
            json.dumps(auswahl, indent=1, ensure_ascii=False), encoding="utf-8")
    return auswahl


def _einheiten(zustaende: dict[str, dict]) -> dict[str, str]:
    return {k: v.get("attributes", {}).get("unit_of_measurement", "")
            for k, v in zustaende.items()}


def exportiere_db(
    ha: HaClient,
    eng: Engine,
    jetzt: datetime | None = None,
    von: date | None = None,
    voll: bool = False,
    parquet: bool | None = None,
    ausgabe=print,
) -> dict:
    """Holt alles Neue aus HA in `rohwerte`. `voll=True` holt ab `von` (Standard: erster Tag)
    erneut – Doppelte entstehen trotzdem nicht."""
    jetzt = (jetzt or datetime.now(UTC)).astimezone(UTC)
    erster = zeitraum(von or ERSTER_TAG).start
    konfig = lade_konfig()
    parquet = konfig.parquet_archiv if parquet is None else parquet
    neu_gesamt = 0
    fruehester = jetzt
    with db.lauf(eng, "export", {"voll": voll, "von": str(von or ERSTER_TAG)}) as lauf:
        conn = lauf.conn
        zustaende = hole_aktuelle_zustaende(ha, RAW_ORDNER if parquet else None)
        with conn.begin():
            schreibe_katalog(conn, entitaeten_katalog(_einheiten(zustaende)))
        stand = {z.entity_id: z.geholt_bis for z in conn.execute(
            text("SELECT entity_id, geholt_bis FROM export_stand"))}
        conn.rollback()
        for gruppe in abfrage_gruppen():
            bekannt = [stand.get(e) for e in gruppe.entitaeten]
            neue_entitaeten = set(gruppe.entitaeten) if voll else {
                e for e, b in zip(gruppe.entitaeten, bekannt, strict=True) if b is None}
            if voll or neue_entitaeten:
                start = erster
            else:
                start = max(erster, min(bekannt) - UEBERLAPPUNG)
            fruehester = min(fruehester, start)
            t, erstes_stueck, neu = start, True, 0
            while t < jetzt:
                ende = min(t + timedelta(days=1), jetzt)
                zeilen = hole_gruppe(ha, Zeitraum(t.astimezone(TZ).date(), t, ende), ende, gruppe)
                df = pd.DataFrame(zeilen, columns=SPALTEN).astype("string")
                roh = roh_aus_parquet(df, t)
                # Startwerte nur beim ersten Holen einer Entität (erstes Stück)
                behalten_start = roh["entity_id"].isin(neue_entitaeten) if erstes_stueck else False
                roh = roh[~roh["startwert"] | behalten_start]
                with conn.begin():
                    neu += merge_rohwerte(conn, roh)
                t, erstes_stueck = ende, False
            with conn.begin():
                setze_export_stand(conn, list(gruppe.entitaeten), pd.Timestamp(jetzt))
            ausgabe(f"  Gruppe {gruppe.name}: {neu} neue Zeilen "
                    f"(ab {start.astimezone(TZ):%d.%m. %H:%M} Uhr)")
            neu_gesamt += neu
        lauf.melde(f"{neu_gesamt} neue Zeilen")
    if parquet:
        schreibe_parquet_archiv(eng, RAW_ORDNER, fruehester.astimezone(TZ).date(), jetzt)
    return {"neu": neu_gesamt, "bis": jetzt, "ab": fruehester}


def schreibe_parquet_archiv(eng: Engine, ziel: Path, von: date, jetzt: datetime,
                            ausgabe=print) -> int:
    """Tagesdateien (Parquet + meta.json) aus der Datenbank schreiben, ab dem Tag `von`."""
    n_tage = 0
    tag = von
    with eng.connect() as conn:
        while zeitraum(tag).start < jetzt:
            zr = zeitraum(tag)
            ende = min(zr.ende, jetzt)
            df = pd.read_sql(text(
                "SELECT entity_id, wert_text AS state, last_changed, ts AS last_updated, "
                "attribute::text AS attributes FROM rohwerte "
                "WHERE ts >= :t0 AND ts < :t1 ORDER BY ts, entity_id"),
                conn, params={"t0": zr.start, "t1": ende})
            if len(df):
                for c in ("last_changed", "last_updated"):
                    df[c] = pd.to_datetime(df[c], utc=True).map(lambda x: x.isoformat())
                ordner = ziel / tag.isoformat()
                ordner.mkdir(parents=True, exist_ok=True)
                tmp = ordner / "zustaende.parquet.tmp"
                df.astype("string").to_parquet(tmp, index=False)
                tmp.replace(ordner / "zustaende.parquet")
                (ordner / "meta.json").write_text(json.dumps({
                    "tag": tag.isoformat(), "start_utc": zr.start.isoformat(),
                    "ende_utc": ende.isoformat(), "abgerufen_utc": jetzt.isoformat(),
                    "vollstaendig": jetzt >= zr.ende + SICHERHEIT, "zeilen": len(df),
                    "entitaeten_angefragt": len(alle_entitaeten()),
                    "entitaeten_mit_daten": int(df["entity_id"].nunique()),
                }, indent=2), encoding="utf-8")
                n_tage += 1
            tag += timedelta(days=1)
    ausgabe(f"  Parquet-Archiv: {n_tage} Tage geschrieben")
    return n_tage

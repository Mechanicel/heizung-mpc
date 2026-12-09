"""Verlauf aus Home Assistant inkrementell in die Datenbank holen (nur lesend).

Je Gruppe von Entitäten wird ab `export_stand` (letzter geholter Zeitpunkt) minus einer
Überlappung bis jetzt geholt, in Tagesstücken. Jedes Stück geht per COPY in eine
Staging-Tabelle und wird mit `ON CONFLICT DO NOTHING` in `rohwerte` übernommen – der
laufende Tag kann beliebig oft nachgeladen werden, ohne Doppelte zu erzeugen.

Der von HA zum Abfragebeginn mitgelieferte Zustand wird nur beim allerersten Holen einer
Entität gespeichert (Markierung `startwert`); in späteren Läufen steht er schon in der DB.

Optional (PARQUET_ARCHIV) werden die Rohdaten danach zusätzlich tageweise als Parquet aus
der Datenbank geschrieben (siehe `archiv.py`).
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from urllib.parse import quote
from zoneinfo import ZoneInfo

import pandas as pd
from sqlalchemy import Engine

from .. import db
from ..db.rohwerte import (
    einheiten_aus_zustaenden,
    entitaeten_katalog,
    export_stand,
    merge_rohwerte,
    roh_aus_parquet,
    schreibe_katalog,
    setze_export_stand,
)
from ..entitaeten import Gruppe, abfrage_gruppen, alle_entitaeten
from ..konfig import TZ, lade_konfig
from .archiv import raw_ordner, schreibe_parquet_archiv, schreibe_zustaende, zeitraum
from .ha import HaClient

UTC = ZoneInfo("UTC")
ERSTER_TAG = date(2026, 11, 26)
UEBERLAPPUNG = timedelta(hours=2)
SPALTEN = ["entity_id", "state", "last_changed", "last_updated", "attributes"]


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
            zeilen.append({
                "entity_id": entity_id,
                "state": z.get("state"),
                "last_changed": z.get("last_changed"),
                "last_updated": z.get("last_updated", z.get("last_changed")),
                "attributes": json.dumps(attrs, ensure_ascii=False, sort_keys=True)
                if attrs is not None else None,
            })
    return zeilen


def hole_gruppe(ha: HaClient, start: datetime, ende: datetime, gruppe: Gruppe) -> list[dict]:
    """`GET /api/history/period/<start>` für eine Gruppe von Entitäten."""
    params: dict[str, str] = {
        "end_time": _iso(ende),
        "filter_entity_id": ",".join(gruppe.entitaeten),
        "significant_changes_only": "0",
    }
    if not gruppe.mit_attributen:
        params["minimal_response"] = ""
        params["no_attributes"] = ""
    antwort = ha.get("/api/history/period/" + quote(_iso(start), safe=""), params=params)
    return zeilen_aus_antwort(antwort, gruppe.mit_attributen)


def hole_aktuelle_zustaende(ha: HaClient) -> dict[str, dict]:
    """Aktuelle Zustände der konfigurierten Entitäten (für die Einheiten)."""
    gesucht = set(alle_entitaeten())
    return {s["entity_id"]: s for s in ha.get("/api/states") if s["entity_id"] in gesucht}


def exportiere_db(
    ha: HaClient,
    eng: Engine,
    jetzt: datetime | None = None,
    von: date | None = None,
    voll: bool = False,
    parquet: bool | None = None,
    ausgabe=print,
    warten: bool | float = False,
) -> dict:
    """Holt alles Neue aus HA in `rohwerte`. `voll=True` holt ab `von` (Standard: erster Tag)
    erneut – Doppelte entstehen trotzdem nicht. `warten`: so viele Sekunden auf die Sperre
    warten, wenn gerade ein anderer Datenlauf läuft."""
    jetzt = (jetzt or datetime.now(UTC)).astimezone(UTC)
    erster = zeitraum(von or ERSTER_TAG).start
    parquet = lade_konfig().parquet_archiv if parquet is None else parquet
    neu_gesamt = 0
    fruehester = jetzt
    with db.lauf(eng, "export", {"voll": voll, "von": str(von or ERSTER_TAG)},
                 warten=warten) as lauf:
        conn = lauf.conn
        zustaende = hole_aktuelle_zustaende(ha)
        if parquet:
            schreibe_zustaende(zustaende, raw_ordner())
        with conn.begin():
            schreibe_katalog(conn, entitaeten_katalog(einheiten_aus_zustaenden(zustaende)))
        stand = export_stand(conn)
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
                df = pd.DataFrame(hole_gruppe(ha, t, ende, gruppe), columns=SPALTEN)
                roh = roh_aus_parquet(df.astype("string"), t)
                # Startwerte nur beim ersten Holen einer Entität (erstes Stück)
                behalten_start = roh["entity_id"].isin(neue_entitaeten) if erstes_stueck else False
                roh = roh[~roh["startwert"] | behalten_start]
                with conn.begin():
                    neu += merge_rohwerte(conn, roh)
                t, erstes_stueck = ende, False
            with conn.begin():
                setze_export_stand(conn, list(gruppe.entitaeten), pd.Timestamp(jetzt))
            ausgabe(f"  Gruppe {gruppe.name}: {neu} neue Zeilen (ab {start:%d.%m. %H:%M} UTC)")
            neu_gesamt += neu
        lauf.melde(f"{neu_gesamt} neue Zeilen")
    if parquet:
        schreibe_parquet_archiv(eng, raw_ordner(), fruehester.astimezone(TZ).date(), jetzt,
                                ausgabe=ausgabe)
    return {"neu": neu_gesamt, "bis": jetzt, "ab": fruehester}

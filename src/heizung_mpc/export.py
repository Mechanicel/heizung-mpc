"""Verlauf aus Home Assistant tageweise holen und unverändert ablegen.

Ablage je lokalem Kalendertag (Europe/Berlin):
    privat/data/raw/<YYYY-MM-DD>/zustaende.parquet   alle Zustände des Tages
    privat/data/raw/<YYYY-MM-DD>/meta.json           Zeitraum, Abrufzeit, vollständig ja/nein

Spalten: entity_id, state, last_changed, last_updated, attributes (JSON-Text oder leer).
Werte bleiben Text, wie HA sie liefert; Zeiten bleiben UTC-Text. Umwandlungen erst
in der Aufbereitung (Schritt 2).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo

import pandas as pd

from .entitaeten import Gruppe, abfrage_gruppen, alle_entitaeten
from .ha import HaClient
from .settings import PROJEKT_ORDNER

TZ = ZoneInfo("Europe/Berlin")
UTC = ZoneInfo("UTC")
ERSTER_TAG = date(2026, 11, 26)
RAW_ORDNER = PROJEKT_ORDNER / "privat" / "data" / "raw"
# so lange nach Tagesende warten, bis ein Tag als vollständig gilt (Recorder schreibt verzögert)
SICHERHEIT = timedelta(minutes=10)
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


def tag_vollstaendig(ordner: Path) -> bool:
    meta = ordner / "meta.json"
    if not meta.exists() or not (ordner / "zustaende.parquet").exists():
        return False
    try:
        return bool(json.loads(meta.read_text(encoding="utf-8")).get("vollstaendig"))
    except (json.JSONDecodeError, OSError):
        return False


def exportiere_tag(ha: HaClient, tag: date, jetzt: datetime, ziel: Path = RAW_ORDNER) -> dict:
    zr = zeitraum(tag)
    ende = min(zr.ende, jetzt)
    zeilen: list[dict] = []
    for gruppe in abfrage_gruppen():
        zeilen += hole_gruppe(ha, zr, ende, gruppe)
    df = pd.DataFrame(zeilen, columns=SPALTEN).astype("string")

    ordner = ziel / tag.isoformat()
    ordner.mkdir(parents=True, exist_ok=True)
    tmp = ordner / "zustaende.parquet.tmp"
    df.to_parquet(tmp, index=False)
    tmp.replace(ordner / "zustaende.parquet")

    meta = {
        "tag": tag.isoformat(),
        "start_utc": _iso(zr.start),
        "ende_utc": _iso(ende),
        "abgerufen_utc": _iso(jetzt),
        "vollstaendig": jetzt >= zr.ende + SICHERHEIT,
        "zeilen": len(df),
        "entitaeten_angefragt": len(alle_entitaeten()),
        "entitaeten_mit_daten": int(df["entity_id"].nunique()),
    }
    (ordner / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def tage(von: date, bis: date) -> list[date]:
    return [von + timedelta(days=i) for i in range((bis - von).days + 1)]


def exportiere(
    ha: HaClient,
    von: date = ERSTER_TAG,
    bis: date | None = None,
    neu: bool = False,
    ziel: Path = RAW_ORDNER,
    ausgabe=print,
) -> list[dict]:
    """Holt alle fehlenden bzw. unvollständigen Tage. `neu=True` holt alles erneut."""
    jetzt = datetime.now(UTC)
    bis = bis or jetzt.astimezone(TZ).date()
    ergebnisse = []
    for tag in tage(von, bis):
        ordner = ziel / tag.isoformat()
        if not neu and tag_vollstaendig(ordner):
            ausgabe(f"{tag}: vorhanden, übersprungen")
            continue
        meta = exportiere_tag(ha, tag, jetzt, ziel)
        status = "vollständig" if meta["vollstaendig"] else "laufender Tag (wird neu geholt)"
        ausgabe(
            f"{tag}: {meta['zeilen']} Zeilen, "
            f"{meta['entitaeten_mit_daten']}/{meta['entitaeten_angefragt']} Entitäten, {status}"
        )
        ergebnisse.append(meta)
    return ergebnisse


def hole_aktuelle_zustaende(ha: HaClient, ziel: Path = RAW_ORDNER) -> dict[str, dict]:
    """Aktuelle Zustände (für Einheiten und Namen) der konfigurierten Entitäten."""
    gesucht = set(alle_entitaeten())
    alle = ha.get("/api/states")
    auswahl = {s["entity_id"]: s for s in alle if s["entity_id"] in gesucht}
    ziel.mkdir(parents=True, exist_ok=True)
    (ziel / "zustand_aktuell.json").write_text(
        json.dumps(auswahl, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    return auswahl

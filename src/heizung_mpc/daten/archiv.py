"""Parquet-Archiv der Rohdaten: tageweise Dateien neben der Datenbank.

Ablage: <daten_ordner>/raw/<Tag>/zustaende.parquet + meta.json (+ zustand_aktuell.json für
die Einheiten). Der Export schreibt das Archiv optional aus der Datenbank (PARQUET_ARCHIV);
`importiere_parquet` liest es idempotent zurück (z. B. in eine neue Datenbank), und
`pruefe_import` vergleicht die Anzahl der Zeilen je Entität und Tag.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from sqlalchemy import Engine, text

from .. import db
from ..db.rohwerte import (
    einheiten_aus_zustaenden,
    entitaeten_katalog,
    merge_rohwerte,
    roh_aus_parquet,
    schreibe_katalog,
    setze_export_stand,
)
from ..entitaeten import alle_entitaeten
from ..konfig import TZ, daten_ordner

UTC = ZoneInfo("UTC")
# so lange nach Tagesende warten, bis ein Tag als vollständig gilt (Recorder schreibt verzögert)
SICHERHEIT = timedelta(minutes=10)


def raw_ordner() -> Path:
    return daten_ordner() / "raw"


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


def schreibe_zustaende(zustaende: dict[str, dict], ziel: Path) -> None:
    """Aktuelle HA-Zustände (für die Einheiten) als zustand_aktuell.json ablegen."""
    ziel.mkdir(parents=True, exist_ok=True)
    (ziel / "zustand_aktuell.json").write_text(
        json.dumps(zustaende, indent=1, ensure_ascii=False), encoding="utf-8")


def lade_einheiten(raw_dir: Path) -> dict[str, str]:
    datei = raw_dir / "zustand_aktuell.json"
    if not datei.exists():
        return {}
    return einheiten_aus_zustaenden(json.loads(datei.read_text(encoding="utf-8")))


def tagesdateien(raw_dir: Path) -> list[tuple[str, Path, dict]]:
    erg = []
    for ordner in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        datei, meta = ordner / "zustaende.parquet", ordner / "meta.json"
        if datei.exists() and meta.exists():
            erg.append((ordner.name, datei, json.loads(meta.read_text(encoding="utf-8"))))
    return erg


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


def importiere_parquet(eng: Engine, raw_dir: Path, ausgabe=print) -> dict:
    """Alle Tage aus dem Parquet-Archiv importieren (idempotent)."""
    with db.lauf(eng, "import", {"quelle": "parquet"}) as lauf:
        conn = lauf.conn
        with conn.begin():
            schreibe_katalog(conn, entitaeten_katalog(lade_einheiten(raw_dir)))
        neu_gesamt = 0
        ende_max = None
        for tag, datei, meta in tagesdateien(raw_dir):
            roh = roh_aus_parquet(pd.read_parquet(datei), pd.Timestamp(meta["start_utc"]))
            with conn.begin():
                neu = merge_rohwerte(conn, roh)
            neu_gesamt += neu
            ende = pd.Timestamp(meta["ende_utc"])
            ende_max = ende if ende_max is None else max(ende_max, ende)
            ausgabe(f"  {tag}: {len(roh)} Zeilen, davon neu {neu}")
        if ende_max is not None:
            with conn.begin():
                setze_export_stand(conn, alle_entitaeten(), ende_max)
        lauf.melde(f"{neu_gesamt} neue Zeilen")
    return {"neu": neu_gesamt, "bis": ende_max}


def pruefe_import(eng: Engine, raw_dir: Path) -> pd.DataFrame:
    """Anzahl Zeilen je Entität und Tag: Parquet (nach Entfernen doppelter Zeitstempel) gegen
    Datenbank. Liefert nur die Abweichungen (leer = alles gleich)."""
    abweichungen = []
    with eng.connect() as conn:
        for tag, datei, meta in tagesdateien(raw_dir):
            roh = roh_aus_parquet(pd.read_parquet(datei), pd.Timestamp(meta["start_utc"]))
            parquet = roh.groupby("entity_id").size()
            von, bis = pd.Timestamp(meta["start_utc"]), pd.Timestamp(meta["ende_utc"])
            # alle Zeilen des Tages: Startwert genau am Tagesbeginn + Meldungen bis Tagesende
            dbz = pd.Series({z.entity_id: z.n for z in conn.execute(text(
                "SELECT entity_id, count(*) AS n FROM rohwerte "
                "WHERE ts >= :t0 AND ts < :t1 GROUP BY entity_id"),
                {"t0": von.to_pydatetime(), "t1": bis.to_pydatetime()})}, dtype=int)
            for e in parquet.index.union(dbz.index):
                p, d = int(parquet.get(e, 0)), int(dbz.get(e, 0))
                if p != d:
                    abweichungen.append({"tag": tag, "entity_id": e, "parquet": p, "db": d,
                                         "differenz": d - p, "von": von, "bis": bis})
    return pd.DataFrame(abweichungen)

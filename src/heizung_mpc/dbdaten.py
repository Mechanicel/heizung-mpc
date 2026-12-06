"""Lesen und Schreiben der Daten in der Datenbank: Rohwerte und Minutenraster.

`lade_roh` liefert die Rohwerte im selben Format wie die Aufbereitung sie erwartet
(entity_id, state, attributes, zeit, startwert). Für ein Fenster [von, bis) kommt je
Entität zusätzlich der letzte Wert VOR dem Fenster mit – so stimmen Vorwärtsfüllen und
Kalibrierung auch bei inkrementeller Aufbereitung.
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text
from sqlalchemy.engine import Connection

from . import db

TZ = ZoneInfo("Europe/Berlin")

# Spalten des Minutenrasters (wie Migration 0001 und die Aufbereitung)
ZAHLEN = (
    "fuehler", "kalibrierung", "fuehler_korr", "fuehler_alter_min", "feuchte",
    "lebenszeichen_alter_min", "soll", "ventil", "extern", "trv_lokal", "aussen",
    "bewoelkung", "sonnenhoehe", "sonne", "restwaerme", "nachheiz_faktor",
    "verlust_korrektur", "nachwaerme_erwartet", "feuchte_spanne",
)
BOOLS = (
    "fuehler_lebt", "thermostat_aus", "heizt", "fenster_offen", "lueften_vermutet",
    "nach_lueften", "hausheizung_pause_annahme", "kochen", "ausschluss", "fit_ok",
)
BOOLS_MIT_LUECKE = ("thermostat_aus", "heizt", "fenster_offen")  # <NA> bleibt erhalten
TEXTE = ("modus", "hvac_action", "ausschluss_grund")
MINUTEN_SPALTEN = ZAHLEN + BOOLS + TEXTE


def _utc(t: datetime | pd.Timestamp | None) -> datetime | None:
    if t is None:
        return None
    return pd.Timestamp(t).tz_convert("UTC").to_pydatetime() if pd.Timestamp(t).tzinfo \
        else pd.Timestamp(t, tz="UTC").to_pydatetime()


def lade_roh(eng: Engine | Connection, von: datetime | pd.Timestamp | None,
             bis: datetime | pd.Timestamp, mit_davor: bool = True) -> pd.DataFrame:
    """Rohwerte im Fenster [von, bis). Mit `mit_davor` je Entität der letzte Wert vor `von`.
    `von=None` = ab Beginn."""
    fenster = ("SELECT entity_id, ts, wert_text AS state, attribute::text AS attributes, "
               "startwert FROM rohwerte WHERE ts < :bis" + (" AND ts >= :von" if von else ""))
    params: dict = {"bis": _utc(bis)}
    if von:
        params["von"] = _utc(von)
    df = pd.read_sql(text(fenster), eng, params=params)
    if von and mit_davor:
        davor = pd.read_sql(text(
            "SELECT DISTINCT ON (entity_id) entity_id, ts, wert_text AS state, "
            "attribute::text AS attributes, startwert FROM rohwerte WHERE ts < :von "
            "ORDER BY entity_id, ts DESC"), eng, params={"von": params["von"]})
        df = pd.concat([davor, df], ignore_index=True)
    df["zeit"] = pd.to_datetime(df["ts"], utc=True)
    df["tag"] = df["zeit"].dt.tz_convert(TZ).dt.strftime("%Y-%m-%d")
    df["attributes"] = df["attributes"].astype("string")
    return df.drop(columns=["ts"]).sort_values("zeit", kind="stable").reset_index(drop=True)


def export_ende(eng: Engine | Connection) -> pd.Timestamp | None:
    """Gemeinsamer Stand des Exports: der früheste `geholt_bis` über alle Entitäten."""
    z = pd.read_sql(text("SELECT min(geholt_bis) AS m FROM export_stand"), eng)["m"].iloc[0]
    return None if pd.isna(z) else pd.Timestamp(z).tz_convert("UTC")


def erster_rohwert(eng: Engine | Connection) -> pd.Timestamp | None:
    z = pd.read_sql(text("SELECT min(ts) AS m FROM rohwerte"), eng)["m"].iloc[0]
    return None if pd.isna(z) else pd.Timestamp(z).tz_convert("UTC")


def letzte_minute(eng: Engine | Connection, raum: str) -> pd.Timestamp | None:
    z = pd.read_sql(text("SELECT max(ts) AS m FROM minuten WHERE raum = :r"), eng,
                    params={"r": raum})["m"].iloc[0]
    return None if pd.isna(z) else pd.Timestamp(z).tz_convert("UTC")


def schreibe_minuten(conn: Connection, raum: str, df: pd.DataFrame, lauf_id: int,
                     ab: pd.Timestamp) -> int:
    """Minuten ab `ab` des Raums ersetzen (löschen + COPY) – in EINER Transaktion, damit ein
    Abbruch keine halben Daten hinterlässt. Muss außerhalb einer offenen Transaktion starten."""
    d = df[df.index >= ab]
    out = pd.DataFrame({"raum": raum, "ts": d.index.tz_convert("UTC")})
    for c in MINUTEN_SPALTEN:
        out[c] = d[c].reset_index(drop=True) if c in d.columns else np.nan
    out["lauf_id"] = lauf_id
    with conn.begin():
        conn.execute(text("DELETE FROM minuten WHERE raum = :r AND ts >= :ab"),
                     {"r": raum, "ab": _utc(ab)})
        return db.kopiere(conn, "minuten", out)


def lade_minuten(eng: Engine | Connection, raum: str, von: pd.Timestamp | None = None,
                 bis: pd.Timestamp | None = None) -> pd.DataFrame:
    """Minutenraster eines Raums, Index = Zeit (Europe/Berlin), Typen wie in der Aufbereitung."""
    sql = "SELECT * FROM minuten WHERE raum = :r"
    params: dict = {"r": raum}
    if von is not None:
        sql += " AND ts >= :v"
        params["v"] = _utc(von)
    if bis is not None:
        sql += " AND ts < :b"
        params["b"] = _utc(bis)
    df = pd.read_sql(text(sql + " ORDER BY ts"), eng, params=params)
    idx = pd.DatetimeIndex(pd.to_datetime(df.pop("ts"), utc=True)).tz_convert(TZ)
    idx.name = "zeit"
    df = df.drop(columns=["raum", "lauf_id"])
    df.index = idx
    for c in ZAHLEN:
        df[c] = df[c].astype("float64")
    for c in BOOLS:
        b = df[c].astype("boolean")
        df[c] = b if c in BOOLS_MIT_LUECKE else b.fillna(False).astype(bool)
    for c in TEXTE:
        df[c] = df[c].astype("string")
    return df[list(MINUTEN_SPALTEN)]

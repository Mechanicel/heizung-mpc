"""Rohdaten und Minutenraster in der Datenbank.

Tabellen: `entitaeten` (Katalog), `rohwerte` (jede Meldung aus HA), `export_stand` (bis wann
je Entität geholt wurde), `minuten` (aufbereitetes 1-Minuten-Raster je Raum).

Abbildung der HA-Zeilen auf `rohwerte` (`roh_aus_parquet`):
- ts = last_updated (ändert sich auch, wenn nur Attribute wechseln), last_changed mit
- wert_text = Zustand wie von HA geliefert (auch unavailable/unknown), wert_num = Zahl
  daraus, falls numerisch
- attribute = JSON (nur climate/weather/sun)
- startwert = von HA zum Abfragebeginn mitgelieferter Zustand (keine echte Meldung)

Übernahme immer per COPY in eine Staging-Tabelle und `INSERT … ON CONFLICT DO NOTHING`:
ein zweiter Import derselben Daten ändert nichts.

`lade_roh` liefert für ein Fenster [von, bis) je Entität zusätzlich den letzten Wert VOR dem
Fenster – so stimmen Vorwärtsfüllen und Kalibrierung auch bei inkrementeller Aufbereitung.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text
from sqlalchemy.engine import Connection

from .. import db
from ..entitaeten import (
    FENSTER,
    GLOBAL,
    RAEUME,
    alle_entitaeten,
    eigene_fensterkontakte,
    mit_attributen,
)
from ..konfig import TZ

ROH_SPALTEN = ["entity_id", "ts", "last_changed", "wert_num", "wert_text", "attribute",
               "startwert"]

# Spalten des Minutenrasters (wie Migration 0001 und die Aufbereitung)
ZAHLEN = (
    "fuehler", "kalibrierung", "fuehler_korr", "fuehler_alter_min", "feuchte",
    "lebenszeichen_alter_min", "soll", "ventil", "extern", "trv_lokal", "aussen",
    "bewoelkung", "sonnenhoehe", "sonne", "restwaerme", "nachheiz_faktor",
    "verlust_korrektur", "nachwaerme_erwartet", "feuchte_spanne",
    # Öffnungsanteil je Minute (Migration 0006): Anteil der Minute mit offenem Ventil und die
    # Öffnung in dieser Zeit, sekundengenau aus den Zeitstempeln; leer vor dem Stichtag
    "offen_anteil", "offen_ventil",
)
BOOLS = (
    "fuehler_lebt", "thermostat_aus", "heizt", "fenster_offen", "lueften_vermutet",
    "nach_lueften", "hausheizung_pause_annahme", "kochen", "ausschluss", "fit_ok",
    "modell_steuert",  # Schalter „Modell steuert“ an (Migration 0005); sonst regelt der Blueprint
)
BOOLS_MIT_LUECKE = ("thermostat_aus", "heizt", "fenster_offen")  # <NA> bleibt erhalten
TEXTE = ("modus", "hvac_action", "ausschluss_grund")
MINUTEN_SPALTEN = ZAHLEN + BOOLS + TEXTE


def _utc(t: datetime | pd.Timestamp | None) -> datetime | None:
    if t is None:
        return None
    ts = pd.Timestamp(t)
    return (ts.tz_convert("UTC") if ts.tzinfo else ts.tz_localize("UTC")).to_pydatetime()


def _ein_zeitpunkt(eng: Engine | Connection, sql: str, params: dict | None = None
                   ) -> pd.Timestamp | None:
    z = pd.read_sql(text(sql), eng, params=params or {})["m"].iloc[0]
    return None if pd.isna(z) else pd.Timestamp(z).tz_convert("UTC")


# ---------------------------------------------------------------- Entitäten-Katalog


def _rolle(entity_id: str) -> str:
    domain, name = entity_id.split(".", 1)
    regeln = (
        ("climate.", "klima"), ("_valve_opening_degree", "ventil"),
        ("_external_temperature_input", "extern"), ("_local_temperature", "trv_lokal"),
        ("_closing_steps", "diagnose"), ("_idle_steps", "diagnose"),
        ("_valve_closing_limit_voltage", "diagnose"),
        ("_valve_motor_running_voltage", "diagnose"), ("temperatursensor_", None),
        ("_temperaturtrend", "trend"), ("_heizkorper_restwarme", "restwaerme"),
        ("_restwarme_ladezeit", "einstellung"), ("_restwarme_abkuhlzeit", "einstellung"),
        ("_nachheiz_faktor", "einstellung"), ("_regler_grundoffnung", "einstellung"),
        ("_verlust_korrektur", "einstellung"), ("_luften_", "einstellung"),
        ("_merker", "merker"), ("input_number.", "soll_vorgabe"),
    )
    if "temperatursensor_" in name:
        for endung, rolle in (("_temperature_calibration", "kalibrierung"),
                              ("_temperature", "fuehler"), ("_humidity", "feuchte"),
                              ("_last_seen", "lebenszeichen")):
            if name.endswith(endung):
                return rolle
    for muster, rolle in regeln:
        if rolle and (entity_id.startswith(muster) or muster in name):
            return rolle
    return {"binary_sensor": "fenster", "weather": "wetter", "sun": "sonne"}.get(
        domain, "aussen" if "aussentemperatur" in name else "sonstiges")


def einheiten_aus_zustaenden(zustaende: dict[str, dict]) -> dict[str, str]:
    """Einheiten aus HA-Zuständen (`/api/states` bzw. zustand_aktuell.json)."""
    return {k: v.get("attributes", {}).get("unit_of_measurement", "")
            for k, v in zustaende.items()}


def entitaeten_katalog(einheiten: dict[str, str] | None = None) -> pd.DataFrame:
    """Alle konfigurierten Entitäten mit Raum, Rolle und Einheit."""
    einheiten = einheiten or {}
    raum_von: dict[str, str] = {}
    for k, r in RAEUME.items():
        for e in alle_entitaeten():
            if f"_{r}_" in e or e.split(".", 1)[1].startswith(f"{r}_") or e.endswith(f"_{r}"):
                raum_von.setdefault(e, k)
    # raumeigene Fensterkontakte der privaten Konfiguration gehören zu ihrem Raum
    for k, kontakte in eigene_fensterkontakte().items():
        raum_von |= dict.fromkeys(kontakte, k)
    zeilen = []
    for e in alle_entitaeten():
        zeilen.append({
            "entity_id": e, "domain": e.split(".", 1)[0],
            "raum": None if e in GLOBAL and e not in FENSTER.values() else raum_von.get(e),
            "rolle": _rolle(e), "einheit": einheiten.get(e) or None,
            "mit_attributen": mit_attributen(e),
        })
    return pd.DataFrame(zeilen)


def schreibe_katalog(conn: Connection, katalog: pd.DataFrame) -> None:
    for z in katalog.itertuples(index=False):
        conn.execute(text(
            "INSERT INTO entitaeten (entity_id, domain, raum, rolle, einheit, mit_attributen) "
            "VALUES (:e, :d, :r, :ro, :ei, :m) ON CONFLICT (entity_id) DO UPDATE SET "
            "domain = EXCLUDED.domain, raum = EXCLUDED.raum, rolle = EXCLUDED.rolle, "
            "einheit = COALESCE(EXCLUDED.einheit, entitaeten.einheit), "
            "mit_attributen = EXCLUDED.mit_attributen"),
            {"e": z.entity_id, "d": z.domain, "r": z.raum, "ro": z.rolle, "ei": z.einheit,
             "m": bool(z.mit_attributen)})


def lade_einheiten(eng: Engine | Connection) -> dict[str, str]:
    """Einheiten aus dem Katalog in der Datenbank."""
    df = pd.read_sql(text("SELECT entity_id, einheit FROM entitaeten "
                          "WHERE einheit IS NOT NULL"), eng)
    return dict(zip(df["entity_id"], df["einheit"].fillna(""), strict=True))


# ---------------------------------------------------------------- Rohwerte schreiben


def roh_aus_parquet(df: pd.DataFrame, start_utc: pd.Timestamp | None) -> pd.DataFrame:
    """HA-Zeilen (Export-/Parquet-Format: entity_id, state, last_changed, last_updated,
    attributes) → Zeilen für `rohwerte` (je (entity_id, ts) eindeutig)."""
    if df.empty:
        return pd.DataFrame(columns=ROH_SPALTEN)
    ts = pd.to_datetime(df["last_updated"], utc=True, format="ISO8601")
    lc = pd.to_datetime(df["last_changed"], utc=True, format="ISO8601")
    state = df["state"].astype("string")
    erg = pd.DataFrame({
        "entity_id": df["entity_id"].astype(str).to_numpy(),
        "ts": ts.to_numpy(),
        "last_changed": lc.to_numpy(),
        "wert_num": pd.to_numeric(state, errors="coerce").to_numpy(),
        "wert_text": state.to_numpy(),
        "attribute": df["attributes"].astype("string").to_numpy(),
        "startwert": (ts <= start_utc).to_numpy() if start_utc is not None else False,
    })
    erg["ts"] = pd.to_datetime(erg["ts"], utc=True)
    erg["last_changed"] = pd.to_datetime(erg["last_changed"], utc=True)
    # gleiche (entity_id, ts) innerhalb eines Stücks: der letzte Eintrag gilt
    return erg.drop_duplicates(["entity_id", "ts"], keep="last").reset_index(drop=True)


def merge_rohwerte(conn: Connection, roh: pd.DataFrame) -> int:
    """COPY in Staging + Merge. Muss innerhalb einer Transaktion laufen. Liefert neue Zeilen."""
    if roh.empty:
        return 0
    conn.execute(text("CREATE TEMP TABLE IF NOT EXISTS rohwerte_staging "
                      "(LIKE rohwerte INCLUDING DEFAULTS) ON COMMIT DELETE ROWS"))
    db.kopiere(conn, "rohwerte_staging", roh[ROH_SPALTEN])
    n = conn.execute(text(
        "INSERT INTO rohwerte SELECT * FROM rohwerte_staging ON CONFLICT DO NOTHING")).rowcount
    conn.execute(text("DELETE FROM rohwerte_staging"))
    return int(n)


def setze_export_stand(conn: Connection, entitaeten: list[str], bis: pd.Timestamp) -> None:
    for e in entitaeten:
        conn.execute(text(
            "INSERT INTO export_stand (entity_id, geholt_bis, aktualisiert) "
            "VALUES (:e, :b, now()) ON CONFLICT (entity_id) DO UPDATE SET "
            "geholt_bis = GREATEST(export_stand.geholt_bis, EXCLUDED.geholt_bis), "
            "aktualisiert = now()"), {"e": e, "b": bis.to_pydatetime()})


def export_stand(conn: Connection) -> dict[str, datetime]:
    """Je Entität: bis wann der Verlauf geholt ist."""
    return {z.entity_id: z.geholt_bis for z in conn.execute(
        text("SELECT entity_id, geholt_bis FROM export_stand"))}


# ---------------------------------------------------------------- Rohwerte lesen


def lade_roh(eng: Engine | Connection, von: datetime | pd.Timestamp | None,
             bis: datetime | pd.Timestamp, mit_davor: bool = True) -> pd.DataFrame:
    """Rohwerte im Fenster [von, bis) im Format der Aufbereitung (entity_id, state,
    attributes, zeit, tag, startwert). Mit `mit_davor` je Entität der letzte Wert vor `von`.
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
    return _ein_zeitpunkt(eng, "SELECT min(geholt_bis) AS m FROM export_stand")


def erster_rohwert(eng: Engine | Connection) -> pd.Timestamp | None:
    return _ein_zeitpunkt(eng, "SELECT min(ts) AS m FROM rohwerte")


# ---------------------------------------------------------------- Minutenraster


def letzte_minute(eng: Engine | Connection, raum: str) -> pd.Timestamp | None:
    return _ein_zeitpunkt(eng, "SELECT max(ts) AS m FROM minuten WHERE raum = :r", {"r": raum})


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


KALIBRIER_GROESSEN = {"valve_closing_limit_voltage": "spannung_mv", "idle_steps": "leerweg",
                      "closing_steps": "schliessweg"}


def kalibrierungen(eng: Engine, raum: str) -> pd.DataFrame:
    """Kalibrierungen eines Thermostats: je Zeile der Zeitpunkt und die Werte danach.
    Aussetzer (unavailable, 0 während des Kalibrierens) zählen nicht; Änderungen innerhalb
    von 10 Minuten gehören zu einer Kalibrierung."""
    r = RAEUME[raum]
    teile = []
    for groesse, name in KALIBRIER_GROESSEN.items():
        with eng.connect() as c:
            d = pd.read_sql(text("SELECT ts, wert_num FROM rohwerte WHERE entity_id = :e "
                                 "AND wert_num > 0 ORDER BY ts"), c,
                            params={"e": f"sensor.thermostat_{r}_{groesse}"})
        s = pd.Series(d["wert_num"].to_numpy(float),
                      index=pd.DatetimeIndex(pd.to_datetime(d["ts"], utc=True)).tz_convert(TZ),
                      name=name)
        teile.append(s[~s.index.duplicated(keep="last")])
    alle = pd.concat(teile, axis=1).sort_index().ffill().dropna()
    wechsel = alle[(alle != alle.shift()).any(axis=1)]
    if len(wechsel) == 0:
        return wechsel
    # Änderungen kurz hintereinander zusammenfassen: letzter Stand der Gruppe zählt
    gruppe = (wechsel.index.to_series().diff() > pd.Timedelta(minutes=10)).cumsum()
    erg = wechsel.groupby(gruppe.to_numpy()).tail(1).copy()
    erg["spannung_vorher"] = erg["spannung_mv"].shift()
    return erg

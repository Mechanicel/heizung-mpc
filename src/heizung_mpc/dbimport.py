"""Rohdaten in die Datenbank: Entitäten-Katalog, Import des Parquet-Archivs, Prüfung.

Import je Tagesdatei in einer Transaktion: COPY in eine temporäre Staging-Tabelle, dann
`INSERT … ON CONFLICT DO NOTHING` nach `rohwerte`. Ein zweiter Import ändert nichts.

Abbildung Parquet → rohwerte:
- ts = last_updated (ändert sich auch, wenn nur Attribute wechseln), last_changed mit
- wert_text = Zustand wie von HA geliefert (auch unavailable/unknown), wert_num = Zahl
  daraus, falls numerisch
- attribute = JSON (nur climate/weather/sun)
- startwert = von HA zum Abfragebeginn mitgelieferter Zustand (keine echte Meldung)
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sqlalchemy import Engine, text
from sqlalchemy.engine import Connection

from . import db
from .entitaeten import FENSTER, GLOBAL, RAEUME, alle_entitaeten

ROH_SPALTEN = ["entity_id", "ts", "last_changed", "wert_num", "wert_text", "attribute",
               "startwert"]


# ---------------------------------------------------------------- Entitäten-Katalog


def _rolle(entity_id: str) -> str:
    domain, name = entity_id.split(".", 1)
    regeln = (
        ("climate.", "klima"), ("_valve_opening_degree", "ventil"),
        ("_external_temperature_input", "extern"), ("_local_temperature", "trv_lokal"),
        ("_closing_steps", "diagnose"), ("_idle_steps", "diagnose"),
        ("_valve_closing_limit_voltage", "diagnose"), ("temperatursensor_", None),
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


def entitaeten_katalog(einheiten: dict[str, str] | None = None) -> pd.DataFrame:
    """Alle konfigurierten Entitäten mit Raum, Rolle und Einheit."""
    einheiten = einheiten or {}
    raum_von: dict[str, str] = {}
    for k, r in RAEUME.items():
        for e in alle_entitaeten():
            if f"_{r}_" in e or e.split(".", 1)[1].startswith(f"{r}_") or e.endswith(f"_{r}"):
                raum_von.setdefault(e, k)
    zeilen = []
    for e in alle_entitaeten():
        domain = e.split(".", 1)[0]
        zeilen.append({
            "entity_id": e, "domain": domain,
            "raum": None if e in GLOBAL and e not in FENSTER.values() else raum_von.get(e),
            "rolle": _rolle(e), "einheit": einheiten.get(e) or None,
            "mit_attributen": domain in ("climate", "weather", "sun"),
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


def lade_einheiten(raw_dir: Path) -> dict[str, str]:
    datei = raw_dir / "zustand_aktuell.json"
    if not datei.exists():
        return {}
    d = json.loads(datei.read_text(encoding="utf-8"))
    return {k: v.get("attributes", {}).get("unit_of_measurement", "") for k, v in d.items()}


# ---------------------------------------------------------------- Umwandlung


def roh_aus_parquet(df: pd.DataFrame, start_utc: pd.Timestamp | None) -> pd.DataFrame:
    """Parquet-Zeilen (Export-Format) → Zeilen für `rohwerte` (je (entity_id, ts) eindeutig)."""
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
    # gleiche (entity_id, ts) innerhalb einer Datei: der letzte Eintrag gilt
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


# ---------------------------------------------------------------- Import + Prüfung


def tagesdateien(raw_dir: Path) -> list[tuple[str, Path, dict]]:
    erg = []
    for ordner in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        datei, meta = ordner / "zustaende.parquet", ordner / "meta.json"
        if datei.exists() and meta.exists():
            erg.append((ordner.name, datei, json.loads(meta.read_text(encoding="utf-8"))))
    return erg


def importiere_parquet(eng: Engine, raw_dir: Path, ausgabe=print) -> dict:
    """Alle Tage aus dem Parquet-Archiv importieren (idempotent) und prüfen."""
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


def setze_export_stand(conn: Connection, entitaeten: list[str], bis: pd.Timestamp) -> None:
    for e in entitaeten:
        conn.execute(text(
            "INSERT INTO export_stand (entity_id, geholt_bis, aktualisiert) "
            "VALUES (:e, :b, now()) ON CONFLICT (entity_id) DO UPDATE SET "
            "geholt_bis = GREATEST(export_stand.geholt_bis, EXCLUDED.geholt_bis), "
            "aktualisiert = now()"), {"e": e, "b": bis.to_pydatetime()})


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

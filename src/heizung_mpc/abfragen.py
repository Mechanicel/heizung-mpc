"""Abfragen für die Oberfläche – ohne UI-Abhängigkeit (liefern Tabellen und Werte).

Die Oberfläche (`ui/`) ruft nur diese und die übrigen Paketfunktionen auf.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

import pandas as pd
from sqlalchemy import Engine, text

from .db import rohwerte
from .entitaeten import FENSTER, RAEUME, RAUMNAMEN
from .konfig import TZ


def uebersicht(eng: Engine) -> dict:
    """Stand der Datenbank: letzte Minute je Raum, Export-Stand, aktive Modelle."""
    with eng.connect() as c:
        zeilen = c.execute(text(
            "SELECT DISTINCT ON (raum) raum, ts, fuehler_korr, soll, thermostat_aus, ventil, "
            "heizt, fenster_offen, feuchte, modus, hvac_action, fuehler_lebt "
            "FROM minuten ORDER BY raum, ts DESC")).mappings().all()
        modelle = c.execute(text(
            "SELECT raum, struktur, erstellt FROM modelle WHERE stufe = 'final' AND aktiv"
        )).mappings().all()
    raeume = {}
    for z in zeilen:
        raeume[z["raum"]] = {
            "name": RAUMNAMEN.get(z["raum"], z["raum"]),
            "ts": pd.Timestamp(z["ts"]).tz_convert(TZ),
            "temperatur": z["fuehler_korr"],
            "soll": None if z["thermostat_aus"] else z["soll"],
            "thermostat_aus": bool(z["thermostat_aus"]),
            "ventil": z["ventil"], "heizt": bool(z["heizt"]),
            "fenster_offen": bool(z["fenster_offen"]), "feuchte": z["feuchte"],
            "fuehler_lebt": bool(z["fuehler_lebt"]),
        }
    stand = rohwerte.export_ende(eng)
    return {
        "raeume": {k: raeume[k] for k in RAEUME if k in raeume},
        "export_stand": None if stand is None else stand.tz_convert(TZ),
        "modelle": {m["raum"]: {"struktur": m["struktur"],
                                "erstellt": pd.Timestamp(m["erstellt"]).tz_convert(TZ)}
                    for m in modelle},
    }


def letzte_laeufe(eng: Engine, anzahl: int = 8) -> pd.DataFrame:
    with eng.connect() as c:
        df = pd.read_sql(text(
            "SELECT id, art, start, ende, status, meldung FROM laeufe ORDER BY id DESC LIMIT :n"),
            c, params={"n": anzahl})
    for spalte in ("start", "ende"):
        df[spalte] = pd.to_datetime(df[spalte], utc=True).dt.tz_convert(TZ)
    return df


def zeitraum_der_daten(eng: Engine) -> tuple[date, date] | None:
    """Erster und letzter Tag (lokal) mit aufbereiteten Daten."""
    with eng.connect() as c:
        z = c.execute(text("SELECT min(ts), max(ts) FROM minuten")).first()
    if z is None or z[0] is None:
        return None
    return (pd.Timestamp(z[0]).tz_convert(TZ).date(), pd.Timestamp(z[1]).tz_convert(TZ).date())


def tag(eng: Engine, raum: str, datum: date) -> pd.DataFrame:
    """Minutenraster eines Raums für einen lokalen Kalendertag."""
    von = datetime.combine(datum, time(0), tzinfo=TZ)
    return rohwerte.lade_minuten(eng, raum, pd.Timestamp(von),
                                 pd.Timestamp(von + timedelta(days=1)))


def live_werte(ha) -> dict[str, dict]:
    """Aktuelle Werte je Raum direkt aus Home Assistant (nur lesend: GET /api/states)."""
    zustaende = {s["entity_id"]: s for s in ha.get("/api/states")}

    def zahl(eid: str, attribut: str | None = None) -> float | None:
        s = zustaende.get(eid)
        if s is None:
            return None
        wert = s.get("attributes", {}).get(attribut) if attribut else s.get("state")
        try:
            return float(wert)
        except (TypeError, ValueError):
            return None

    erg = {}
    for k, r in RAEUME.items():
        klima = zustaende.get(f"climate.thermostat_{r}", {})
        fenster = zustaende.get(FENSTER[k], {}).get("state")
        erg[k] = {
            "temperatur": zahl(f"sensor.temperatursensor_{r}_temperature"),
            "soll": zahl(f"climate.thermostat_{r}", "temperature"),
            "modus": klima.get("state"),
            "hvac_action": klima.get("attributes", {}).get("hvac_action"),
            "ventil": zahl(f"number.thermostat_{r}_valve_opening_degree"),
            "fenster_offen": fenster == "on",
            "zeit": pd.Timestamp(klima["last_updated"]).tz_convert(TZ)
            if klima.get("last_updated") else None,
        }
    return erg

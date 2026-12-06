"""Kommandozeile von heizung-mpc (`uv run heizung-mpc <befehl>`).

Home Assistant wird nur gelesen. Alle Daten liegen in der PostgreSQL-Datenbank.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date

import httpx

from .ha import HaClient
from .settings import lade_ha_settings


def _ausgabe(s: str) -> None:
    print(s, flush=True)


def _check() -> int:
    settings = lade_ha_settings()
    try:
        with HaClient(settings) as ha:
            meldung = ha.api_status()
    except httpx.HTTPStatusError as e:
        print(f"Fehler: HTTP {e.response.status_code}", file=sys.stderr)
        return 1
    except httpx.HTTPError as e:
        print(f"Fehler: keine Verbindung ({type(e).__name__})", file=sys.stderr)
        return 1
    print(f"Home Assistant: {meldung}")
    return 0 if meldung == "API running." else 1


def _export(von: date | None, voll: bool) -> int:
    from .db import engine
    from .export import exportiere_db

    eng = engine()
    with HaClient(lade_ha_settings()) as ha:
        erg = exportiere_db(ha, eng, von=von, voll=voll, ausgabe=_ausgabe)
    print(f"Export fertig: {erg['neu']} neue Zeilen, Stand {erg['bis']:%d.%m. %H:%M} UTC")
    return _bericht()


def _bericht() -> int:
    from .bericht import bericht_aus_db
    from .db import engine
    from .konfig import lade_konfig

    datei = lade_konfig().data_dir / "bericht_export.md"
    datei.parent.mkdir(parents=True, exist_ok=True)
    datei.write_text(bericht_aus_db(engine()), encoding="utf-8")
    print(f"Bericht: {datei}")
    return 0


def _standort() -> int:
    from .aufbereitung import KONFIG_ORDNER

    with HaClient(lade_ha_settings()) as ha:
        c = ha.get("/api/config")
    KONFIG_ORDNER.mkdir(parents=True, exist_ok=True)
    datei = KONFIG_ORDNER / "standort.toml"
    datei.write_text(
        "# Standort für die Sonnenhöhe (aus HA /api/config). Privat, nicht ins Repo.\n"
        f"breite = {round(c['latitude'], 3)}\nlaenge = {round(c['longitude'], 3)}\n"
        f'zeitzone = "{c["time_zone"]}"\n',
        encoding="utf-8",
    )
    print(f"Standort gespeichert: {datei}")
    return 0


def _aufbereiten(voll: bool, mit_plots: bool) -> int:
    from .aufbereitung import bereite_auf
    from .db import engine

    eng = engine()
    bereite_auf(eng, voll=voll, ausgabe=_ausgabe)
    if mit_plots:
        from .plots import erstelle_plots

        erstelle_plots(eng, ausgabe=_ausgabe)
    return 0


def _fit(raeume: list[str], tage: int | None, kerne: int | None, neu: bool) -> int:
    from .db import engine
    from .fitlauf import bewerten, modellbau

    eng = engine()
    modellbau(eng, raeume, tage=tage, kerne=kerne, neu=neu, ausgabe=_ausgabe)
    if tage is None:
        bewerten(eng, raeume, ausgabe=_ausgabe)
    return 0


def _bewerten(raeume: list[str], kalibrieren: bool) -> int:
    from .db import engine
    from .fitlauf import bewerten, neu_kalibrieren

    eng = engine()
    if kalibrieren:
        neu_kalibrieren(eng, raeume, ausgabe=_ausgabe)
    bewerten(eng, raeume, ausgabe=_ausgabe)
    return 0


def _aktualisieren() -> int:
    from .ablauf import aktualisieren
    from .db import engine

    with HaClient(lade_ha_settings()) as ha:
        aktualisieren(engine(), ha, ausgabe=_ausgabe)
    return 0


def _db_migrieren() -> int:
    from .db import migriere

    migriere()
    print("Datenbank ist auf dem neuesten Schema.")
    return 0


def _db_import() -> int:
    from .db import engine
    from .dbimport import importiere_parquet, pruefe_import
    from .konfig import lade_konfig

    raw = lade_konfig().data_dir / "raw"
    eng = engine()
    erg = importiere_parquet(eng, raw)
    print(f"Import fertig: {erg['neu']} neue Zeilen, Daten bis {erg['bis']}")
    abw = pruefe_import(eng, raw)
    bericht = lade_konfig().data_dir / "bericht_db_import.md"
    if abw.empty:
        text = "# Prüfung DB-Import\n\nKeine Abweichungen: Anzahl je Entität und Tag gleich.\n"
        print("Prüfung: keine Abweichungen (Anzahl je Entität und Tag in DB = Parquet).")
    else:
        text = "# Prüfung DB-Import\n\n" + abw.to_markdown(index=False) + "\n"
        print(f"Prüfung: {len(abw)} Abweichungen, siehe {bericht}")
    bericht.write_text(text, encoding="utf-8")
    return 0 if abw.empty else 1


def _db_modelle_import() -> int:
    from .db import engine
    from .fitlauf import importiere_modelle
    from .schaetzung import MODELL_ORDNER

    importiere_modelle(engine(), MODELL_ORDNER, ausgabe=_ausgabe)
    return 0


def _db_status() -> int:
    from sqlalchemy import text

    from .db import engine

    with engine().connect() as c:
        version = c.execute(text("SELECT version_num FROM alembic_version")).scalar()
        print(f"Schema-Version: {version}")
        for t in ("entitaeten", "rohwerte", "minuten", "modelle", "vorhersagen", "bewertungen",
                  "laeufe"):
            n = c.execute(text(f"SELECT count(*) FROM {t}")).scalar()
            print(f"  {t:12s} {n:>10,d} Zeilen".replace(",", "."))
        stand = c.execute(text("SELECT min(geholt_bis) FROM export_stand")).scalar()
        if stand:
            from zoneinfo import ZoneInfo

            print(f"  Export-Stand: {stand.astimezone(ZoneInfo('Europe/Berlin')):%d.%m.%Y %H:%M} Uhr")
        for z in c.execute(text("SELECT id, art, start, status, meldung FROM laeufe "
                                "ORDER BY id DESC LIMIT 6")):
            print(f"  Lauf {z.id}: {z.art}, {z.start:%d.%m. %H:%M}, {z.status}"
                  + (f" – {z.meldung}" if z.meldung else ""))
    return 0


def _parser() -> argparse.ArgumentParser:
    raeume = ["WZ", "SZ", "KU", "AZ"]
    parser = argparse.ArgumentParser(prog="heizung-mpc")
    unter = parser.add_subparsers(dest="befehl", required=True)
    unter.add_parser("check", help="Verbindung zu Home Assistant testen")
    p = unter.add_parser("export", help="Neues aus Home Assistant in die Datenbank holen")
    p.add_argument("--von", type=date.fromisoformat, default=None, help="Beginn bei --voll")
    p.add_argument("--voll", action="store_true", help="alles ab --von erneut holen (idempotent)")
    unter.add_parser("bericht", help="Export-Bericht aus der Datenbank")
    unter.add_parser("standort", help="Standort aus HA nach privat/config/ holen")
    p = unter.add_parser("aufbereiten", help="Minutenraster je Raum (inkrementell)")
    p.add_argument("--voll", action="store_true", help="alles neu berechnen")
    p.add_argument("--plots", action="store_true", help="danach Übersichtsplots erzeugen")
    unter.add_parser("plots", help="Übersichtsplots je Raum und Tag")
    p = unter.add_parser("fit", help="Raummodell schätzen und bewerten")
    p.add_argument("--raum", nargs="+", default=raeume)
    p.add_argument("--tage", type=int, default=None,
                   help="nur die letzten n Trainingstage (schneller Entwicklungslauf)")
    p.add_argument("--kerne", type=int, default=None,
                   help="Anzahl paralleler Prozesse (Standard: ein Prozess je Raum)")
    p.add_argument("--neu", action="store_true", help="Zwischenergebnisse nicht wiederverwenden")
    p = unter.add_parser("bewerten", help="Vorhersagetest mit den aktiven Modellen "
                         "(neue Tage kommen automatisch dazu)")
    p.add_argument("--raum", nargs="+", default=raeume)
    p.add_argument("--kalibrieren", action="store_true",
                   help="Intervalle vorher neu kalibrieren (ohne neu zu schätzen)")
    unter.add_parser("aktualisieren", help="export → aufbereiten → bewerten")
    unter.add_parser("db-migrieren", help="Datenbankschema anlegen/aktualisieren (Alembic)")
    unter.add_parser("db-status", help="Schema-Version, Zeilen je Tabelle, letzte Läufe")
    unter.add_parser("db-import", help="Parquet-Archiv in die Datenbank (idempotent) + Prüfung")
    unter.add_parser("db-modelle-import", help="Modelle aus den alten JSON-Dateien übernehmen")
    return parser


def _ausfuehren(args: argparse.Namespace) -> int:
    b = args.befehl
    if b == "check":
        return _check()
    if b == "export":
        return _export(args.von, args.voll)
    if b == "bericht":
        return _bericht()
    if b == "standort":
        return _standort()
    if b == "aufbereiten":
        return _aufbereiten(args.voll, args.plots)
    if b == "plots":
        from .db import engine
        from .plots import erstelle_plots

        erstelle_plots(engine(), ausgabe=_ausgabe)
        return 0
    if b == "fit":
        return _fit(args.raum, args.tage, args.kerne, args.neu)
    if b == "bewerten":
        return _bewerten(args.raum, args.kalibrieren)
    if b == "aktualisieren":
        return _aktualisieren()
    return {"db-migrieren": _db_migrieren, "db-status": _db_status, "db-import": _db_import,
            "db-modelle-import": _db_modelle_import}[b]()


def main(argv: list[str] | None = None) -> int:
    from .db import LaeuftSchon
    from .konfig import KonfigFehler

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Umlaute in der Windows-Konsole
    args = _parser().parse_args(argv)
    try:
        return _ausfuehren(args)
    except (KonfigFehler, LaeuftSchon) as e:
        print(f"Fehler: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

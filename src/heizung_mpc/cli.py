"""Kommandozeile: `heizung-mpc check` testet die Verbindung zu Home Assistant."""

from __future__ import annotations

import argparse
import sys
from datetime import date

import httpx

from .ha import HaClient
from .settings import lade_ha_settings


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


def _export(von: date, bis: date | None, neu: bool) -> int:
    from .export import exportiere, hole_aktuelle_zustaende

    with HaClient(lade_ha_settings()) as ha:
        exportiere(ha, von=von, bis=bis, neu=neu)
        hole_aktuelle_zustaende(ha)
    return _bericht()


def _bericht() -> int:
    from .bericht import erstelle_bericht
    from .export import RAW_ORDNER

    text = erstelle_bericht()
    datei = RAW_ORDNER.parent / "bericht_export.md"
    datei.write_text(text, encoding="utf-8")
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


def _aufbereiten(mit_plots: bool) -> int:
    from .aufbereitung import bereite_auf

    bereite_auf()
    if mit_plots:
        from .plots import erstelle_plots

        erstelle_plots()
    return 0


def _fit(raeume: list[str], tage: int | None, kerne: int | None, neu: bool) -> int:
    from .fitlauf import bewerten, modellbau

    def aus(s: str) -> None:
        print(s, flush=True)

    modellbau(raeume, tage=tage, kerne=kerne, neu=neu, ausgabe=aus)
    if tage is None:
        bewerten(raeume, ausgabe=aus)
    return 0


def _bewerten(raeume: list[str], kalibrieren: bool) -> int:
    from .fitlauf import bewerten, neu_kalibrieren

    if kalibrieren:
        neu_kalibrieren(raeume, ausgabe=lambda s: print(s, flush=True))
    bewerten(raeume, ausgabe=lambda s: print(s, flush=True))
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
        for z in c.execute(text("SELECT id, art, start, status, meldung FROM laeufe "
                                "ORDER BY id DESC LIMIT 5")):
            print(f"  Lauf {z.id}: {z.art}, {z.start:%d.%m. %H:%M}, {z.status}"
                  + (f" – {z.meldung}" if z.meldung else ""))
    return 0


def main(argv: list[str] | None = None) -> int:
    from .export import ERSTER_TAG

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Umlaute in der Windows-Konsole
    parser = argparse.ArgumentParser(prog="heizung-mpc")
    unter = parser.add_subparsers(dest="befehl", required=True)
    unter.add_parser("check", help="Verbindung zu Home Assistant testen")
    p = unter.add_parser("export", help="Verlauf tageweise nach privat/data/raw/ holen")
    p.add_argument("--von", type=date.fromisoformat, default=ERSTER_TAG)
    p.add_argument("--bis", type=date.fromisoformat, default=None)
    p.add_argument("--neu", action="store_true", help="auch vorhandene Tage neu holen")
    unter.add_parser("bericht", help="Plausibilitätsbericht über die Rohdaten")
    unter.add_parser("standort", help="Standort aus HA nach privat/config/ holen")
    p = unter.add_parser("aufbereiten", help="1-Minuten-Tabellen je Raum erzeugen")
    p.add_argument("--ohne-plots", action="store_true")
    unter.add_parser("plots", help="Übersichtsplots je Raum und Tag")
    p = unter.add_parser("fit", help="Raummodell schätzen und bewerten")
    p.add_argument("--raum", nargs="+", default=["WZ", "SZ", "KU", "AZ"])
    p.add_argument("--tage", type=int, default=None,
                   help="nur die letzten n Trainingstage (schneller Entwicklungslauf)")
    p.add_argument("--kerne", type=int, default=None,
                   help="Anzahl paralleler Prozesse (Standard: ein Prozess je Raum)")
    p.add_argument("--neu", action="store_true", help="Zwischenergebnisse verwerfen")
    unter.add_parser("db-migrieren", help="Datenbankschema anlegen/aktualisieren (Alembic)")
    unter.add_parser("db-status", help="Schema-Version, Zeilen je Tabelle, letzte Läufe")
    unter.add_parser("db-import", help="Parquet-Archiv in die Datenbank (idempotent) + Prüfung")
    p = unter.add_parser("bewerten", help="Vorhersagetest mit den gespeicherten Modellen "
                         "(neue Tage kommen automatisch dazu)")
    p.add_argument("--raum", nargs="+", default=["WZ", "SZ", "KU", "AZ"])
    p.add_argument("--kalibrieren", action="store_true",
                   help="Intervalle vorher neu kalibrieren (ohne neu zu schätzen)")
    args = parser.parse_args(argv)
    if args.befehl == "check":
        return _check()
    if args.befehl == "export":
        return _export(args.von, args.bis, args.neu)
    if args.befehl == "bericht":
        return _bericht()
    if args.befehl == "standort":
        return _standort()
    if args.befehl == "aufbereiten":
        return _aufbereiten(not args.ohne_plots)
    if args.befehl == "fit":
        return _fit(args.raum, args.tage, args.kerne, args.neu)
    if args.befehl in ("db-migrieren", "db-status", "db-import"):
        from .konfig import KonfigFehler

        try:
            return {"db-migrieren": _db_migrieren, "db-status": _db_status,
                    "db-import": _db_import}[args.befehl]()
        except KonfigFehler as e:
            print(f"Fehler: {e}", file=sys.stderr)
            return 1
    if args.befehl == "bewerten":
        return _bewerten(args.raum, args.kalibrieren)
    if args.befehl == "plots":
        from .plots import erstelle_plots

        erstelle_plots()
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

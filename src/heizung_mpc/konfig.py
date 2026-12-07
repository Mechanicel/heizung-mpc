"""Konfiguration aus `.env` bzw. Umgebung, Zeitzone und Ablageorte.

Jeder Befehl verlangt nur die Variablen, die er braucht (`benoetigt`). Fehlt etwas,
bricht das Programm mit den Namen der fehlenden Variablen ab – nie mit Werten.
Geheimnisse (Token, Passwort, Session-Schlüssel) werden in `repr` verdeckt.

Ablage: Daten, Berichte und Plots unter `daten_ordner()` (Standard privat/data), private
Einstellungen (Standort, Ausschlüsse, Blueprint-Werte) unter `KONFIG_ORDNER` (privat/config).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

PROJEKT_ORDNER = Path(__file__).resolve().parents[2]
load_dotenv(PROJEKT_ORDNER / ".env", override=False)
# private Einstellungen (Standort, Ausschlüsse, Blueprint-Werte): Standard privat/config,
# auf dem Server ein eigener Ordner (KONFIG_DIR), der aus dem privaten Repo kommt
KONFIG_ORDNER = Path(os.environ.get("KONFIG_DIR", "").strip()
                     or PROJEKT_ORDNER / "privat" / "config")
if not KONFIG_ORDNER.is_absolute():
    KONFIG_ORDNER = PROJEKT_ORDNER / KONFIG_ORDNER
# versionierte Einstellungen ohne persönliche Daten (z. B. die aktiven Modelle)
REPO_KONFIG = PROJEKT_ORDNER / "config"
TZ = ZoneInfo("Europe/Berlin")  # alle Zeiten der Wohnung; HA liefert UTC

HA = ("HA_URL", "HA_TOKEN")
DB = ("DATENBANK",)  # DATABASE_URL oder POSTGRES_HOST/PORT/DB/USER/PASSWORD
UI = ("UI_SESSION_SECRET",)
_DB_EINZELN = ("POSTGRES_HOST", "POSTGRES_PORT", "POSTGRES_DB", "POSTGRES_USER",
               "POSTGRES_PASSWORD")


class KonfigFehler(RuntimeError):
    pass


@dataclass(frozen=True)
class Konfig:
    ha_url: str = ""
    ha_token: str = field(default="", repr=False)
    datenbank_url: str = field(default="", repr=False)
    ui_host: str = "127.0.0.1"
    ui_port: int = 8080
    ui_session_secret: str = field(default="", repr=False)
    ui_cookie_secure: bool = False
    ui_hinter_proxy: bool = False
    app_mode: str = "dev"
    deploy_protokoll: Path | None = None
    data_dir: Path = PROJEKT_ORDNER / "privat" / "data"
    parquet_archiv: bool = True
    tz: str = "Europe/Berlin"

    def __repr__(self) -> str:
        return (f"Konfig(ha_url={self.ha_url!r}, ha_token=***, datenbank_url=***, "
                f"ui={self.ui_host}:{self.ui_port}, data_dir={self.data_dir}, tz={self.tz})")


def _bool(wert: str, standard: bool) -> bool:
    if not wert:
        return standard
    return wert.strip().lower() in ("1", "true", "ja", "yes", "on")


def datenbank_url(umgebung: dict[str, str]) -> str:
    """DATABASE_URL, sonst aus POSTGRES_* zusammengesetzt (Treiber psycopg 3)."""
    url = umgebung.get("DATABASE_URL", "").strip()
    if url:
        if url.startswith(("postgresql://", "postgres://")):
            url = "postgresql+psycopg://" + url.split("://", 1)[1]
        return url
    if not all(umgebung.get(n, "").strip() for n in _DB_EINZELN):
        return ""
    u = {n: umgebung[n].strip() for n in _DB_EINZELN}
    return (f"postgresql+psycopg://{quote(u['POSTGRES_USER'], safe='')}:"
            f"{quote(u['POSTGRES_PASSWORD'], safe='')}@{u['POSTGRES_HOST']}:"
            f"{u['POSTGRES_PORT']}/{quote(u['POSTGRES_DB'], safe='')}")


def lade_konfig(benoetigt: tuple[str, ...] = (), env_datei: Path | None = None,
                umgebung: dict[str, str] | None = None) -> Konfig:
    """Liest `.env` (vorhandene Umgebungsvariablen haben Vorrang) und prüft `benoetigt`."""
    if umgebung is None:
        load_dotenv(env_datei or PROJEKT_ORDNER / ".env", override=False)
        umgebung = dict(os.environ)
    g = {k: v for k, v in umgebung.items()}

    fehlend: list[str] = []
    for name in benoetigt:
        if name == "DATENBANK":
            if not datenbank_url(g):  # weder DATABASE_URL noch alle POSTGRES_* gesetzt
                fehlend += [n for n in _DB_EINZELN if not g.get(n, "").strip()]
        elif not g.get(name, "").strip():
            fehlend.append(name)
    if fehlend:
        raise KonfigFehler(
            "In .env fehlt: " + ", ".join(dict.fromkeys(fehlend))
            + " (siehe .env.example)")

    data_dir = Path(g.get("DATA_DIR", "").strip() or "privat/data")
    if not data_dir.is_absolute():
        data_dir = PROJEKT_ORDNER / data_dir
    try:
        port = int(g.get("UI_PORT", "").strip() or 8080)
    except ValueError as e:
        raise KonfigFehler("UI_PORT ist keine Zahl") from e
    return Konfig(
        ha_url=g.get("HA_URL", "").strip().rstrip("/"),
        ha_token=g.get("HA_TOKEN", "").strip(),
        datenbank_url=datenbank_url(g),
        ui_host=g.get("UI_HOST", "").strip() or "127.0.0.1",
        ui_port=port,
        ui_session_secret=g.get("UI_SESSION_SECRET", "").strip(),
        ui_cookie_secure=_bool(g.get("UI_COOKIE_SECURE", ""), False),
        ui_hinter_proxy=_bool(g.get("UI_HINTER_PROXY", ""), False),
        app_mode=_app_mode(g),
        deploy_protokoll=(Path(g["DEPLOY_PROTOKOLL"].strip())
                          if g.get("DEPLOY_PROTOKOLL", "").strip() else None),
        data_dir=data_dir,
        parquet_archiv=_bool(g.get("PARQUET_ARCHIV", ""), True),
        tz=g.get("TZ", "").strip() or "Europe/Berlin",
    )


def _app_mode(g: dict[str, str]) -> str:
    modus = g.get("APP_MODE", "").strip().lower() or "dev"
    if modus not in ("dev", "prod"):
        raise KonfigFehler("APP_MODE muss dev oder prod sein")
    return modus


def ist_prod() -> bool:
    """Prod-Instanz: nur aktive Modelle; Versuche, Walk-Forward und Diagnose sind gesperrt."""
    return lade_konfig().app_mode == "prod"


def nur_dev(was: str) -> None:
    """Bricht in der Prod-Instanz ab (Versuchsfunktion)."""
    if ist_prod():
        raise KonfigFehler(f"{was} ist in der Prod-Instanz gesperrt (APP_MODE=prod). "
                           "Versuche laufen nur in der Entwicklung.")


def daten_ordner() -> Path:
    """Ablage für Daten, Berichte und Plots (DATA_DIR, Standard privat/data)."""
    return lade_konfig().data_dir


def modell_ordner() -> Path:
    """Berichte und Plots zum Modell (die Modelle selbst liegen in der Datenbank)."""
    return daten_ordner() / "modell"

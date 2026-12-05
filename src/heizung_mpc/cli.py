"""Kommandozeile: `heizung-mpc check` testet die Verbindung zu Home Assistant."""

from __future__ import annotations

import argparse
import sys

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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="heizung-mpc")
    unter = parser.add_subparsers(dest="befehl", required=True)
    unter.add_parser("check", help="Verbindung zu Home Assistant testen")
    args = parser.parse_args(argv)
    if args.befehl == "check":
        return _check()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

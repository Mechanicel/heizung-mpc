"""Verbindungsdaten zu Home Assistant aus `.env` laden.

Der Token wird nie ausgegeben oder geloggt; `repr` verdeckt ihn.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJEKT_ORDNER = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class HaSettings:
    url: str
    token: str = field(repr=False)

    def __repr__(self) -> str:  # Token nie zeigen
        return f"HaSettings(url={self.url!r}, token=***)"


def lade_ha_settings(env_datei: Path | None = None) -> HaSettings:
    """Liest HA_URL und HA_TOKEN aus `.env` (bzw. aus der Umgebung)."""
    load_dotenv(env_datei or PROJEKT_ORDNER / ".env", override=False)
    url = os.environ.get("HA_URL", "").strip().rstrip("/")
    token = os.environ.get("HA_TOKEN", "").strip()
    fehlend = [name for name, wert in (("HA_URL", url), ("HA_TOKEN", token)) if not wert]
    if fehlend:
        from .konfig import KonfigFehler

        raise KonfigFehler(f"In .env fehlt: {', '.join(fehlend)} (siehe .env.example)")
    return HaSettings(url=url, token=token)

"""Die einzigen Aufrufe des Projekts, die in Home Assistant etwas ändern.

Erlaubt ist genau (PLAN.md „Direkte Steuerung mit dem Modell“):
- das Puls-Skript starten (Raum, Öffnung, Dauer),
- das Lebenszeichen drücken,
- den Grund einer Rückschaltung oder einen Hinweis in den Helfer des Raums schreiben,
- den Schalter „Modell steuert“ eines Raums AUSschalten (eingeschaltet wird nur von Hand).

Alles andere lehnt `Schreiber._rufe` ab, bevor eine Anfrage entsteht. Ventil, Thermostat und
externer Temperaturwert werden nie direkt gestellt – das macht das Puls-Skript in Home Assistant.
"""

from __future__ import annotations

import httpx

from ..entitaeten import RAEUME
from ..konfig import HA, lade_konfig
from .namen import Namen


class NichtErlaubt(RuntimeError):
    """Ein Aufruf, der nicht auf der Erlaubnisliste steht."""


class Schreiber:
    def __init__(self, namen: Namen, client: httpx.Client | None = None,
                 raeume: dict[str, str] = RAEUME) -> None:
        self.namen = namen
        self.raeume = raeume
        if client is None:
            konfig = lade_konfig(HA)
            client = httpx.Client(base_url=konfig.ha_url, timeout=15.0,
                                  headers={"Authorization": f"Bearer {konfig.ha_token}"})
        self._client = client
        # (Domäne, Dienst) → erlaubte Entitäten
        self.erlaubt: dict[tuple[str, str], frozenset[str]] = {
            ("script", "turn_on"): frozenset({namen.puls_skript}),
            ("input_button", "press"): frozenset({namen.lebenszeichen}),
            ("input_text", "set_value"): frozenset(namen.grund.values()),
            ("input_boolean", "turn_off"): frozenset(namen.schalter.values()),
        }

    def close(self) -> None:
        self._client.close()

    def _rufe(self, domaene: str, dienst: str, entitaet: str, daten: dict | None = None) -> None:
        if entitaet not in self.erlaubt.get((domaene, dienst), frozenset()):
            raise NichtErlaubt(f"{domaene}.{dienst} auf {entitaet} steht nicht auf der "
                               "Erlaubnisliste")
        antwort = self._client.post(f"/api/services/{domaene}/{dienst}",
                                    json={"entity_id": entitaet, **(daten or {})})
        antwort.raise_for_status()

    def puls(self, kuerzel: str, oeffnung: int, dauer_s: int) -> None:
        """Puls-Skript starten (kehrt sofort zurück; das Skript läuft in Home Assistant)."""
        if not (10 <= int(oeffnung) <= 100 and 5 <= int(dauer_s) <= 1800):
            raise NichtErlaubt(f"Puls außerhalb der Grenzen: {oeffnung} %, {dauer_s} s")
        self._rufe("script", "turn_on", self.namen.puls_skript, {"variables": {
            "raum": self.raeume[kuerzel], "oeffnung": int(oeffnung), "dauer": int(dauer_s)}})

    def lebenszeichen(self) -> None:
        self._rufe("input_button", "press", self.namen.lebenszeichen)

    def hinweis(self, kuerzel: str, text: str) -> None:
        """Einen Hinweis in den Helfer des Raums schreiben; der Schalter bleibt, wie er ist
        (das Modell steuert weiter)."""
        self._rufe("input_text", "set_value", self.namen.grund[kuerzel], {"value": text[:250]})

    def zurueck(self, kuerzel: str, grund: str) -> None:
        """Raum an den Blueprint zurückgeben: erst den Grund schreiben, dann ausschalten."""
        self._rufe("input_text", "set_value", self.namen.grund[kuerzel],
                   {"value": grund[:250]})
        self._rufe("input_boolean", "turn_off", self.namen.schalter[kuerzel])

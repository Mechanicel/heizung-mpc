"""Namen der Helfer und des Puls-Skripts in Home Assistant.

Sie stehen in der privaten Konfiguration (`regler.toml`, Format siehe
`config/regler.beispiel.toml`), nicht im öffentlichen Repo. `{raum}` wird durch den Raumnamen
der Entitäten ersetzt (`entitaeten.RAEUME`).
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from ..entitaeten import RAEUME
from ..konfig import KONFIG_ORDNER

DATEI = "regler.toml"
# Schlüssel der Datei → erlaubte Domäne der Entität
DOMAENEN = {"puls_skript": "script", "lebenszeichen": "input_button",
            "schalter": "input_boolean", "soll": "input_number", "puls": "input_boolean",
            "grund": "input_text"}
JE_RAUM = ("schalter", "soll", "puls", "grund")
# Darf fehlen: Helfer mit dem Ende des laufenden Pulses (Datum und Uhrzeit). Ohne ihn stellt
# der Dienst einen laufenden Puls nicht nach (PLAN.md „Der Regler führt den Puls“).
WAHLWEISE = {"puls_ende": "input_datetime"}


@dataclass(frozen=True)
class Namen:
    puls_skript: str
    lebenszeichen: str
    schalter: dict[str, str]  # Kürzel → Entität
    soll: dict[str, str]
    puls: dict[str, str]
    grund: dict[str, str]
    puls_ende: dict[str, str] | None = None

    def lesend(self) -> list[str]:
        """Entitäten, deren Verlauf mit abgerufen wird (wer hat wann gesteuert)."""
        return [*self.schalter.values(), *self.puls.values(), *self.soll.values()]


def lade(datei: Path | None = None, raeume: dict[str, str] = RAEUME) -> Namen | None:
    """Namen aus der privaten Konfiguration; None, wenn die Datei fehlt (dann gibt es keine
    Modell-Steuerung). `raeume`: Kürzel → Raumname, sonst die Räume des Dienstes."""
    datei = datei or KONFIG_ORDNER / DATEI
    if not datei.exists():
        return None
    daten = tomllib.loads(datei.read_text(encoding="utf-8"))
    for schluessel, domaene in (DOMAENEN | WAHLWEISE).items():
        if schluessel in WAHLWEISE and schluessel not in daten:
            continue
        wert = str(daten.get(schluessel, ""))
        if not wert.startswith(domaene + "."):
            raise ValueError(f"{datei.name}: `{schluessel}` muss eine {domaene}-Entität sein")
        if (schluessel in JE_RAUM or schluessel in WAHLWEISE) and "{raum}" not in wert:
            raise ValueError(f"{datei.name}: `{schluessel}` braucht den Platzhalter {{raum}}")
    je_raum = {s: {k: daten[s].format(raum=r) for k, r in raeume.items()}
               for s in (*JE_RAUM, *WAHLWEISE) if s in daten}
    return Namen(daten["puls_skript"], daten["lebenszeichen"], **je_raum)

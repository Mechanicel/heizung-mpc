"""Welche Entitäten aus Home Assistant geholt werden.

Nur Raum-Entitäten der Heizung, Fenster, Außentemperatur, Wetter und Sonne –
keine Personen, Handys, Tracker oder Zeitpläne (siehe CLAUDE.md, Regel 1).
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .konfig import KONFIG_ORDNER, TZ

# Kürzel -> Raumname in den Entitäten (ohne Umlaut)
RAEUME: dict[str, str] = {
    "WZ": "wohnzimmer",
    "SZ": "schlafzimmer",
    "KU": "kuche",
    "AZ": "arbeitszimmer",
    "BD": "badezimmer",
}
# Räume, die später dazukamen: ab hier gibt es brauchbare Daten (Thermostat und Fühler
# angelernt, Ventil kalibriert). Raster und Training beginnen dort, nicht am 28.11.
RAUM_BEGINN: dict[str, datetime] = {
    "BD": datetime(2026, 12, 16, 23, 15, tzinfo=TZ),
}
# Räume mit dem ganzen Verlauf: Auf ihnen rechnen die Auswertungen im Labor (Walk-Forward,
# Kandidaten, Prüfungen), die alle Testtage seit dem 06.12. brauchen
RAEUME_MIT_VERLAUF = {k: r for k, r in RAEUME.items() if k not in RAUM_BEGINN}
# Kürzel -> Anzeigename (Plots, Berichte, Oberfläche)
RAUMNAMEN: dict[str, str] = {
    "WZ": "Wohnzimmer",
    "SZ": "Schlafzimmer",
    "KU": "Küche",
    "AZ": "Arbeitszimmer",
    "BD": "Badezimmer",
}

# Fenster je Raum: der Eingang, der gilt, solange ein Raum keinen eigenen Kontakt hat. Für
# WZ/AZ war das bis zum 16.12.2026 alle_fenster_offen – eine Gruppe aus den Kontakten von SZ,
# KU und Bad, nur an, wenn alle drei gleichzeitig offen waren (grober Hinweis, siehe
# lueften_vermutet). Eigene Kontakte stehen in der privaten Konfiguration
# (`eigene_fensterkontakte`) und gelten ab ihrer ersten Meldung; WZ und AZ haben seit dem
# 16.12. je einen. Seitdem gehören deren Kontakte auch zur Gruppe (an erst, wenn alle fünf
# offen sind) – für die Zeit danach taugt sie nicht mehr als Ersatz.
FENSTER: dict[str, str] = {
    "WZ": "binary_sensor.alle_fenster_offen",
    "AZ": "binary_sensor.alle_fenster_offen",
    "SZ": "binary_sensor.fenstersensor_schlafzimmer_contact",
    "KU": "binary_sensor.fenstersensor_kuche_contact",
    "BD": "binary_sensor.fenstersensor_badezimmer_contact",
}
# Räume, deren Eintrag in FENSTER der eigene Kontakt ist
MIT_EIGENEM_KONTAKT = ("SZ", "KU", "BD")
# Bezugsraum für Räume ohne eigenen Kontakt: „alle Fenster offen“ endet, sobald das erste der
# drei Fenster zu ist. In der Variante „Lüften bis zum Schließen“ (Entscheidung des Nutzers
# vom 12.12.) gilt das Fenster dort ab „alle Fenster offen“ als offen, bis der Kontakt dieses
# Raums wieder zu meldet (`modell.raumdaten.fenster_bis_bezug`).
LUEFTEN_BEZUG = "SZ"
FENSTER_DATEI = "fenster.toml"


def eigene_fensterkontakte(datei: Path | None = None) -> dict[str, tuple[str, ...]]:
    """Raumeigene Fensterkontakte aus der privaten Konfiguration (`fenster.toml`):

        [WZ]
        kontakte = ["binary_sensor.…_contact", "binary_sensor.…_contact"]

    Ein Raum gilt als gelüftet, wenn mindestens einer seiner Kontakte offen ist. Erlaubt sind
    nur Kontakte (`binary_sensor.*`) der Räume aus `RAEUME`. Ohne Datei: keine."""
    datei = datei or KONFIG_ORDNER / FENSTER_DATEI
    if not datei.exists():
        return {}
    erg = {}
    for k, eintrag in tomllib.loads(datei.read_text(encoding="utf-8")).items():
        if k not in RAEUME:
            raise ValueError(f"Unbekannter Raum in {datei.name}: {k}")
        kontakte = tuple(dict.fromkeys(eintrag.get("kontakte", [])))
        falsch = [e for e in kontakte if not str(e).startswith("binary_sensor.")]
        if falsch:
            raise ValueError(f"{datei.name}: nur binary_sensor.* als Fensterkontakt ({falsch})")
        if kontakte:
            erg[k] = kontakte
    return erg


def regler_helfer(datei: Path | None = None) -> list[str]:
    """Helfer der direkten Steuerung, deren Verlauf mit abgerufen wird (Schalter „Modell
    steuert“, „Puls läuft“, Soll-Hilfswert je Raum): So bleibt in den Rohdaten, wer wann
    gesteuert hat. Namen aus der privaten Konfiguration (`regler.toml`); ohne Datei keine."""
    datei = datei or KONFIG_ORDNER / "regler.toml"
    if not datei.exists():
        return []
    daten = tomllib.loads(datei.read_text(encoding="utf-8"))
    erlaubt = {"schalter": "input_boolean.", "puls": "input_boolean.", "soll": "input_number."}
    erg = []
    for schluessel, anfang in erlaubt.items():
        muster = str(daten.get(schluessel, ""))
        if muster.startswith(anfang) and "{raum}" in muster:
            erg += [muster.format(raum=r) for r in RAEUME.values()]
    return erg


def regler_schalter(datei: Path | None = None) -> dict[str, str]:
    """Schalter „Modell steuert“ je Raum-Kürzel aus der privaten Konfiguration (`regler.toml`);
    ohne Datei leer."""
    datei = datei or KONFIG_ORDNER / "regler.toml"
    if not datei.exists():
        return {}
    muster = str(tomllib.loads(datei.read_text(encoding="utf-8")).get("schalter", ""))
    if not (muster.startswith("input_boolean.") and "{raum}" in muster):
        return {}
    return {k: muster.format(raum=r) for k, r in RAEUME.items()}


def raeume_mit_kontakt() -> tuple[str, ...]:
    """Räume mit eigenem Fensterkontakt (fest oder aus der privaten Konfiguration)."""
    eigene = eigene_fensterkontakte()
    return tuple(k for k in RAEUME if k in MIT_EIGENEM_KONTAKT or k in eigene)

# Räume, die eine Verlust-Korrektur haben
MIT_VERLUST_KORREKTUR = {"WZ", "SZ"}

# Räume ohne Steigleitung (nur WZ und AZ haben je zwei Rohre) → k_steig dort fest 0
OHNE_STEIGLEITUNG = {"SZ", "KU", "BD"}

# Domänen, bei denen die Attribute gebraucht werden (Soll, hvac_action, Sonnenhöhe ...)
DOMAENEN_MIT_ATTRIBUTEN = {"climate", "weather", "sun"}


def raum_entitaeten(kuerzel: str) -> list[str]:
    r = RAEUME[kuerzel]
    e = [
        f"climate.thermostat_{r}",
        f"number.thermostat_{r}_valve_opening_degree",
        f"number.thermostat_{r}_external_temperature_input",
        f"sensor.thermostat_{r}_local_temperature",
        f"sensor.thermostat_{r}_closing_steps",
        f"sensor.thermostat_{r}_idle_steps",
        f"sensor.thermostat_{r}_valve_closing_limit_voltage",
        # vom Gerät gemeldet, wenn der Ventilmotor gelaufen ist (die Öffnung selbst zeigt nur
        # den Befehl): die einzige echte Rückmeldung zur Ventilbewegung
        f"sensor.thermostat_{r}_valve_motor_running_voltage",
        f"sensor.temperatursensor_{r}_temperature",
        f"sensor.temperatursensor_{r}_humidity",
        f"sensor.temperatursensor_{r}_last_seen",
        f"number.temperatursensor_{r}_temperature_calibration",
        f"sensor.{r}_temperaturtrend",
        f"input_number.{r}_heizkorper_restwarme",
        f"input_number.{r}_restwarme_ladezeit",
        f"input_number.{r}_restwarme_abkuhlzeit",
        f"input_number.{r}_nachheiz_faktor",
        f"input_number.{r}_regler_grundoffnung",
        f"input_number.{r}_komfort",
        f"input_number.{r}_morgen",
        f"input_number.{r}_abwesend",
        f"input_number.{r}_luften_grundpause",
        f"input_number.{r}_luften_restwarme_faktor",
        f"input_text.{r}_nachheiz_merker",
        f"input_text.{r}_ketten_merker",
        f"input_text.{r}_halte_merker",
        f"input_text.{r}_luften_merker",
    ]
    if kuerzel in MIT_VERLUST_KORREKTUR:
        e.append(f"input_number.{r}_verlust_korrektur")
    return e


GLOBAL: list[str] = [
    "sensor.aussentemperatur",
    "weather.forecast_home",
    "sun.sun",
    "sensor.kuche_feuchte_spanne_90_min",
    "binary_sensor.alle_fenster_offen",
    "binary_sensor.fenstersensor_schlafzimmer_contact",
    "binary_sensor.fenstersensor_kuche_contact",
    "binary_sensor.fenstersensor_badezimmer_contact",
    "binary_sensor.fenster",
]


@dataclass(frozen=True)
class Gruppe:
    """Eine Abfrage an die History-API (eine URL)."""

    name: str
    entitaeten: tuple[str, ...]
    mit_attributen: bool


def mit_attributen(entity_id: str) -> bool:
    return entity_id.split(".", 1)[0] in DOMAENEN_MIT_ATTRIBUTEN


def globale_entitaeten() -> list[str]:
    """Entitäten ohne festen Raum im Namen: `GLOBAL` und die raumeigenen Fensterkontakte der
    privaten Konfiguration."""
    eigene = [e for kontakte in eigene_fensterkontakte().values() for e in kontakte]
    return list(dict.fromkeys([*GLOBAL, *eigene, *regler_helfer()]))


def alle_entitaeten() -> list[str]:
    alle: list[str] = []
    for k in RAEUME:
        alle += raum_entitaeten(k)
    alle += globale_entitaeten()
    return list(dict.fromkeys(alle))  # Reihenfolge behalten, doppelte raus


def abfrage_gruppen() -> list[Gruppe]:
    """Aufteilung in kurze URLs: je Raum ohne Attribute, global ohne, und alle mit Attributen."""
    mit = [e for e in alle_entitaeten() if mit_attributen(e)]
    gruppen = [Gruppe("attribute", tuple(mit), True)]
    for k in RAEUME:
        ohne = [e for e in raum_entitaeten(k) if e not in mit]
        gruppen.append(Gruppe(k, tuple(ohne), False))
    ohne_global = [e for e in globale_entitaeten() if e not in mit]
    gruppen.append(Gruppe("global", tuple(ohne_global), False))
    return gruppen

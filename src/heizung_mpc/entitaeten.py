"""Welche Entitäten aus Home Assistant geholt werden.

Nur Raum-Entitäten der Heizung, Fenster, Außentemperatur, Wetter und Sonne –
keine Personen, Handys, Tracker oder Zeitpläne (siehe CLAUDE.md, Regel 1).
"""

from __future__ import annotations

from dataclasses import dataclass

# Kürzel -> Raumname in den Entitäten (ohne Umlaut)
RAEUME: dict[str, str] = {
    "WZ": "wohnzimmer",
    "SZ": "schlafzimmer",
    "KU": "kuche",
    "AZ": "arbeitszimmer",
}
# Kürzel -> Anzeigename (Plots, Berichte, Oberfläche)
RAUMNAMEN: dict[str, str] = {
    "WZ": "Wohnzimmer",
    "SZ": "Schlafzimmer",
    "KU": "Küche",
    "AZ": "Arbeitszimmer",
}

# Fenster je Raum. WZ/AZ haben keinen eigenen Kontakt: alle_fenster_offen schaltet nur,
# wenn SZ, KU und Bad gleichzeitig offen sind (grober Hinweis, siehe lueften_vermutet).
FENSTER: dict[str, str] = {
    "WZ": "binary_sensor.alle_fenster_offen",
    "AZ": "binary_sensor.alle_fenster_offen",
    "SZ": "binary_sensor.fenstersensor_schlafzimmer_contact",
    "KU": "binary_sensor.fenstersensor_kuche_contact",
}

# Räume, die eine Verlust-Korrektur haben
MIT_VERLUST_KORREKTUR = {"WZ", "SZ"}

# Räume ohne Steigleitung (nur WZ und AZ haben je zwei Rohre) → k_steig dort fest 0
OHNE_STEIGLEITUNG = {"SZ", "KU"}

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


def alle_entitaeten() -> list[str]:
    alle: list[str] = []
    for k in RAEUME:
        alle += raum_entitaeten(k)
    alle += GLOBAL
    return list(dict.fromkeys(alle))  # Reihenfolge behalten, doppelte raus


def abfrage_gruppen() -> list[Gruppe]:
    """Aufteilung in kurze URLs: je Raum ohne Attribute, global ohne, und alle mit Attributen."""
    mit = [e for e in alle_entitaeten() if mit_attributen(e)]
    gruppen = [Gruppe("attribute", tuple(mit), True)]
    for k in RAEUME:
        ohne = [e for e in raum_entitaeten(k) if e not in mit]
        gruppen.append(Gruppe(k, tuple(ohne), False))
    ohne_global = [e for e in GLOBAL if e not in mit]
    gruppen.append(Gruppe("global", tuple(ohne_global), False))
    return gruppen

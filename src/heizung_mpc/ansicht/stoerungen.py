"""Störungen: was auf der Startseite oben steht – und wann es wieder verschwindet.

| Störung | verschwindet |
|---|---|
| Regler entscheidet nicht mehr (5 min ohne Entscheidung, wie der Wächter in HA) | mit der nächsten Entscheidung |
| Lebenszeichen fehlt | mit dem nächsten gedrückten Lebenszeichen |
| Raum nicht gerechnet (Fehler in der letzten Runde) | mit der nächsten Runde ohne Fehler |
| Raum an den Blueprint zurückgegeben | sobald das Modell den Raum wieder steuert |
| Fühler stumm (180 min ohne Lebenszeichen) | sobald er wieder meldet |
| nächtlicher Lauf fehlgeschlagen, hängt oder Abruf zu alt | mit dem nächsten Lauf |
| Nachtraining: Größe gesprungen oder Modell nicht aktiviert | mit dem nächsten Nachtraining |
| Deploy fehlgeschlagen | mit dem nächsten Deploy |

Jede Störung folgt allein aus dem heutigen Stand der Daten; nichts wird gemerkt oder weggeklickt.
„Zu warm“ und „zu kalt“ kommen nur hier vor, wenn der Regler einen Raum deshalb zurückgibt.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..regler.abbruch import FUEHLER_STUMM_MIN
from .worte import MIT_ARTIKEL, lokal, raumname, vor, wann

REGLER_STEHT_MIN = 5  # wie der Wächter in Home Assistant


@dataclass(frozen=True)
class Stoerung:
    art: str
    was: str  # fett, ein Satz
    mehr: str = ""
    raum: str = ""


def entscheidung(takt: dict | None) -> pd.Timestamp | None:
    """Zeitpunkt der letzten Entscheidung des Dienstes: Er legt am Ende jeder vollständigen
    Runde den „letzten Takt“ ab; scheitert die Runde, bleibt der alte stehen."""
    return lokal((takt or {}).get("zeit"))


def regler_steht(takt: dict | None, jetzt: pd.Timestamp) -> bool:
    t = entscheidung(takt)
    return t is None or jetzt - t > pd.Timedelta(minutes=REGLER_STEHT_MIN)


def vom_regler(takt: dict | None, jetzt: pd.Timestamp) -> list[Stoerung]:
    t = entscheidung(takt)
    if t is None:
        return [Stoerung("regler", "Der Regler hat noch nichts entschieden.",
                         "Es gibt keinen letzten Takt des Dienstes.")]
    if regler_steht(takt, jetzt):
        return [Stoerung("regler", "Der Regler entscheidet nicht mehr.",
                         f"Letzte Entscheidung {wann(t, jetzt)}, {vor(t, jetzt)}. Nach "
                         f"{REGLER_STEHT_MIN} min gibt der Wächter in Home Assistant alle Räume "
                         "an den Blueprint.")]
    erg = []
    if takt.get("lebenszeichen") is False:
        erg.append(Stoerung("lebenszeichen", "Das Lebenszeichen kommt nicht in Home Assistant an.",
                            "Nach 5 min gibt der Wächter alle Räume an den Blueprint."))
    for k, r in (takt.get("raeume") or {}).items():
        if r.get("art") == "fehler":
            erg.append(Stoerung("raum", f"{raumname(k)}: Der Regler konnte nicht rechnen.",
                                str(r.get("grund") or ""), k))
    return erg


def warm_kalt(grund: str) -> str:
    """„zu warm“ oder „zu kalt“, wenn der Regler den Raum deshalb zurückgegeben hat."""
    if grund.startswith("Überschwingen"):
        return "zu warm"
    return "zu kalt" if "unter Soll" in grund else ""


def rueckgaben(letzte: dict[str, dict | None], jetzt: pd.Timestamp) -> list[Stoerung]:
    """`letzte[raum]`: letzte Rückgabe des Raums, nach der das Modell ihn nicht wieder
    gesteuert hat (`abfragen.offene_rueckgaben`): ts, grund."""
    erg = []
    for k, z in letzte.items():
        if not z:
            continue
        art = warm_kalt(z["grund"])
        was = (f"{MIT_ARTIKEL[k]} war {art}, der Blueprint hat übernommen." if art
               else f"{MIT_ARTIKEL[k]} steuert jetzt der Blueprint.")
        erg.append(Stoerung("rueckgabe", was, f"{wann(z['ts'], jetzt)}: {z['grund']}.", k))
    return erg


def stumme_fuehler(letzte_minuten: dict[str, dict], jetzt: pd.Timestamp) -> list[Stoerung]:
    """`letzte_minuten[raum]`: letzte Zeile des Minutenrasters (ts, fuehler, lebenszeichen_alter_min)."""
    erg = []
    for k, z in letzte_minuten.items():
        alter = z.get("lebenszeichen_alter_min")
        if z.get("fuehler") is None or pd.isna(z["fuehler"]):
            erg.append(Stoerung("fuehler", f"{raumname(k)}: Der Raumfühler liefert keinen Wert.",
                                "", k))
        elif alter is not None and not pd.isna(alter) and alter >= FUEHLER_STUMM_MIN:
            gesehen = lokal(z["ts"]) - pd.Timedelta(minutes=float(alter))
            erg.append(Stoerung("fuehler", f"{raumname(k)}: Der Raumfühler ist stumm.",
                                f"Letzte Meldung {wann(gesehen, jetzt)}, {vor(gesehen, jetzt)}.", k))
    return erg


LAUF_NAMEN = {"export": "Abruf aus Home Assistant", "aufbereiten": "Aufbereitung",
              "bewerten": "Bewertung", "nachtraining": "Nachtraining"}


def aus_laeufen(probleme: list[dict], jetzt: pd.Timestamp) -> list[Stoerung]:
    """`probleme` aus `abfragen.lauf_probleme`."""
    erg = []
    for p in probleme:
        name = LAUF_NAMEN.get(p["art"], p["art"])
        seit = wann(p["start"], jetzt) if p.get("start") is not None else ""
        if p["problem"] == "fehler":
            erg.append(Stoerung("lauf", f"{name} fehlgeschlagen.",
                                f"{seit}: {p['meldung']}".rstrip(": ")))
        elif p["problem"] == "haengt":
            erg.append(Stoerung("lauf", f"{name} wird nicht fertig.", f"Läuft seit {seit}."))
        elif p["problem"] == "alt":
            erg.append(Stoerung("lauf", "Es kommen keine neuen Daten aus Home Assistant.",
                                f"Letzter Abruf {seit}." if seit else "Noch kein Abruf."))
    return erg


def aus_nachtraining(ergebnis: dict | None) -> list[Stoerung]:
    """`ergebnis` aus `ansicht.betrieb.nachtraining`."""
    erg = []
    for r in (ergebnis or {}).get("raeume", []):
        if not r["aktiviert"]:
            erg.append(Stoerung("nachtraining",
                                f"{r['name']}: Das neue Modell wurde nicht aktiviert.",
                                f"{r['grund']}. Das bisherige steuert weiter.", r["raum"]))
        if r["spruenge"]:
            erg.append(Stoerung("nachtraining", f"{r['name']}: Nachtraining mit Sprung.",
                                "; ".join(r["spruenge"]) + ".", r["raum"]))
    return erg


def aus_deploy(eintraege: list[dict], jetzt: pd.Timestamp) -> list[Stoerung]:
    """`eintraege`: Deploy-Protokoll, neueste zuerst."""
    if not eintraege or eintraege[0]["ergebnis"] == "ok":
        return []
    e = eintraege[0]
    return [Stoerung("deploy", "Der letzte Deploy ist gescheitert.",
                     f"{wann(e['zeit'], jetzt)}, Commit {e['commit']}: {e['ergebnis']}.")]

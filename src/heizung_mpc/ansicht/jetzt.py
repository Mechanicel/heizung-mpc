"""Bereich „Jetzt“: alle Räume auf einen Blick, ein Satz zur Lage, Störungen."""

from __future__ import annotations

import pandas as pd
from sqlalchemy import Engine

from .. import abfragen
from ..bewertung.bewerten import aktives_modell
from ..entitaeten import RAEUME
from ..konfig import TZ, lade_konfig
from . import betrieb, stoerungen
from .daten import raumdaten
from .raum import entscheidung_text, je_minute, lage, letzter_puls, naechster_puls, vorhersage
from .worte import dauer, kopfsatz, uhr, vor, zahl
from .zeitleiste import kopf, spezifikation, tageswerte

VORHER = pd.Timedelta(minutes=180)
NACHHER = pd.Timedelta(minutes=90)
ZEICHEN = {0.0: "passt", -1.0: "unter", 1.0: "ueber"}


def raumkarte(d, k: str, letzter, modell: tuple, stand: dict | None,
              jetzt: pd.Timestamp) -> dict:
    """Ein Raum: Werte, Wort, Regler-Kurzfassung und das kleine Diagramm. `letzter`: siehe
    `raum.lage`; `modell`: (Modell, Kalibrierung)."""
    la = lage(d, k, None, letzter)
    vo = vorhersage(la, *modell)
    zeile, werte = d.df.iloc[-1], kopf(la) | tageswerte(la)
    ja = lambda spalte: pd.notna(zeile.get(spalte)) and bool(zeile.get(spalte))
    minuten = je_minute(d, la.schnitt, tage=1)
    zustand = minuten["zustand"].iloc[-1] if len(minuten) else float("nan")
    takt = (stand or {}).get("takt")
    steuert = bool(takt.get("steuert")) if takt else ja("modell_steuert")
    grund = entscheidung_text(takt, (stand or {}).get("letzter"))
    if la.laeuft and steuert:
        ende = la.letzter["ts"] + pd.Timedelta(seconds=float(la.letzter["daten"]["dauer_s"]))
        rest = (ende - jetzt).total_seconds()
        grund = f"Puls läuft noch {dauer(rest)}" if rest > 0 else "Puls endet gerade"
    elif not steuert and takt:
        grund = "Das Modell ist aus" if takt.get("schalter") == "off" else grund
    offen = ja("fenster_offen")
    return werte | {
        "soll_text": "Heizung aus" if ja("thermostat_aus") else f"Soll {zahl(la.soll, 1, '°C')}",
        "zeichen": "aus" if offen else "heizt" if ja("heizt") or la.laeuft else
        ZEICHEN.get(float(zustand) if pd.notna(zustand) else 9.0, "fehlt"),
        "zustand": None if pd.isna(zustand) else float(zustand), "fenster": offen,
        "unterwegs": werte["zusatz"],
        "ventil": f"Ventil {zahl(zeile['ventil'], 0, '%')}" + (", heizt" if ja("heizt") else ""),
        "steuert": "Modell" if steuert else "Blueprint", "grund": grund,
        "naechster": naechster_puls(takt), "puls": letzter_puls(stand),
        "diagramm": spezifikation(la, vo, la.schnitt - VORHER, la.schnitt + NACHHER,
                                  kompakt=True)}


def ansicht(eng: Engine, jetzt: pd.Timestamp | None = None) -> dict:
    jetzt = jetzt or pd.Timestamp.now(tz=TZ)
    konfig = lade_konfig()
    prod = konfig.app_mode == "prod"
    takt, daten = abfragen.regler_takt(), raumdaten(eng)
    staende = abfragen.regler_stand(eng) or {}
    raeume = {k: raumkarte(daten[k], k, lambda t, k=k: abfragen.letzter_puls(eng, k, t),
                           aktives_modell(eng, k)[:2], staende.get(k), jetzt)
              for k in RAEUME if k in daten}
    mit_regler = prod or bool(takt)  # im Labor läuft keiner, die Daten sind eine Kopie
    liste: list[stoerungen.Stoerung] = []
    if mit_regler:
        liste += stoerungen.vom_regler(takt, jetzt)
        liste += stoerungen.rueckgaben(abfragen.offene_rueckgaben(eng, takt), jetzt)
    if prod:
        liste += stoerungen.stumme_fuehler(
            {k: d.df.iloc[-1].to_dict() | {"ts": d.index[-1]} for k, d in daten.items()}, jetzt)
        liste += stoerungen.aus_laeufen(abfragen.lauf_probleme(eng, jetzt), jetzt)
        liste += stoerungen.aus_deploy(abfragen.deploy_eintraege(konfig.deploy_protokoll), jetzt)
    liste += stoerungen.aus_nachtraining(betrieb.nachtraining(eng))
    steht = mit_regler and stoerungen.regler_steht(takt, jetzt)
    regler = "" if steht else "Labor: Hier läuft kein Regler." if not mit_regler else (
        f"Der Regler läuft, letzte Entscheidung {vor(stoerungen.entscheidung(takt), jetzt)}.")
    stand, n = abfragen.letzter_zeitpunkt(eng), len(liste)
    return {
        "satz": kopfsatz(raeume, steht, [s.raum for s in liste if s.art == "rueckgabe"]),
        "regler": regler, "stoerungen": liste,
        "stoerungssatz": {0: "Keine Störung.", 1: "Eine Störung."}.get(n, f"{n} Störungen."),
        "datenstand": "" if stand is None else f"Daten bis {uhr(stand)} ({vor(stand, jetzt)}).",
        "raeume": raeume}

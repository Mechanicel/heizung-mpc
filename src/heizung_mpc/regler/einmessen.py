"""Einmessen: ein neuer Raum fährt einen Tag lang eine feste Pulstabelle statt des Planers.

Damit ein Raum ohne Verlauf schnell ein eigenes Modell bekommt, wählt hier nicht der Planer
Öffnung, Dauer und Zeitpunkt, sondern eine Tabelle (PLAN.md „Einmess-Tag“). Das läuft als
eigener Befehl (`heizung-mpc einmessen`), getrennt vom Dienst der anderen Räume: Es braucht weder
ein Modell noch die Datenbank und kennt nur den einen Raum. Die Messdaten stehen im Verlauf von
Home Assistant, dazu schreibt das Programm die Pulse in eine Datei im Datenordner.

Geöffnet und geschlossen wird das Ventil ausschließlich vom Puls-Skript in Home Assistant, mit
dessen Sicherungen. Gepulst wird nur, wenn der Schalter „Modell steuert“ des Raums an ist; ihn
auszuschalten beendet auch einen laufenden Puls.

Ablauf der Tabelle:
- Der Vorpuls (Nr. 0) fällt in den Anlauf der Hausheizung und legt nichts fest.
- Der Maßpuls (Nr. 1) bestimmt die Bezugsdauer D: so lang, dass ein Puls mit 100 % etwa
  `ZIEL_HUB` bringt. Bleibt er ohne Wirkung, wird er mit doppelter Dauer wiederholt.
- Nr. 2 bis 8 in gemischter Reihenfolge, damit sich Öffnung und Tageszeit nicht vermischen.
  Passt einer gerade nicht unter die Obergrenze, kommt der nächste passende zuerst.
- Nr. 9 bis 11 sind die Prüfpulse für die Abnahme des Modells, sie kommen zuletzt; ab
  `PRUEFPULSE_AB` haben sie Vorrang vor dem Rest der Tabelle.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..daten.ha import fehlertext
from ..konfig import TZ, daten_ordner
from .namen import Namen
from .schreiben import Schreiber

# Räume, die eingemessen werden können. Das Programm liest alles selbst aus Home Assistant und
# braucht weder `entitaeten.RAEUME` noch ein Modell.
RAEUME_NEU = {"BD": "badezimmer"}

D_START_S = 240  # Dauer von Vorpuls und erstem Maßpuls
ZIEL_HUB = 0.8  # K, so viel soll ein Puls mit 100 % und Dauer D bringen
D_GRENZEN_S = (90, 600)
STUFE = 0.2  # K, Raster des Raumfühlers
MASS_VERSUCHE = 3
VERSUCHE = 2  # so oft wird ein Puls begonnen, wenn ihn ein offenes Fenster abbricht
MAX_FEHLSTARTS = 3  # so oft darf das Puls-Skript hintereinander nicht anlaufen
HUB_UNBEKANNT = 1.5  # K, vorsichtige Annahme für D_START_S, solange D nicht feststeht
WARTEN_MIN = (60, 120)  # nach einem Puls: frühestens und spätestens weiter
FOLGE_SPIEL_MIN = 10  # so viel später darf ein Folgepuls kommen, sonst entfällt er
FENSTER_ZU_MIN = 30
FEUCHTE_ANSTIEG = 5.0  # Prozentpunkte in `FEUCHTE_MIN` Minuten: geduscht
FEUCHTE_MIN = 30
NACH_DUSCHEN_MIN = 30
FUEHLER_STUMM_MIN = 180
PRUEFPULSE_AB = "18:00"
RUECKBLICK_H = 4
TAKT_S = 60


@dataclass(frozen=True)
class Schritt:
    nr: int
    oeffnung: int  # %
    faktor: float  # Dauer in Vielfachen von D
    nach_min: int | None = None  # fester Abstand zum vorigen Puls statt Warten auf das Abklingen


VORPULS, MASSPULS = 0, 1
TABELLE = (
    Schritt(VORPULS, 100, 1.0),
    Schritt(MASSPULS, 100, 1.0),
    Schritt(2, 50, 1.0),
    Schritt(3, 100, 0.4),
    Schritt(4, 30, 1.0),
    Schritt(5, 100, 1.0),
    Schritt(6, 20, 2.0),
    Schritt(7, 70, 1.0),
    Schritt(8, 100, 2.5),
    Schritt(9, 40, 2.0),
    Schritt(10, 50, 1.0),
    Schritt(11, 50, 1.0, nach_min=15),
)
PRUEFPULSE = (9, 10, 11)


@dataclass(frozen=True)
class Lage:
    """Was Home Assistant über den Raum meldet. Die Verläufe sind Reihen (Zeit → Wert) der
    letzten Stunden, der erste Wert gilt ab dem Beginn des Ausschnitts."""

    jetzt: pd.Timestamp
    schalter_an: bool
    puls_laeuft: bool
    modus: str
    fuehler: pd.Series
    feuchte: pd.Series
    fenster: pd.Series  # 1 = offen
    gemeldet: pd.Timestamp | None  # letzte Meldung des Raumfühlers


@dataclass(frozen=True)
class Plan:
    """Ergebnis einer Runde: `puls`, `warten`, `zurueck` (Schalter aus) oder `fertig`."""

    art: str
    grund: str
    schritt: Schritt | None = None
    dauer_s: int = 0


def wert_bei(reihe: pd.Series, zeit: pd.Timestamp) -> float:
    vorher = reihe[reihe.index <= zeit]
    return float(vorher.iloc[-1]) if len(vorher) else float("nan")


def zwischen(reihe: pd.Series, von: pd.Timestamp, bis: pd.Timestamp) -> pd.Series:
    """Werte, die zwischen `von` und `bis` galten (auch der schon zu Beginn geltende)."""
    innen = reihe[(reihe.index > von) & (reihe.index <= bis)]
    vorher = reihe[reihe.index <= von].iloc[-1:]
    return pd.concat([vorher, innen]) if len(vorher) else innen


def ende(p: dict) -> pd.Timestamp:
    return pd.Timestamp(p["start"]) + pd.Timedelta(seconds=p["dauer_s"])


def gueltige(pulse: list[dict]) -> list[dict]:
    return [p for p in pulse if not p.get("ungueltig")]


def werte_aus(pulse: list[dict], lage: Lage) -> None:
    """Den letzten Puls fortschreiben: höchster Wert seit dem Beginn, Hub, Fenster offen."""
    if not pulse:
        return
    p = pulse[-1]
    start = pd.Timestamp(p["start"])
    verlauf = zwischen(lage.fuehler, start, lage.jetzt).dropna()
    if len(verlauf) and p.get("vorher") is not None:
        p["spitze"] = float(verlauf.max())
        p["hub"] = round(p["spitze"] - p["vorher"], 2)
    if (zwischen(lage.fenster, start, min(ende(p), lage.jetzt)) > 0).any():
        p["ungueltig"] = "Fenster offen"
    if _minuten(ende(p), lage.jetzt) < WARTEN_MIN[0] and geduscht(lage):
        # der Hub stimmt nicht mehr; nur beim Maßpuls hängt der Rest der Tabelle daran
        p["ungueltig" if p["nr"] == MASSPULS else "gestoert"] = "geduscht"


def bezugsdauer(pulse: list[dict]) -> int | None:
    """D in Sekunden aus dem letzten Maßpuls; None, solange er fehlt oder wiederholt wird."""
    mass = [p for p in gueltige(pulse) if p["nr"] == MASSPULS]
    if not mass:
        return None
    hub = mass[-1].get("hub") or 0.0
    if hub < STUFE - 1e-6:
        return D_GRENZEN_S[1] if len(mass) >= MASS_VERSUCHE else None
    d = mass[-1]["dauer_s"] * ZIEL_HUB / hub
    return int(round(min(max(d, D_GRENZEN_S[0]), D_GRENZEN_S[1]) / 5) * 5)


def geduscht(lage: Lage) -> bool:
    """Ist die Feuchte in den letzten Minuten (samt Nachlauf) sprunghaft gestiegen?"""
    f = lage.feuchte.dropna()
    ab = lage.jetzt - pd.Timedelta(minutes=NACH_DUSCHEN_MIN)
    for zeit, wert in f[(f.index > ab) & (f.index <= lage.jetzt)].items():
        davor = zwischen(f, zeit - pd.Timedelta(minutes=FEUCHTE_MIN), zeit)
        if len(davor) and wert - float(davor.min()) >= FEUCHTE_ANSTIEG:
            return True
    return False


def _offen(pulse: list[dict], nr: int) -> bool:
    eigene = [p for p in pulse if p["nr"] == nr]
    return not gueltige(eigene) and len(eigene) < VERSUCHE


def _minuten(von: pd.Timestamp, bis: pd.Timestamp) -> float:
    return (bis - von).total_seconds() / 60


def _hindernis(lage: Lage) -> str:
    """Warum gerade gar nicht gepulst werden darf (leer: nichts im Weg)."""
    if not lage.schalter_an:
        return "Schalter „Modell steuert“ ist aus"
    if lage.puls_laeuft:
        return "Puls läuft"
    if lage.modus != "heat":
        return f"Thermostat nicht im Modus heat ({lage.modus})"
    if lage.gemeldet is None or _minuten(lage.gemeldet, lage.jetzt) > FUEHLER_STUMM_MIN:
        return "Raumfühler meldet nicht"
    if not len(lage.fuehler.dropna()) or pd.isna(lage.fuehler.iloc[-1]):
        return "kein Wert vom Raumfühler"
    ab = lage.jetzt - pd.Timedelta(minutes=FENSTER_ZU_MIN)
    fenster = zwischen(lage.fenster, ab, lage.jetzt)
    if not len(fenster) or fenster.isna().iloc[-1]:
        return "Fensterkontakt meldet nicht"
    if (fenster > 0).any():
        return f"Fenster offen oder keine {FENSTER_ZU_MIN} min zu"
    if geduscht(lage):
        return "Feuchte gestiegen (Duschen)"
    return ""


def _abgeklungen(pulse: list[dict], lage: Lage) -> str:
    """Warten nach dem letzten Puls: leer, sobald der Fühler nach der Spitze eine Stufe gefallen
    ist (oder der Puls nichts bewirkt hat), frühestens und spätestens nach `WARTEN_MIN`."""
    if not pulse:
        return ""
    p = pulse[-1]
    seit = _minuten(ende(p), lage.jetzt)
    if seit >= WARTEN_MIN[1]:
        return ""
    if seit < WARTEN_MIN[0]:
        return f"wartet {WARTEN_MIN[0]} min nach dem letzten Puls"
    spitze, vorher = p.get("spitze"), p.get("vorher")
    jetzt = float(lage.fuehler.dropna().iloc[-1])
    if spitze is None or vorher is None or spitze <= vorher + 1e-6 \
            or jetzt <= spitze - STUFE + 1e-6:
        return ""
    return "wartet, bis der Fühler nach der Spitze eine Stufe fällt"


def plane(pulse: list[dict], lage: Lage, tag: pd.Timestamp, von: str, bis: str,
          obergrenze: float) -> Plan:
    """Was in dieser Minute zu tun ist. `pulse` sind die bisherigen Pulse (fortgeschrieben mit
    `werte_aus`), `tag` ist der Beginn des Einmess-Tags."""
    uhr = lambda s: tag + pd.Timedelta(hours=int(s[:2]), minutes=int(s[3:]))
    werte = lage.fuehler.dropna()
    if lage.schalter_an and lage.puls_laeuft and len(werte) \
            and float(werte.iloc[-1]) >= obergrenze - 1e-6:
        return Plan("zurueck", f"Einmessen: Obergrenze {obergrenze:.1f} °C im Puls erreicht")
    d = bezugsdauer(pulse)
    if not any(_offen(pulse, s.nr) for s in TABELLE if s.nr > MASSPULS):
        if lage.puls_laeuft or _minuten(ende(pulse[-1]), lage.jetzt) < WARTEN_MIN[0]:
            return Plan("warten", "letzter Puls klingt ab")
        return Plan("fertig", "alle Pulse der Tabelle gefahren")
    if lage.jetzt > uhr(bis) and not lage.puls_laeuft:
        return Plan("fertig", f"Einmess-Tag endet um {bis}")
    if lage.jetzt < uhr(von):
        return Plan("warten", f"Beginn {tag:%d.%m.} {von}")
    if grund := _hindernis(lage):
        return Plan("warten", grund)

    raum = float(werte.iloc[-1])
    letzte = gueltige(pulse)[-1] if gueltige(pulse) else None
    folge = next((s for s in TABELLE if s.nach_min is not None and letzte is not None
                  and letzte["nr"] == s.nr - 1 and _offen(pulse, s.nr)
                  and _minuten(ende(letzte), lage.jetzt) <= s.nach_min + FOLGE_SPIEL_MIN), None)
    if folge is not None and d is not None and raum + ZIEL_HUB * folge.faktor <= obergrenze:
        if _minuten(ende(letzte), lage.jetzt) < folge.nach_min - 0.5:
            return Plan("warten", f"Folgepuls {folge.nach_min} min nach dem vorigen")
        return Plan("puls", "Folgepuls", folge, _dauer(folge, d))
    if grund := _abgeklungen(pulse, lage):
        return Plan("warten", grund)

    if _offen(pulse, VORPULS):
        moeglich = [(TABELLE[VORPULS], D_START_S)]
    elif d is None:
        mass = [p for p in gueltige(pulse) if p["nr"] == MASSPULS]
        moeglich = [(TABELLE[MASSPULS], D_START_S * 2 ** len(mass))]
    else:
        rest = [s for s in TABELLE if s.nr > MASSPULS and s.nach_min is None
                and _offen(pulse, s.nr)]
        pruef = [s for s in rest if s.nr in PRUEFPULSE]
        mess = [s for s in rest if s.nr not in PRUEFPULSE]
        erst = pruef if pruef and (not mess or lage.jetzt >= uhr(PRUEFPULSE_AB)) else mess
        moeglich = [(s, _dauer(s, d)) for s in erst]
        if not moeglich:
            return Plan("fertig", "alle Pulse der Tabelle gefahren")
    for s, dauer in moeglich:
        # vor dem Maßpuls ist die Wirkung unbekannt; danach ist der Hub bei voller Öffnung die
        # vorsichtige Annahme für jede Öffnung. Ein Maßpuls wird nur verlängert, wenn der
        # kürzere nichts bewirkt hat: Auch dann gilt die Annahme für D_START_S.
        hub = HUB_UNBEKANNT if d is None else ZIEL_HUB * s.faktor
        if raum + hub <= obergrenze + 1e-6:
            return Plan("puls", f"Nr. {s.nr}", s, dauer)
    return Plan("warten", f"Raum zu warm für den nächsten Puls (Obergrenze {obergrenze:.1f} °C)")


def _dauer(s: Schritt, d: int) -> int:
    return int(min(max(round(s.faktor * d / 5) * 5, 30), 1800))


# ---------------------------------------------------------------- Home Assistant und Ablauf


def _reihe(eintraege: list[dict], wandle: Callable[[str], float]) -> pd.Series:
    zeiten, werte = [], []
    for e in eintraege:
        try:
            wert = wandle(e["state"])
        except (KeyError, ValueError):
            wert = float("nan")  # unavailable/unknown ist eine Lücke, kein Wert
        zeiten.append(pd.Timestamp(e.get("last_changed") or e["last_updated"]).tz_convert(TZ))
        werte.append(wert)
    return pd.Series(werte, index=pd.DatetimeIndex(zeiten, tz=TZ), dtype=float).sort_index()


def _kontakt(zustand: str) -> float:
    return {"on": 1.0, "off": 0.0}[zustand] if zustand in ("on", "off") else float("nan")


def lies_lage(ha, kuerzel: str, namen: Namen, jetzt: pd.Timestamp) -> Lage:
    r = RAEUME_NEU[kuerzel]
    fuehler = f"sensor.temperatursensor_{r}_temperature"
    feuchte = f"sensor.temperatursensor_{r}_humidity"
    fenster = f"binary_sensor.fenstersensor_{r}_contact"
    zustaende = {z["entity_id"]: z for z in ha.get("/api/states")}
    ab = (jetzt - pd.Timedelta(hours=RUECKBLICK_H)).tz_convert("UTC")
    verlauf = {}
    for liste in ha.get(f"/api/history/period/{ab:%Y-%m-%dT%H:%M:%S}+00:00", {
            "filter_entity_id": f"{fuehler},{feuchte},{fenster}",
            "end_time": f"{jetzt.tz_convert('UTC'):%Y-%m-%dT%H:%M:%S}+00:00",
            "no_attributes": ""}):
        if liste:
            verlauf[liste[0]["entity_id"]] = liste
    zustand = lambda e: (zustaende.get(e) or {}).get("state", "")
    meldungen = [pd.Timestamp(z.get("last_reported") or z["last_updated"]).tz_convert(TZ)
                 for e in (fuehler, feuchte) if (z := zustaende.get(e))
                 and z["state"] not in ("unavailable", "unknown")]
    return Lage(jetzt, zustand(namen.schalter[kuerzel]) == "on",
                zustand(namen.puls[kuerzel]) == "on", zustand(f"climate.thermostat_{r}"),
                _reihe(verlauf.get(fuehler, []), float), _reihe(verlauf.get(feuchte, []), float),
                _reihe(verlauf.get(fenster, []), _kontakt), max(meldungen, default=None))


def stand_datei(kuerzel: str, tag: pd.Timestamp) -> Path:
    return daten_ordner() / "einmessen" / f"{kuerzel}_{tag:%Y-%m-%d}.json"


def lade_stand(datei: Path) -> list[dict]:
    return json.loads(datei.read_text(encoding="utf-8"))["pulse"] if datei.exists() else []


def schreibe_stand(datei: Path, pulse: list[dict]) -> None:
    datei.parent.mkdir(parents=True, exist_ok=True)
    neu = datei.with_suffix(".neu")
    neu.write_text(json.dumps({"bezugsdauer_s": bezugsdauer(pulse), "pulse": pulse},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(neu, datei)


def lauf(ha, schreiber: Schreiber | None, namen: Namen, kuerzel: str, tag: pd.Timestamp,
         von: str = "04:00", bis: str = "21:30", obergrenze: float = 23.0, ausgabe=print,
         uhr: Callable[[], pd.Timestamp] = lambda: pd.Timestamp.now(tz=TZ),
         schlafe: Callable[[float], None] = time.sleep) -> list[dict]:
    """Die Tabelle abfahren, bis sie fertig ist oder der Einmess-Tag endet. Ohne Schreiber
    (`--probe`) wird einmal geplant und nichts geschrieben. Der Stand liegt vor dem Auslösen auf
    der Platte: Nach einem Neustart läuft kein Puls doppelt."""
    datei = stand_datei(kuerzel, tag)
    pulse = lade_stand(datei)
    letzter_grund, fehlstarts = "", 0
    while True:
        try:
            lage = lies_lage(ha, kuerzel, namen, uhr())
            werte_aus(pulse, lage)
            p = plane(pulse, lage, tag, von, bis, obergrenze)
        except Exception as e:
            meldung, abgelehnt = fehlertext(e)
            if abgelehnt or schreiber is None:
                raise  # abgelehnter Zugang: nicht weiter anfragen (Sperre der Adresse)
            ausgabe(f"{kuerzel}: {meldung}")
            schlafe(TAKT_S)
            continue
        if p.grund != letzter_grund:
            ausgabe(f"{kuerzel}: {p.art} – {p.grund}")
            letzter_grund = p.grund
        if schreiber is None:
            return pulse
        if p.art == "fertig":
            schreibe_stand(datei, pulse)
            return pulse
        if p.art == "zurueck":
            schreiber.zurueck(kuerzel, p.grund)
        elif p.art == "puls":
            pulse.append({"nr": p.schritt.nr, "oeffnung": p.schritt.oeffnung,
                          "dauer_s": p.dauer_s, "start": lage.jetzt.isoformat(),
                          "vorher": float(lage.fuehler.dropna().iloc[-1])})
            schreibe_stand(datei, pulse)
            try:
                schreiber.puls(kuerzel, p.schritt.oeffnung, p.dauer_s)
                schlafe(10)
                laeuft = lies_lage(ha, kuerzel, namen, uhr()).puls_laeuft
            except Exception as e:
                meldung, abgelehnt = fehlertext(e)
                if abgelehnt:
                    raise
                # Ob der Puls läuft, ist offen: wie ein gefahrener behandeln, nicht wiederholen
                ausgabe(f"{kuerzel}: Nr. {p.schritt.nr} nicht bestätigt ({meldung})")
                pulse[-1]["unbestaetigt"] = True
                laeuft = True
            if laeuft:
                fehlstarts = 0
                ausgabe(f"{kuerzel}: Nr. {p.schritt.nr} läuft, {p.schritt.oeffnung} % für "
                        f"{p.dauer_s} s bei {pulse[-1]['vorher']:.1f} °C")
            else:
                pulse.pop()
                fehlstarts += 1
                ausgabe(f"{kuerzel}: Puls-Skript ist nicht angelaufen ({fehlstarts}.)")
                if fehlstarts >= MAX_FEHLSTARTS:
                    schreibe_stand(datei, pulse)
                    raise RuntimeError("Puls-Skript läuft nicht an – Einmessen beendet")
            letzter_grund = ""
        schreibe_stand(datei, pulse)
        schlafe(TAKT_S)

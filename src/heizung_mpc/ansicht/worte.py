"""Wörter und Zahlen der Oberfläche. Ein Wort hat eine Bedeutung:

- **passt**: Der Fühler liegt höchstens 0,1 K neben dem Soll (`regelguete.zustand`).
- **0,2 K über Soll / unter Soll**: mehr als 0,1 K daneben, neutral.
- **heizt auf / kühlt ab**: Zusatz, solange das aktuelle Soll noch nicht erreicht war.
- **zu warm / zu kalt**: nur, wenn die Rückgabe-Grenze des Reglers erreicht ist
  (`regler.abbruch`); dann ist es eine Störung.
"""

from __future__ import annotations

import math

import pandas as pd

from ..bewertung import regelguete as rg
from ..entitaeten import RAUMNAMEN
from ..konfig import TZ

NBSP = " "
MIT_ARTIKEL = {"WZ": "Das Wohnzimmer", "SZ": "Das Schlafzimmer", "KU": "Die Küche",
               "AZ": "Das Arbeitszimmer", "BD": "Das Badezimmer"}
KURZNAMEN = {"WZ": "Wohnen", "SZ": "Schlafen", "KU": "Küche", "AZ": "Arbeiten", "BD": "Bad"}
ZAHLWORT = {1: "Ein", 2: "Zwei", 3: "Drei", 4: "Vier", 5: "Fünf"}


def fehlt(wert) -> bool:
    return wert is None or bool(pd.isna(wert)) or (
        isinstance(wert, float) and not math.isfinite(wert))


def zahl(wert, stellen: int = 1, einheit: str = "", vorzeichen: bool = False) -> str:
    """Zahl mit Komma und geschütztem Leerzeichen vor der Einheit; „–“, wenn sie fehlt."""
    if fehlt(wert):
        return "–"
    t = f"{float(wert):{'+' if vorzeichen else ''}.{stellen}f}".replace(".", ",")
    if t.strip("+-0,") == "":  # „-0,0“ → „0,0“
        t = t.lstrip("+-")
    return t.replace("-", "−") + (NBSP + einheit if einheit else "")


def prozent(anteil) -> str:
    return "–" if fehlt(anteil) else f"{100 * float(anteil):.0f}{NBSP}%"


def lokal(zeit) -> pd.Timestamp | None:
    """Zeitpunkt in Ortszeit (auch aus Text wie im letzten Takt des Reglers)."""
    if zeit is None or zeit == "" or pd.isna(zeit):
        return None
    t = pd.Timestamp(zeit)
    return (t.tz_localize("UTC") if t.tzinfo is None else t).tz_convert(TZ)


def uhr(zeit, sekunden: bool = False) -> str:
    t = lokal(zeit)
    return "–" if t is None else f"{t:%H:%M:%S}" if sekunden else f"{t:%H:%M}"


def wann(zeit, jetzt: pd.Timestamp) -> str:
    """„14:24“, „gestern 14:24“ oder „13.12. 14:24“."""
    t = lokal(zeit)
    if t is None:
        return "–"
    tage = (jetzt.tz_convert(TZ).normalize() - t.normalize()).days
    return (f"{t:%H:%M}" if tage == 0 else f"gestern {t:%H:%M}" if tage == 1
            else f"{t:%d.%m. %H:%M}")


def dauer(sekunden) -> str:
    """„85 s“ oder „4 min 40 s“."""
    s = max(round(float(sekunden)), 0)
    if s < 120:
        return f"{s}{NBSP}s"
    m, r = divmod(s, 60)
    return f"{m}{NBSP}min" + (f" {r}{NBSP}s" if r else "")


def vor(zeit, jetzt: pd.Timestamp) -> str:
    """„vor 20 s“, „vor 7 min“, „vor 3 h 2 min“."""
    s = max((jetzt - lokal(zeit)).total_seconds(), 0)
    if s < 120:
        return f"vor {s:.0f}{NBSP}s"
    if s < 7200:
        return f"vor {s / 60:.0f}{NBSP}min"
    h, m = divmod(int(s // 60), 60)
    return f"vor {h}{NBSP}h {m}{NBSP}min" if h < 48 else f"vor {h // 24} Tagen"


def puls(oeffnung, dauer_s) -> str:
    return f"{float(oeffnung):.0f}{NBSP}% für {float(dauer_s):.0f}{NBSP}s"


def abstand(fuehler, soll) -> str:
    """„Passt“, „0,2 K unter Soll“ oder „0,2 K über Soll“."""
    if fehlt(fuehler) or fehlt(soll):
        return "Kein Wert"
    z = float(rg.zustand(fuehler, soll))
    if z == 0:
        return "Passt"
    return f"{zahl(abs(float(fuehler) - float(soll)), 1, 'K')} {'über' if z > 0 else 'unter'} Soll"


def unterwegs(zustand, halten: bool, gueltig: bool = True) -> str:
    """Zusatz, solange der Raum das aktuelle Soll noch nicht erreicht hat."""
    if halten or not gueltig or fehlt(zustand) or zustand == 0:
        return ""
    return "heizt auf" if zustand < 0 else "kühlt ab"


def tagesbilanz(anteile: dict) -> str:
    """„84 % am Soll, 16 % unter Soll, nie über Soll“ (Anteile aus `regelguete`)."""
    if not anteile or anteile["halte_min"] < 1:
        return "Das Soll wurde heute noch nicht erreicht."
    teile = [f"{prozent(anteile['am_soll'])} am Soll"]
    for wert, name in ((anteile["zu_kalt"], "unter Soll"), (anteile["ueber"], "über Soll")):
        teile.append(f"nie {name}" if wert == 0 else
                     f"unter 1{NBSP}% {name}" if wert < 0.005 else f"{prozent(wert)} {name}")
    return ", ".join(teile)


def _menge(raeume: list[str], eins: str, viele: str) -> str:
    """„Die Küche heizt auf.“ / „Zwei Räume heizen auf.“"""
    if len(raeume) == 1:
        return f"{MIT_ARTIKEL[raeume[0]]} {eins}."
    return f"{ZAHLWORT.get(len(raeume), str(len(raeume)))} Räume {viele}."


def kopfsatz(raeume: dict[str, dict], regler_steht: bool, zurueck: list[str]) -> str:
    """Ein bis zwei Sätze zur Lage. `raeume[k]`: zustand (−1/0/+1/NaN), unterwegs, fenster."""
    if regler_steht:
        return "Der Regler entscheidet nicht mehr."
    if zurueck:
        return (f"{MIT_ARTIKEL[zurueck[0]]} hat der Blueprint übernommen." if len(zurueck) == 1
                else f"{ZAHLWORT.get(len(zurueck), str(len(zurueck)))} Räume hat der Blueprint "
                     "übernommen.")
    if not raeume:
        return "Noch keine Daten."
    gruppen: dict[str, list[str]] = {n: [] for n in
                                     ("fenster", "heizt auf", "kühlt ab", "unter", "über", "passt")}
    for k, r in raeume.items():
        z = r.get("zustand")
        name = ("fenster" if r.get("fenster") else r["unterwegs"] if r.get("unterwegs")
                else None if fehlt(z) else {0: "passt", -1: "unter", 1: "über"}[int(z)])
        if name:
            gruppen[name].append(k)
    if len(gruppen["passt"]) == len(raeume):
        return "Alle Räume passen."
    saetze = []
    if gruppen["passt"]:
        saetze.append(_menge(gruppen["passt"], "passt", "passen"))
    for name, eins, viele in (("fenster", "lüftet", "lüften"), ("heizt auf", "heizt auf", "heizen auf"),
                              ("kühlt ab", "kühlt ab", "kühlen ab"),
                              ("unter", "liegt unter Soll", "liegen unter Soll"),
                              ("über", "liegt über Soll", "liegen über Soll")):
        if gruppen[name]:
            saetze.append(_menge(gruppen[name], eins, viele))
    return " ".join(saetze[:2])


def raumname(k: str) -> str:
    return RAUMNAMEN.get(k, k)

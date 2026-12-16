"""Bereich „Räume“, Rechnung: ein Raum zu einem frei wählbaren Zeitpunkt.

Gerechnet wird wie im Regler: dasselbe aktive Modell, derselbe Filter mit denselben Messungen,
dieselbe Vorhersage (`regler.planer.Rechnung`) – nur mit dem, was zum Zeitpunkt bekannt war. Ohne
eigenen Puls gelten im Rückblick die tatsächlich gefahrenen Ventilbefehle, ab jetzt der Rest
eines laufenden Pulses und danach nichts mehr. „Puls durchrechnen“ fragt den Planer
(`regler.planer.beurteile`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..bewertung import regelguete as rg
from ..daten.ventil import puls_je_minute
from ..konfig import TZ
from ..modell.raumdaten import RaumDaten
from ..regler import planer
from ..regler.sperre import soll_hebt_auf, sperre_bis, wartegrund
from .daten import sollreihe
from .worte import NBSP, puls, tagesbilanz, uhr, zahl

MINUTE = pd.Timedelta(minutes=1)


@dataclass
class Lage:
    """Ein Raum zu einem Zeitpunkt."""

    raum: str
    d: RaumDaten
    schnitt: pd.Timestamp  # bis hier (ausschließlich) kennt die Rechnung Messungen
    ende: pd.Timestamp  # erste Minute ohne Daten = „jetzt“
    s: int  # letzte bekannte Minute (Position in d)
    soll: float
    warten: str  # Grund des Dienstes, gerade nicht zu planen
    letzter: dict | None  # letzter Puls vor dem Zeitpunkt (Protokoll des Reglers)
    laeuft: bool  # … und er läuft noch

    @property
    def ist_jetzt(self) -> bool:
        return self.schnitt >= self.ende


@dataclass
class Vorhersage:
    """Vorhersage je Minute ab dem Zeitpunkt, mit der halben Breite des 95-%-Bandes."""

    zeiten: pd.DatetimeIndex
    mitte: np.ndarray
    halb: np.ndarray
    ohne: np.ndarray | None  # beim Durchrechnen: dasselbe ohne den Puls
    temperatur: float  # geschätzter Fühlerwert
    stand: pd.Timestamp  # Minute, für die er gilt
    urteil: planer.Urteil | None


def fruehester(d: RaumDaten) -> pd.Timestamp:
    """Ab hier lässt sich rechnen (der Filter braucht ein paar Stunden Vorlauf)."""
    return min(d.index[0] + pd.Timedelta(hours=3), d.index[-1] + MINUTE)


def lage(d: RaumDaten, raum: str, schnitt: pd.Timestamp | None = None, letzter=None) -> Lage:
    """`letzter`: Funktion, die zu einem Zeitpunkt den letzten Puls davor liefert
    (`abfragen.letzter_puls`: ts, steuert, daten) oder None."""
    ende = d.index[-1] + MINUTE
    t = ende if schnitt is None else pd.Timestamp(schnitt).tz_convert(TZ).floor("min")
    t = min(max(t, fruehester(d)), ende)
    s = int(d.index.searchsorted(t)) - 1
    soll_verlauf = sollreihe(d.df).to_numpy(dtype=float)
    # das Soll, das in der gewählten Minute gilt: Das Raster zeigt den Stand zum Minutenbeginn,
    # ein Sprung um 7:00:05 Uhr steht also erst in der Minute danach
    soll = float(soll_verlauf[min(s + 2, len(soll_verlauf) - 1)])
    p = letzter(t) if letzter is not None else None
    laeuft, warten = False, ""
    if p is not None:
        start, x = p["ts"], p["daten"]
        laeuft = bool(p["steuert"]) and t < start + pd.Timedelta(
            seconds=float(x.get("dauer_s") or 0))
        bis = sperre_bis(start, x.get("spitze_min"))
        if soll_hebt_auf(bis, t, laeuft, soll, x.get("soll")):
            bis = None
        # gewartet wird, wenn die Spitze auch am Ende der gewählten Minute noch aussteht
        warten = wartegrund(t if t >= ende else t + MINUTE, bis, laeuft)
    return Lage(raum, d, t, ende, s, soll, warten, p, laeuft)


def kommende_befehle(la: Lage, m, u0: float, v: planer.Vorgaben) -> np.ndarray:
    """Wirksame Öffnung je Minute ab dem Zeitpunkt, soweit bekannt: im Rückblick die
    gefahrenen Befehle, ab jetzt der Rest eines laufenden Pulses."""
    if not la.ist_jetzt:
        return np.asarray(m.u_wirksam(la.d), dtype=float)[la.s + 1:]
    if not la.laeuft:
        return np.zeros(0)
    x = la.letzter["daten"]
    ende = la.letzter["ts"] + pd.Timedelta(seconds=float(x["dauer_s"]) + v.verzug_zu_s)
    rest = (ende - la.schnitt).total_seconds()
    if rest <= 0:
        return np.zeros(0)
    return np.asarray(m.wirksam(float(x["oeffnung"]) / 100.0, u0, puls_je_minute(0.0, rest)),
                      dtype=float)


def vorhersage(la: Lage, m, c: dict, eigener: tuple[float, float] | None = None,
               v: planer.Vorgaben | None = None) -> Vorhersage:
    """`eigener`: (Öffnung in Prozent, Dauer in s) eines Pulses zum Durchrechnen."""
    v = v or planer.Vorgaben()
    bekannt = la.d.ausschnitt(la.d.index[0], la.schnitt)
    zeiten = pd.DatetimeIndex(la.schnitt + pd.to_timedelta(np.arange(v.horizont_min), unit="min"))
    stand = la.d.index[la.s]
    if eigener is not None:
        u = planer.beurteile(bekannt, m, c, la.soll, eigener[0] / 100.0, float(eigener[1]), v,
                             warten=la.warten)
        return Vorhersage(zeiten, u.mit, u.halb95, u.ohne, u.temperatur, stand, u)
    r = planer.Rechnung(bekannt, m, c, la.soll, v, 60.0)
    mitte, halb = r.mit_befehlen(kommende_befehle(la, m, r.u0, v))
    return Vorhersage(zeiten, mitte, halb, None, r.temperatur, stand, None)


# ---------------------------------------------------------------- Texte

FAST_SO_GUT = 1.05  # Kosten höchstens 5 % über denen des besten Pulses
SPERRTEXT = {
    "Puls läuft": "Es läuft schon ein Puls.",
    "Fenster offen oder Lüften erkannt": "Das Fenster ist offen, oder er hat Lüften erkannt.",
    "Ventil ist offen": "Das Ventil ist noch offen.",
    "Fühler meldet über Soll": "Der Fühler meldet schon mehr als das Soll.",
    "Nachtpause der Hausheizung laut Modell":
        "In der Nachtpause der Hausheizung kommt laut Modell kein warmes Wasser.",
    "kein Soll oder kein Zustand": "Es fehlt ein Soll oder ein Wert des Fühlers.",
}


def urteil_text(u: planer.Urteil, schnitt: pd.Timestamp, v: planer.Vorgaben | None = None
                ) -> dict[str, str]:
    """Das Urteil des Planers in Worten: satz, grund, zahlen."""
    v = v or planer.Vorgaben()
    p, statt = u.planer, ""
    if p is not None:
        wann = "jetzt" if p["start_min"] == 0 else f"in {p['start_min']}{NBSP}min"
        statt = f"{wann} {puls(p['oeffnung'], p['dauer_s'])}"
    sperre = SPERRTEXT.get(u.grund) or f"{u.grund[:1].upper()}{u.grund[1:]}."
    grund = {
        "gesperrt": sperre,
        "oeffnung": (f"Die Öffnung ist zu klein: Mindestens {u.kleinste_oeffnung}{NBSP}%, denn "
                     f"bis {zahl(u.totbereich, 0, '%')} fließt laut Modell kein Wasser."),
        "dauer": f"Erlaubt sind {v.dauer_min_s} bis {v.dauer_max_s}{NBSP}s.",
        "versuch": (f"Heute läuft der Versuch auf warmem Heizkörper, da plant er nur mit "
                    f"100{NBSP}% Öffnung (bis {pd.Timestamp(v.versuch_bis):%d.%m.})."),
        "grenze": (f"Die obere Grenze (80{NBSP}%) läge bei {zahl(u.oben, 2, '°C')}. Erlaubt sind "
                   f"{zahl(u.grenze, 2, '°C')}, also Soll + {zahl(v.grenze_ueber_soll, 1, 'K')}."),
        "nutzen": (f"Über seinen Zyklus von {u.zyklus_min}{NBSP}min bringt er nicht mehr als "
                   "Nichtstun."),
        "besser": (f"Erlaubt wäre er, und fast so günstig wie der beste: {statt}."
                   if p is not None and u.kosten <= FAST_SO_GUT * p["kosten"]
                   else f"Erlaubt wäre er. Günstiger ist {statt}."),
        "passt": "Nichts sperrt, die Grenze hält, und kein anderer Puls ist günstiger.",
    }[u.regel]
    if u.regel in ("oeffnung", "dauer", "versuch", "grenze", "nutzen"):
        grund += f" Er nähme {statt}." if statt else " Er würde gerade gar nicht heizen."
    z, ab = float(rg.zustand(u.spitze, u.soll)), abs(u.spitze - u.soll)
    gegen = ("am Soll" if z == 0 else f"{zahl(ab, 2, 'K')} {'über' if z > 0 else 'unter'} Soll")
    return {
        "satz": ("Der Planer würde ihn senden." if u.senden
                 else "Der Planer würde ihn nicht senden."),
        "grund": grund,
        "zahlen": (f"Höchster Wert {zahl(u.spitze, 2, '°C')} um "
                   f"{uhr(schnitt + pd.Timedelta(minutes=max(u.spitze_min - 1, 0)))} ({gegen}), "
                   f"obere Grenze (80{NBSP}%) {zahl(u.oben, 2, '°C')}."),
    }


def entscheidung_text(takt: dict | None, letzter: dict | None = None) -> str:
    """Die letzte Entscheidung des Dienstes in Worten; ohne letzten Takt (Labor) der letzte
    Eintrag seines Protokolls."""
    if not takt and letzter:
        x = letzter["daten"] or {}
        was = x.get("grund") if letzter["art"] != "puls" else puls(x["oeffnung"], x["dauer_s"])
        takt = {"art": letzter["art"], "grund": was}
    if not takt:
        return "–"
    art, grund = takt.get("art"), takt.get("grund") or ""
    vorspann = {"puls": "Puls gesendet, ", "probe": "Nur geplant, nicht gesendet: ",
                "zurueck": "Raum zurückgegeben: ", "fehler": "Nicht gerechnet: "}.get(art)
    if vorspann:
        return vorspann + grund
    if grund == planer.KEIN_PULS:
        return "Kein Puls nötig"
    return (grund[:1].upper() + grund[1:]) or "–"


def naechster_puls(takt: dict | None) -> str:
    if not takt:
        return "–"
    if not takt.get("steuert"):
        return "legt der Blueprint fest"
    if takt.get("puls_laeuft"):
        return "erst nach dem laufenden Puls"
    frei = takt.get("naechster_puls_ab")
    if frei and pd.Timestamp(frei) > pd.Timestamp(takt["zeit"]):
        return f"frühestens {uhr(frei)}"
    return "jetzt möglich"


def letzter_puls(stand: dict | None) -> dict | None:
    """Erwartet gegen gemessen zum letzten Puls des Protokolls (`abfragen.regler_stand`)."""
    p = (stand or {}).get("puls")
    if not p:
        return None
    x = p["daten"]
    return {"zeit": p["ts"], "gesendet": bool(p["steuert"]),
            "was": puls(x.get("oeffnung") or 0, x.get("dauer_s") or 0),
            "start": f"bei {zahl(x.get('temperatur'), 2, '°C')}, Soll {zahl(x.get('soll'), 1, '°C')}",
            "spitze": zahl(x.get("spitze"), 2), "grenze": zahl(x.get("oben"), 2),
            "gemessen": zahl(stand.get("gemessen_max"), 1), "versuch": x.get("versuch") or ""}


# ---------------------------------------------------------------- Tagesbilanz


def je_minute(d: RaumDaten, bis: pd.Timestamp, tage: int = 2) -> pd.DataFrame:
    """Regelgüte je Minute der letzten `tage` Tage bis `bis` (`regelguete.je_minute`)."""
    von = bis.normalize() - pd.Timedelta(days=tage - 1)
    df = d.df[(d.df.index >= von) & (d.df.index < bis)]
    return rg.je_minute(df) if len(df) else pd.DataFrame()


def bilanz(minuten: pd.DataFrame, df: pd.DataFrame, tag: pd.Timestamp) -> dict:
    """Anteile am Soll und Zahl der Pulse eines Tages, getrennt danach, wer steuerte."""
    g = minuten[minuten.index.normalize() == tag] if len(minuten) else minuten
    if g.empty:
        return {"text": "Keine Daten für diesen Tag.", "pulse": ""}
    oeffnen = g["oeffnen"].to_numpy(dtype=bool)
    modell = (df["modell_steuert"].reindex(g.index).fillna(False).to_numpy(dtype=bool)
              if "modell_steuert" in df else np.zeros(len(g), dtype=bool))
    n, vom_blueprint = int(oeffnen.sum()), int((oeffnen & ~modell).sum())
    text = "kein Puls" if n == 0 else f"{n} Puls" + ("e" if n > 1 else "")
    if n and vom_blueprint:
        text += ", alle vom Blueprint" if vom_blueprint == n else f", {vom_blueprint} vom Blueprint"
    anteile = rg._anteile(g)
    return {"text": tagesbilanz(anteile), "pulse": text, "anteile": anteile}

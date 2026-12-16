"""Bereich „Betrieb“: Ergebnis des Nachtrainings, Läufe, Deploy."""

from __future__ import annotations

import pandas as pd
from sqlalchemy import Engine, text

from .. import abfragen
from ..aktive_modelle import MIN_STARTS, RAND_K
from ..entitaeten import RAEUME
from ..konfig import TZ
from ..modelltabelle import ZEILEN
from .stoerungen import LAUF_NAMEN
from .worte import NBSP, raumname, wann, zahl

# Was die Sicherung des Nachtrainings wirklich prüft (`aktive_modelle.pruefe_vortag`)
SICHERUNG_TEXT = (
    "Mittlere Abweichung der 60-min-Vorhersage am Vortag. Ein neues Modell wird nur aktiv, wenn "
    f"es höchstens {zahl(RAND_K, 2, 'K')} schlechter ist als das bisherige. Der Vergleich "
    f"entfällt nach einer Änderung am Rezept und bei weniger als {MIN_STARTS} Startpunkten.")
OHNE_VERGLEICH = "Rezept geändert, ohne Vergleich aktiviert"


def sprung_texte(spruenge: dict[str, list[float]]) -> list[str]:
    """„Rauschen Heizkörper von 0,042 auf 0,564“ je gesprungener Größe."""
    info = {z.name: z for z in ZEILEN}
    erg = []
    for n, (alt, neu) in spruenge.items():
        z = info.get(n)
        name = n if z is None else z.label.removeprefix("Filter-Stellgröße: ")
        f = 1.0 if z is None else z.faktor
        a, b = (f"{x * f:.3g}".replace(".", ",") for x in (alt, neu))
        erg.append(f"{name} von {a} auf {b}" + ("" if z is None or not z.einheit
                                              else f"{NBSP}{z.einheit}"))
    return erg


def nachtraining(eng: Engine) -> dict | None:
    """Ergebnis des letzten erfolgreichen Nachtrainings je Raum."""
    with eng.connect() as c:
        lauf = c.execute(text("SELECT id, start, ende FROM laeufe WHERE art = 'nachtraining' "
                              "AND status = 'ok' ORDER BY id DESC LIMIT 1")).first()
        if lauf is None:
            return None
        zeilen = c.execute(text("SELECT id, raum, zusatz FROM modelle WHERE lauf_id = :l "
                                "AND stufe = 'final'"), {"l": lauf.id}).all()
    je = {z.raum: z for z in zeilen}
    raeume = []
    for k in (k for k in RAEUME if k in je):
        z = je[k].zusatz or {}
        s = z.get("sicherung") or {}
        raeume.append({"raum": k, "name": raumname(k), "modell_id": je[k].id,
                       "aktiviert": "abgelehnt" not in z, "bisher": s.get("alt"),
                       "neu": s.get("neu"),
                       "grund": z.get("abgelehnt") or s.get("grund") or OHNE_VERGLEICH,
                       "spruenge": sprung_texte(z.get("spruenge") or {})})
    return {"start": lauf.start, "ende": lauf.ende, "raeume": raeume}


def ansicht(eng: Engine, konfig, jetzt: pd.Timestamp | None = None) -> dict:
    jetzt = jetzt or pd.Timestamp.now(tz=TZ)
    ergebnis = nachtraining(eng)
    probleme = [p for p in abfragen.lauf_probleme(eng, jetzt) if p["problem"] != "hinweis"] if (
        konfig.app_mode == "prod") else []
    laeufe = [{"wann": wann(z.start, jetzt), "was": LAUF_NAMEN.get(z.art, z.art),
               "dauer": "" if pd.isna(z.ende) else
               f"{(z.ende - z.start).total_seconds():.0f}{NBSP}s",
               "status": {"ok": "in Ordnung", "fehler": "Fehler"}.get(z.status, z.status),
               "meldung": z.meldung or ""}
              for z in abfragen.letzte_laeufe(eng, 12, naechtlich=True).itertuples()]
    nicht = [r for r in (ergebnis or {}).get("raeume", []) if not r["aktiviert"]]
    if probleme:
        satz = "Beim nächtlichen Lauf ist etwas schiefgegangen."
    elif ergebnis is None:
        satz = "Noch kein Nachtraining."
    elif nicht:
        satz = "Der nächtliche Lauf ist durch, aber nicht jedes neue Modell wurde aktiv."
    else:
        satz = "Der nächtliche Lauf war in Ordnung."
    return {"satz": satz, "nachtraining": ergebnis, "laeufe": laeufe, "probleme": probleme,
            "unter": "" if ergebnis is None else
            f"Nachtraining fertig: {wann(ergebnis['ende'], jetzt)}.",
            "sicherung": SICHERUNG_TEXT,
            "deploy": [e | {"wann": wann(e["zeit"], jetzt)}
                       for e in abfragen.deploy_eintraege(konfig.deploy_protokoll)]}

"""Bereich „Räume“, Anzeige: die Zeitleiste eines Raums als Diagrammdaten und alles daneben.

Bis zum gewählten Zeitpunkt steht das Gemessene, danach die Vorhersage; liegt er in der
Vergangenheit, läuft das Gemessene zum Vergleich weiter. Das Zeitfenster ist am gewählten Zeitpunkt
ausgerichtet, nicht am Jetzt.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sqlalchemy import Engine

from .. import abfragen
from ..bewertung import regelguete as rg
from ..bewertung.bewerten import aktives_modell
from ..entitaeten import raeume_mit_kontakt
from ..konfig import TZ
from ..modell.mehrschritt import situationen
from ..modell.raumdaten import RaumDaten
from ..regler import planer
from . import diagramm as dg
from .daten import letzter_wert, raumdaten, sollreihe
from .raum import (
    MINUTE,
    Lage,
    Vorhersage,
    bilanz,
    fruehester,
    je_minute,
    lage,
    letzter_puls,
    urteil_text,
    vorhersage,
)
from .worte import NBSP, abstand, raumname, unterwegs, wann, zahl

VORHER_H, NACHHER_H = 5, 2  # Zeitfenster um den gewählten Zeitpunkt
# zuschaltbare Kurven: Spalte → (Name, Nachkommastellen, Einheit, Faktor)
WEITERE = {"feuchte": ("Luftfeuchte", 0, " %", 1.0), "aussen": ("Außentemperatur", 1, "°", 1.0),
           "sonne": ("Sonne", 0, " %", 100.0),
           "extern": ("An das Thermostat gesendet", 1, "°", 1.0)}


def fenster_um(schnitt: pd.Timestamp, ganzer_tag: bool) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Gezeigter Zeitraum: am gewählten Zeitpunkt ausgerichtet, damit rechts davon genau die
    Vorhersage Platz hat und nichts leer bleibt – oder der ganze Kalendertag."""
    if ganzer_tag:
        tag = (schnitt - MINUTE).normalize()
        return tag, (tag + pd.Timedelta(hours=36)).normalize()
    return schnitt - pd.Timedelta(hours=VORHER_H), schnitt + pd.Timedelta(hours=NACHHER_H)


def _maske(df: pd.DataFrame, spalte: str) -> pd.Series:
    if spalte not in df:
        return pd.Series(False, index=df.index)
    return df[spalte].fillna(False).astype(bool)


def lueftspannen(df: pd.DataFrame, raum: str) -> tuple[list, list]:
    """(Fenster offen laut Kontakt, Lüften vermutet). Räume ohne eigenen Kontakt haben nur
    „Lüften vermutet“: aus dem Temperatursturz, oder weil alle drei Kontakte der Wohnung
    gleichzeitig offen sind."""
    offen, vermutet = _maske(df, "fenster_offen"), _maske(df, "lueften_vermutet")
    if raum in raeume_mit_kontakt():
        return dg.spannen(offen), dg.spannen(vermutet & ~offen)
    return [], dg.spannen(vermutet | offen)


def _hinweise(df: pd.DataFrame, raum: str) -> list[list]:
    """Was beim Ablesen dabeisteht: Markierungen des Minutenrasters als Text."""
    offen, vermutet = lueftspannen(df, raum)
    erg = [[a, b, "Fenster offen"] for a, b in offen]
    erg += [[a, b, "Lüften vermutet"] for a, b in vermutet]
    for spalte, text in (("nach_lueften", "nach Lüften"), ("kochen", "Kochen erkannt"),
                         ("thermostat_aus", "Thermostat aus"), ("ausschluss", "Ausschluss")):
        erg += [[a, b, text] for a, b in dg.spannen(_maske(df, spalte))]
    if "fit_ok" in df:
        erg += [[a, b, "nicht im Training"] for a, b in dg.spannen(~_maske(df, "fit_ok"))]
    return erg


def _steuert(df: pd.DataFrame) -> list[list]:
    if "modell_steuert" not in df or not len(df):
        return []
    m = _maske(df, "modell_steuert")
    return sorted([[a, b, "Modell"] for a, b in dg.spannen(m)]
                  + [[a, b, "Blueprint"] for a, b in dg.spannen(~m)])


def _heizt_text(df: pd.DataFrame, u: pd.Series) -> list[list]:
    """Heizt das Thermostat? Und wo Ventil und Thermostat sich widersprechen."""
    heizt = pd.Series(np.nan_to_num(u.to_numpy(dtype=float)) > 0, index=df.index)
    offen = df["ventil"].fillna(0) > 0
    return ([[a, b, "Thermostat heizt"] for a, b in dg.spannen(heizt)]
            + [[a, b, "Ventil offen, Thermostat heizt nicht"]
               for a, b in dg.spannen(offen & ~heizt)])


def _weiteres_feld(df: pd.DataFrame, n: str) -> dict:
    """Ein eigenes Feld für Luftfeuchte, Außentemperatur, Sonne oder den gesendeten Wert."""
    name, _stellen, _einheit, faktor = WEITERE[n]
    reihe = df[n] * faktor
    werte = reihe.dropna()
    if n == "sonne" or (n == "feuchte" and werte.empty):
        lo, hi, striche = 0.0, 100.0, [[0, "0 %"], [100, "100 %"]]
    elif n == "feuchte":
        lo, hi = 10.0 * np.floor(werte.min() / 10), 10.0 * np.ceil((werte.max() + 0.1) / 10)
        striche = [[lo, f"{lo:.0f} %"], [hi, f"{hi:.0f} %"]]
    else:
        lo, hi, s = dg.achse(werte.tolist(), schritt_max=3)
        striche = [[x, f"{x}°"] for x in s]
    elemente = [{"art": "linie", "punkte": dg.treppe(reihe), "treppe": True, "breite": 1.8,
                 "farbe": "var(--tinte2)", "name": name}]
    if n == "feuchte" and (k := dg.spannen(_maske(df, "kochen"))):
        # an der Feuchte sieht man, ob „Kochen erkannt“ stimmt
        elemente.insert(0, {"art": "spanne", "bereiche": k, "farbe": "var(--tinte2)",
                            "muster": "", "name": "Kochen erkannt"})
    return {"hoehe": 1.4, "y": [float(lo), float(hi)], "striche": striche, "elemente": elemente,
            "name": name}


def _temperaturfeld(la: Lage, vo: Vorhersage, df: pd.DataFrame, bis: pd.Timestamp,
                    vergleich: dict | None, kompakt: bool) -> tuple[dict, dict]:
    """(Feld, Punkte zum Ablesen): Fühler, Soll, Vorhersage mit Band, Markierungen."""
    farbe = dg.RAUMFARBE[la.raum]
    da = np.asarray(vo.zeiten < bis)
    vz = vo.zeiten[da]
    soll = sollreihe(la.d.df).reindex(df.index)
    soll_p = dg.treppe(soll)
    if la.ende < bis and len(soll):  # ab jetzt gilt das heutige Soll weiter
        soll_p.append([dg.ms(bis), dg._rund(soll.iloc[-1])])
    fuehler_p = dg.treppe(df["fuehler_korr"])
    erwartet_p = dg.linie(vz, vo.mitte[da])
    band_p = dg.band(vz, vo.mitte[da], vo.halb[da])
    offen, vermutet = lueftspannen(df, la.raum)
    e = [{"art": "spanne", "bereiche": b, "farbe": f, "muster": m, "name": n}
         for b, f, m, n in ((offen, "var(--rot)", "", "Fenster offen"),
                            (vermutet, "var(--rot)", "schraffur", "Lüften vermutet"),
                            (dg.spannen(_maske(df, "kochen")), "var(--tinte2)", "", "Kochen"))
         if b]
    e += [{"art": "band", "punkte": band_p, "farbe": farbe, "name": "erwartet, 95 %"},
          {"art": "linie", "punkte": soll_p, "farbe": "var(--tinte)", "breite": 1.5,
           "strich": "6 4", "name": "Soll", "treppe": True}]
    for name, reihe, strich in (() if vergleich is None else (
            ("Blueprint", vergleich["blueprint"], "2 3"),
            ("bleibt wie jetzt", vergleich["bleibt"], ""))):
        e.append({"art": "linie", "punkte": dg.linie(vz, reihe[da]), "name": name,
                  "farbe": "var(--tinte2)", "breite": 1.5, "strich": strich})
    if vo.ohne is not None:
        e.append({"art": "linie", "punkte": dg.linie(vz, vo.ohne[da]), "farbe": farbe,
                  "breite": 1.2, "blass": True, "name": "ohne den Puls"})
    e += [{"art": "linie", "punkte": erwartet_p, "farbe": farbe, "breite": 2,
           "name": "erwartet"},
          {"art": "linie", "punkte": fuehler_p, "farbe": farbe, "breite": 3, "treppe": True,
           "name": "Fühler"}]
    werte = [p[1] for p in fuehler_p + soll_p] + [x for p in band_p for x in p[1:]]
    lo, hi, striche = dg.achse(werte, schritt_max=4 if kompakt else 6)
    feld = {"hoehe": 5, "y": [lo, hi], "striche": [[x, f"{x}°"] for x in striche],
            "elemente": e, "name": "Temperatur"}
    return feld, {"fuehler": fuehler_p, "soll": soll_p, "erwartet": erwartet_p, "band": band_p}


def _ventilfeld(la: Lage, df: pd.DataFrame, u: pd.Series, eigener: tuple[float, float] | None,
                kompakt: bool) -> dict:
    """Ventil: der Befehl als Linie, gefüllt, solange das Thermostat wirklich heizt."""
    e = [{"art": "balken", "bereiche": dg.pulse(u, df.get("offen_anteil")),
          "farbe": "var(--glut)", "name": "Thermostat heizt"}]
    if not kompakt:
        e.append({"art": "linie", "punkte": dg.treppe(df["ventil"]), "treppe": True,
                  "farbe": "var(--glut)", "breite": 1.2, "name": "Ventil"})
    start = dg.ms(la.schnitt)
    leer = lambda name, bis, oeffnung: {"art": "balken", "leer": True, "farbe": "var(--glut)",
                                        "name": name, "bereiche": [[start, bis, oeffnung]]}
    if la.ist_jetzt and la.laeuft:  # der laufende Puls bis zu seinem geplanten Ende
        x = la.letzter["daten"]
        e.append(leer("geplant", dg.ms(la.letzter["ts"] + pd.Timedelta(
            seconds=float(x["dauer_s"]))), float(x["oeffnung"])))
    if eigener is not None:
        e.append(leer("dein Puls", start + int(1000 * eigener[1]), float(eigener[0])))
    return {"hoehe": 1, "y": [0, 100], "elemente": e, "name": "Ventil",
            "striche": [] if kompakt else [[0, "0 %"], [100, "100 %"]]}


def spezifikation(la: Lage, vo: Vorhersage, von: pd.Timestamp, bis: pd.Timestamp,
                  eigener: tuple[float, float] | None = None, vergleich: dict | None = None,
                  weitere: tuple[str, ...] = (), kompakt: bool = False) -> dict:
    """Diagrammdaten der Zeitleiste für `ui/neu/diagramm.js`."""
    df = la.d.df[(la.d.df.index >= von) & (la.d.df.index < bis)]
    u = pd.Series(rg.stellung(df), index=df.index)
    temperatur, p = _temperaturfeld(la, vo, df, bis, vergleich, kompakt)
    felder = [temperatur, _ventilfeld(la, df, u, eigener, kompakt)]
    ablesen = [
        {"name": "Fühler", "art": "treppe", "punkte": p["fuehler"], "stellen": 1, "einheit": "°"},
        {"name": "Erwartet, 95 %", "art": "linie", "punkte": p["erwartet"], "stellen": 1,
         "einheit": "°", "pm": [[x[0], (x[2] - x[1]) / 2] for x in p["band"]
                               if x[1] is not None and x[2] is not None]},
        {"name": "Soll", "art": "treppe", "punkte": p["soll"], "stellen": 1, "einheit": "°"},
        {"name": "Ventil", "art": "treppe", "punkte": dg.treppe(df["ventil"]), "stellen": 0,
         "einheit": " %"}]
    if not kompakt:
        weitere = tuple(n for n in weitere if n in WEITERE and n in df)
        felder.append({"streifen": _steuert(df), "name": "Steuert"})
        felder += [_weiteres_feld(df, n) for n in weitere]
        for n in weitere:
            name, stellen, einheit, faktor = WEITERE[n]
            ablesen.append({"name": name, "art": "treppe", "stellen": stellen,
                            "einheit": einheit, "punkte": dg.treppe(df[n] * faktor)})
        ablesen += [{"name": "Steuert", "art": "spannen", "bereiche": _steuert(df)},
                    {"name": "Dazu", "art": "spannen", "nur_wenn": True,
                     "bereiche": _heizt_text(df, u) + _hinweise(df, la.raum)}]
    linien = [{"x": dg.ms(la.schnitt), "art": "schnitt"}]
    if not la.ist_jetzt and la.ende < bis:
        linien.append({"x": dg.ms(la.ende), "art": "jetzt"})
    return {"x": [dg.ms(von), dg.ms(bis)], "zeit": True, "felder": felder, "linien": linien,
            "striche": dg.stundenstriche(von, bis, 5 if kompakt else 13), "ablesen": ablesen,
            "farbe": dg.RAUMFARBE[la.raum], "kompakt": kompakt, "name": raumname(la.raum),
            "punkt": [dg.ms(la.schnitt), letzter_wert(la.d.fuehler[max(la.s - 400, 0):la.s + 1])],
            "grenzen": [dg.ms(fruehester(la.d)), dg.ms(la.ende)]}


# ---------------------------------------------------------------- alles zusammen


def ansicht(eng: Engine, raum: str, schnitt: pd.Timestamp | None = None,
            ganzer_tag: bool = False, eigener: tuple[float, float] | None = None,
            vergleich: bool = False, weitere: tuple[str, ...] = ()) -> dict | None:
    """Alles für die Seite „Räume“ außer dem Stand des Reglers (None: keine Daten)."""
    d = raumdaten(eng).get(raum)
    if d is None:
        return None
    la = lage(d, raum, schnitt, lambda t: abfragen.letzter_puls(eng, raum, t))
    m, c, modell_id = aktives_modell(eng, raum)
    v = planer.Vorgaben()
    if eigener is not None:
        eigener = (min(max(float(eigener[0]), 1.0), 100.0),
                   min(max(float(eigener[1]), 1.0), float(v.dauer_max_s)))
    vo = vorhersage(la, m, c, eigener, v)
    vgl = {"blueprint": abfragen.blueprint_verlauf(d, raum, la.s, len(vo.zeiten)),
           "bleibt": np.full(len(vo.zeiten), letzter_wert(d.fuehler[:la.s + 1]) or np.nan)}
    von, bis = fenster_um(la.schnitt, ganzer_tag)
    return {"diagramm": spezifikation(la, vo, von, bis, eigener, vgl if vergleich else None,
                                      weitere),
            **kopf(la), **tageswerte(la),
            "schaetzung": {"wert": zahl(vo.temperatur, 2, "°C"), "stand": vo.stand,
                           "modell_id": modell_id},
            "urteil": None if vo.urteil is None else urteil_text(vo.urteil, la.schnitt, v),
            "senden": vo.urteil is not None and vo.urteil.senden,
            "zahlen": zahlen(la, vo, vgl), "situation": situation(d, la.s)}


def kopf(la: Lage) -> dict:
    """Werte zum gewählten Zeitpunkt."""
    d, zeile = la.d, la.d.df.iloc[la.s]
    wert = letzter_wert(d.fuehler[max(la.s - 400, 0):la.s + 1])
    offen = pd.notna(zeile["fenster_offen"]) and bool(zeile["fenster_offen"])
    modell = pd.notna(zeile.get("modell_steuert")) and bool(zeile.get("modell_steuert"))
    return {"raum": la.raum, "name": raumname(la.raum), "schnitt": la.schnitt, "ende": la.ende,
            "ist_jetzt": la.ist_jetzt, "fuehler": zahl(wert, 1), "soll": zahl(la.soll, 1),
            "wort": abstand(wert, la.soll) if not offen else (
                "Fenster offen" if la.raum in raeume_mit_kontakt() else "Lüften vermutet"),
            "steuert": "Modell" if modell else "Blueprint",
            "erster_tag": d.index[0].date(), "letzter_tag": d.index[-1].date()}


def tageswerte(la: Lage) -> dict:
    """Zusatz „heizt auf“/„kühlt ab“ und die Bilanz des Tages bis zum Zeitpunkt."""
    minuten = je_minute(la.d, la.schnitt)
    tag = (la.schnitt - MINUTE).normalize()
    zeile = la.d.df.iloc[la.s]
    offen = pd.notna(zeile["fenster_offen"]) and bool(zeile["fenster_offen"])
    zusatz = ""
    if len(minuten) and not offen:
        z = minuten.iloc[-1]
        zusatz = unterwegs(z["zustand"], bool(z["halten"]), pd.notna(z["zustand"]))
    return {"zusatz": zusatz, "bilanz": bilanz(minuten, la.d.df, tag), "tag": tag}


def zahlen(la: Lage, vo: Vorhersage, vgl: dict) -> list[dict]:
    """Genaue Zahlen nach 30, 60 und 120 min: gemessen, Modell ± (95 %), Blueprint, „bleibt“,
    jeweils mit der Abweichung vom Gemessenen."""
    erg = []
    for h in (30, 60, 120):
        i, p = h - 1, la.s + h
        if i >= len(vo.zeiten):
            continue
        ist = float(la.d.fuehler[p]) if p < len(la.d.fuehler) else float("nan")
        zeile = {"nach": f"{h}{NBSP}min", "ist": zahl(ist, 1),
                 "ohne": "" if vo.ohne is None else zahl(vo.ohne[i], 2)}
        for n, w, stellen in (("modell", vo.mitte[i], 2), ("blueprint", vgl["blueprint"][i], 2),
                              ("bleibt", vgl["bleibt"][i], 1)):
            zeile[n] = zahl(w, stellen)
            zeile[n + "_ab"] = zahl(w - ist, 2, vorzeichen=True)
        zeile["modell"] += f" ± {zahl(vo.halb[i], 2)}"
        erg.append(zeile)
    return erg


def situation(d: RaumDaten, s: int) -> str:
    z = situationen(d, np.array([s])).iloc[0]
    merkmale = [n for n in ("Puls", "morgens", "nach Lüften") if z[n]]
    return (f"mit Änderung ({', '.join(merkmale)})" if z["Änderung"] else "ruhig") + (
        "" if bool(d.fit_ok[s]) else ", nicht im Training")


def regler_details(stand: dict | None, jetzt: pd.Timestamp) -> list[tuple[str, str]]:
    """Aufklappbar „Regler heute“: Schalter, Pulse, Runden ohne Puls, Rückgaben, Hinweise."""
    if not stand:
        return []
    takt, heute = stand.get("takt") or {}, stand.get("heute") or {}
    zeilen = []
    if takt:
        an = {"on": "an", "off": "aus"}.get(takt.get("schalter"), "nicht lesbar")
        seit = takt.get("schalter_seit")
        zeilen.append(("Schalter", f"{an}, seit {wann(seit, jetzt)}" if seit else an))
    zeilen.append(("Pulse heute",
                   f"{heute.get('pulse', 0)} gesendet, {heute.get('probe', 0)} nur geplant"))
    if takt.get("zaehler_tag") == f"{jetzt.tz_convert(TZ):%Y-%m-%d}":
        ohne = {k.split(": ", 1)[1]: n for k, n in (takt.get("zaehler") or {}).items()
                if k.startswith(("kein_puls: ", "warten: "))}
        if ohne:
            zeilen.append(("Runden ohne Puls", "; ".join(
                f"{n}× {'kein Puls nötig' if g == planer.KEIN_PULS else g}"
                for g, n in sorted(ohne.items(), key=lambda x: -x[1]))))
    zeilen.append(("Fehler heute", str(heute.get("fehler") or "keine")))
    for name, schluessel, leer in (("Letzte Rückgabe", "zurueck", "keine"),
                                   ("Letzter Hinweis", "hinweis", ""),
                                   ("Letzte Ausnahme", "ausnahme", "")):
        if x := stand.get(schluessel):
            zeilen.append((name, f"{wann(x['ts'], jetzt)}: {(x['daten'] or {}).get('grund', '')}"))
        elif leer:
            zeilen.append((name, leer))
    if (p := letzter_puls(stand)) and p["versuch"]:
        zeilen.append(("Versuch", f"letzter Puls im Arm „{p['versuch']}“"))
    if takt.get("daten_alter_min") is not None:
        frisch = (stand.get("runde") or {}).get("daten_frisch")
        zeilen.append(("Daten", f"{zahl(takt['daten_alter_min'], 1, 'min')} alt" + (
            ", geplant mit den vorhandenen (anderer Lauf aktiv)" if frisch is False else "")))
    return zeilen

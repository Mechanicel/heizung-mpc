"""Bericht „Bausteine je Raum“ (nur Labor; Regeln: PLAN.md): je Raum die gewählte
Kombination und die Tabelle der Kandidaten, Kurzdiagnose, Profile von H1/H0b, Fenster,
Totbereich nach einer Kalibrierung, Obergrenze der Stufe-1-Quote.

Der Bericht liegt im Datenordner (privat): Er enthält Zählungen zum Lüften.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import heizkoerperpruefung as hp
from . import kandidaten as kd
from . import totbereichnachlauf as tn
from .bewertung import pulsantwort as pa
from .entitaeten import RAEUME_MIT_VERLAUF as RAEUME
from .entitaeten import RAUMNAMEN
from .modell import profil
from .modell.raumdaten import lade_raumdaten
from .modell.rezept import BEGINN

_z, _tab = hp._z, hp._tab


def _iv(z: dict, kurz: str) -> str:
    """Differenz mit 90-%-Intervall aus einer Zeile von `kandidaten.stand`."""
    d = z.get(f"{kurz}_diff")
    if d is None or not math.isfinite(d):
        return "–"
    return (f"{d:+.3f} [{z[f'{kurz}_von']:+.3f}; {z[f'{kurz}_bis']:+.3f}]").replace(".", ",")


def _puls(name: str) -> dict[str, dict]:
    """Pulsantwort der langen Pulse je Raum (leer, wenn nicht gerechnet)."""
    if not pa.datei(name).exists():
        return {}
    k = pa.kennzahlen(pd.read_parquet(pa.datei(name)))
    if k.empty:
        return {}
    k = k[(k["klasse"] == "lang") & (k["ungestoert"] > 0)]
    return {z["raum"]: z for z in k.to_dict("records")}


def _lade_json(name: str) -> dict | None:
    d = kd.ordner() / name
    return json.loads(d.read_text(encoding="utf-8")) if d.exists() else None


def _klasse(p: dict) -> str:
    """Einteilung eines Profils, kurz; in Klammern, ob die Daten allein beide Seiten
    begrenzen."""
    w = p["wert"]
    li = any(d > profil.SCHWELLE for x, d in zip(p["gitter"], p["delta_ll"], strict=True)
             if x < w)
    re = any(d > profil.SCHWELLE for x, d in zip(p["gitter"], p["delta_ll"], strict=True)
             if x > w)
    seiten = "beide Seiten" if li and re else "nur oben" if re else "nur unten" if li else "flach"
    kurz = (p["klasse"].replace("identifizierbar", "bestimmbar")
            .replace("praktisch nicht bestimmbar", "praktisch nicht")
            .replace("strukturell nicht bestimmbar", "nicht"))
    return f"{kurz.split(' (')[0]} ({seiten})"


def _fenster_zaehlung() -> list[list[str]]:
    """WZ und AZ: Minuten und Ereignisse je Lüften-Eingang seit Trainingsbeginn."""
    zeilen = []
    for k in kd.OHNE_KONTAKT:
        d = lade_raumdaten(k)
        m = d.index >= BEGINN
        spalte = lambda n, d=d: (d.df[n].fillna(False).to_numpy(dtype=bool)
                                 if n in d.df.columns else np.zeros(len(d.u), bool))
        gemeinsam, vermutet = spalte("fenster_offen") & m, spalte("lueften_vermutet") & m
        erkannt = d.lueften_erkannt()[0] & m
        beginne = lambda a: int((a & ~np.r_[False, a[:-1]]).sum())
        # erkannte Phasen, die ein gemeinsames Lüften bzw. ein vermutetes berühren
        start = np.flatnonzero(erkannt & ~np.r_[False, erkannt[:-1]])
        nah = lambda a, start=start: int(sum(a[max(i - 15, 0): i + 31].any() for i in start))
        zeilen.append([k, f"{int(gemeinsam.sum())} min in {beginne(gemeinsam)} Phasen",
                       f"{int(vermutet.sum())} min in {beginne(vermutet)} Phasen",
                       f"{int(erkannt.sum())} min in {beginne(erkannt)} Phasen",
                       f"{nah(gemeinsam)} von {len(start)}", f"{nah(vermutet)} von {len(start)}"])
    return zeilen


def schreibe() -> Path:
    st = kd.stand()
    wahl = st["auswahl"]
    zeilen = pd.DataFrame(st["zeilen"])
    namen = list(dict.fromkeys(zeilen["name"])) if len(zeilen) else []
    puls = {n: _puls(n) for n in (kd.V_BASIS, *namen)}
    karten = {n: hp._lade("map", n) for n in namen}
    t = ["# Bausteine je Raum", "", st["stand"], "",
         (f"**Testtage:** {len(st['testtage'])} ({', '.join(x[5:] for x in st['testtage'])}); "
          "Training je Testtag mit allen Tagen davor ab 28.11. Alle Urteile sind bei so wenigen "
          "Testtagen Anhaltswerte."), "",
         ("**Hauptkennzahl:** mittlere Abweichung der Vorhersage nach 60 min, Starts „mit "
          "Änderung“, ohne gestörte Starts (bis zum Ziel Kochen, Fensterkontakt, Lüften "
          "vermutet oder Lüften erkannt). **Regel:** gegen „Basis“ im Raum „nicht schlechter“ "
          "(alle Starts, ruhig und mit Änderung, obere Grenze höchstens +0,02 K); unter diesen "
          "die kleinste Hauptkennzahl."), ""]

    t += ["## Labor gegen Prod", "",
          ("Das Labor wählt jede Nacht frei unter seinen Kandidaten; Prod folgt nicht "
           "automatisch. Dort ändert sich ein Rezept nur über die Aktivierungsregel und mit "
           "dem OK des Nutzers (`config/aktive_modelle.toml`)."), "",
          *(f"- {e['zeile']}" for e in st["prod"].values()), ""]

    # ------------------------------------------------------------ Auswahl
    t += ["## Auswahl je Raum (Regeln 1 und 5)", "",
          ("„beste“: kleinste Hauptkennzahl unter denen, die gegen „Basis“ nicht schlechter "
           "sind. Spitzengruppe: alle davon, deren gepaarte Differenz zur besten eine obere "
           "90-%-Grenze von höchstens +0,02 K hat (in Klammern die Zahl der geschätzten "
           "Größen). **Gewählt** ist die Kombination der Spitzengruppe mit den wenigsten "
           "Größen, bei Gleichstand die mit der kleineren Hauptkennzahl."), ""]
    kopf = ["Raum", "gewählt", "Größen", "Hauptkennzahl", "beste", "Hauptkennzahl der besten",
            "„Basis“", "B2", "Stufe 1 gewählt", "Stufe 1 „Basis“", "ungestörte Starts",
            "Spitzengruppe"]
    zl = []
    for k, w in wahl.items():
        b2 = zeilen[(zeilen["name"] == kd.V_B2) & (zeilen["raum"] == k)]
        gew = zeilen[(zeilen["name"] == w["gewaehlt"]) & (zeilen["raum"] == k)]
        zl.append([k, w["gewaehlt"],
                   str(int(gew["groessen"].iloc[0])) if len(gew) else "–",
                   _z(w["haupt"], 3, " K"), w.get("beste", "–"),
                   _z(w.get("haupt_beste"), 3, " K"), _z(w["haupt_basis"], 3, " K"),
                   _z(float(b2["haupt"].iloc[0]), 3, " K") if len(b2) else "–",
                   _z(100 * float(gew["stufe1"].iloc[0]), 0, " %") if len(gew) else "–",
                   _z(100 * st["basis"][k]["stufe1"], 0, " %"),
                   str(int(st["basis"][k]["n_ungestoert"])),
                   ", ".join(f"{s['name']} ({s['groessen']})" for s in w.get("spitze", []))
                   or "keine"])
    t += _tab(kopf, zl)

    # ------------------------------------------------------------ Kandidaten je Raum
    for k in RAEUME:
        if k not in wahl:
            continue
        t += [f"## {k} ({RAUMNAMEN[k]}): Kandidaten", "",
              ("Differenzen = Kombination minus Vergleich in K (negativ: besser), mit "
               "90-%-Intervall. „ungestört“: Starts mit Änderung ohne gestörte Starts "
               "(Hauptkennzahl). Pulsantwort: lange Pulse, Training je Tag ohne den Tag; "
               "Zeitfehler auf dem Fühler-Raster."), ""]
        bp = puls[kd.V_BASIS].get(k, {})
        zl = [["Basis", "–", "–", "–", "–", _z(st["basis"][k]["haupt"], 3), "–", "–", "–", "–",
               "–", _z(100 * st["basis"][k]["stufe1"], 0, " %"),
               _z(st["basis"][k]["abweichung"], 3),
               _z(100 * bp.get("eine_stufe", np.nan), 0, " %"),
               _z(bp.get("fehler_betrag"), 2, " K"), _z(bp.get("fehler_mittel"), 2, " K", True),
               _z(bp.get("zeitfehler_raster_mittel"), 0, " min", True),
               _z(bp.get("zeitfehler_raster_betrag"), 0, " min")]]
        raum = zeilen[zeilen["raum"] == k].sort_values("haupt")
        for z in raum.to_dict("records"):
            p = puls[z["name"]].get(k, {})
            marke = " **←**" if z["name"] == wahl[k]["gewaehlt"] else ""
            zl.append([z["name"] + marke, _iv(z, "ruhig"), _iv(z, "aenderung"),
                       "ja" if z.get("erfuellt") else "nein",
                       ("–" if z["name"] == kd.V_B2
                        else "ja" if z.get("b2_erfuellt") else "nein"),
                       _z(z["haupt"], 3), _iv(z, "ungestoert"), _iv(z, "b2_ungestoert"),
                       str(int(z["groessen"])) if z.get("groessen") == z.get("groessen")
                       and z.get("groessen") is not None else "–",
                       "ja" if z.get("spitze") is True else "–", _iv(z, "beste"),
                       _z(100 * z["stufe1"], 0, " %"), _z(z["abweichung"], 3),
                       _z(100 * p.get("eine_stufe", np.nan), 0, " %"),
                       _z(p.get("fehler_betrag"), 2, " K"),
                       _z(p.get("fehler_mittel"), 2, " K", True),
                       _z(p.get("zeitfehler_raster_mittel"), 0, " min", True),
                       _z(p.get("zeitfehler_raster_betrag"), 0, " min")])
        t += _tab(["Kombination", "gegen Basis: ruhig", "gegen Basis: mit Änderung",
                   "Regel gegen Basis", "Regel gegen B2", "ungestört (K)",
                   "ungestört gegen Basis", "ungestört gegen B2", "Größen", "Spitzengruppe",
                   "ungestört gegen die beste", "Stufe 1",
                   "mit Änderung, alle Starts (K)", "Puls ≤ 1 Stufe", "Höhenfehler (Betrag)",
                   "Höhenfehler (Mittel)", "Zeitfehler (Mittel)", "Zeitfehler (Betrag)"], zl)

    # ------------------------------------------------------------ Kurzdiagnose
    t += ["## Kurzdiagnose der Kombinationen (Regel 4)", "",
          ("Werte der gemeinsamen Schätzung aller Räume (Training 28.11. bis 05.12.). "
           "„Δ log L“: gegen die Grundlage der Kombination (E1 bzw. B2); vergleichbar nur bei "
           "gleichen Messungen – Kombinationen mit Lüften (E3, E3r) zählen zusätzliche "
           "Minuten als Messung, ihr Wert steht in Klammern. „Rand“: Größe an einer Grenze."),
          ""]
    zl = []
    for n in namen:
        m = karten[n]
        vor = hp._lade("map", m["aufbauend_auf"]) if m and m.get("aufbauend_auf") else None
        for k in RAEUME:
            if m is None or k not in m["fits"] or not kd.zaehlt(n, k):
                continue
            f = m["fits"][k]
            w = f["werte"]
            delta = f["ll"] - vor["fits"][k]["ll"] if vor else float("nan")
            andere_messungen = "k_fenster" in w
            zl.append([n, k, m["strukturen"][k], _z(f["ll"], 1),
                       (f"({_z(delta, 1, '', True)})" if andere_messungen
                        else _z(delta, 1, "", True)),
                       _z(w.get("tau_hk"), 0, " min"), _z(w.get("r_h"), 3),
                       _z(100 * w.get("u0", 0.0), 0, " %"),
                       _z(w.get("k_fenster"), 4),
                       _z(w.get("f_lw"), 2) if w.get("lueften_zustand") else "–",
                       _z(w.get("tau_wk"), 2, " min"),
                       _z(w.get("r_x"), 2), _z(w.get("tau_s"), 2, " min"),
                       ", ".join(g for g in f.get("am_rand", [])) or "–"])
    t += _tab(["Kombination", "Raum", "Struktur", "log L", "Δ log L", "Abkühlzeit", "r_h",
               "Totbereich (Raumwert)", "k_fenster", "Anteil auf die Wand", "tau_wk", "r_x",
               "tau_s", "Rand"], zl)

    # ------------------------------------------------------------ Profile
    pr = _lade_json("profile.json")
    if pr:
        t += ["## Profile (log L + log Prior)", "",
              ("Je Raum für die gewählte Kombination; dazu die Größen von H1 (Kopplung Wasser → "
               "Körper `tau_wk`, Kapazitätsverhältnis `r_x`) und H0b (Zeitkonstante des "
               "Fühlers `tau_s`) in der Kombination mit beiden. In Klammern, ob die Daten "
               "allein (ohne Prior) die Größe nach beiden Seiten begrenzen."), ""]
        groessen = list(dict.fromkeys(g for raeume in pr.values() for p in raeume.values()
                                      for g in p))
        zl = []
        for n, raeume in pr.items():
            for k in RAEUME:
                if k in raeume:
                    zl.append([n + (" **←**" if wahl.get(k, {}).get("gewaehlt") == n else ""),
                               k, *(_klasse(raeume[k][g]) if g in raeume[k] else "–"
                                    for g in groessen)])
        t += _tab(["Kombination", "Raum", *groessen], zl)

    # ------------------------------------------------------------ Residuen
    rs = _lade_json("residuen.json")
    if rs:
        t += ["## Residuen der gewählten Kombination (Training)", "",
              ("Mittel und Streuung der normierten Residuen je Phase; in Klammern die Spanne "
               "aus Simulationen mit dem Modell selbst."), ""]
        zl = []
        for k in RAEUME:
            if k not in rs:
                continue
            for ph in ("Ventil offen", "Nachwärme", hp.NACH_LUEFTEN):
                b = rs[k]["befunde"].get(ph)
                if not b or not b.get("n"):
                    continue
                ref = rs[k]["referenz"].get(ph)
                spanne = lambda s, ref=ref: (
                    f" [{_z(ref[s][0], 2, '', True)}; {_z(ref[s][1], 2, '', True)}]"
                    if ref else "")
                auff = hp.dg.auffaellig(b, ref) if ref and "acf1" in b else []
                zl.append([k, rs[k]["name"], ph, str(b["n"]),
                           _z(b["mittel"], 2, "", True) + spanne("mittel"),
                           _z(b["streuung"], 2) + spanne("streuung"), ", ".join(auff) or "–"])
        t += _tab(["Raum", "Kombination", "Phase", "n", "Mittel", "Streuung", "auffällig"], zl)

    # ------------------------------------------------------------ Fenster
    t += ["## Fensterkontakte und Lüften in WZ und AZ", "",
          ("In Home Assistant gibt es Fensterkontakte nur für Schlafzimmer, Küche und Bad. "
           "Dazu zwei abgeleitete Sensoren: „alle Fenster offen“ (alle drei gleichzeitig) und "
           "„irgendein Fenster“. WZ und AZ haben keinen eigenen Kontakt. Genutzt wurde für "
           "SZ und KU der eigene Kontakt; für WZ und AZ einmal „alle Fenster offen“ (E3, "
           "„gemeinsam“) und einmal nur „Lüften erkannt“ aus dem eigenen Fühler (E3r, "
           "„raumeigen“: Abfall von mindestens 0,4 K in 10 min ohne Heizen, bis zur ersten "
           "steigenden Meldung, höchstens 30 min). Dazu der unsichere Luftverlust (E3u: bei "
           "offenem Fenster mehr Prozessrauschen auf der Luft, die Fensterzeit bleibt), der "
           "verlängerte gemeinsame Eingang (E3s: ab „alle Fenster offen“, bis der Kontakt im "
           "Schlafzimmer wieder zu ist) und beides zusammen (E3su)."), ""]
    try:
        t += _tab(["Raum", "„alle Fenster offen“", "Lüften vermutet (rückblickend)",
                   "Lüften erkannt (nur Vergangenheit)", "erkannte Phasen bei „alle Fenster“",
                   "erkannte Phasen bei „vermutet“"], _fenster_zaehlung())
    except Exception as e:  # noqa: BLE001 – ohne Daten bleibt die Zählung weg
        t += [f"(Zählung nicht möglich: {type(e).__name__})", ""]
    t += [("Für SZ und KU (eigener Kontakt) dazu zwei genauere Formen: E3b – der Verlust folgt "
           "der aktuellen Lufttemperatur des Modells (bei offenem Fenster eine höhere "
           "Verlustrate der Luft); E3c – zusätzlich geht ein geschätzter Anteil des "
           "Lüftverlusts direkt auf die Wand."), ""]
    formen = {**{k: (("", "ohne Lüften-Modell"), ("+E3", "gemeinsam („alle Fenster offen“)"),
                     ("+E3r", "raumeigen (Lüften erkannt)"),
                     ("+E3u", "gemeinsam, unsicherer Luftverlust"),
                     ("+E3s", "gemeinsam, bis Schlafzimmer zu"),
                     ("+E3su", "bis Schlafzimmer zu, unsicherer Luftverlust"))
                 for k in kd.OHNE_KONTAKT},
              **{k: (("", "ohne Lüften-Modell"), ("+E3", "Kontakt, Temperatur beim Öffnen"),
                     ("+E3b", "Kontakt, folgt der Lufttemperatur"),
                     ("+E3c", "wie E3b, Anteil auf die Wand")) for k in kd.MIT_KONTAKT}}
    zl = []
    for k in RAEUME:
        for dyn in ("", "+H1", "+H0b", "+H1+H0b", "+H0bg", "+H1+H0bg"):
            for lueften, text_ in formen.get(k, ()):
                n = f"E1{lueften}{dyn}"
                z = zeilen[(zeilen["name"] == n) & (zeilen["raum"] == k)]
                if z.empty:
                    continue
                z = z.iloc[0].to_dict()
                w = karten[n]["fits"][k]["werte"] if karten.get(n) else {}
                zl.append([k, n, text_, _z(z["haupt"], 3), _iv(z, "ungestoert"),
                           "ja" if z.get("erfuellt") else "nein", _z(z["abweichung"], 3),
                           _z(100 * z["stufe1"], 0, " %"), _z(w.get("k_fenster"), 4),
                           _z(w.get("f_lw"), 2) if w.get("lueften_zustand") else "–"])
    t += _tab(["Raum", "Kombination", "Lüften-Eingang", "ungestört (K)", "ungestört gegen Basis",
               "Regel gegen Basis", "mit Änderung, alle Starts (K)", "Stufe 1", "k_fenster",
               "Anteil auf die Wand"], zl)

    # ------------------------------------------------------------ Totbereich
    tb = tn.lade()
    if tb:
        v = tb["vorhersage"]
        t += ["## Totbereich nach einer Kalibrierung", "",
              "### Vorhersage aus den Kalibrierwerten", "",
              ("Nachträgliche Abschnittswerte (Rezept „E1“, trainiert mit allen Daten bis "
               "heute). „geschätzt“: Im Abschnitt war das Ventil offen."), ""]
        t += _tab(["Raum", "Abschnitt", "Beginn", "Leerweg", "Schließschritte",
                   "Schließ-Spannung (mV)", "offen (min)", "Totbereich", "geschätzt"],
                  [[z["raum"], str(z["abschnitt"]), z["beginn"][:16].replace("T", " "),
                    _z(z["leerweg"], 0), _z(z["schliessweg"], 0), _z(z["spannung_mv"], 0),
                    str(z["offen_min"]), _z(100 * z["totbereich"], 0, " %"),
                    "ja" if z["geschaetzt"] else "nein"] for z in tb["abschnitte"]])
        if v.get("fehler"):
            t += [(f"Über {v['n']} geschätzte Abschnitte, je einer weggelassen – mittlerer "
                   "Betrag des Fehlers in Prozentpunkten: " + ", ".join(
                       f"{n} {_z(100 * f, 1)}" for n, f in v["fehler"].items())
                   + ". Korrelation mit dem Totbereich: " + ", ".join(
                       f"{n} {_z(r, 2, '', True)}" for n, r in v["korrelation"].items())
                   + f". **Vorhersagbar nach der Regel: {'ja' if v['vorhersagbar'] else 'nein'}"
                   "** (verlangt: Regression mindestens 20 % besser als der Raumwert)."), ""]
        t += ["### Einschwingen", "",
              ("Alle übrigen Größen wie im Training bis zum Tagesbeginn der Kalibrierung; frei "
               "ist nur der Totbereich des neuen Abschnitts (Raster 0 bis 40 %, Normal-Prior "
               "5 Prozentpunkte um den Startwert). „häufig“: 30 min nach jedem beendeten "
               "Heizpuls; „nächtlich“: 04:30. „sicher“: Standardabweichung höchstens 2 und "
               "Abstand zum Endwert höchstens 3 Prozentpunkte, und es bleibt so. Endwert: "
               "Schätzung mit allen Daten des Abschnitts (höchstens 72 h). „nahe am Endwert“: "
               "nur der Abstand (höchstens 3 Prozentpunkte, dauerhaft), ohne die Bedingung an "
               "die Standardabweichung; „von Anfang an“ heißt, schon der Raumwert lag so nah."),
              ""]
        zl = []
        for e in tb["kalibrierungen"]:
            wann = e["kalibrierung"][:16].replace("T", " ")
            if "entfaellt" in e:
                zl.append([e["k"], str(e["abschnitt"]), wann, "–", "–", "–", "–", "–", "–",
                           "–", "–", e["entfaellt"]])
                continue

            def sicher(schluessel: str, e=e) -> str:
                s = e["einschwingen"].get(schluessel)
                if s is None:
                    return "–"
                if s["sicher"] is None:
                    return f"nicht in {_z(e['stunden'], 0)} h"
                z = s["sicher"]
                return (f"nach {_z(z['stunden'], 1)} h ({z['pulse']} Pulse, "
                        f"{_z(z['offen_h'], 1)} h offen)")

            def nahe(schluessel: str, e=e) -> str:
                s = e["einschwingen"].get(schluessel)
                if s is None or not s["verlauf"]:
                    return "–"
                ok = [abs(z["mittel"] - e["endwert"]) <= tn.SICHER_ABSTAND + 1e-9
                      for z in s["verlauf"]]
                if not ok[-1]:
                    return f"nicht in {_z(e['stunden'], 0)} h"
                ab = max((i + 1 for i, o in enumerate(ok) if not o), default=0)
                if ab == 0 and abs(e["raumwert"] - e["endwert"]) <= tn.SICHER_ABSTAND + 1e-9:
                    return "von Anfang an"
                z = s["verlauf"][ab]
                return f"nach {_z(z['stunden'], 1)} h ({z['pulse']} Pulse)"

            zl.append([e["k"], str(e["abschnitt"]), wann, _z(100 * e["raumwert"], 0, " %"),
                       (_z(100 * e["start_kal"], 0, " %") if e.get("start_kal") is not None
                        else "–"),
                       f"{_z(100 * e['endwert'], 0)} ± {_z(100 * e['endwert_sd'], 0)} %",
                       nahe("häufig | Raumwert"), nahe("nächtlich | Raumwert"),
                       sicher("häufig | Raumwert"), sicher("häufig | Kalibrierwerte"),
                       sicher("nächtlich | Raumwert"),
                       (f"{e['pulse']} Pulse, {_z(e['offen_h'], 1)} h offen in "
                       f"{_z(e['stunden'], 0)} h")])
        t += _tab(["Raum", "Abschnitt", "Kalibrierung", "Raumwert", "Start aus Kalibrierwerten",
                   "Endwert", "nahe am Endwert: häufig", "nahe am Endwert: nächtlich",
                   "sicher: häufig", "sicher: häufig, Start aus Kalibrierwerten",
                   "sicher: nächtlich", "Daten danach"], zl)
        t += ["### Vorhersagegüte in den ersten 48 h nach der Kalibrierung", "",
              ("Hauptkennzahl (60 min, mit Änderung, ohne gestörte Starts) über die Starts "
               "nach den Kalibrierungen. „nachträglich“: mit dem Endwert von Anfang an – so "
               "gut wäre E1, wenn der Abschnittswert sofort bekannt wäre."), ""]
        zl = []
        for gruppe, g in tb["guete"].items():
            if g:
                zl.append([gruppe, *(f"{_z(g[s]['abweichung'], 3)} (n = {g[s]['n']})"
                                     if s in g else "–" for s in tn.STRATEGIEN)])
        t += _tab(["Raum", *tn.STRATEGIEN], zl)

    # ------------------------------------------------------------ Obergrenze
    og = _lade_json("obergrenze.json")
    if og:
        faktoren = sorted((x for x in next(iter(og.values())) if x.replace(".", "", 1).isdigit()),
                          key=float, reverse=True)
        anteil = lambda v: "–" if v is None else _z(v, 2)
        t += ["## Obergrenze der Stufe-1-Quote", "",
              ("Ein Modell, das exakt stimmt, mit dem echten Meldeverhalten des Fühlers "
               "(0,2-K-Raster, Meldung nur bei Änderung), auf denselben Startpunkten wie die "
               "Stufe-1-Kennzahl; 30 Wiederholungen, Mittel und 90-%-Spanne. „Rauschanteil“: "
               "Anteil der geschätzten Standardabweichung des Prozessrauschens (1 = wie "
               "geschätzt; es enthält auch Modellfehler; 0 = ganz ohne, nur Fühler-Raster und "
               "Meldeverhalten). Die Ventilbefehle sind die echten und reagieren nicht auf den "
               "erzeugten Verlauf."), "",
              "![Quote gegen Rauschanteil](obergrenze.png)", "",
              "**Quote je Rauschanteil** (Mittel [90-%-Spanne]):", ""]
        quote = lambda e: (f"{_z(100 * e['quote'], 0)} % [{_z(100 * e['quote_von'], 0)}; "
                           f"{_z(100 * e['quote_bis'], 0)}]")
        t += _tab(["Raum", "Kombination", "Starts", *(f"Anteil {_z(float(f), 3).rstrip('0').rstrip(',')}"
                                                      for f in faktoren)],
                  [[k, e["name"], str(e[faktoren[0]]["n"]), *(quote(e[f]) for f in faktoren)]
                   for k, e in og.items()])
        t += ["**Mittlere Abweichung je Rauschanteil** (K):", ""]
        t += _tab(["Raum", *(f"Anteil {_z(float(f), 3).rstrip('0').rstrip(',')}"
                             for f in faktoren)],
                  [[k, *(_z(e[f]["abweichung"], 3) for f in faktoren)] for k, e in og.items()])
        t += ["**Einordnung der gemessenen Werte:**", ""]
        t += _tab(["Raum", "Stufe 1 gemessen", "entspricht Rauschanteil",
                   "Abweichung gemessen", "entspricht Rauschanteil", "97 % bei Rauschanteil",
                   "dafür müsste die Unruhe sinken auf"],
                  [[k, _z(100 * e["ist"]["stufe1"], 0, " %"), anteil(e.get("anteil_quote")),
                    _z(e["ist"]["haupt"], 3, " K"), anteil(e.get("anteil_abweichung")),
                    anteil(e.get("anteil_97")),
                    (_z(100 * e["anteil_97"] / e["anteil_quote"], 0, " % von heute")
                     if e.get("anteil_97") is not None and e.get("anteil_quote")
                     else "–")] for k, e in og.items()])
        t += [("Lesart: „entspricht Rauschanteil“ sagt, bei welchem Anteil des geschätzten "
               "Rauschens ein perfektes Modell genau den gemessenen Wert hätte – so groß ist "
               "die Unruhe über 60 min, gemessen am geschätzten Rauschen. Liegt der Wert unter "
               "1, ist das geschätzte Rauschen größer als die wirkliche Unruhe (es enthält "
               "Modellfehler, die sich nicht wie Rauschen verhalten; außerdem verraten die "
               "echten Ventilbefehle etwas über die echte Störung, über die erzeugte nicht). "
               "Die letzte Spalte: auf wie viel von heute die Unruhe sinken müsste, damit ein "
               "perfektes Modell 97 % erreicht."), ""]
    aktiv = _lade_json("aktiv_labor.json")
    if aktiv:
        t += ["## Aktiv im Labor", "",
              ("Nur im Labor aktiv geschaltet (eigene Rezeptdatei im Datenordner; Prod und "
               "„Basis“ unverändert): " + ", ".join(f"{k} {n}" for k, n in aktiv["aktiv"].items())
               + f". {aktiv['stand']}"), ""]
    ziel = kd.ordner() / "bericht_kandidaten.md"
    ziel.write_text("\n".join(t) + "\n", encoding="utf-8")
    return ziel


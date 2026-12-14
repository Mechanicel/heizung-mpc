"""Bausteine je Raum kombinieren, je Raum auswählen und laufend bewerten (nur Labor; Regeln:
PLAN.md, „Bausteine je Raum“).

Kombinationen (alle auf B2):
  E1                      Totbereich je Kalibrier-Abschnitt
  E1+E3                   dazu Lüften als zusätzlicher Verlust (Fensterkontakt; WZ und AZ mit
                          dem gemeinsamen Eingang „alle Fenster offen“)
  …+H1, …+H0b, …+H1+H0b   dazu Wasserspeicher des Heizkörpers, Trägheit des Fühlers, beides
  …H0bg                   Trägheit des Fühlers mit einer Zeitkonstante für alle vier Räume
  E1+E3r…                 Lüften in WZ und AZ nur aus dem eigenen Fühler erkannt („Lüften
                          erkannt“, `RaumDaten.lueften_erkannt`); SZ und KU wie E1+E3
  E1+E3u…                 Lüften in WZ und AZ mit unsicherem Luftverlust: In den Minuten mit
                          offenem Fenster kommt Prozessrauschen auf die Luft dazu (`q_fenster`),
                          die Fensterzeit bleibt, wie sie ist. Fällt der Fühler stärker als
                          erwartet, geht das auf die Luft und nicht auf die Wand; SZ und KU
                          wie E1+E3
  E1+E3s…, E1+E3su…       Lüften in WZ und AZ ab „alle Fenster offen“, bis der Kontakt im
                          Schlafzimmer wieder zu ist (`RaumDaten.fenster_lang`); E3su dazu
                          mit unsicherem Luftverlust; SZ und KU wie E1+E3
  E1+E3b…, E1+E3c…        Lüften in SZ und KU (eigener Fensterkontakt) mit einem Verlust, der
                          der aktuellen Lufttemperatur des Modells folgt (E3b); dazu ein
                          geschätzter Anteil direkt auf die Wand (E3c); WZ und AZ wie E1+E3

Geschätzt wird jede Kombination für alle Räume gemeinsam, ausgewählt wird je Raum:
`auswahl()` nach Regel (1) – gegen „Basis“ im Raum „nicht schlechter“, darunter die kleinste
Abweichung „mit Änderung, ohne gestörte Starts“ nach 60 min.

Schritte (Ergebnisse unter <daten>/modell/heizkoerper/ und <daten>/modell/kandidaten/):
  map, walkforward, pulsantwort   wie in `heizkoerperpruefung`, für die genannten Kombinationen
  profil       Profile und Residuen der je Raum gewählten Kombination; dazu die Größen von H1
               und H0b in der Kombination mit beiden
  totbereich   Totbereich nach einer Kalibrierung: Vorhersage aus den Kalibrierwerten,
               Einschwingen, Vorhersagegüte in dieser Zeit (`totbereichnachlauf`)
  obergrenze   Obergrenze der Stufe-1-Quote: ein exakt stimmendes Modell mit dem echten
               Meldeverhalten des Fühlers, als Kurve über den Anteil des Prozessrauschens
               (`bewertung/obergrenze`)
  nacht        laufende Bewertung: Walk-Forward aller Kombinationen auf die aktuellen Testtage
               bringen (nur die fehlenden Tage), Stand je Raum als JSON (Seite „Kandidaten“
               der Labor-Oberfläche)
  aktivieren   die gewählte Kombination je Raum im Labor aktiv schalten (eigene Rezeptdatei
               im Datenordner; `config/aktive_modelle.toml` bleibt unberührt)
  bericht      Bericht neu schreiben

In der Prod-Instanz ist alles hier gesperrt; dort wird nichts aktiviert.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import db
from . import heizkoerperpruefung as hp
from .bewertung import walkforward as wf
from .entitaeten import RAEUME, raeume_mit_kontakt
from .konfig import modell_ordner
from .modell import raummodell as rm
from .modell.parallel import verteile

V_BASIS, V_B2 = hp.V_BASIS, hp.V_B2
# Räume mit und ohne eigenen Fensterkontakt (WZ und AZ bekommen ihn über die private
# Konfiguration, sobald Kontakte eingebunden sind; danach müssen die Kombinationen mit
# Lüften neu geschätzt werden)
MIT_KONTAKT = raeume_mit_kontakt()
OHNE_KONTAKT = tuple(k for k in RAEUME if k not in MIT_KONTAKT)
H = 60  # Horizont der Hauptkennzahl in Minuten
# Regel 5 (berichtigt am 09.12.): obere 90-%-Grenze der Differenz zur besten in K
SPITZE_OBERGRENZE = 0.02

_E3 = {"zusatz": ("k_fenster",), "start": {"k_fenster": 0.005}, "neue": ("k_fenster",)}
# Lüften-Formen nur für Räume ohne eigenen Fensterkontakt (in den anderen wie E3)
NUR_OHNE_KONTAKT = ("E3r", "E3u", "E3s", "E3su")
# Unsicherer Luftverlust beim Lüften (E3u, E3su) in K/√min: Je Minute mit offenem Fenster kann
# die Luft um rund 1 K mehr oder weniger fallen, als das Modell erwartet. Das Ergebnis hängt
# kaum am Wert (geprüft von 0,5 bis 2 K/√min), deshalb fest und nicht geschätzt.
Q_FENSTER = 1.0
# Heizkurve (A1, A1r), fest und nicht geschätzt: Der Vorlauf folgt der Außentemperatur mit
# drei Stunden Verzögerung (ANNAHME: Heizungsregler rechnen mit einer gedämpften
# Außentemperatur; sie ändert sich ohnehin nur langsam) und ohne eigenes Rauschen (kleinster
# zulässiger Wert: im Gleichgewicht rund 0,01 K Streuung).
TAU_HEIZKURVE = 180.0
Q_HEIZKURVE = 1e-3
_M1 = {"zusatz": ("a_schub", "tau_schub"), "start": {"a_schub": 0.3, "tau_schub": 120.0},
       "neue": ("a_schub", "tau_schub")}
_M2 = {"zusatz": rm.MORGEN, "start": {n: 0.1 for n in rm.MORGEN}, "neue": rm.MORGEN}
_A1 = {"vorlauf": True, "zusatz": ("s_vor",), "start": {"s_vor": 0.5}, "neue": ("s_vor",),
       "fest": {"q_vor": Q_HEIZKURVE, "tau_vor": TAU_HEIZKURVE}}
_TEILE: dict[str, dict] = {
    "E3": _E3,
    "E3r": _E3 | {"fest_raum": {k: {"lueften_erkannt": 1.0} for k in OHNE_KONTAKT}},
    "E3u": _E3 | {"fest_raum": {k: {"q_fenster": Q_FENSTER} for k in OHNE_KONTAKT}},
    "E3s": _E3 | {"fest_raum": {k: {"lueften_lang": 1.0} for k in OHNE_KONTAKT}},
    "E3su": _E3 | {"fest_raum": {k: {"lueften_lang": 1.0, "q_fenster": Q_FENSTER}
                                 for k in OHNE_KONTAKT}},
    "E3b": _E3 | {"fest_raum": {k: {"lueften_zustand": 1.0} for k in MIT_KONTAKT}},
    "E3c": {"zusatz": ("k_fenster",), "start": {"k_fenster": 0.005, "f_lw": 0.3},
            "neue": ("k_fenster", "f_lw"),
            "fest_raum": {k: {"lueften_zustand": 1.0} for k in MIT_KONTAKT},
            "zusatz_raum": {k: ("f_lw",) for k in MIT_KONTAKT}},
    "H1": {"wasser": True, "start": {"tau_wk": 5.0, "r_x": 0.5}, "neue": ("tau_wk", "r_x")},
    "H0b": {"fuehler": True, "start": {"tau_s": 2.0}, "neue": ("tau_s",)},
    "H0bg": {"fuehler": True, "start": {"tau_s": 2.0}, "neue": ("tau_s",),
             "gemeinsam": ("tau_s",)},
    # Vorlauftemperatur der Hausheizung als Zustand (Strukturen …v): Der Filter lernt bei
    # jedem Puls, wie viel Wärme gerade je Ventilöffnung ankommt
    "V1": {"vorlauf": True, "start": {"q_vor": 0.37, "tau_vor": 720.0},
           "neue": ("q_vor", "tau_vor")},
    # dasselbe mit fest vorgegebenem langsamem Vorlauf: Rückkehr in 12 h, Streuung rund 7 K
    # (so weit lag die passende Vorlauftemperatur einzelner Aufheiz-Episoden auseinander).
    # Die freie Schätzung (V1) macht aus dem Zustand sonst ein schnelles Rauschen, das von
    # einem Puls zum nächsten nichts behält.
    "V2": {"vorlauf": True, "fest": {"q_vor": 0.37, "tau_vor": 720.0}},
    # Heizkurve: Die Vorlauftemperatur folgt der Außentemperatur (`s_vor`, Kelvin Vorlauf je
    # Kelvin kälter). Der Vorlauf-Zustand ist hier kein lernender Zustand, sondern folgt nur
    # der Heizkurve: kleinstes Rauschen, Verzögerung fest. „A1r“ schätzt die Steigung je Raum
    # (zeigt, ob die Räume dasselbe sehen), „A1“ einen Wert für alle Räume (ein Haus, eine
    # Heizkurve).
    "A1r": _A1,
    "A1": _A1 | {"gemeinsam": ("s_vor",)},
    # Wärmeabgabe des Heizkörpers ∝ ΔT^n statt linear (`hk_exp`, fest und nicht geschätzt):
    # 1,3 nach EN 442 für Plattenheizkörper, 1,24 als Gegenprobe (Voreinstellung der
    # Modelica-Buildings-Bibliothek). Rechnet im allgemeinen Kern, deshalb nicht mit den
    # Lüften-Formen des festen Kerns (E3u, E3b, E3c).
    "N13": {"fest": {"hk_exp": 1.3}},
    "N124": {"fest": {"hk_exp": 1.24}},
    # Morgen-Schub der Hausheizung (`a_schub`, `tau_schub`): Nach dem Ende der Nachtpause
    # kommt über das Ventil mehr an als im glatten Tagesprofil. „M1r“ schätzt Höhe und
    # Abklingzeit je Raum, „M1“ einen Satz für alle Räume (eine Hausheizung).
    "M1r": _M1,
    "M1": _M1 | {"gemeinsam": ("a_schub", "tau_schub")},
    # Morgen-Form der Hausheizung (`a_mo1` … `a_mo5`): wie der Morgen-Schub ein Faktor auf
    # a(t) für das Ventil, aber mit freier Form – je ein Wert bei 04:30, 05:30, 06:30, 07:30
    # und 08:30 Uhr. Der Schub „M1“ ist direkt nach der Nachtpause am stärksten; die
    # Abweichung der Pulse liegt aber zwischen 6 und 8 Uhr. „M2r“ je Raum, „M2“ gemeinsam.
    "M2r": _M2,
    "M2": _M2 | {"gemeinsam": rm.MORGEN},
    # Heizkörper aus drei Abschnitten in Reihe (Strukturen …3): Das heiße Wasser läuft als
    # Front durch; keine neue Größe.
    "R3": {"reihe": True},
    # Strang als Zustand: wie V1 (Vorlauftemperatur als Zustand), dazu wärmt der Zustand die
    # Raumluft mit (`k_sv`). Was die Nachbarn am selben Strang gerade tun, misst niemand; so
    # liest der Filter es laufend aus dem Gang des Raums und rechnet die Pulse damit.
    "S1": {"vorlauf": True, "zusatz": ("k_sv",),
           "start": {"q_vor": 0.37, "tau_vor": 720.0, "k_sv": 0.0005},
           "neue": ("q_vor", "tau_vor", "k_sv")},
}
# Bausteine mit einem gemeinsamen Wert für alle Räume → derselbe Baustein mit einem Wert je
# Raum, auf dem die gemeinsame Schätzung aufbaut (`_baustein`)
_JE_RAUM = {"H0bg": "H0b", "A1": "A1r", "M1": "M1r", "M2": "M2r"}
_TEXT = {"E3": "Lüften (Fensterkontakt)", "E3r": "Lüften (WZ und AZ nur aus dem Fühler erkannt)",
         "E3u": "Lüften (WZ und AZ: unsicherer Luftverlust)",
         "E3s": "Lüften (WZ und AZ: „alle Fenster offen“ bis Schlafzimmer zu)",
         "E3su": "Lüften (WZ und AZ: wie E3s, unsicherer Luftverlust)",
         "E3b": "Lüften (SZ und KU: Verlust folgt der Lufttemperatur des Modells)",
         "E3c": "Lüften (SZ und KU: wie E3b, ein Anteil direkt auf die Wand)",
         "H1": "Wasserspeicher", "H0b": "Trägheit des Fühlers",
         "H0bg": "Trägheit des Fühlers (eine Zeitkonstante für alle Räume)",
         "V1": "Vorlauftemperatur als Zustand",
         "V2": "Vorlauftemperatur als Zustand (langsam, fest vorgegeben)",
         "A1r": "Heizkurve: Vorlauf folgt der Außentemperatur (Steigung je Raum)",
         "A1": "Heizkurve: Vorlauf folgt der Außentemperatur (eine Steigung für alle Räume)",
         "N13": "Heizkörper gibt mit ΔT^1,3 ab",
         "N124": "Heizkörper gibt mit ΔT^1,24 ab",
         "M1r": "Morgen-Schub der Hausheizung (je Raum)",
         "M1": "Morgen-Schub der Hausheizung (ein Satz für alle Räume)",
         "M2r": "Morgen-Form der Hausheizung (fünf Werte je Raum)",
         "M2": "Morgen-Form der Hausheizung (fünf Werte für alle Räume)",
         "R3": "Heizkörper aus drei Abschnitten in Reihe",
         "S1": "Strang als Zustand (Vorlauf-Zustand, der die Raumluft mitwärmt)"}


def _baustein(teile: tuple[str, ...]) -> hp.Baustein:
    """Kombination auf „E1“: alle genannten Teile zusammen. Mit der gemeinsamen
    Zeitkonstante der Fühler („H0bg“) baut sie auf derselben Kombination mit einer
    Zeitkonstante je Raum auf: Die Schätzung wechselt zwischen gemeinsamen Werten und Räumen
    ab und bliebe sonst bei „kein träger Fühler“ hängen. Ebenso die gemeinsame Steigung der
    Heizkurve („A1“) auf der Steigung je Raum („A1r“)."""
    t = [_TEILE[n] for n in teile]
    basis = ("+".join(("E1", *(_JE_RAUM.get(n, n) for n in teile)))
             if set(_JE_RAUM) & set(teile) else "E1")
    return hp.Baustein(
        basis, "E1 + " + ", ".join(_TEXT[n] for n in teile),
        zusatz=tuple(dict.fromkeys(z for x in t for z in x.get("zusatz", ()))),
        start={k: v for x in t for k, v in x.get("start", {}).items()},
        fest={k: v for x in t for k, v in x.get("fest", {}).items()},
        wasser=any(x.get("wasser", False) for x in t),
        fuehler=any(x.get("fuehler", False) for x in t),
        vorlauf=any(x.get("vorlauf", False) for x in t),
        reihe=any(x.get("reihe", False) for x in t),
        neue=tuple(dict.fromkeys(z for x in t for z in x.get("neue", ()))),
        gemeinsam=tuple(dict.fromkeys(z for x in t for z in x.get("gemeinsam", ()))),
        fest_raum={k: v for x in t for k, v in x.get("fest_raum", {}).items()},
        zusatz_raum={k: v for x in t for k, v in x.get("zusatz_raum", {}).items()})


# Rezepte von Prod ohne „E1“ (WZ, SZ, KU, AZ), auf denen die Heizkurve geprüft wird
HEIZKURVE_AUF = (("E3u", "H0bg"), ("E3b",), (), ("H0bg",))
# Heizkörperexponent: auf „E1“ und auf dem Rezept des WZ mit dem Lüften-Baustein des
# allgemeinen Kerns (E3 statt E3u); 1,24 nur auf dem zweiten
EXPONENT_AUF = ((("E3", "H0bg"), ("N13", "N124")), ((), ("N13",)))


def _kombinationen() -> dict[str, tuple[str, ...]]:
    erg: dict[str, tuple[str, ...]] = {}
    neu = (("E3u",), ("E3s",), ("E3su",))
    for lueften in ((), ("E3",), ("E3r",), ("E3b",), ("E3c",), *neu):
        for dyn in ((), ("H1",), ("H0b",), ("H1", "H0b"), ("H0bg",), ("H1", "H0bg")):
            teile = (*lueften, *dyn)
            # die gemeinsame Zeitkonstante nur ohne Lüften, mit dem Fensterkontakt (E3) und
            # mit den Formen vom 12.12. (das Rezept des WZ in Prod hat die gemeinsame
            # Zeitkonstante)
            if teile and not ("H0bg" in teile and lueften not in ((), ("E3",), *neu)):
                erg["+".join(("E1", *teile))] = teile
            # dieselbe Kombination mit der Vorlauftemperatur als Zustand (ohne die mit
            # Wasserspeicher: Dort wären es zu viele Größen für die wenigen Heizphasen)
            if "H1" not in dyn and not ("H0bg" in teile and lueften not in ((), ("E3",), *neu)):
                for vor in ("V1", "V2"):
                    erg["+".join(("E1", *teile, vor))] = (*teile, vor)
    # Heizkurve nur auf den Rezepten, die in Prod aktiv sind (je Raum eines): Steigung je
    # Raum und gemeinsam, dazu die Zwischenstufen, auf denen die gemeinsamen Schätzungen
    # aufbauen (Zeitkonstante der Fühler und Steigung je Raum)
    for teile in HEIZKURVE_AUF:
        for kurve in ("A1r", "A1", "M1r", "M1", "R3", "S1", "M2r", "M2"):
            voll = (*teile, kurve)
            erg["+".join(("E1", *voll))] = voll
            vorstufe = tuple(_JE_RAUM.get(n, n) for n in voll)
            erg.setdefault("+".join(("E1", *vorstufe)), vorstufe)
    for teile, exponenten in EXPONENT_AUF:
        for exp in exponenten:
            voll = (*teile, exp)
            erg["+".join(("E1", *voll))] = voll
            vorstufe = tuple(_JE_RAUM.get(n, n) for n in voll)
            erg.setdefault("+".join(("E1", *vorstufe)), vorstufe)
    return erg


KOMBINATIONEN = _kombinationen()
hp.BAUSTEINE |= {name: _baustein(teile) for name, teile in KOMBINATIONEN.items()}
# Reihenfolge der Tabellen; „E1“ gibt es schon (heizkoerperpruefung)
ALLE = (V_B2, "E1", *KOMBINATIONEN)
# Varianten aus dem Auftrag davor (mit Kalibrier-Stoß): nur noch auf Wunsch zum Vergleich
FRUEHER = ("E123", "H1", "H0b")


def raumeigen(name: str) -> bool:
    """Kombination mit „Lüften erkannt“ in WZ und AZ (für SZ und KU dasselbe wie mit E3)."""
    return "E3r" in name.split("+")


def zaehlt(name: str, raum: str) -> bool:
    """Zählt die Kombination in diesem Raum? „Lüften erkannt“ (E3r), der unsichere
    Luftverlust (E3u) und der verlängerte gemeinsame Eingang (E3s, E3su) nur in den Räumen
    ohne eigenen Fensterkontakt, E3b/E3c nur in denen mit – in den anderen Räumen sind diese
    Kombinationen dasselbe wie mit E3."""
    teile = name.split("+")
    if set(NUR_OHNE_KONTAKT) & set(teile):
        return raum in OHNE_KONTAKT or raum == "alle"
    if "E3b" in teile or "E3c" in teile:
        return raum in MIT_KONTAKT or raum == "alle"
    return True


def ordner() -> Path:
    o = modell_ordner() / "kandidaten"
    o.mkdir(parents=True, exist_ok=True)
    return o


def gerechnet(namen: tuple[str, ...] | list[str] | None = None) -> list[str]:
    """Kombinationen mit MAP-Schätzung und einem Walk-Forward über dieselben Testtage wie
    „Basis“ (die laufende Bewertung rechnet nur die Kandidaten neu; ältere Ergebnisse mit
    weniger Testtagen zählen dann nicht mehr mit)."""
    da = [n for n in (namen or ALLE) if hp._lade("map", n) is not None and hp._wf_vorhanden(n)]
    if not da or not hp._wf_vorhanden(V_BASIS):
        return da
    tage = set(wf.lade(V_BASIS)["testtag"].unique())
    return [n for n in da if set(wf.lade(n)["testtag"].unique()) == tage]


# ---------------------------------------------------------------- Kennzahlen und Auswahl


MARKEN = ("kochen", "fenster", "lueften", "erkannt")  # was einen Start „gestört“ macht


def tabelle(name: str, h: int = H) -> pd.DataFrame:
    """Walk-Forward-Tabelle einer Kombination; die Markierungen der gestörten Starts kommen
    für alle aus der Tabelle von „Basis“ (gleiche Startpunkte, gleiche Menge für alle – auch
    für Ergebnisse, die vor „Lüften erkannt“ gerechnet wurden)."""
    a = wf.lade(name)
    if name == V_BASIS:
        return a
    spalten = [f"{m}{h}" for m in MARKEN]
    b = wf.lade(V_BASIS)
    b = b[["raum", "start", *(s for s in spalten if s in b.columns)]]
    return a.drop(columns=[s for s in spalten if s in a.columns]).merge(
        b, on=["raum", "start"], how="left")


def urteil(alt: str, neu: str, h: int = H, ungestoert: bool = False) -> pd.DataFrame:
    """Gepaarter Vergleich nach der Aktivierungsregel; mit `ungestoert` nur auf den Starts
    ohne Störung bis zum Ziel."""
    a = tabelle(alt, h)
    if ungestoert:
        a = a[~hp.gestoert_maske(a, h)]
    return wf.gepaarter_vergleich(a, wf.lade(neu), h)


def kennzahlen(name: str, h: int = H) -> pd.DataFrame:
    """Je Raum (und „alle“): Hauptkennzahl („mit Änderung, ohne gestörte Starts“), Stufe 1,
    Abweichung über alle Starts mit Änderung, Zahl der Starts und Anteil der gestörten."""
    a = tabelle(name, h)
    s1 = hp.stufe1(a, h).set_index("Raum")
    t = a[a["Änderung"] & a[f"y{h}"].notna() & a[f"m{h}"].notna()]
    fehler = (t[f"m{h}"] - t[f"y{h}"]).abs()
    alle = {**fehler.groupby(t["raum"]).mean().to_dict(), "alle": float(fehler.mean())}
    return pd.DataFrame({
        "haupt": s1["Abweichung ungestört"], "stufe1": s1["Quote"],
        "n_ungestoert": s1["n ungestört"], "gestoert": s1["gestört"],
        "abweichung": pd.Series(alle)}).reindex(s1.index)


def regel(name: str, gegen: str = V_BASIS) -> dict[str, dict]:
    """Aktivierungsregel je Raum gegen `gegen` (alle Starts, ruhig und mit Änderung, 60 min)
    und der gepaarte Vergleich auf den ungestörten Starts mit Änderung."""
    g = urteil(gegen, name)
    u = urteil(gegen, name, ungestoert=True)
    erg = {}
    for raum, t in g.groupby("Raum", sort=False):
        zeile = lambda tab, sit, raum=raum: tab[(tab["Raum"] == raum) & (tab["Situation"] == sit)]
        erg[raum] = {
            "erfuellt": bool(t["nicht schlechter"].all()),
            "besser": [s for s in ("ruhig", "Änderung")
                       if len(zeile(g, s)) and bool(zeile(g, s)["besser"].iloc[0])],
            **{f"{kurz}_{feld}": (float(zeile(tab, sit)[spalte].iloc[0])
                                  if len(zeile(tab, sit)) else float("nan"))
               for kurz, tab, sit in (("ruhig", g, "ruhig"), ("aenderung", g, "Änderung"),
                                      ("ungestoert", u, "Änderung"))
               for feld, spalte in (("diff", "Differenz"), ("von", "90 % von"),
                                    ("bis", "90 % bis"))}}
    return erg


def groessen(name: str, raum: str) -> int:
    """Zahl der geschätzten Größen einer Kombination in einem Raum (Regel 5): die freien
    Größen des Raums und die gemeinsamen Größen aller Räume, ohne die Abweichungen des
    Totbereichs je Kalibrier-Abschnitt."""
    m = hp._lade("map", name)
    frei = {n for n in m["fits"][raum]["frei"] if not n.startswith("u0_d")}
    gemeinsam = {n for n, raeume in (m.get("gemeinsam_raeume") or {}).items() if raum in raeume}
    return len(frei | gemeinsam)


def auswahl(namen: list[str] | None = None) -> dict[str, dict]:
    """Auswahl je Raum (PLAN.md, Regeln 1 und 5). Die beste Kombination ist die, die gegen
    „Basis“ im Raum „nicht schlechter“ ist und die kleinste Hauptkennzahl hat. Zur
    Spitzengruppe gehören alle, die die Regel erfüllen und deren gepaarte Differenz zur
    besten eine obere 90-%-Grenze von höchstens +0,02 K hat. Gewählt wird daraus die mit den
    wenigsten geschätzten Größen (bei Gleichstand die mit der kleineren Hauptkennzahl);
    liegt die beste nicht unter „Basis“, bleibt es bei „Basis“. Kombinationen mit „Lüften
    erkannt“ zählen nur in Räumen ohne eigenen Kontakt, E3b/E3c nur in denen mit."""
    namen = gerechnet(namen)
    basis = kennzahlen(V_BASIS)
    kz = {n: kennzahlen(n) for n in namen}
    rg = {n: regel(n) for n in namen}
    erg = {}
    for raum in RAEUME:
        if raum not in basis.index:
            continue
        zeilen = []
        for n in namen:
            if not zaehlt(n, raum):
                continue
            if raum not in kz[n].index or raum not in rg[n]:
                continue
            zeilen.append({"name": n, "haupt": float(kz[n].loc[raum, "haupt"]),
                           "erfuellt": rg[n][raum]["erfuellt"]})
        ok = sorted((z for z in zeilen if z["erfuellt"] and np.isfinite(z["haupt"])),
                    key=lambda z: z["haupt"])
        haupt_basis = float(basis.loc[raum, "haupt"])
        spitze: list[dict] = []
        if ok and ok[0]["haupt"] < haupt_basis:
            beste = ok[0]["name"]
            spitze.append({"name": beste, "haupt": ok[0]["haupt"],
                           "groessen": groessen(beste, raum), "diff": 0.0, "von": 0.0,
                           "bis": 0.0})
            for z in ok[1:]:
                g = urteil(beste, z["name"], ungestoert=True)
                g = g[(g["Raum"] == raum) & (g["Situation"] == "Änderung")]
                if g.empty:
                    continue
                von, bis = float(g["90 % von"].iloc[0]), float(g["90 % bis"].iloc[0])
                z |= {"diff": float(g["Differenz"].iloc[0]), "von": von, "bis": bis}
                if bis <= SPITZE_OBERGRENZE + 1e-12:
                    spitze.append({"name": z["name"], "haupt": z["haupt"],
                                   "groessen": groessen(z["name"], raum),
                                   "diff": z["diff"], "von": von, "bis": bis})
            gewaehlt = min(spitze, key=lambda s: (s["groessen"], s["haupt"]))["name"]
        else:
            beste = gewaehlt = V_BASIS
        erg[raum] = {"gewaehlt": gewaehlt, "beste": beste, "spitze": spitze,
                     "rang": [z["name"] for z in ok],
                     "gegen_beste": {z["name"]: [z["diff"], z["von"], z["bis"]]
                                     for z in ok if "diff" in z},
                     "haupt_basis": haupt_basis,
                     "haupt": float(kz[gewaehlt].loc[raum, "haupt"]) if gewaehlt != V_BASIS
                     else haupt_basis,
                     "haupt_beste": float(kz[beste].loc[raum, "haupt"]) if beste != V_BASIS
                     else haupt_basis,
                     "testtage": int(wf.lade(V_BASIS)["testtag"].nunique())}
    return erg


# ---------------------------------------------------------------- Profile (Regel 4)


def profile(eng, kerne: int = 4, ausgabe=print) -> None:
    """Profil-Likelihood und Residuen nur für die je Raum gewählte Kombination; dazu die
    Größen von H1 und H0b in der Kombination mit beiden (je Raum die mit der kleineren
    Hauptkennzahl), um zu sehen, ob beide zusammen bestimmbar sind."""
    wahl = auswahl()
    auftraege = {(w["gewaehlt"], k): None for k, w in wahl.items() if w["gewaehlt"] != V_BASIS}
    beide = [n for n in gerechnet() if {"H1", "H0b"} <= set(n.split("+"))]
    for k in wahl:
        da = [n for n in beide if zaehlt(n, k)]
        if da:
            kz = {n: float(kennzahlen(n).loc[k, "haupt"]) for n in da}
            auftraege.setdefault((min(kz, key=kz.get), k), ("tau_wk", "r_x", "tau_s"))
    liste = [(k, name, nur) for (name, k), nur in auftraege.items()]
    ausgabe("Profile: " + ", ".join(f"{k} „{n}“" + (" (nur H1/H0b)" if nur else "")
                                    for k, n, nur in liste))
    res = verteile(_w_profil, liste, kerne, ausgabe)
    erg: dict[str, dict] = {}
    for r in res:
        erg.setdefault(r["name"], {})[r["k"]] = r["profile"]
    (ordner() / "profile.json").write_text(json.dumps(erg), encoding="utf-8")
    gewaehlt = [(k, w["gewaehlt"]) for k, w in wahl.items() if w["gewaehlt"] != V_BASIS]
    res = verteile(hp._w_residuen, gewaehlt, kerne, lambda s: None)
    (ordner() / "residuen.json").write_text(json.dumps(
        {r["k"]: {"name": n, "befunde": r["befunde"], "referenz": r["referenz"]}
         for r, (_k, n) in zip(res, gewaehlt, strict=True)}), encoding="utf-8")


def _w_profil(k: str, name: str, nur: tuple[str, ...] | None) -> dict:
    return hp._w_profil(k, name, nur) | {"name": name}


# ---------------------------------------------------------------- Obergrenze der Stufe-1-Quote

# Anteil der geschätzten Standardabweichung des Prozessrauschens: 1 = wie geschätzt, 0 = ganz
# ohne (nur Fühler-Raster und Meldeverhalten); dazwischen als Kurve
RAUSCH_FAKTOREN = (1.0, 0.75, 0.5, 0.35, 0.25, 0.125, 0.0)


def _w_obergrenze(k: str, name: str, start_iso: list[str], wiederholungen: int) -> dict:
    """Ein Raum: Quote eines exakt stimmenden Modells (Werte der gemeinsamen Schätzung) auf
    den Startpunkten der Stufe-1-Kennzahl, je Rauschstärke."""
    from .bewertung import obergrenze as og
    from .modell import raummodell as rm
    from .modell.raumdaten import lade_raumdaten
    from .modell.schaetzung import Modell

    m = hp._lade("map", name)
    modell = Modell(rm.STRUKTUREN[m["strukturen"][k]], hp._zahlen(m["fits"][k]["werte"]))
    d = lade_raumdaten(k)
    st = d.index.get_indexer(pd.DatetimeIndex(pd.to_datetime(start_iso, utc=True))
                             .tz_convert(d.index.tz))
    st = st[st >= 0]
    erg = {str(f): og.zusammenfassung(og.quoten(d, og.mit_rauschen(modell, f), st,
                                                wiederholungen, H))
           for f in RAUSCH_FAKTOREN}
    return {"k": k, "name": name, "ergebnis": erg, "protokoll": [
        f"  {k} „{name}“: " + "; ".join(
            f"Rauschen × {f}: {e['quote']:.0%} [{e['quote_von']:.0%}; {e['quote_bis']:.0%}]"
            for f, e in erg.items()) + f" ({erg['1.0']['n']} Starts)"]}


def obergrenze(kerne: int = 4, ausgabe=print, wiederholungen: int = 30) -> Path:
    """Schritt 3: Obergrenze der Stufe-1-Quote je Raum mit der gewählten Kombination (bleibt
    ein Raum bei „Basis“: mit der besten Kombination nach der Hauptkennzahl)."""
    wahl = auswahl()
    basis = tabelle(V_BASIS)
    t = basis[basis["Änderung"] & basis[f"y{H}"].notna() & basis[f"m{H}"].notna()]
    t = t[~hp.gestoert_maske(t, H)]
    auftraege = []
    for k, w in wahl.items():
        name = w["gewaehlt"]
        if name == V_BASIS:
            da = [n for n in gerechnet() if zaehlt(n, k)]
            name = min(da, key=lambda n, k=k: float(kennzahlen(n).loc[k, "haupt"]))
        starts = [pd.Timestamp(x).isoformat() for x in t.loc[t["raum"] == k, "start"]]
        auftraege.append((k, name, starts, wiederholungen))
    from .bewertung.obergrenze import rauschanteil

    res = verteile(_w_obergrenze, auftraege, kerne, ausgabe)
    erg = {}
    for r in res:
        kz = kennzahlen(r["name"])
        ist = {"stufe1": float(kz.loc[r["k"], "stufe1"]), "haupt": float(kz.loc[r["k"], "haupt"])}
        faktoren = [float(f) for f in r["ergebnis"]]
        quote = [r["ergebnis"][str(f)]["quote"] for f in faktoren]
        abw = [r["ergebnis"][str(f)]["abweichung"] for f in faktoren]
        # welchem Rauschanteil entspricht der gemessene Wert, und bei welchem wären es 97 %?
        erg[r["k"]] = {"name": r["name"], **r["ergebnis"], "ist": ist,
                       "anteil_quote": rauschanteil(faktoren, quote, ist["stufe1"]),
                       "anteil_abweichung": rauschanteil(faktoren, abw, ist["haupt"]),
                       "anteil_97": rauschanteil(faktoren, quote, ZIEL_STUFE1)}
        e = erg[r["k"]]
        ausgabe(f"  {r['k']}: gemessen {ist['stufe1']:.0%} entspricht Rauschanteil "
                f"{_anteil(e['anteil_quote'])} (nach der Abweichung "
                f"{_anteil(e['anteil_abweichung'])}); 97 % bei {_anteil(e['anteil_97'])}")
    ziel = ordner() / "obergrenze.json"
    ziel.write_text(json.dumps(erg), encoding="utf-8")
    _obergrenze_bild(erg, ordner() / "obergrenze.png")
    return ziel


ZIEL_STUFE1 = 0.97  # PLAN.md „Zielkennzahl“


def _anteil(v: float | None) -> str:
    return "–" if v is None else f"{v:.2f}".replace(".", ",")


def _obergrenze_bild(erg: dict, datei: Path) -> None:
    """Kurve „Quote gegen Rauschanteil“ je Raum mit 90-%-Spanne, dazu die gemessene Quote und
    das Ziel 97 %. Zeigt nur Kennzahlen der Modelle."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, achsen = plt.subplots(1, len(erg), figsize=(4.2 * len(erg), 3.6), sharey=True)
    for ax, (k, e) in zip(np.atleast_1d(achsen), erg.items(), strict=True):
        f = sorted(float(x) for x in e if x.replace(".", "", 1).isdigit())
        q = [100 * e[str(x)]["quote"] for x in f]
        ax.fill_between(f, [100 * e[str(x)]["quote_von"] for x in f],
                        [100 * e[str(x)]["quote_bis"] for x in f], alpha=0.25, color="tab:blue")
        ax.plot(f, q, marker="o", color="tab:blue", label="exakt stimmendes Modell")
        ax.axhline(100 * e["ist"]["stufe1"], color="tab:orange", label="gemessen")
        ax.axhline(100 * ZIEL_STUFE1, color="gray", linestyle="--", label="Ziel 97 %")
        if e.get("anteil_quote") is not None:
            ax.axvline(e["anteil_quote"], color="tab:orange", linestyle=":")
        ax.set_title(f"{k}: {e['name']}", fontsize=9)
        ax.set_xlabel("Anteil des geschätzten Prozessrauschens")
        ax.set_xlim(0, 1)
        ax.grid(alpha=0.3)
    np.atleast_1d(achsen)[0].set_ylabel("Stufe-1-Quote (%)")
    np.atleast_1d(achsen)[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(datei, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- laufende Bewertung


def stand(namen: list[str] | None = None) -> dict:
    """Stand der Kombinationen je Raum (für die Seite „Kandidaten“ und den Bericht): Regel
    gegen „Basis“, Hauptkennzahl, Stufe 1, Zahl der Größen, Spitzengruppe, Zahl der
    Testtage. Enthält nur Kennzahlen der Modelle."""
    namen = gerechnet(namen)
    wahl = auswahl(namen)
    basis = wf.lade(V_BASIS)
    kz_basis = kennzahlen(V_BASIS)
    zeilen = []
    for n in namen:
        kz, rg, rb = kennzahlen(n), regel(n), (regel(n, V_B2) if n != V_B2 else {})
        for raum in (*RAEUME, "alle"):
            if raum not in kz.index or not zaehlt(n, raum) or (
                    raum == "alle" and len(n.split("+")) > 1
                    and {*NUR_OHNE_KONTAKT, "E3b", "E3c"} & set(n.split("+"))):
                continue
            w = wahl.get(raum, {})
            gegen = w.get("gegen_beste", {}).get(n)
            zeilen.append({"name": n, "raum": raum, **{s: float(kz.loc[raum, s]) for s in kz},
                           **rg.get(raum, {}),
                           **{f"b2_{s}": v for s, v in rb.get(raum, {}).items()},
                           **({"groessen": groessen(n, raum),
                               "spitze": any(s["name"] == n for s in w.get("spitze", []))}
                              if raum != "alle" else {}),
                           **({"beste_diff": gegen[0], "beste_von": gegen[1],
                               "beste_bis": gegen[2]} if gegen else {})})
    erg = {"stand": db.stand_zeile(), "erzeugt": str(pd.Timestamp.now(tz="Europe/Berlin"))[:16],
           "testtage": sorted(basis["testtag"].unique()),
           "basis": {raum: {s: float(kz_basis.loc[raum, s]) for s in kz_basis}
                     for raum in kz_basis.index},
           "auswahl": wahl, "zeilen": zeilen}
    return erg | {"prod": gegen_prod(erg)}


def prod_rezepte() -> dict[str, str]:
    """Name des aktiven Rezepts je Raum in Prod (`config/aktive_modelle.toml`; im Walk-Forward
    ist das „Basis“)."""
    from .aktive_modelle import lade_rezepte

    return {k: r.name for k, r in lade_rezepte().items()}


def gegen_prod(st: dict, prod: dict[str, str] | None = None) -> dict[str, dict]:
    """Labor gegen Prod (Entscheidung des Nutzers vom 10.12.): Das Labor wählt nachts frei,
    Prod folgt nicht automatisch – dort ändert sich ein Rezept nur über die Aktivierungsregel
    und mit dem OK des Nutzers. Je Raum: die Wahl des Labors, das aktive Rezept von Prod, ob
    sie abweichen und wie weit (Hauptkennzahl beider und die gepaarte Differenz auf den
    ungestörten Starts mit Änderung; negativ = die Wahl des Labors sagt besser vorher).
    `zeile` ist der Satz für den nächtlichen Bericht."""
    prod = prod_rezepte() if prod is None else prod
    zahl = lambda v, vz=False: ("–" if v is None or not np.isfinite(v) else
                                f"{v:{'+' if vz else ''}.3f}".replace(".", ","))
    erg = {}
    for raum, w in st["auswahl"].items():
        name, aktiv = w["gewaehlt"], prod.get(raum, "–")
        abweichend = name not in (V_BASIS, aktiv)
        z = next((x for x in st["zeilen"] if x["raum"] == raum and x["name"] == name), {})
        e = {"labor": name if abweichend else aktiv, "prod": aktiv, "weicht_ab": abweichend,
             "haupt_labor": w["haupt"], "haupt_prod": w["haupt_basis"],
             "diff": z.get("ungestoert_diff"), "von": z.get("ungestoert_von"),
             "bis": z.get("ungestoert_bis"), "testtage": w["testtage"]}
        if abweichend:
            e["zeile"] = (
                f"{raum}: Labor wählt „{name}“, Prod hat „{aktiv}“ – Hauptkennzahl "
                f"{zahl(e['haupt_labor'])} gegen {zahl(e['haupt_prod'])} K, Differenz "
                f"{zahl(e['diff'], True)} K [{zahl(e['von'], True)}; {zahl(e['bis'], True)}] "
                f"auf {e['testtage']} Testtagen (negativ = Wahl des Labors besser)")
        else:
            e["zeile"] = (f"{raum}: keine Abweichung – Labor wählt das Rezept von Prod "
                          f"(„{aktiv}“, Hauptkennzahl {zahl(e['haupt_prod'])} K, "
                          f"{e['testtage']} Testtage)")
        erg[raum] = e
    return erg


def walkforward_fortschreiben(eng, name: str, kerne: int = 4, ausgabe=print) -> int:
    """Walk-Forward einer Kombination auf die aktuellen Testtage bringen: Es werden nur die
    Testtage gerechnet, die noch fehlen (die Ergebnisse früherer Testtage ändern sich nicht,
    denn trainiert wird je Testtag nur mit den Tagen davor). Rückgabe: Zahl der neu
    gerechneten Testtage."""
    tage = wf.testtage(eng)
    datei = wf.ordner() / f"{wf._dateiname(name)}.parquet"
    werte_datei = wf.ordner() / f"{wf._dateiname(name)}_werte.parquet"
    alt = pd.read_parquet(datei) if datei.exists() else None
    if alt is not None and (f"erkannt{H}" not in alt.columns or not werte_datei.exists()):
        alt = None  # ältere Form der Tabelle: ganz neu rechnen
    kennung = wf.ordner() / f"{wf._dateiname(name)}_daten.txt"
    if alt is not None and not (kennung.exists() and kennung.read_text(
            encoding="utf-8") == wf.DATEN_KENNUNG):
        # mit einem älteren Stand der Eingangsdaten gerechnet: die betroffenen Testtage neu
        alt = alt[alt["testtag"] < wf.DATEN_GEAENDERT_AB]
        if alt.empty:
            alt = None
    da = set(alt["testtag"].unique()) if alt is not None else set()
    fehlend = [t for t in tage if t.strftime("%Y-%m-%d") not in da]
    if not fehlend:
        return 0
    alt_werte = pd.read_parquet(werte_datei) if alt is not None else None
    rz = hp.rezepte(name)
    neu = wf.walkforward(eng, list(rz), rz, kerne=kerne, ausgabe=ausgabe, tage=fehlend)
    if alt is not None:
        heute = {t.strftime("%Y-%m-%d") for t in tage}
        pd.concat([alt[alt["testtag"].isin(heute)], neu], ignore_index=True).to_parquet(datei)
        behalten = alt_werte[alt_werte["testtag"].isin(set(alt["testtag"]))]
        pd.concat([behalten, pd.read_parquet(werte_datei)],
                  ignore_index=True).to_parquet(werte_datei)
    kennung.write_text(wf.DATEN_KENNUNG, encoding="utf-8")
    return len(fehlend)


def nacht(eng, kerne: int = 4, ausgabe=print) -> Path:
    """Laufende Bewertung: Walk-Forward aller geschätzten Kombinationen und von „Basis“ auf
    die aktuellen Testtage bringen (nur die fehlenden Tage rechnen), Stand je Raum ablegen."""
    namen = [n for n in ALLE if hp._lade("map", n) is not None]
    ausgabe(f"{len(namen)} Kombinationen: {', '.join(namen)}")
    hp.walkforward(eng, [], kerne, ausgabe)  # „Basis“ (wird nur bei neuen Testtagen gerechnet)
    for n in namen:
        walkforward_fortschreiben(eng, n, kerne, ausgabe)
    st = stand(namen)
    ziel = ordner() / "stand.json"
    ziel.write_text(json.dumps(st), encoding="utf-8")
    for raum, w in st["auswahl"].items():
        ausgabe(f"  {raum}: gewählt {w['gewaehlt']} ({w['haupt']:.3f} K, Basis "
                f"{w['haupt_basis']:.3f} K); beste {w['beste']} ({w['haupt_beste']:.3f} K); "
                f"Spitzengruppe: " + ", ".join(f"{s['name']} [{s['groessen']}]"
                                               for s in w["spitze"])
                + f"; {w['testtage']} Testtage")
    ausgabe("Labor gegen Prod (Prod folgt nicht automatisch):")
    for e in st["prod"].values():
        ausgabe("  " + e["zeile"])
    return ziel


def lade_stand() -> dict | None:
    datei = ordner() / "stand.json"
    return json.loads(datei.read_text(encoding="utf-8")) if datei.exists() else None


# ---------------------------------------------------------------- aktiv im Labor


def rezeptdatei_labor() -> Path:
    return ordner() / "aktive_modelle_labor.toml"


def aktiviere_labor(eng, wahl: dict[str, str] | None = None, ausgabe=print) -> dict[str, str]:
    """Je Raum die gewählte Kombination im Labor aktiv schalten: Rezepte in eine eigene Datei
    im Datenordner schreiben, darauf nachtrainieren und bewerten. `wahl`: Raum → Kombination
    (Standard: die Auswahl nach Regel 1). `config/aktive_modelle.toml` und damit die
    Vergleichsbasis „Basis“ bleiben unverändert; in Prod gesperrt."""
    from .aktive_modelle import lade_rezepte, nachtrainieren, schreibe_rezepte
    from .bewertung.bewerten import bewerten
    from .konfig import nur_dev

    nur_dev("Das Aktivschalten im Labor")
    wahl = wahl or {k: w["gewaehlt"] for k, w in auswahl().items()}
    basis = lade_rezepte()
    rezepte = {}
    for k in RAEUME:
        name = wahl.get(k, V_BASIS)
        rezepte[k] = basis[k] if name == V_BASIS else hp.rezepte(name)[k]
    datei = schreibe_rezepte(rezepte, rezeptdatei_labor())
    ausgabe("Aktiv im Labor: " + ", ".join(f"{k} {r.name}" for k, r in rezepte.items())
            + f" (Rezepte: {datei})")
    nachtrainieren(eng, list(rezepte), ausgabe=ausgabe, rezepte=lade_rezepte(datei))
    bewerten(eng, list(rezepte), ausgabe=ausgabe)
    (ordner() / "aktiv_labor.json").write_text(json.dumps(
        {"stand": db.stand_zeile(), "aktiv": {k: r.name for k, r in rezepte.items()}}),
        encoding="utf-8")
    return {k: r.name for k, r in rezepte.items()}


# ---------------------------------------------------------------- Ablauf


def lauf(eng, schritte: list[str], namen: list[str], kerne: int = 4, ausgabe=print,
         wahl: dict[str, str] | None = None) -> None:
    kurz = {n.lower(): n for n in (*ALLE, *FRUEHER)}
    namen = [kurz.get(n.lower(), n) for n in namen] or list(ALLE)
    for s in schritte:
        ausgabe(f"== Schritt {s}")
        if s == "map":
            for n in namen:
                hp.schaetze_variante(eng, n, kerne, ausgabe)
        elif s == "walkforward":
            hp.walkforward(eng, namen, kerne, ausgabe)
        elif s == "pulsantwort":
            hp.pulsantwort(eng, namen, kerne, ausgabe)
        elif s == "auswahl":
            w = auswahl()
            for raum, z in w.items():
                ausgabe(f"  {raum}: gewählt {z['gewaehlt']} ({z['haupt']:.3f} K gegen Basis "
                        f"{z['haupt_basis']:.3f} K); beste {z['beste']}; Spitzengruppe: "
                        + (", ".join(f"{s['name']} [{s['groessen']}]" for s in z["spitze"])
                           or "keine"))
            (ordner() / "stand.json").write_text(json.dumps(stand()), encoding="utf-8")
        elif s == "profil":
            profile(eng, kerne, ausgabe)
        elif s == "totbereich":
            from . import totbereichnachlauf

            ausgabe(f"Totbereich: {totbereichnachlauf.rechne(kerne, ausgabe)}")
        elif s == "obergrenze":
            ausgabe(f"Obergrenze: {obergrenze(kerne, ausgabe)}")
        elif s == "nacht":
            ausgabe(f"Stand: {nacht(eng, kerne, ausgabe)}")
        elif s == "aktivieren":
            aktiviere_labor(eng, wahl, ausgabe)
        elif s == "bericht":
            from . import kandidatenbericht

            ausgabe(f"Bericht: {kandidatenbericht.schreibe()}")
        else:
            raise ValueError(f"Unbekannter Schritt: {s}")


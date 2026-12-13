"""Heizkörper-Priors nach Größe und ihre Bewertung (nur Labor; Regeln: PLAN.md,
„Heizkörper-Priors und Störgrößen-Zustand“).

Varianten:
  Basis 2   Strukturen der aktiven Rezepte, neues Hausheizprofil, MAP mit den Gebäude-Priors,
            Nachtraining auf 30/60 min (Referenz)
  B1        Basis 2 + Heizkörper-Prior nach Größe, gemeinsame Abkühlzeit mit schmaler
            Abweichung je Raum, Totbereich in WZ und AZ
  B2        wie B1, Abkühlzeit je Raum mit dem Prior 20–60 min
  … ohne Totbereich   die bessere der beiden ohne Totbereich (nur zum Zuordnen)
  E1, E2, E3, E123   Bekanntes ins Modell, auf B2 (PLAN.md „Unerklärte Wärme erklären“):
            Totbereich je Kalibrier-Abschnitt, Kalibrier-Stoß, Lüften, alle zusammen
  H1 … H4, H0a, H0b, H+   Heizkörper-Dynamik auf der besten Variante aus Schritt 1:
            Wasserspeicher, Strahlung auf die Wand, S-Kurve des Ventils, Totzeit nach
            Durchfluss; zum Vergleich feste Totzeit 10 min und Trägheit des Fühlers; H+ = die
            Bausteine zusammen, die einzeln die Regel erfüllen und die Abweichung senken
  C1        beste B-Variante (sonst Basis 2) + Störgrößen-Zustand als Random Walk
  C2        wie C1, die Störgröße kehrt mit geschätzter Zeitkonstante zu 0 zurück

Schritte je Variante (Ergebnisse unter <daten>/modell/heizkoerper/):
  map          MAP aller Räume auf dem festen Trainingszeitraum (Unsicherheiten, Maßstäbe)
  walkforward  rollierendes Testen; „Basis“ wird als Vergleich mitgerechnet, falls nötig
  pulsantwort  Spitze nach jeder Heizphase (Training je Tag ohne den Tag)
  profil       Profil von log L + log Prior für tau_hk, r_h, k_steig, Totzeit, q_a
  residuen     Residuen je Phase gegen die Referenz aus Simulationen des Modells
  stoerung     (nur C1/C2) Selbstkontrollen des Störgrößen-Zustands
  stoerfaktor  Störgröße je Minute der besten C-Variante in die Datenbank (für die Seite
               „Störfaktor“ der Oberfläche)
  detektor     Detektor-Reihen (Störgröße mit festem, gleichem Rauschen) auf dem besten
               Modell aus Schritt 3 und auf B2: Ablage, Rückprall-Test, Auswertungen mit und
               ohne bekannte Ereignisse
  bericht      Bericht neu schreiben

Es wird nichts aktiviert.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import db
from .aktive_modelle import lade_rezepte
from .bewertung import pulsantwort as pa
from .bewertung import walkforward as wf
from .entitaeten import OHNE_STEIGLEITUNG, RAEUME
from .konfig import modell_ordner
from .modell import diagnose as dg
from .modell import map_schaetzung as ms
from .modell import prior, profil
from .modell import raummodell as rm
from .modell import stoergroesse as sg
from .modell.parallel import verteile
from .modell.raumdaten import TRAIN, lade_raumdaten
from .modell.rezept import BEGINN, Rezept
from .modell.schaetzung import Modell, schaetze

V_BASIS, V_BASIS2, V_B1, V_B2 = "Basis", "Basis 2", "B1", "B2"
OHNE = " ohne Totbereich"
# Variante → (Heizkörper-Priors, Räume mit Totbereich, Startwerte aus)
VARIANTEN: dict[str, tuple[tuple[str, ...], tuple[str, ...], str | None]] = {
    V_BASIS2: ((), (), None),
    V_B1: (("groesse", "tau_gemeinsam"), ("WZ", "AZ"), V_BASIS2),
    V_B2: (("groesse",), ("WZ", "AZ"), V_BASIS2),
    V_B1 + OHNE: (("groesse", "tau_gemeinsam"), (), V_BASIS2),
    V_B2 + OHNE: (("groesse",), (), V_BASIS2),
}
V_C1, V_C2 = "C1", "C2"
FORM = {V_C1: "d", V_C2: "dr"}  # Anhang an den Strukturnamen
PROFIL_GROESSEN = ("tau_hk", "r_h", "k_steig", "totzeit", "q_a")


@dataclass(frozen=True)
class Baustein:
    """Eine Variante, die auf einer anderen aufbaut (PLAN.md „Unerklärte Wärme erklären“)."""

    basis: str  # Name der Grundlage oder "@E" (beste Variante aus Schritt 1)
    text: str
    tot_art: dict[str, str] = field(default_factory=dict)  # Raum → "b" / "0"
    zusatz: tuple[str, ...] = ()  # zusätzliche freie Größen in allen Räumen
    start: dict[str, float] = field(default_factory=dict)  # Startwerte der neuen Größen
    # Startwerte, die die Schätzung der Grundlage ersetzen, und Faktoren auf ihre Werte – nur
    # in dem Schritt, der den Wasserspeicher neu einführt (ein anderer Bereich der Größen,
    # den die Schätzung vom alten Startpunkt aus nicht findet)
    start_ueber: dict[str, float] = field(default_factory=dict)
    start_faktor: dict[str, float] = field(default_factory=dict)
    fest: dict[str, float] = field(default_factory=dict)  # fest gesetzte Größen
    struktur: dict[str, str] = field(default_factory=dict)  # Struktur alt → neu
    wasser: bool = False  # Heizkörper mit Wasserspeicher (Struktur …2)
    fuehler: bool = False  # Trägheit des Fühlers (Struktur …s)
    vorlauf: bool = False  # Vorlauftemperatur als Zustand (Struktur …v)
    masse: bool = False  # Wand aus Schicht und Mauer (Struktur …m)
    neue: tuple[str, ...] = ()  # neue Größen (für die Profile)
    gemeinsam: tuple[str, ...] = ()  # Größen mit einem Wert für alle Räume (z. B. tau_s)
    # feste Werte nur in einzelnen Räumen (z. B. „Lüften erkannt“ statt Fensterkontakt)
    fest_raum: dict[str, dict[str, float]] = field(default_factory=dict)
    # zusätzliche freie Größen nur in einzelnen Räumen
    zusatz_raum: dict[str, tuple[str, ...]] = field(default_factory=dict)


_TOT_E1 = {"WZ": "b", "KU": "b", "AZ": "b", "SZ": "0"}
BAUSTEINE: dict[str, Baustein] = {
    "E1": Baustein(V_B2, "Totbereich je Kalibrier-Abschnitt (WZ, KU, AZ), SZ mit Prior um 0",
                   tot_art=_TOT_E1, neue=("u0",)),
    "E2": Baustein(V_B2, "Kalibrier-Stoß als Eingang", zusatz=("kal_dauer",),
                   start={"kal_dauer": 3.0}, neue=("kal_dauer",)),
    "E3": Baustein(V_B2, "Lüften als zusätzlicher Verlust", zusatz=("k_fenster",),
                   start={"k_fenster": 0.005}, neue=("k_fenster",)),
    "E123": Baustein(V_B2, "E1, E2 und E3 zusammen", tot_art=_TOT_E1,
                     zusatz=("kal_dauer", "k_fenster"),
                     start={"kal_dauer": 3.0, "k_fenster": 0.005},
                     neue=("u0", "kal_dauer", "k_fenster")),
}
SCHRITT_1 = ("E1", "E2", "E3", "E123")
BAUSTEINE |= {
    "H1": Baustein("@E", "Heizkörper mit zwei Speichern (Wasser und Körper)", wasser=True,
                   start={"tau_wk": 5.0, "r_x": 0.5}, neue=("tau_wk", "r_x")),
    "H2": Baustein("@E", "Strahlungsanteil direkt auf die Wand", zusatz=("f_str",),
                   start={"f_str": 0.2}, neue=("f_str",)),
    "H3": Baustein("@E", "Ventilkennlinie als S-Kurve (statt u^γ)", zusatz=("s_n", "s_m"),
                   start={"s_n": 1.5, "s_m": 1.0}, fest={"gamma": 1.0}, neue=("s_n", "s_m")),
    "H4": Baustein("@E", "Totzeit abhängig vom Durchfluss", zusatz=("tz_fluss",),
                   start={"tz_fluss": 0.5}, neue=("tz_fluss",)),
    "H0a": Baustein("@E", "Vergleich: Totzeit fest 10 min", fest={"totzeit": 10.0},
                    struktur={"LHW": "LHWT"}),
    "H0b": Baustein("@E", "Vergleich: Trägheit des Fühlers", fuehler=True,
                    start={"tau_s": 5.0}, neue=("tau_s",)),
}
H_BAUSTEINE = ("H1", "H2", "H3", "H4", "H5")  # was sich zu „H+“ verbinden lässt
SCHRITT_3 = ("H1", "H2", "H3", "H4", "H5", "H0a", "H0b", "H+")


def kombiniere(namen: list[str]) -> Baustein:
    """„H+“: mehrere Bausteine zusammen (gleiche Grundlage)."""
    teile = [BAUSTEINE[n] for n in namen]
    return Baustein(
        "@E", "zusammen: " + ", ".join(namen),
        zusatz=tuple(dict.fromkeys(z for b in teile for z in b.zusatz)),
        start={k: v for b in teile for k, v in b.start.items()},
        start_ueber={k: v for b in teile for k, v in b.start_ueber.items()},
        start_faktor={k: v for b in teile for k, v in b.start_faktor.items()},
        fest={k: v for b in teile for k, v in b.fest.items()},
        struktur={k: v for b in teile for k, v in b.struktur.items()},
        wasser=any(b.wasser for b in teile), fuehler=any(b.fuehler for b in teile),
        vorlauf=any(b.vorlauf for b in teile), masse=any(b.masse for b in teile),
        neue=tuple(dict.fromkeys(z for b in teile for z in b.neue)))


def gewinner_h() -> list[str]:
    """Bausteine aus Schritt 3, die einzeln gegen ihre Grundlage gepoolt „nicht schlechter“
    sind und die mittlere Abweichung „mit Änderung“ senken (PLAN.md)."""
    basis, _ = beste_e()
    grund = abweichung_aenderung(basis)
    return [n for n in H_BAUSTEINE
            if _lade("map", n) is not None and _wf_vorhanden(n)
            and nicht_schlechter(basis, n).get("alle", False)
            and abweichung_aenderung(n) < grund]


def beste_h() -> tuple[str, bool]:
    """Bestes Modell aus Schritt 3: unter H1 … H5 und H+ die Variante, die gegen ihre
    Grundlage gepoolt „nicht schlechter“ ist, mit der kleinsten Abweichung „mit Änderung“;
    sonst die Grundlage (beste Variante aus Schritt 1)."""
    basis, _ = beste_e()
    da = [n for n in (*H_BAUSTEINE, "H+") if _lade("map", n) is not None and _wf_vorhanden(n)]
    ok = [n for n in da if nicht_schlechter(basis, n).get("alle", False)]
    if not ok:
        return basis, False
    beste = min(ok, key=abweichung_aenderung)
    return (beste, True) if abweichung_aenderung(beste) < abweichung_aenderung(basis) else (
        basis, False)
NACH_LUEFTEN = "nach Lüften (2 h)"
PHASEN = ("Ventil offen", "Nachwärme", "Ventil zu", NACH_LUEFTEN)


def ordner() -> Path:
    o = modell_ordner() / "heizkoerper"
    o.mkdir(parents=True, exist_ok=True)
    return o


def _datei(art: str, name: str) -> Path:
    return ordner() / f"{art}_{wf._dateiname(name)}.json"


def _lade(art: str, name: str) -> dict | None:
    d = _datei(art, name)
    return json.loads(d.read_text(encoding="utf-8")) if d.exists() else None


def _zahlen(werte: dict) -> dict[str, float]:
    return {n: float(v) for n, v in werte.items() if isinstance(v, (int, float))}


# ---------------------------------------------------------------- MAP je Variante


def schaetze_variante(eng, name: str, kerne: int = 4, ausgabe=print) -> dict:
    """MAP aller Räume für eine Variante auf dem festen Trainingszeitraum."""
    from .mappruefung import profil_werte

    if name in FORM:
        return schaetze_c(name, kerne, ausgabe)
    if name in BAUSTEINE or name == "H+":
        return schaetze_baustein(name, kerne, ausgabe)
    hk, tot, start_aus = VARIANTEN[name]
    rezepte = lade_rezepte()
    raeume = [k for k in RAEUME if k in rezepte]
    gem_profil = profil_werte(eng, "neu")
    strukturen = {k: rezepte[k].struktur for k in raeume}
    zusatz = {k: tuple(dict.fromkeys((*rezepte[k].zusatz, *(("u0",) if k in tot else ()))))
              for k in raeume}
    if start_aus is None:
        start = {k: dict(rezepte[k].start) | gem_profil for k in raeume}
    else:
        vor = _lade("map", start_aus)
        if vor is None:
            raise RuntimeError(f"Erst „{start_aus}“ schätzen (Schritt map).")
        start = {k: _zahlen(vor["fits"][k]["werte"]) | ({"u0": 0.1} if k in tot else {"u0": 0.0})
                 for k in raeume}
    ausgabe(f"MAP „{name}“ (Heizkörper-Priors: {', '.join(hk) or 'keine'}; Totbereich: "
            f"{', '.join(tot) or 'keiner'}) …")
    erg = ms.map_alle(raeume, strukturen, start, zusatz, dict.fromkeys(raeume, gem_profil),
                      TRAIN, kerne, ausgabe, runden=8, hk=hk)
    erg |= {"name": name, "hk": list(hk), "totbereich": list(tot), "gem_profil": gem_profil,
            "strukturen": strukturen, "zusatz": {k: list(v) for k, v in zusatz.items()},
            "train": [str(t) for t in TRAIN], "stand": db.stand_zeile()}
    _datei("map", name).write_text(json.dumps(erg), encoding="utf-8")
    ausgabe(f"  Σ log L = {sum(f['ll'] for f in erg['fits'].values()):.1f}, Ziel "
            f"{erg['ziel']:.1f}; tau_hk " + ", ".join(
                f"{k} {f['werte']['tau_hk']:.0f}" for k, f in erg["fits"].items())
            + "; r_h " + ", ".join(f"{k} {f['werte']['r_h']:.3g}"
                                   for k, f in erg["fits"].items()))
    return erg


def schaetze_c(name: str, kerne: int = 4, ausgabe=print, basis: str | None = None) -> dict:
    """MAP mit Störgrößen-Zustand, aufgebaut auf der besten B-Variante nach der Regel (sonst
    „Basis 2“). Rauschstärke und Zeitkonstante der Störgröße werden mitgeschätzt."""
    erfuellt = None
    if basis is None:
        basis, erfuellt = beste_fuer_c()
    vor = _lade("map", basis)
    if vor is None:
        raise RuntimeError(f"Erst „{basis}“ schätzen (Schritt map).")
    raeume = list(vor["fits"])
    strukturen = {k: vor["strukturen"][k] + FORM[name] for k in raeume}
    zusatz = {k: tuple(vor["zusatz"][k]) for k in raeume}
    start = {k: _zahlen(vor["fits"][k]["werte"]) | {"q_d": 3e-4, "tau_d": 240.0}
             for k in raeume}
    ausgabe(f"MAP „{name}“ auf „{basis}“"
            + ("" if erfuellt is None else " (Regel erfüllt)" if erfuellt
               else " (keine B-Variante erfüllt die Regel)") + " …")
    erg = ms.map_alle(raeume, strukturen, start, zusatz,
                      dict.fromkeys(raeume, vor["gem_profil"]), TRAIN, kerne, ausgabe,
                      runden=8, hk=tuple(vor["hk"]))
    erg |= {"name": name, "hk": vor["hk"], "totbereich": vor["totbereich"],
            "gem_profil": vor["gem_profil"], "strukturen": strukturen,
            "zusatz": {k: list(v) for k, v in zusatz.items()},
            "train": [str(t) for t in TRAIN], "stand": db.stand_zeile(),
            "aufbauend_auf": basis, "regel_erfuellt": erfuellt}
    _datei("map", name).write_text(json.dumps(erg), encoding="utf-8")
    ausgabe(f"  Σ log L = {sum(f['ll'] for f in erg['fits'].values()):.1f} (vorher "
            f"{sum(f['ll'] for f in vor['fits'].values()):.1f}); q_d "
            + ", ".join(f"{k} {f['werte']['q_d']:.2g}" for k, f in erg["fits"].items())
            + ("; tau_d " + ", ".join(f"{k} {f['werte']['tau_d']:.0f}"
                                      for k, f in erg["fits"].items())
               if name == V_C2 else ""))
    return erg


def grundlage(name: str) -> str:
    """Name der Variante, auf der ein Baustein aufbaut ("@E" = beste aus Schritt 1)."""
    b = BAUSTEINE[name].basis
    return beste_e()[0] if b == "@E" else b


def schaetze_baustein(name: str, kerne: int = 4, ausgabe=print) -> dict:
    """MAP für eine Variante, die einer Grundlage einen Baustein hinzufügt: gleiche Priors,
    dazu die neuen Größen, Strukturen oder Festwerte des Bausteins."""
    teile = None
    if name == "H+":
        teile = gewinner_h()
        if len(teile) < 2:
            ausgabe(f"„H+“ entfällt: {len(teile)} Baustein(e) erfüllen die Bedingung "
                    f"({', '.join(teile) or 'keiner'}).")
            return {}
        BAUSTEINE["H+"] = kombiniere(teile)
    b = BAUSTEINE[name]
    basis = grundlage(name)
    vor = _lade("map", basis)
    if vor is None:
        raise RuntimeError(f"Erst „{basis}“ schätzen (Schritt map).")
    raeume = list(vor["fits"])
    strukturen = {k: rm.struktur_name(b.struktur.get(vor["strukturen"][k], vor["strukturen"][k]),
                                      wasser=b.wasser, fuehler=b.fuehler, vorlauf=b.vorlauf,
                                      masse=b.masse)
                  for k in raeume}
    tot_art = vor.get("totbereich_art", {}) | b.tot_art
    zusatz = {k: tuple(dict.fromkeys(
        n for n in (*vor["zusatz"][k], *b.zusatz, *b.zusatz_raum.get(k, ()))
        if n not in b.fest)) for k in raeume}
    fest_raum = {k: vor.get("fest_raum", {}).get(k, {}) | b.fest_raum.get(k, {})
                 for k in raeume}
    # Startwerte neuer Größen nur, wo sie geschätzt werden und die Grundlage sie noch nicht
    # geschätzt hat
    start = {k: {n: v for n, v in b.start.items()
                 if n in zusatz[k] or n in rm.STRUKTUREN[strukturen[k]].parameter}
             | _zahlen(vor["fits"][k]["werte"]) | b.fest | fest_raum[k] for k in raeume}
    for k in raeume:
        # anderer Startpunkt, wenn dieser Schritt den Wasserspeicher neu einführt
        if b.wasser and "x" not in rm.STRUKTUREN[vor["strukturen"][k]].zustaende:
            frei = rm.STRUKTUREN[strukturen[k]].parameter
            start[k] |= {n: v for n, v in b.start_ueber.items() if n in frei}
            start[k] |= {n: start[k][n] * v for n, v in b.start_faktor.items() if n in frei}
    fest = {k: vor["gem_profil"] | vor.get("fest", {}) | b.fest | fest_raum[k] for k in raeume}
    # gemeinsame Größen: die üblichen, dazu die der Grundlage und des Bausteins (alle Räume)
    gem_namen = tuple(dict.fromkeys((*vor.get("gemeinsam_zusatz", ()), *b.gemeinsam)))
    gemeinsam = ms.gemeinsam_standard(raeume) | {n: list(raeume) for n in gem_namen}
    ausgabe(f"MAP „{name}“ auf „{basis}“: {b.text} …")
    erg = ms.map_alle(raeume, strukturen, start, zusatz, fest, TRAIN, kerne, ausgabe,
                      runden=8, hk=tuple(vor["hk"]), totbereich=tot_art, gemeinsam=gemeinsam)
    erg |= {"name": name, "hk": vor["hk"], "totbereich": vor["totbereich"],
            "totbereich_art": tot_art, "gem_profil": vor["gem_profil"],
            "fest": vor.get("fest", {}) | b.fest, "fest_raum": fest_raum,
            "gemeinsam_zusatz": list(gem_namen),
            "strukturen": strukturen, "zusatz": {k: list(v) for k, v in zusatz.items()},
            "zusatz_fit": {k: [n for n in f["frei"]
                               if n not in rm.STRUKTUREN[strukturen[k]].parameter]
                           for k, f in erg["fits"].items()},
            "neue": sorted({*vor.get("neue", []), *b.neue}),
            "train": [str(t) for t in TRAIN], "stand": db.stand_zeile(),
            "aufbauend_auf": basis, "text": b.text, "teile": teile}
    _datei("map", name).write_text(json.dumps(erg), encoding="utf-8")
    ausgabe(f"  Σ log L = {sum(f['ll'] for f in erg['fits'].values()):.1f} (vorher "
            f"{sum(f['ll'] for f in vor['fits'].values()):.1f}); "
            + "; ".join(f"{n} " + ", ".join(
                f"{k} {f['werte'][n]:.3g}" for k, f in erg["fits"].items() if n in f["werte"])
                for n in erg["neue"]))
    return erg


def beste_e() -> tuple[str, bool]:
    """Beste Variante aus Schritt 1 (PLAN.md): die gegen B2 gepoolt „nicht schlechter“ ist,
    bei mehreren die mit der kleinsten Abweichung „mit Änderung“; sonst B2. Zweiter Wert:
    Hat eine Variante die Regel erfüllt?"""
    da = [n for n in SCHRITT_1 if _lade("map", n) is not None and _wf_vorhanden(n)]
    ok = [n for n in da if nicht_schlechter(V_B2, n).get("alle", False)]
    if not ok:
        return V_B2, False
    return min(ok, key=abweichung_aenderung), True


def rezepte(name: str) -> dict[str, Rezept]:
    """Rezepte einer Variante für Walk-Forward und Pulsantwort: gemeinsame Werte (Sonne,
    Steigleitung) und die Maßstäbe der Priors fest aus der MAP-Schätzung aller Räume."""
    if name == V_BASIS:
        basis = lade_rezepte()
        for r in basis.values():
            r.name = V_BASIS
        return basis
    m = _lade("map", name)
    if m is None:
        raise RuntimeError(f"Erst „{name}“ schätzen (Schritt map).")
    massstab = {"prior_skala_verlust": float(m["skala"] or 0.0)}
    if m.get("skala_hk"):
        massstab["prior_skala_hk"] = float(m["skala_hk"])
    if m.get("tau_hk_gem"):
        massstab["prior_tau_hk_gem"] = float(m["tau_hk_gem"])
    # Rauschen und Zeitkonstante der Störgröße bleiben im Nachtraining die Werte der
    # MAP-Schätzung (PLAN.md: geschätzt per ML/MAP)
    fest_nach = ("fuehler_versatz", "k_nw", *(("q_d", "tau_d") if name in FORM else ()))
    # Festwerte eines Bausteins (z. B. eine feste Totzeit) und gemeinsame Größen aller Räume
    # (z. B. eine Zeitkonstante für alle Fühler) bleiben auch im Walk-Forward fest
    fest = ("g_sonne", "k_steig", *m.get("fest", {}), *m.get("gemeinsam_zusatz", ()))
    # ebenso Rauschen und Rückkehrzeit der Vorlauftemperatur (Strukturen …v) und die Mauer
    # hinter der Wandschicht (Strukturen …m: zu träge für die wenigen Tage des Nachtrainings)
    def vorlauf(k: str) -> tuple[str, ...]:
        z = rm.STRUKTUREN[m["strukturen"][k]].zustaende
        return (*(("q_vor", "tau_vor") if "v" in z else ()),
                *(("tau_wm", "r_m") if "m" in z else ()))
    return {k: Rezept(name, m["strukturen"][k], tuple(m["zusatz"][k]),
                      _zahlen(f["werte"]) | massstab, (*fest_nach, *vorlauf(k)), 0,
                      totbereich=m.get("totbereich_art", {}).get(k, ""),
                      prior=True, fest=(*fest, *m.get("fest_raum", {}).get(k, {})),
                      nachtraining=(30, 60))
            for k, f in m["fits"].items()}


# ---------------------------------------------------------------- Walk-Forward, Pulsantwort


def _basis_kennung() -> str:
    """Kennung der aktiven Rezepte: Ändert sich `config/aktive_modelle.toml`, ist die
    Walk-Forward-Tabelle von „Basis“ veraltet und wird neu gerechnet."""
    import hashlib
    from dataclasses import asdict

    inhalt = json.dumps({k: asdict(r) for k, r in lade_rezepte().items()}, sort_keys=True,
                        default=str) + wf.DATEN_KENNUNG
    return hashlib.sha256(inhalt.encode("utf-8")).hexdigest()


def _basis_aktuell(eng) -> bool:
    """Liegt die Walk-Forward-Tabelle von „Basis“ für die heutigen Testtage und die heutigen
    aktiven Rezepte vor?"""
    datei = wf.ordner() / f"{wf._dateiname(V_BASIS)}.parquet"
    kennung = wf.ordner() / "basis_kennung.txt"
    if not datei.exists():
        return False
    alt = wf.lade(V_BASIS)
    if "erkannt60" not in alt.columns or len(alt["testtag"].unique()) != len(wf.testtage(eng)):
        return False
    if not kennung.exists():  # erster Lauf mit Kennung: den Stand festhalten
        kennung.write_text(_basis_kennung(), encoding="utf-8")
        return True
    return kennung.read_text(encoding="utf-8") == _basis_kennung()


def walkforward(eng, namen: list[str], kerne: int = 4, ausgabe=print) -> None:
    for name in dict.fromkeys((V_BASIS, *namen)):
        if name == V_BASIS and _basis_aktuell(eng):
            continue
        rz = rezepte(name)
        wf.walkforward(eng, list(rz), rz, kerne=kerne, ausgabe=ausgabe)
        if name == V_BASIS:
            (wf.ordner() / "basis_kennung.txt").write_text(_basis_kennung(), encoding="utf-8")


def pulsantwort(eng, namen: list[str], kerne: int = 4, ausgabe=print) -> None:
    for name in dict.fromkeys((V_BASIS, *namen)):
        if name == V_BASIS and pa.datei(V_BASIS).exists():
            continue
        ausgabe(f"Pulsantwort „{name}“ …")
        pa.rechne(eng, rezepte(name), kerne=kerne, ausgabe=lambda s: None, name=name)


def stufe1(alle: pd.DataFrame, h: int = 60) -> pd.DataFrame:
    """Stufe-1-Kennzahl (PLAN.md „Zielkennzahl“): Quote ±1 Stufe nach h min, „mit Änderung“,
    ohne Starts, bei denen bis zum Ziel gekocht, das Fenster geöffnet, Lüften vermutet oder
    (soweit schon so gerechnet) „Lüften erkannt“ wird. Dazu der Anteil dieser gestörten
    Starts und die Quote über alle."""
    t = alle[alle[f"y{h}"].notna() & alle[f"m{h}"].notna() & alle["Änderung"]]
    gestoert = gestoert_maske(t, h)
    fehler = (t[f"m{h}"] - t[f"y{h}"]).abs().to_numpy()
    treffer = fehler < 0.3
    zeilen = []
    for raum in [*sorted(t["raum"].unique(), key=list(RAEUME).index), "alle"]:
        m = np.ones(len(t), dtype=bool) if raum == "alle" else (t["raum"] == raum).to_numpy()
        sauber = m & ~gestoert
        zeilen.append({"Raum": raum, "n": int(m.sum()), "gestört": float(gestoert[m].mean())
                       if m.any() else np.nan, "n ungestört": int(sauber.sum()),
                       "Quote": float(treffer[sauber].mean()) if sauber.any() else np.nan,
                       "Abweichung ungestört": (float(fehler[sauber].mean()) if sauber.any()
                                                else np.nan),
                       "Quote alle": float(treffer[m].mean()) if m.any() else np.nan})
    return pd.DataFrame(zeilen)


def gestoert_maske(t: pd.DataFrame, h: int = 60) -> np.ndarray:
    """Je Start: Wird bis zum Ziel gekocht, öffnet ein Fenster, wird Lüften vermutet oder
    erkannt? (PLAN.md „Bausteine je Raum“, Regel 2)"""
    gestoert = np.zeros(len(t), dtype=bool)
    for s in (f"kochen{h}", f"fenster{h}", f"lueften{h}", f"erkannt{h}"):
        if s in t.columns:
            gestoert |= t[s].fillna(False).to_numpy(dtype=bool)
    return gestoert


def urteil(alt: str, neu: str, h: int = 60) -> pd.DataFrame:
    return wf.gepaarter_vergleich(wf.lade(alt), wf.lade(neu), h)


def nicht_schlechter(alt: str, neu: str) -> dict[str, bool]:
    """Je Raum (und „alle“): Aktivierungsregel bei 60 min in beiden Situationen erfüllt?"""
    g = urteil(alt, neu)
    return {raum: bool(t["nicht schlechter"].all()) for raum, t in g.groupby("Raum", sort=False)}


def abweichung_aenderung(name: str, h: int = 60) -> float:
    a = wf.lade(name)
    t = a[a["Änderung"] & a[f"y{h}"].notna() & a[f"m{h}"].notna()]
    return float((t[f"m{h}"] - t[f"y{h}"]).abs().mean())


def bessere_b() -> str:
    """Die bessere von B1 und B2 nach PLAN.md: die die Regel gegen „Basis 2“ (gepoolt)
    erfüllt; erfüllen beide oder keine, die mit der kleineren Abweichung „mit Änderung“."""
    ok = {n: nicht_schlechter(V_BASIS2, n).get("alle", False) for n in (V_B1, V_B2)}
    if ok[V_B1] != ok[V_B2]:
        return V_B1 if ok[V_B1] else V_B2
    return min((V_B1, V_B2), key=abweichung_aenderung)


def beste_fuer_c() -> tuple[str, bool]:
    """Auf welcher Variante der Störgrößen-Zustand aufbaut: die B-Variante, die gegen
    „Basis 2“ „nicht schlechter“ ist (bei mehreren die mit der kleineren Abweichung), sonst
    „Basis 2“. Zweiter Wert: Hat eine B-Variante die Regel erfüllt?"""
    ok = [n for n in (V_B1, V_B2) if nicht_schlechter(V_BASIS2, n).get("alle", False)]
    if not ok:
        return V_BASIS2, False
    return min(ok, key=abweichung_aenderung), True


# ---------------------------------------------------------------- Profil und Residuen


def _gitter(name: str, wert: float) -> list[float]:
    lo, hi = rm.grenzen(name)
    if name == "k_steig":
        pts = np.linspace(0.0, max(3.0 * wert, 2.0 / 60), 7)
    elif name == "totzeit":
        pts = np.linspace(0.0, 12.0, 7)
    elif name == "u0":
        pts = np.linspace(0.0, 0.4, 9)
    elif name == "kal_dauer":
        pts = np.linspace(0.0, 15.0, 7)
    elif name == "k_fenster":
        pts = np.linspace(0.0, max(3.0 * wert, 0.02), 7)
    elif not rm.PARAMETER[rm.NAMEN.index(name)].log:
        pts = np.linspace(lo, hi, 7)
    else:
        pts = np.clip(wert * 4.0 ** np.linspace(-1, 1, 7), lo, hi)
    return sorted({float(x) for x in pts} | {float(wert)})


def _w_profil(k: str, name: str, groessen: tuple[str, ...] | None = None) -> dict:
    """Ein Raum: Profil von log L + log Prior. Die Größe wird festgehalten, alles andere neu
    geschätzt; ihr eigener Prior zählt mit. Δ = 2·(Ziel_max − Ziel). `groessen`: nur diese
    (Standard: die Heizkörper-Größen und die neuen Größen der Variante)."""
    rm.setze_weite_grenzen(True)
    m = _lade("map", name)
    geb = prior.gebaeude().get(k)
    struktur = m["strukturen"][k]
    zusatz = tuple(m.get("zusatz_fit", m["zusatz"])[k])  # mit den Abschnitts-Abweichungen
    werte = _zahlen(m["fits"][k]["werte"])
    fest = (m["gem_profil"] | m.get("fest", {}) | m.get("fest_raum", {}).get(k, {})
            | ms.gem_fuer(k, m["gemeinsam"]) | prior.raum_fest_aus_gebaeude(geb))
    pr = [p for p in prior.priors_raum(struktur, geb, m["skala"], zusatz,
                                       skala_hk=m.get("skala_hk"),
                                       tau_hk_gem=m.get("tau_hk_gem")) if p.groesse not in fest]
    st_raum = prior.strafe(struktur, pr)
    d = lade_raumdaten(k)
    st_tot = prior.totbereich_zusatz(m.get("totbereich_art", {}).get(k, ""), d, TRAIN, werte,
                                     zusatz)[3]
    st = st_raum if st_tot is None else (lambda w: st_raum(w) + st_tot(w))

    def ziel(fest_zusatz: dict) -> tuple[float, float]:
        e = schaetze(d, struktur, start=werte | fest | fest_zusatz, fest=fest | fest_zusatz,
                     hesse=False, powell=False, train=TRAIN, zusatz=zusatz,
                     ausgabe=lambda s: None, strafe=st, polieren=False)
        gemeinsam = prior.strafe_gemeinsam(
            {n: e.werte[n] for n in ("k_steig",) if k not in OHNE_STEIGLEITUNG})
        return e.ll - st(e.werte) - gemeinsam, e.ll

    ref, ll_ref = ziel({})
    erg = {}
    frei = [n for n in (*rm.STRUKTUREN[struktur].parameter, *zusatz)]
    for groesse in groessen or dict.fromkeys((*PROFIL_GROESSEN, *m.get("neue", []))):
        if groesse not in frei or (groesse == "k_steig" and k in OHNE_STEIGLEITUNG):
            continue
        pts = _gitter(groesse, werte[groesse])
        delta, delta_ll = [], []
        for v in pts:
            z, ll = ziel({groesse: v})
            delta.append(max(0.0, 2 * (ref - z)))
            delta_ll.append(2 * (ll_ref - ll))
        erg[groesse] = {"gitter": pts, "delta": delta, "delta_ll": delta_ll,
                        "wert": werte[groesse],
                        **profil.klassifiziere(pts, delta, werte[groesse])}
    return {"k": k, "profile": erg, "protokoll": [
        f"  {k}: " + "; ".join(f"{g} {p['klasse']}" for g, p in erg.items())]}


def _w_residuen(k: str, name: str) -> dict:
    m = _lade("map", name)
    modell = Modell(rm.STRUKTUREN[m["strukturen"][k]], _zahlen(m["fits"][k]["werte"]))
    d = lade_raumdaten(k)
    res = dg.standardisierte_residuen(d, modell, TRAIN)
    befunde = {b.phase: vars(b) for b in dg.phasenbefunde(res)}
    # zwei Stunden nach dem Lüften (Fenster offen oder Lüften vermutet): Wird der Raum danach
    # wärmer als vorhergesagt, hat das Modell die Wand beim Lüften zu stark auskühlen lassen
    df = d.df
    gelueftet = pd.Series(False, index=df.index)
    for spalte in ("fenster_offen", "lueften_vermutet"):
        if spalte in df:
            gelueftet |= df[spalte].fillna(False).astype(bool)
    danach = (gelueftet.astype(float).rolling(120, min_periods=1).max() > 0) & ~gelueftet
    z = res.loc[danach.reindex(res.index).fillna(False).to_numpy(), "z"].to_numpy()
    befunde[NACH_LUEFTEN] = {"phase": NACH_LUEFTEN, "n": len(z),
                             "mittel": float(z.mean()) if len(z) else float("nan"),
                             "streuung": float(z.std()) if len(z) else float("nan")}
    # Random Walk (…d): Frei simuliert läuft die Störgröße ohne Messungen beliebig weit weg;
    # eine Referenz aus solchen Läufen sagt nichts. Dann nur die Befunde.
    frei_laufend = modell.struktur.name.endswith("d")
    return {"k": k, "befunde": befunde,
            "referenz": {} if frei_laufend else dg.referenz_simulation(d, modell, TRAIN)}


def _w_stoerung(k: str, name: str) -> dict:
    """Ein Raum: Selbstkontrollen des Störgrößen-Zustands (alles in K/h, ab Trainingsbeginn)."""
    m = _lade("map", name)
    modell = Modell(rm.STRUKTUREN[m["strukturen"][k]], _zahlen(m["fits"][k]["werte"]))
    d = lade_raumdaten(k)
    v = sg.verlauf(d, modell)
    ab = int(d.index.searchsorted(BEGINN))
    g, f = v["geglaettet"].to_numpy(), v["gefiltert"].to_numpy()
    gut = np.zeros(len(g), dtype=bool)
    gut[ab:] = d.fit_ok[ab:]
    a_arr = modell.a_verlauf(d)

    def korr(x: np.ndarray) -> float:
        return float(np.corrcoef(g[gut], x[gut])[0, 1]) if np.std(x[gut]) > 0 else float("nan")

    zeit, mittel_g, n = sg.um_heizende(g[ab:], d.u[ab:])
    _zeit, mittel_f, _n = sg.um_heizende(f[ab:], d.u[ab:])
    voll = sg.heizleistung_voll(modell)
    return {"k": k, "n_heizphasen": n, "zeit": [int(x) for x in zeit],
            "um_heizende_geglaettet": [float(x) for x in mittel_g],
            "um_heizende_gefiltert": [float(x) for x in mittel_f],
            "mittel": float(g[gut].mean()), "streuung": float(g[gut].std()),
            "p05": float(np.quantile(g[gut], 0.05)), "p95": float(np.quantile(g[gut], 0.95)),
            "sd_geglaettet": float(v["sd_geglaettet"].to_numpy()[gut].mean()),
            "sd_gefiltert": float(v["sd_gefiltert"].to_numpy()[gut].mean()),
            "korr_a": korr(a_arr), "korr_aussen": korr(d.t_aussen), "korr_sonne": korr(d.sonne),
            "heizleistung_voll": voll, "tage": float(gut.sum() / 1440.0)}


def stoerung(namen: list[str], kerne: int = 4, ausgabe=print) -> None:
    for name in [n for n in namen if n in FORM]:
        ausgabe(f"Störgröße „{name}“ …")
        raeume = list(_lade("map", name)["fits"])
        res = verteile(_w_stoerung, [(k, name) for k in raeume], kerne, lambda s: None)
        _datei("stoerung", name).write_text(
            json.dumps({r["k"]: r for r in res}), encoding="utf-8")


def _w_reihe(k: str, name: str) -> dict:
    """Ein Raum: Störgröße je Minute ab Trainingsbeginn, dazu a(t) und die Bezugsleistung."""
    m = _lade("map", name)
    modell = Modell(rm.STRUKTUREN[m["strukturen"][k]], _zahlen(m["fits"][k]["werte"]))
    d = lade_raumdaten(k)
    v = sg.verlauf(d, modell)
    v["a"] = modell.a_verlauf(d)
    return {"k": k, "reihe": v[v.index >= BEGINN],
            "heizleistung_voll": sg.heizleistung_voll(modell)}


def stoerfaktor_ablegen(eng, kerne: int = 4, ausgabe=print) -> None:
    """Störgröße je Raum und Minute der besten C-Variante in die Tabelle `stoerfaktor`."""
    from . import stoerfaktor as sf

    name = beste_c()
    m = _lade("map", name)
    res = verteile(_w_reihe, [(k, name) for k in m["fits"]], kerne, lambda s: None)
    n = sf.speichere(eng, name, {r["k"]: r["reihe"] for r in res}, {
        "aufbauend_auf": m["aufbauend_auf"], "regel_erfuellt": m.get("regel_erfuellt"),
        "heizleistung_voll": {r["k"]: r["heizleistung_voll"] for r in res},
        "stand": db.stand_zeile()})
    ausgabe(f"Störfaktor „{name}“: {n} Minuten in der Datenbank")


V_DETEKTOR = "Detektor"


def _w_detektor(k: str, name: str) -> dict:
    """Ein Raum: Detektor-Reihe auf dem Modell der Variante `name` (ab Trainingsbeginn), dazu
    bekannte Ereignisse, Rückprall-Phasen und die Eingänge für die Zusammenhänge."""
    from . import stoerfaktor as sf

    m = _lade("map", name)
    modell = sg.detektor_modell(
        Modell(rm.STRUKTUREN[m["strukturen"][k]], _zahlen(m["fits"][k]["werte"])))
    d = lade_raumdaten(k)
    v = sg.verlauf(d, modell)
    v["a"] = modell.a_verlauf(d)
    v["aussen"], v["sonne"] = d.t_aussen, d.sonne
    v["bewoelkung"] = (d.df["bewoelkung"].to_numpy(dtype=float) if "bewoelkung" in d.df
                       else np.nan)
    ereignisse = sf.bekannte_ereignisse(d.df)
    for art in (*sf.EREIGNISSE, "bekannt"):
        v[art] = ereignisse[art].to_numpy()
    v = v[v.index >= BEGINN]
    rp = sf.rueckprall(v["geglaettet"].to_numpy(),
                       v["wand"].to_numpy() if "wand" in v else None)
    if len(rp):
        bekannt = v["bekannt"].to_numpy()
        rp["bekannt"] = [bool(bekannt[a:e].any()) for a, e in zip(rp["beginn"], rp["ende"],
                                                                  strict=True)]
        rp["zeit"] = [str(v.index[a])[:16] for a in rp["beginn"]]
    return {"k": k, "reihe": v, "rueckprall": rp, "struktur": modell.struktur.name,
            "heizleistung_voll": sg.heizleistung_voll(modell)}


def detektor(eng, kerne: int = 4, ausgabe=print) -> None:
    """Detektor-Reihen auf dem besten Modell aus Schritt 3 und (zum Vergleich) auf B2 rechnen,
    ablegen und auswerten (PLAN.md „Unerklärte Wärme erklären“, Schritt 4)."""
    from . import stoerfaktor as sf
    from .bewertung import vorpruefung as vp

    bestes, erfuellt = beste_h()
    ausgabe(f"Detektor auf „{bestes}“" + ("" if erfuellt else " (keine Variante aus Schritt 3 "
                                           "erfüllt die Regel)") + " und auf „B2“ …")
    aus: dict = {"bestes": bestes, "regel_erfuellt": erfuellt, "q_d": sg.Q_DETEKTOR,
                 "stand": db.stand_zeile(), "raeume": {}}
    reihen: dict[str, dict[str, pd.DataFrame]] = {}
    for basis, variante in ((bestes, V_DETEKTOR), (V_B2, f"{V_DETEKTOR} B2")):
        m = _lade("map", basis)
        res = verteile(_w_detektor, [(k, basis) for k in m["fits"]], kerne, lambda s: None)
        reihen[variante] = {r["k"]: r["reihe"] for r in res}
        n = sf.speichere(eng, variante, reihen[variante], {
            "aufbauend_auf": basis, "regel_erfuellt": erfuellt, "detektor": True,
            "heizleistung_voll": {r["k"]: r["heizleistung_voll"] for r in res},
            "stand": db.stand_zeile()}, standard=variante == V_DETEKTOR)
        ausgabe(f"  „{variante}“: {n} Minuten in der Datenbank")
        if variante != V_DETEKTOR:
            continue
        erstes = next(iter(reihen[variante].values()))
        wind = sf.wind(eng, erstes.index)
        aus["wind_vorhanden"] = bool(wind.notna().any())
        for r in res:
            k, v, rp = r["k"], r["reihe"], r["rueckprall"]
            v = v.assign(wind=wind.reindex(v.index).to_numpy(),
                         tag=[str(t.date()) for t in v.index])
            zehntel = v.iloc[::10]  # für die Zusammenhänge reicht jede zehnte Minute
            ohne = zehntel[~zehntel["bekannt"]]
            zus = {}
            for groesse in ("aussen", "a", "sonne", "bewoelkung", "wind"):
                if v[groesse].notna().sum() < 100 or v[groesse].nunique() < 3:
                    continue
                zus[groesse] = {"alle": vp.bootstrap(zehntel,
                                                     vp.rang_korrelation(groesse, "geglaettet"),
                                                     ziehungen=500),
                                "ohne": vp.bootstrap(ohne,
                                                     vp.rang_korrelation(groesse, "geglaettet"),
                                                     ziehungen=500)}
            g = v["geglaettet"]
            rp_ohne = rp[~rp["bekannt"]] if len(rp) else rp
            aus["raeume"][k] = {
                "struktur": r["struktur"], "streuung": sf.streuung(g, v["bekannt"]),
                "sd_geglaettet": float(v["sd_geglaettet"].mean()),
                "anteil_bekannt": float(v["bekannt"].mean()),
                "je_ereignis": {art: {"minuten": int(v[art].sum()),
                                      "mittel": float(g[v[art]].mean()) if v[art].any()
                                      else float("nan"),
                                      "groesster": float(g[v[art]].abs().max()) if v[art].any()
                                      else float("nan")} for art in sf.EREIGNISSE},
                "zusammenhang": zus,
                "rueckprall": {
                    "phasen": len(rp), "phasen_ohne": len(rp_ohne),
                    "verhaeltnis_median": float(rp["verhaeltnis"].median()) if len(rp)
                    else float("nan"),
                    "verhaeltnis_median_ohne": float(rp_ohne["verhaeltnis"].median())
                    if len(rp_ohne) else float("nan"),
                    "positiv_summe": float(rp["positiv"].sum()) if len(rp) else 0.0,
                    "negativ_summe": float(rp["negativ"].sum()) if len(rp) else 0.0,
                    "wand_median": float(rp["wand_aenderung"].median())
                    if len(rp) and "wand_aenderung" in rp else float("nan"),
                    "liste": rp.drop(columns=["beginn", "ende"]).to_dict("records")
                    if len(rp) else []}}
    # Raumvergleich und erklärter Anteil (Streuung auf dem besten Modell gegen die auf B2)
    best, b2 = reihen[V_DETEKTOR], reihen[f"{V_DETEKTOR} B2"]
    breit = pd.DataFrame({k: v["geglaettet"] for k, v in best.items()})
    bekannt_irgendwo = pd.DataFrame({k: v["bekannt"] for k, v in best.items()}).any(axis=1)
    for name, tab in (("alle", breit), ("ohne", breit[~bekannt_irgendwo])):
        rv = sf.raumvergleich(tab)
        aus[f"raumvergleich_{name}"] = {
            "korrelation": rv["korrelation"].round(3).to_dict(), "minuten": rv["minuten"],
            "anteil_mind_3": rv["anteil_mind_3"], "anteil_genau_1": rv["anteil_genau_1"],
            "anteil_keiner": rv["anteil_je_anzahl"].get(0, float("nan"))}
    for k in best:
        ohne = ~best[k]["bekannt"].to_numpy()
        aus["raeume"][k]["erklaert"] = {
            "streuung_b2": float(b2[k]["geglaettet"].std()),
            "streuung_b2_ohne": float(b2[k]["geglaettet"][ohne].std()),
            "anteil": 1.0 - float(best[k]["geglaettet"].var() / b2[k]["geglaettet"].var()),
            "anteil_ohne": 1.0 - float(best[k]["geglaettet"][ohne].var()
                                       / b2[k]["geglaettet"][ohne].var())}
    _datei("detektor", V_DETEKTOR).write_text(json.dumps(aus), encoding="utf-8")


def beste_c() -> str:
    """Die C-Variante mit der kleineren Abweichung „mit Änderung“ (60 min) unter denen, die
    gegen ihre Grundlage „nicht schlechter“ sind; erfüllt keine die Regel, die mit der
    kleineren Abweichung."""
    da = [n for n in FORM if _lade("map", n) is not None and _wf_vorhanden(n)]
    if not da:
        raise RuntimeError("Erst C1/C2 schätzen und im Walk-Forward rechnen.")
    ok = [n for n in da
          if nicht_schlechter(_lade("map", n)["aufbauend_auf"], n).get("alle", False)]
    return min(ok or da, key=abweichung_aenderung)


def _w_abschnitte(k: str, name: str) -> dict:
    """Ein Raum: Totbereich je Kalibrier-Abschnitt und die Werte der Kalibrierung dazu."""
    from .db import datenstand, engine, rohwerte

    m = _lade("map", name)
    w = _zahlen(m["fits"][k]["werte"])
    d = lade_raumdaten(k)
    if d.abschnitt is None:
        return {"k": k, "zeilen": []}
    o = datenstand.ordner()
    kal = datenstand.kalibrierungen(o, k) if o is not None else rohwerte.kalibrierungen(
        engine(), k)
    im_training = d.maske(*TRAIN) & (d.u > 0) & d.fit_ok
    zeilen = []
    for j in np.unique(d.abschnitt):
        i0 = int(np.flatnonzero(d.abschnitt == j)[0])
        pos = int(np.searchsorted(kal.index, d.index[i0], side="right")) - 1
        werte_kal = kal.iloc[max(pos, 0)] if len(kal) else {}
        zeilen.append({
            "abschnitt": int(j), "beginn": str(d.index[i0])[:16],
            "leerweg": float(werte_kal.get("leerweg", np.nan)),
            "schliessweg": float(werte_kal.get("schliessweg", np.nan)),
            "spannung_mv": float(werte_kal.get("spannung_mv", np.nan)),
            "offen_min": int((im_training & (d.abschnitt == j)).sum()),
            "geschaetzt": f"u0_d{int(j)}" in w,
            "totbereich": float(w.get("u0", 0.0) + w.get(f"u0_d{int(j)}", 0.0))})
    return {"k": k, "zeilen": zeilen}


def abschnitte(namen: list[str], kerne: int = 4, ausgabe=print) -> None:
    """Totbereich je Kalibrier-Abschnitt für die Varianten, die ihn schätzen."""
    for name in namen:
        m = _lade("map", name)
        if not any(v == "b" for v in m.get("totbereich_art", {}).values()):
            continue
        res = verteile(_w_abschnitte, [(k, name) for k in m["fits"]], kerne, lambda s: None)
        _datei("abschnitte", name).write_text(
            json.dumps({r["k"]: r["zeilen"] for r in res}), encoding="utf-8")
        ausgabe(f"Abschnitte „{name}“ abgelegt")


def profile(namen: list[str], kerne: int = 4, ausgabe=print) -> None:
    for name in namen:
        ausgabe(f"Profil „{name}“ …")
        raeume = list(_lade("map", name)["fits"])
        res = verteile(_w_profil, [(k, name) for k in raeume], kerne, ausgabe)
        _datei("profil", name).write_text(
            json.dumps({r["k"]: r["profile"] for r in res}), encoding="utf-8")


def residuen(namen: list[str], kerne: int = 4, ausgabe=print) -> None:
    for name in namen:
        ausgabe(f"Residuen „{name}“ …")
        raeume = list(_lade("map", name)["fits"])
        res = verteile(_w_residuen, [(k, name) for k in raeume], kerne, lambda s: None)
        _datei("residuen", name).write_text(
            json.dumps({r["k"]: {"befunde": r["befunde"], "referenz": r["referenz"]}
                        for r in res}), encoding="utf-8")


# ---------------------------------------------------------------- Bericht


def groessen(werte: dict[str, dict], geb: dict[str, dict]) -> dict[str, dict]:
    """Je Raum: tau_hk, r_h und die wirksame Heizkörpergröße (r_h × Volumen) im Verhältnis zur
    Angabe; normiert so, dass das geometrische Mittel der Verhältnisse 1 ist (nur die
    Verhältnisse der Räume untereinander sind bestimmt)."""
    roh = {k: w["r_h"] / g for k, w in werte.items() if (g := prior.hk_gewicht(geb.get(k)))}
    mitte = math.exp(sum(math.log(v) for v in roh.values()) / len(roh)) if roh else float("nan")
    return {k: {"tau_hk": w["tau_hk"], "r_h": w["r_h"],
                "verhaeltnis": roh[k] / mitte if k in roh else float("nan")}
            for k, w in werte.items()}


def _z(v, stellen: int = 2, einheit: str = "", vz: bool = False) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    return f"{v:{'+' if vz else ''}.{stellen}f}".replace(".", ",") + einheit


def _tab(kopf: list[str], zeilen: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(kopf) + " |", "|" + "---|" * len(kopf),
            *("| " + " | ".join(z) + " |" for z in zeilen), ""]


def _intervall(t: pd.DataFrame, raum: str, sit: str) -> str:
    s = t[(t["Raum"] == raum) & (t["Situation"] == sit)]
    if s.empty:
        return "–"
    s = s.iloc[0]
    return f"{s['Differenz']:+.3f} [{s['90 % von']:+.3f}; {s['90 % bis']:+.3f}]".replace(".", ",")


def _wf_vorhanden(name: str) -> bool:
    return (wf.ordner() / f"{wf._dateiname(name)}.parquet").exists()


def bericht(namen: list[str] | None = None) -> Path:
    """Gesamttabellen je Variante und Raum, soweit gerechnet."""
    namen = namen or [n for n in dict.fromkeys((*VARIANTEN, *FORM, *BAUSTEINE, "H+"))
                      if _lade("map", n) is not None]
    geb = prior.gebaeude()
    alle = [V_BASIS, *namen]
    werte = {V_BASIS: {k: _zahlen(r.start) for k, r in lade_rezepte().items()}}
    werte |= {n: {k: _zahlen(f["werte"]) for k, f in _lade("map", n)["fits"].items()}
              for n in namen}
    raeume = list(werte[V_BASIS])
    t = ["# Heizkörper-Priors nach Größe", "", db.stand_zeile(), "",
         __doc__.split("\n\n")[1], "",
         ("Regeln und Bewertung: PLAN.md („Heizkörper-Priors und Störgrößen-Zustand“). Alle "
          "Urteile sind bei der kleinen Zahl von Testtagen Anhaltswerte."), ""]
    mit_wf = [n for n in alle if _wf_vorhanden(n)]
    if mit_wf:
        a0 = wf.lade(mit_wf[0])
        tage = sorted(a0["testtag"].unique())
        t += [(f"**Testtage:** {len(tage)} ({', '.join(x[8:] + '.' + x[5:7] + '.' for x in tage)})"
              f"; Trainingstage je Testtag: {int(a0['trainingstage'].min())} bis "
              f"{int(a0['trainingstage'].max())}. MAP und Profile: Training "
              f"{TRAIN[0]:%d.%m.} bis {TRAIN[1]:%d.%m.} (Ende ausschließlich)."), ""]

    t += ["## Physik: Heizkörper im Modell", "",
          ("„Größe im Modell / Angabe“: wirksame Heizkörpergröße (`r_h` × Raumvolumen) geteilt "
           "durch die angegebene relative Größe, normiert auf das Mittel der Räume. 1,0 heißt: "
           "Die Räume stehen im Modell im selben Verhältnis wie nach den Angaben."), ""]
    zeilen = []
    for n in alle:
        g = groessen(werte[n], geb)
        m = _lade("map", n) if n != V_BASIS else None
        for k in raeume:
            zeilen.append([n, k, _z(g[k]["tau_hk"], 0, " min"), _z(g[k]["r_h"], 3),
                           _z(g[k]["verhaeltnis"], 2), _z(werte[n][k].get("tau_lade"), 1, " min"),
                           _z(100 * werte[n][k].get("u0", 0.0), 0, " %"),
                           _z(60 * werte[n][k].get("k_steig", 0.0), 2, " K/h"),
                           _z(werte[n][k].get("totzeit"), 1, " min"),
                           _z(werte[n][k].get("q_a"), 4)])
        if m and (m.get("skala_hk") or m.get("tau_hk_gem")):
            zeilen.append([n, "gemeinsam", _z(m.get("tau_hk_gem"), 0, " min"),
                           f"Maßstab {_z(m.get('skala_hk'), 2)}", "", "", "", "", "", ""])
    t += _tab(["Variante", "Raum", "tau_hk", "r_h", "Größe im Modell / Angabe", "tau_lade",
               "Totbereich", "Steigleitung", "Totzeit", "q_a"], zeilen)

    if len(mit_wf) > 1:
        t += ["## Walk-Forward nach der Aktivierungsregel", "",
              ("Differenz der mittleren Abweichung in K (neu − alt, negativ = besser) mit "
               "90-%-Intervall, je Raum; „erfüllt“: in beiden Situationen „nicht schlechter“."),
              ""]
        zeilen = []
        for n in mit_wf[1:]:
            # Bausteine werden gegen „Basis“ und gegen B2 gemessen, die älteren Varianten
            # gegen „Basis“ und „Basis 2“ (jeweils wie in PLAN.md festgelegt)
            for alt in ((V_BASIS, V_B2) if n in BAUSTEINE or n == "H+"
                        else (V_BASIS, V_BASIS2)):
                if alt == n or not _wf_vorhanden(alt):
                    continue
                for h in (60, 120):
                    g = urteil(alt, n, h)
                    for raum in [*raeume, "alle"]:
                        s = g[g["Raum"] == raum]
                        zeilen.append([n, f"gegen {alt}", str(h), raum,
                                       _intervall(g, raum, "ruhig"),
                                       _intervall(g, raum, "Änderung"),
                                       "ja" if len(s) and s["nicht schlechter"].all() else "nein",
                                       ", ".join(s.loc[s["besser"], "Situation"]) or "–"])
        t += _tab(["Variante", "Vergleich", "Horizont", "Raum", "ruhig", "mit Änderung",
                   "erfüllt", "besser in"], zeilen)
        t += ["## Mittlere Abweichung und Stufe-1-Kennzahl", "",
              ("Mittlere Abweichung nach 60 und 120 min (K). Stufe 1: Quote ±1 Stufe nach "
               "60 min, „mit Änderung“, ohne Starts mit Lüften oder Kochen bis zum Ziel "
               "(Schwelle 97 %); daneben der Anteil dieser gestörten Starts. „ohne gestörte“: "
               "mittlere Abweichung „mit Änderung“ nach 60 min nur über die ungestörten Starts. "
               "Das ist der faire Vergleich für Varianten, die das Lüften abbilden: In den "
               "übrigen Spalten kennt das Modell auch ein künftiges Fensteröffnen als Eingang, "
               "was ein Regler nicht wüsste."), ""]
        zeilen = []
        for n in mit_wf:
            a = wf.lade(n)
            s1 = stufe1(a).set_index("Raum")
            for raum in [*raeume, "alle"]:
                g = a if raum == "alle" else a[a["raum"] == raum]

                def mae(sit: str, h: int, g=g) -> float:
                    x = g[g[sit] & g[f"y{h}"].notna() & g[f"m{h}"].notna()]
                    return float((x[f"m{h}"] - x[f"y{h}"]).abs().mean()) if len(x) else np.nan

                zeilen.append([n, raum, _z(mae("ruhig", 60), 3), _z(mae("Änderung", 60), 3),
                               _z(mae("ruhig", 120), 3), _z(mae("Änderung", 120), 3),
                               _z(s1.loc[raum, "Abweichung ungestört"], 3),
                               _z(100 * s1.loc[raum, "Quote"], 0, " %"),
                               str(int(s1.loc[raum, "n ungestört"])),
                               _z(100 * s1.loc[raum, "gestört"], 0, " %")])
        t += _tab(["Variante", "Raum", "ruhig 60", "mit Änderung 60", "ruhig 120",
                   "mit Änderung 120", "ohne gestörte 60", "Stufe 1", "Starts", "gestört"],
                  zeilen)

    mit_pa = [n for n in alle if pa.datei(n).exists()]
    if mit_pa:
        t += ["## Pulsantwort (lange Pulse, ab Pulsbeginn)", "",
              ("Höhenfehler = höchster vorhergesagter Wert minus höchste Meldung. Zeitfehler = "
               "Minute der vorhergesagten Spitze minus Minute der gemessenen (positiv: im "
               "Modell später). Je Mittel und mittlerer Betrag. „auf dem Raster“: Der Fühler "
               "erreicht seine höchste Stufe schon an der Stufengrenze, die stufenlose "
               "Vorhersage ihren Höchstwert später; für diese Spalten liegt auch die "
               "Vorhersage auf dem 0,2-K-Raster (soweit schon so gerechnet)."), ""]
        zeilen = []
        for n in mit_pa:
            kz = pa.kennzahlen(pd.read_parquet(pa.datei(n)))
            for z in kz[kz["klasse"] == "lang"].itertuples():
                if not z.ungestoert:
                    continue
                zeilen.append([n, z.raum, str(z.ungestoert), _z(z.fehler_mittel, 2, " K", True),
                               _z(z.fehler_betrag, 2, " K"), _z(100 * z.eine_stufe, 0, " %"),
                               _z(100 * z.gleiche_stufe, 0, " %"),
                               _z(getattr(z, "zeitfehler_mittel", np.nan), 0, " min", True),
                               _z(getattr(z, "zeitfehler_betrag", np.nan), 0, " min"),
                               _z(getattr(z, "zeitfehler_raster_mittel", np.nan), 0, " min",
                                  True),
                               _z(getattr(z, "zeitfehler_raster_betrag", np.nan), 0, " min"),
                               _z(z.spitze_spaeter_min, 0, " min", True),
                               _z(z.betrag_ende, 2, " K")])
        t += _tab(["Variante", "Raum", "Ereignisse", "Höhenfehler (Mittel)",
                   "Höhenfehler (Betrag)", "≤ 1 Stufe", "dieselbe Stufe", "Zeitfehler (Mittel)",
                   "Zeitfehler (Betrag)", "auf dem Raster (Mittel)", "auf dem Raster (Betrag)",
                   "Zeitfehler (Median)", "ab Pulsende (Betrag)"], zeilen)

    mit_neu = [n for n in namen if (_lade("map", n) or {}).get("neue")]
    if mit_neu:
        t += ["## Neue Größen der Bausteine", "",
              ("Totbereich (`u0`, Raumwert), Dauer des Kalibrier-Stoßes (`kal_dauer`, min) und "
               "Zusatzverlust beim Lüften (`k_fenster`, je Minute; mal 60 mal dem Unterschied "
               "Raum − außen ergibt K/h). In Klammern die Standardabweichung aus der "
               "Hesse-Matrix, soweit bestimmt."), ""]
        zeilen = []
        for n in mit_neu:
            m = _lade("map", n)
            for k in raeume:
                f = m["fits"][k]
                for g in m["neue"]:
                    if g not in f["werte"] or g not in f["frei"]:
                        continue
                    sd = f["sigma"].get(g)
                    zeilen.append([n, k, g, f"{f['werte'][g]:.3g}".replace(".", ","),
                                   f"{sd:.2g}".replace(".", ",") if isinstance(sd, (int, float))
                                   and math.isfinite(sd) else "–",
                                   "an der Grenze" if g in f["am_rand"] else ""])
        t += _tab(["Variante", "Raum", "Größe", "Wert", "Standardabweichung", "Hinweis"], zeilen)
    mit_abschnitten = [n for n in namen if _lade("abschnitte", n) is not None]
    for n in mit_abschnitten:
        ab = _lade("abschnitte", n)
        t += [f"## Totbereich je Kalibrier-Abschnitt („{n}“)", "",
              ("„geschätzt“: Im Abschnitt war das Ventil im Training offen; sonst gilt der "
               "Raumwert. „offen“: Minuten mit offenem Ventil im Training."), ""]
        zeilen, punkte = [], []
        for k in raeume:
            for z in ab.get(k, []):
                zeilen.append([k, str(z["abschnitt"]), z["beginn"], _z(z["leerweg"], 0),
                               _z(z["schliessweg"], 0), _z(z["spannung_mv"], 0),
                               str(z["offen_min"]), _z(100 * z["totbereich"], 0, " %"),
                               "ja" if z["geschaetzt"] else "nein"])
                if z["geschaetzt"]:
                    punkte.append(z)
        t += _tab(["Raum", "Abschnitt", "Beginn", "Leerweg", "Schließweg", "Schließ-Spannung (mV)",
                   "offen", "Totbereich", "geschätzt"], zeilen)
        if len(punkte) >= 4:
            y = np.array([z["totbereich"] for z in punkte])
            teile = []
            for g, text_ in (("leerweg", "Leerweg"), ("schliessweg", "Schließweg"),
                             ("spannung_mv", "Schließ-Spannung")):
                x = np.array([z[g] for z in punkte])
                ok = np.isfinite(x) & np.isfinite(y)
                r = (float(np.corrcoef(x[ok], y[ok])[0, 1])
                     if ok.sum() >= 4 and np.std(x[ok]) > 0 and np.std(y[ok]) > 0 else np.nan)
                teile.append(f"{text_} {_z(r, 2, '', True)}")
            t += [(f"Zusammenhang des Totbereichs mit den Kalibrierwerten über {len(punkte)} "
                   "geschätzte Abschnitte aller Räume (Korrelation): " + ", ".join(teile)
                   + ". Bei so wenigen Abschnitten ist das ein Hinweis, kein Beleg."), ""]
    mit_profil = [n for n in namen if _lade("profil", n) is not None]
    if mit_profil:
        t += ["## Bestimmbarkeit (Profil von log L + log Prior)", "",
              ("Je Größe: Einteilung nach dem Profil; in Klammern, ob die Daten allein (ohne "
               "Prior) die Größe nach beiden Seiten begrenzen."), ""]
        profil_spalten = list(dict.fromkeys(
            [*PROFIL_GROESSEN, *(g for n in mit_profil
                                 for raum_p in _lade("profil", n).values() for g in raum_p)]))
        zeilen = []
        for n in mit_profil:
            pr = _lade("profil", n)
            for k in raeume:
                zelle = []
                for g in profil_spalten:
                    p = pr.get(k, {}).get(g)
                    if p is None:
                        zelle.append("–")
                        continue
                    w = p["wert"]
                    li = any(d > profil.SCHWELLE for x, d in zip(p["gitter"], p["delta_ll"],
                                                                strict=True) if x < w)
                    re = any(d > profil.SCHWELLE for x, d in zip(p["gitter"], p["delta_ll"],
                                                                strict=True) if x > w)
                    daten = ("Daten: beide Seiten" if li and re else "Daten: nur unten" if li
                             else "Daten: nur oben" if re else "Daten: flach")
                    kurz = p["klasse"].split(" (")[0]
                    zelle.append(f"{kurz} ({daten})")
                zeilen.append([n, k, *zelle])
        t += _tab(["Variante", "Raum", *profil_spalten], zeilen)

    mit_res = [n for n in namen if _lade("residuen", n) is not None]
    if mit_res:
        t += ["## Residuen nach dem Heizen (Training)", "",
              ("Mittel und Streuung der standardisierten Residuen je Phase; in eckigen Klammern "
               "die Spanne aus Simulationen des Modells selbst. Mittel über 0: Der Raum ist "
               "wärmer als vorhergesagt. Für C1 gibt es keine Spanne: Ein frei simulierter "
               "Random Walk läuft ohne Messungen beliebig weit weg."), ""]
        zeilen = []
        for n in mit_res:
            rs = _lade("residuen", n)
            for k in raeume:
                for ph in PHASEN:
                    b = rs[k]["befunde"].get(ph)
                    if not b or b["n"] < (10 if ph == NACH_LUEFTEN else 30):
                        continue
                    ref = rs[k]["referenz"].get(ph, {})

                    def spanne(s: str, ref=ref) -> str:
                        return (f" [{_z(ref[s][0], 2, '', True)}; {_z(ref[s][1], 2, '', True)}]"
                                if s in ref else "")

                    zeilen.append([n, k, ph, str(b["n"]),
                                   _z(b["mittel"], 2, "", True) + spanne("mittel"),
                                   _z(b["streuung"], 2) + spanne("streuung"),
                                   (", ".join(dg.auffaellig(b, ref or None)) or "–")
                                   if "acf1" in b else "–"])
        t += _tab(["Variante", "Raum", "Phase", "n", "Mittel", "Streuung", "auffällig"], zeilen)
    mit_stoerung = [n for n in FORM if _lade("stoerung", n) is not None]
    if mit_stoerung:
        t += ["## Störgrößen-Zustand: Größenordnung und Selbstkontrollen", ""]
        for n in mit_stoerung:
            m = _lade("map", n)
            regel = m.get("regel_erfuellt")
            t += [(f"**{n}** baut auf „{m['aufbauend_auf']}“ auf"
                   + ("." if regel else " – **keine B-Variante hat die Regel erfüllt; die "
                      "Störgröße kann deshalb Fehler des Heizkörpers im Modell aufsaugen.**"
                      if regel is False else ".")), ""]
        t += [("Alle Werte in K/h auf die Raumluft, geglättete Schätzung ab Trainingsbeginn, nur "
               "Minuten im Fit. „Anteil“: Streuung der Störgröße im Verhältnis zur Dauerleistung "
               "des Heizkörpers bei Ventil 100 % (Raum 20 °C, volle Hausheizung, laut Modell). "
               "„nach dem Heizen“: mittlere Änderung der Störgröße von Heizbeginn bis 30 und "
               "60 min nach dem Heizende – liegt sie regelmäßig deutlich über 0, steckt der "
               "Fehler im Heizkörper des Modells, nicht in einer Störung."), ""]
        zeilen = []
        for n in mit_stoerung:
            st, m = _lade("stoerung", n), _lade("map", n)
            for k in raeume:
                s = st[k]
                zeit = np.array(s["zeit"])
                um = np.array(s["um_heizende_geglaettet"], dtype=float)

                def bei(minute: int, zeit=zeit, um=um) -> float:
                    return float(um[zeit == minute][0])

                w = m["fits"][k]["werte"]
                zeilen.append([
                    n, k, _z(s["mittel"], 2, "", True), _z(s["streuung"], 2),
                    f"{_z(s['p05'], 2, '', True)} … {_z(s['p95'], 2, '', True)}",
                    _z(s["sd_geglaettet"], 2), _z(s["sd_gefiltert"], 2),
                    _z(100 * s["streuung"] / s["heizleistung_voll"], 0, " %"),
                    (f"{_z(bei(30), 2, '', True)} / {_z(bei(60), 2, '', True)} "
                    f"({s['n_heizphasen']})"),
                    _z(s["korr_a"], 2, "", True), _z(s["korr_aussen"], 2, "", True),
                    _z(s["korr_sonne"], 2, "", True), f"{w['q_d']:.2g}".replace(".", ","),
                    _z(w.get("tau_d"), 0, " min") if n == V_C2 else "–"])
        t += _tab(["Variante", "Raum", "Mittel", "Streuung", "5 % … 95 %",
                   "Unsicherheit geglättet", "gefiltert", "Anteil", ("nach dem Heizen 30 / 60 min "
                   "(Heizphasen)"), "mit a(t)", "mit außen", "mit Sonne", "q_d", "tau_d"], zeilen)
        t += [("Zur Auflösung: Der Fühler meldet in 0,2-K-Stufen. Eine zusätzliche Wärme wird "
               "erst sichtbar, wenn die Temperatur die nächste Stufe erreicht; ein Ereignis "
               "verschmiert dadurch auf grob 15 bis 30 Minuten."), ""]
    det = _lade("detektor", V_DETEKTOR)
    if det:
        from . import stoerfaktor as sf

        def iv(x) -> str:
            wert, lo, hi, _tage = x
            if lo is None or not math.isfinite(lo):
                return _z(wert, 2, "", True)
            return f"{_z(wert, 2, '', True)} [{_z(lo, 2, '', True)}; {_z(hi, 2, '', True)}]"

        t += ["## Störfaktor als Detektor", "",
              (f"Detektor-Reihe auf „{det['bestes']}“"
               + ("" if det["regel_erfuellt"] else " (keine Variante aus Schritt 3 erfüllt die "
                  "Regel; das ist die Grundlage aus Schritt 1)")
               + f": Störgröße als Random Walk mit festem Rauschen {60 * det['q_d']:.2f} K/h je "
               "√min in allen Räumen, alle anderen Größen wie im Modell. Nur zur Analyse. Alle "
               "Werte in K/h, geglättet, ab Trainingsbeginn. „ohne“: ohne Minuten mit bekannten "
               "Ereignissen (Leck/Ausfall, Kalibrierung, Lüften, Kochen)."), ""]
        zeilen = []
        for k in raeume:
            r = det["raeume"].get(k)
            if not r:
                continue
            s, e = r["streuung"], r["erklaert"]
            zeilen.append([k, r["struktur"], _z(100 * r["anteil_bekannt"], 0, " %"),
                           _z(s["streuung"], 2), _z(s["streuung_ohne"], 2),
                           _z(s["mittel_ohne"], 2, "", True), _z(r["sd_geglaettet"], 2),
                           _z(e["streuung_b2"], 2), _z(e["streuung_b2_ohne"], 2),
                           _z(100 * e["anteil"], 0, " %"), _z(100 * e["anteil_ohne"], 0, " %")])
        t += _tab(["Raum", "Struktur", "Zeit mit bekannten Ereignissen", "Streuung",
                   "Streuung ohne", "Mittel ohne", "Unsicherheit", "Streuung auf B2",
                   "auf B2 ohne", "erklärt (Varianz)", "erklärt ohne"], zeilen)
        t += [("„erklärt“: um so viel ist die Varianz der Detektor-Reihe auf dem besten Modell "
               "kleiner als auf B2 – der Teil der unerklärten Wärme, den die Bausteine aus "
               "Schritt 1 und 3 erklären."), "",
              "### Was der Detektor bei bekannten Ereignissen zeigt", "",
              "Mittel und größter Betrag der Störgröße während der Ereignisse (Minuten).", ""]
        zeilen = []
        for k in raeume:
            r = det["raeume"].get(k)
            if not r:
                continue
            zeilen.append([k, *(f"{_z(x['mittel'], 2, '', True)} / {_z(x['groesster'], 2)} "
                                f"({x['minuten']})" for x in (r["je_ereignis"][a]
                                                              for a in sf.EREIGNISSE))])
        t += _tab(["Raum", *sf.EREIGNISSE], zeilen)
        t += ["### Rückprall-Test", "",
              (f"Positive Phasen (über {sf.SCHWELLE_PHASE} K/h, mindestens {sf.PHASE_MIN} min) "
               f"und die negative Fläche in den {sf.RUECKPRALL_FENSTER // 60} h danach. Liegt "
               "das Verhältnis negativ/positiv im Median zwischen 0,7 und 1,3, gilt der "
               "Rückprall nach der Regel als Artefakt (Störgröße und Wandspeicher teilen sich "
               "die Wärme)."), ""]
        zeilen = []
        for k in raeume:
            r = det["raeume"].get(k, {}).get("rueckprall")
            if not r:
                continue
            artefakt = lambda v: ("ja" if isinstance(v, float) and 0.7 <= v <= 1.3 else
                                  "–" if not isinstance(v, float) or not math.isfinite(v)
                                  else "nein")
            zeilen.append([k, str(r["phasen"]), _z(r["positiv_summe"], 1, " K"),
                           _z(r["negativ_summe"], 1, " K"), _z(r["verhaeltnis_median"], 2),
                           artefakt(r["verhaeltnis_median"]), str(r["phasen_ohne"]),
                           _z(r["verhaeltnis_median_ohne"], 2),
                           artefakt(r["verhaeltnis_median_ohne"]),
                           _z(r["wand_median"], 2, " K", True)])
        t += _tab(["Raum", "Phasen", "positive Fläche", "negative Fläche danach",
                   "Verhältnis (Median)", "Artefakt", "Phasen ohne bekannte Ereignisse",
                   "Verhältnis ohne", "Artefakt ohne", "Wandspeicher über die Phase (Median)"],
                  zeilen)
        t += ["### Zusammenhänge (Rangkorrelation, 90-%-Intervall über Tage)", "",
              ("Alle Minuten / ohne bekannte Ereignisse. "
               + ("" if det.get("wind_vorhanden") else "Wind ist im Verlauf nicht vorhanden.")),
              ""]
        groessen_z = [("aussen", "Außentemperatur"), ("a", "a(t)"), ("sonne", "Sonne"),
                      ("bewoelkung", "Bewölkung"), ("wind", "Wind")]
        zeilen = []
        for k in raeume:
            z = det["raeume"].get(k, {}).get("zusammenhang", {})
            zeilen.append([k, *(f"{iv(z[g]['alle'])} / {iv(z[g]['ohne'])}" if g in z else "–"
                                for g, _name in groessen_z)])
        t += _tab(["Raum", *(n for _g, n in groessen_z)], zeilen)
        t += ["### Vergleich der Räume", ""]
        for name, text_ in (("alle", "alle Minuten"), ("ohne", "ohne bekannte Ereignisse")):
            rv = det.get(f"raumvergleich_{name}")
            if not rv:
                continue
            kor = rv["korrelation"]
            paare_text = ", ".join(f"{a}/{b} {_z(kor[a][b], 2, '', True)}"
                                   for i, a in enumerate(raeume) for b in raeume[i + 1:]
                                   if a in kor and b in kor[a])
            t += [(f"- **{text_}** ({rv['minuten']} Minuten): erhöht (über {sf.ERHOEHT} K/h) in "
                   f"mindestens drei Räumen {_z(100 * rv['anteil_mind_3'], 0, ' %')}, in genau "
                   f"einem {_z(100 * rv['anteil_genau_1'], 0, ' %')}, in keinem "
                   f"{_z(100 * rv['anteil_keiner'], 0, ' %')}. Korrelation: {paare_text}.")]
        t += [""]
    datei = ordner() / "bericht_heizkoerper.md"
    datei.write_text("\n".join(t) + "\n", encoding="utf-8")
    return datei


def lauf(eng, schritte: list[str], namen: list[str], kerne: int = 4, ausgabe=print) -> None:
    # Namen ohne Leerzeichen erlauben („Basis2“): Lab-Läufe werden ohne Anführungszeichen
    # gestartet
    kurz = {n.replace(" ", "").lower(): n for n in (*VARIANTEN, *FORM, *BAUSTEINE, "H+")}
    namen = [bessere_b() + OHNE if n == "ohne" else kurz.get(n.replace(" ", "").lower(), n)
             for n in namen]
    for s in schritte:
        ausgabe(f"== Schritt {s}: {', '.join(namen)}")
        if s == "map":
            for n in namen:
                if n in ("H+", *VARIANTEN, *FORM, *BAUSTEINE):
                    schaetze_variante(eng, n, kerne, ausgabe)
                else:
                    ausgabe(f"„{n}“ ist nicht definiert (entfällt).")
            continue
        # entfallene Varianten (z. B. „H+“ ohne genug Bausteine, H5) überspringen
        fehlt = [n for n in namen if _lade("map", n) is None and n != V_BASIS]
        if fehlt and s != "bericht":
            ausgabe(f"  ohne Schätzung, übersprungen: {', '.join(fehlt)}")
        namen_alle, namen = namen, [n for n in namen if n not in fehlt]
        if s == "map":
            pass
        elif s == "walkforward":
            walkforward(eng, namen, kerne, ausgabe)
        elif s == "pulsantwort":
            pulsantwort(eng, namen, kerne, ausgabe)
        elif s == "profil":
            profile(namen, kerne, ausgabe)
        elif s == "residuen":
            residuen(namen, kerne, ausgabe)
        elif s == "abschnitte":
            abschnitte(namen, kerne, ausgabe)
        elif s == "stoerung":
            stoerung(namen, kerne, ausgabe)
        elif s == "stoerfaktor":
            stoerfaktor_ablegen(eng, kerne, ausgabe)
        elif s == "detektor":
            detektor(eng, kerne, ausgabe)
        elif s == "bericht":
            ausgabe(f"Bericht: {bericht()}")
        else:
            raise ValueError(f"Unbekannter Schritt: {s}")
        namen = namen_alle


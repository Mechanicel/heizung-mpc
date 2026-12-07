"""Gesamter Modellbau für alle Räume, parallel auf mehreren CPU-Kernen.

Stufen (Zwischenstände in der Tabelle `modelle`, ein abgebrochener Lauf setzt dort fort):
  A   Vorwärtsauswahl je Raum (L → LH → LHW → LHW+), Hausheizung je Raum
  B   Totzeit Ventil → Heizkörper (LHW → LHWT), LR-Test je Raum
  B2  Fühler-Richtung: Meldung liegt an der Stufengrenze (Versatz), LR-Test je Raum
  B3  Austausch mit den Nachbarräumen k_nb·(T_Nachbarn − T_a), LR-Test je Raum
  C   Hausheizung gemeinsam (Pausenbeginn/-ende, Abklingen, Anlauf); LR-Test gegen
      „je Raum“ (df = 4·(Räume − 1))
  C2  zusätzlich Steigleitung je Raum mit eigener Verzögerung und eigenem Anlauf bei
      gemeinsamer Pause; LR-Test gegen C (df = 2·Räume)
  D   Tagesgang der Hausheizung (4 Parameter), LR-Test
  E   Endabstimmung auf die 30/60-min-Vorhersage, Kalibrierung der Intervalle je
      Situation (ruhig / mit Änderung) → Endmodell je Raum (Stufe 'final', aktiv)
Danach folgt der Vorhersagetest (`bewertung.bewerten`).

Gemeinsame Parameter werden abwechselnd geschätzt: erst die gemeinsamen bei festen
Raumparametern (Summe der log L aller Räume), dann die Räume parallel bei festen
gemeinsamen Parametern – bis sich die Summe um weniger als 0,5 verbessert.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import partial

import numpy as np
from scipy.optimize import minimize

from .. import db
from ..db import modelle as dbm
from ..entitaeten import OHNE_STEIGLEITUNG
from . import nacht, parallel
from . import raummodell as rm
from .mehrschritt import kalibriere, mehrschritt_fit
from .parallel import setze_threads
from .raumdaten import VORLAUF, RaumDaten, lade_raumdaten, training
from .schaetzung import (
    FTOL,
    SIGNIFIKANZ,
    FitErgebnis,
    Modell,
    Parametrisierung,
    lr_p,
    schaetze,
    vorwaertsauswahl,
)

# Nachbarkopplung (Stufe B3) ist in KU/AZ signifikant, verschlechterte am Testtag 06.12. aber
# die 60-min-Vorhersage mit Änderung (65 % → 62 % innerhalb ±0,2 K). Erweiterungen müssen
# sich auch an Testtagen bewähren → vorerst nur geprüft, nicht übernommen.
NACHBARN_UEBERNEHMEN = False


def zusatz_von(f: FitErgebnis, ohne: tuple[str, ...] = ()) -> tuple[str, ...]:
    """Frei geschätzte Parameter, die nicht zur Struktur gehören (z. B. Versatz, Steigleitung)."""
    s = rm.STRUKTUREN[f.struktur]
    return tuple(n for n in f.frei if n not in s.parameter and n not in ohne)


def kalibrier_text(k: str, c: dict) -> str:
    return (f"  {k}: Kalibrierfaktor 60 min ruhig {c['ruhig'][1]:.2f}, mit Änderung "
            f"{c['Änderung'][1]:.2f}")


# ---------------------------------------------------------------- Arbeiter (je Prozess)


def _w_nacht(k: str, tage: int | None, verluste: dict | None = None) -> dict:
    """Stufe N: Verluste aus den Nächten, dazu die faire Abkühlprüfung des gewählten Modells."""
    prot: list[str] = []
    d = lade_raumdaten(k)
    train = training(tage)
    erg = nacht.nacht_fit(d, train, ausgabe=prot.append)
    gew = next(FitErgebnis.aus_dict(e) for e in erg["ergebnisse"]
               if e["struktur"] == erg["gewaehlt"])
    pr = nacht.abkuehlung_pruefung(d, Modell(rm.STRUKTUREN[gew.struktur], gew.werte), train=train)
    erg["abkuehlung"] = [{**r, "nacht": str(r["nacht"])} for r in pr.to_dict("records")]
    return {"k": k, **erg, "protokoll": prot}


def _w_vorwaerts(k: str, tage: int | None, verluste: dict | None = None) -> dict:
    prot: list[str] = []
    erg, tests, gew = vorwaertsauswahl(lade_raumdaten(k), train=training(tage),
                                       ausgabe=prot.append, fest=(verluste or {}).get(k))
    return {"k": k, "ergebnisse": [e.als_dict() for e in erg],
            "tests": [asdict(t) for t in tests], "gewaehlt": gew, "protokoll": prot}


def _w_schaetze(k: str, struktur: str, start: dict, fest: dict, tage: int | None,
                hesse: bool, zusatz: tuple = (), verluste: dict | None = None) -> dict:
    prot: list[str] = []
    fest = fest | (verluste or {}).get(k, {})
    e = schaetze(lade_raumdaten(k), struktur, start=start | fest, fest=fest, hesse=hesse,
                 powell=False, train=training(tage), zusatz=tuple(zusatz), ausgabe=prot.append)
    return {"k": k, "fit": e.als_dict(), "protokoll": prot}


def _w_mehrschritt(k: str, struktur: str, werte: dict, fest: tuple, tage: int | None,
                   zusatz: tuple, verluste: dict | None = None) -> dict:
    prot: list[str] = []
    v = (verluste or {}).get(k, {})
    werte = werte | v
    fest = (*fest, *v)  # Verluste aus den Nächten bleiben auch im Nachtraining fest
    d = lade_raumdaten(k)
    train = training(tage)
    w, info = mehrschritt_fit(d, struktur, werte, tuple(fest), train, tuple(zusatz),
                              ausgabe=prot.append)
    c = kalibriere(Modell(rm.STRUKTUREN[struktur], w), d, train)
    prot.append(kalibrier_text(k, c) + " (1,96 = Modellunsicherheit passt genau)")
    return {"k": k, "werte": w, "c": c, "info": info, "protokoll": prot}


def _parallel(fn, auftraege: list[tuple], kerne: int, ausgabe) -> list[dict]:
    """Aufträge in `kerne` Prozessen; in jedem Prozess teilen sich die übrigen Kerne die
    unabhängigen Filterläufe (Ableitungen, Hesse-Matrix) per Threads."""
    n = min(kerne, len(auftraege), int(os.environ.get("HEIZUNG_MAX_PROZESSE", "0")) or 10**6)
    if _VERLUSTE:  # Verluste aus den Nächten (Stufe N) gelten für alle folgenden Stufen
        fn = partial(fn, verluste=_VERLUSTE)
    if n <= 1:
        setze_threads(parallel.kerne())  # ein Prozess: alle Kerne für die Threads
        erg = [fn(*a) for a in auftraege]
    else:
        threads = int(os.environ.get("HEIZUNG_THREADS", "0")) or max(1, parallel.kerne() // n)
        with parallel.prozesse(n, threads) as pool:
            erg = list(pool.map(fn, *zip(*auftraege, strict=True)))
    for r in erg:
        for z in r.get("protokoll", []):
            ausgabe(z)
    return erg


# ---------------------------------------------------------------- Zwischenspeicher


# Im Nachtraining auf die 30/60-min-Vorhersage festgehalten: Der Fühler-Versatz wirkt nur zu
# den Meldezeitpunkten im Filter, das Ziel ist aber der gehaltene Wert – freigegeben wird er
# dort beliebig (in WZ, KU, AZ lief er auf 0, obwohl die ML-Schätzung ihn klar fand).
# k_nw (Nachbarwohnungen) ist ein physikalischer Wärmestrom und bleibt ebenfalls bei der
# Maximum-Likelihood-Schätzung.
# Die Rauschparameter gehören ebenfalls nicht ins Nachtraining: Das Ziel dort ist der Fehler
# der mittleren Vorhersage, er sagt nichts über die Streuung. Freigegeben liefen sie an die
# Grenzen (AZ q_h 0,47 → 2,0; q_a 0,028 → 0,001) und verfälschten die Intervalle.
NACHTRAINING_FEST = ("fuehler_versatz", "k_nw", "q_h", "q_a", "q_w")
# Stufe N (Verluste aus den Nächten festhalten) ist ein Versuch und standardmäßig aus:
# Der Nacht-Fit wählt je Raum eine eigene Struktur (SZ/AZ: LH ohne Wände). Sein tau_la
# beschreibt dort die gesamte Nachtabkühlung und passt nicht in ein Modell mit Wänden, in dem
# tau_la nur der direkte Anteil ist. Im Vorhersagetest wurden WZ und AZ damit schlechter.
NACHT_VERLUSTE = os.environ.get("HEIZUNG_NACHT_VERLUSTE", "0") == "1"

# feste Verluste je Raum aus Stufe N (gesetzt in `_modellbau`, gelten für alle späteren Stufen)
_VERLUSTE: dict[str, dict[str, float]] = {}

STUFEN_REIHE = ("N", "A", "B", "B2", "V", "B3", "C", "C2", "D", "C3", "C4", "E")


class Speicher:
    """Zwischenstände des Modellbaus in der Datenbank (Tabelle `modelle`).

    Ohne `neu` werden vorhandene Ergebnisse mit gleichem Trainingszeitraum wiederverwendet
    (ein abgebrochener Lauf setzt dort fort); mit `neu` zählen nur Ergebnisse dieses Laufs.
    Mit `ab` (z. B. "E") werden nur diese Stufe und alle späteren neu gerechnet.
    """

    def __init__(self, eng, lauf, train, neu: bool, ab: str | None = None) -> None:
        if ab is not None and ab not in STUFEN_REIHE:
            raise ValueError(f"Unbekannte Stufe {ab!r}; erlaubt: {', '.join(STUFEN_REIHE)}")
        self.eng, self.lauf, self.train, self.neu, self.ab = eng, lauf, train, neu, ab

    def _neu_rechnen(self, stufe: str) -> bool:
        return self.neu or (self.ab is not None
                            and STUFEN_REIHE.index(stufe) >= STUFEN_REIHE.index(self.ab))

    def lade(self, stufe: str, raeume: list[str]) -> dict[str, dict] | None:
        return dbm.lade_stufen(self.eng, stufe, raeume, self.train,
                               self.lauf.id if self._neu_rechnen(stufe) else None)

    def speichere(self, stufe: str, raum: str, inhalt: dict) -> None:
        dbm.speichere_stufe(self.lauf.conn, self.lauf.id, raum, stufe, inhalt, self.train)

    def lade_oder_rechne(self, stufe: str, raeume: list[str], titel: str, ausgabe,
                         rechne: Callable[[], dict[str, dict]]) -> dict[str, dict]:
        """Zwischenstand laden; fehlt er, `rechne()` (liefert Inhalt je Raum) und speichern."""
        st = self.lade(stufe, raeume)
        if st is None:
            ausgabe(titel)
            for k, inhalt in rechne().items():
                self.speichere(stufe, k, inhalt)
            st = self.lade(stufe, raeume)
        return st


# ---------------------------------------------------------------- gemeinsame Parameter


def _fit_gemeinsam(daten: dict[str, RaumDaten], fits: dict[str, FitErgebnis],
                   gem: dict[str, float], namen: tuple[str, ...], train) -> dict[str, float]:
    """Gemeinsame Parameter bei festen Raumparametern (Summe der log L)."""
    ausschnitte = {k: d.ausschnitt(train[0] - VORLAUF, train[1]) for k, d in daten.items()}
    masken = {k: a.maske(*train) for k, a in ausschnitte.items()}
    par = Parametrisierung(gem, list(namen))

    raeume = list(ausschnitte)

    def schaetze_mit(karte: Callable) -> np.ndarray:
        def nll(z: np.ndarray) -> float:
            g = par.werte_aus(z)

            def eines(k: str) -> float:
                m = Modell(rm.STRUKTUREN[fits[k].struktur], fits[k].werte | g)
                return m.log_likelihood(ausschnitte[k], masken[k])

            # die Räume sind unabhängig: parallel rechnen, in fester Reihenfolge aufsummieren
            tot = 0.0
            for ll in karte(eines, raeume):
                tot -= ll
            return tot if np.isfinite(tot) else 1e12

        z = par.z0()
        z = minimize(nll, z, method="Powell", bounds=par.grenzen,
                     options={"maxfev": 4000, "xtol": 1e-4, "ftol": FTOL}).x
        res = minimize(nll, z, method="L-BFGS-B", bounds=par.grenzen,
                       options={"maxiter": 500, "eps": 1e-6, "ftol": FTOL})
        return res.x if res.fun <= nll(z) else z

    if len(raeume) <= 1:
        return par.werte_aus(schaetze_mit(lambda f, punkte: [f(p) for p in punkte]))
    # ein Thread je Raum, für alle Auswertungen dieser Schätzung dieselben Threads
    with ThreadPoolExecutor(max_workers=len(raeume)) as threads:
        return par.werte_aus(schaetze_mit(threads.map))


def gemeinsam_schaetzen(raeume: list[str], fits: dict[str, FitErgebnis],
                        namen: tuple[str, ...], tage: int | None, kerne: int, ausgabe,
                        zusatz_neu: tuple[str, ...] = ()
                        ) -> tuple[dict[str, FitErgebnis], dict[str, float]]:
    train = training(tage)
    daten = {k: lade_raumdaten(k) for k in raeume}
    gem = {n: float(np.median([fits[k].werte[n] for k in raeume])) for n in namen}
    zusatz = {k: tuple(dict.fromkeys(zusatz_von(fits[k], namen) + zusatz_neu)) for k in raeume}
    ll_alt = -np.inf
    bestes = (ll_alt, fits, gem)
    for runde in range(1, 6):
        t0 = time.perf_counter()
        gem = _fit_gemeinsam(daten, fits, gem, namen, train)
        auftraege = [(k, fits[k].struktur, fits[k].werte | gem, gem, tage, False, zusatz[k])
                     for k in raeume]
        res = _parallel(_w_schaetze, auftraege, kerne, lambda s: None)
        fits = {r["k"]: FitErgebnis.aus_dict(r["fit"]) for r in res}
        ll = sum(f.ll for f in fits.values())
        ausgabe(f"  Runde {runde}: Σ log L = {ll:.1f} ({time.perf_counter() - t0:.0f} s); "
                + ", ".join(f"{n} = {v:.3g}" for n, v in gem.items()))
        if ll > bestes[0]:
            bestes = (ll, fits, gem)
        if ll - ll_alt < 0.5:
            break
        ll_alt = ll
    _, fits, gem = bestes  # beste Runde behalten
    auftraege = [(k, fits[k].struktur, fits[k].werte, gem, tage, True, zusatz[k])
                 for k in raeume]
    res = _parallel(_w_schaetze, auftraege, kerne, lambda s: None)
    fits = {r["k"]: FitErgebnis.aus_dict(r["fit"]) for r in res}
    return fits, gem


# ---------------------------------------------------------------- Stufen-Bausteine


def _einzelstufe(sp: Speicher, stufe: str, titel: str, auftraege: list[tuple],
                 raeume: list[str], kerne: int, ausgabe) -> dict[str, dict]:
    """Ein Fit je Raum (Auftrag für `_w_schaetze`); Räume ohne Auftrag bekommen fit=None."""

    def rechne() -> dict[str, dict]:
        erg = {r["k"]: r for r in _parallel(_w_schaetze, auftraege, kerne, ausgabe)}
        return {k: erg.get(k, {"k": k, "fit": None}) for k in raeume}

    return sp.lade_oder_rechne(stufe, raeume, titel, ausgabe, rechne)


def _pruefe_erweiterung(st: dict[str, dict], gew: dict[str, FitErgebnis], param: str,
                        text: Callable[[str, dict], str], ausgabe,
                        uebernehmen: bool = True) -> dict[str, dict]:
    """LR-Test (df = 1) je Raum: Erweiterung um `param` gegen das bisher gewählte Modell.
    Angenommene Erweiterungen ersetzen `gew[k]`. Liefert das Protokoll je Raum."""
    prot = {}
    for k, bisher in list(gew.items()):  # Reihenfolge der Räume wie angefragt
        if st[k]["fit"] is None:
            prot[k] = {"geprueft": False, "grund": f"Struktur {bisher.struktur}"}
            continue
        neu = FitErgebnis.aus_dict(st[k]["fit"])
        t = lr_p(bisher.ll, neu.ll, 1) | {"wert": neu.werte[param]}
        t["signifikant"] = t["p"] < SIGNIFIKANZ
        t["angenommen"] = t["signifikant"] and uebernehmen
        prot[k] = t
        if t["angenommen"]:
            gew[k] = neu
        ausgabe(text(k, t))
    return prot


def _gemeinsame_stufe(sp: Speicher, stufe: str, titel: str, start: dict[str, FitErgebnis],
                      namen: tuple[str, ...], raeume: list[str], tage: int | None, kerne: int,
                      ausgabe, zusatz_neu: tuple[str, ...] = ()
                      ) -> tuple[dict[str, FitErgebnis], dict[str, float], float]:
    """Gemeinsame Parameter `namen` für alle Räume. Liefert (Fits, gemeinsame Werte, Σ log L)."""

    def rechne() -> dict[str, dict]:
        fits, gem = gemeinsam_schaetzen(raeume, start, namen, tage, kerne, ausgabe, zusatz_neu)
        return {k: {"fit": fits[k].als_dict(), "gemeinsam": gem} for k in raeume}

    st = sp.lade_oder_rechne(stufe, raeume, titel, ausgabe, rechne)
    fits = {k: FitErgebnis.aus_dict(v["fit"]) for k, v in st.items()}
    gem = next(iter(st.values()))["gemeinsam"]
    return fits, gem, sum(f.ll for f in fits.values())


def _ja(t: dict, ja: str = "aufnehmen", nein: str = "nicht nötig") -> str:
    return ja if t["angenommen"] else nein


# ---------------------------------------------------------------- Ablauf


def modellbau(eng, raeume: list[str], tage: int | None = None, kerne: int | None = None,
              neu: bool = False, ausgabe=print, ab: str | None = None,
              versuch: str | None = None) -> dict:
    """Modellbau in Stufen (neue Endmodelle sind Versuche, siehe `speichere_final`).
    Läuft als Datenlauf (Sperre, Protokoll); Zwischenstände und Endmodelle landen in der
    Datenbank."""
    with db.lauf(eng, "modellbau", {"raeume": raeume, "tage": tage, "neu": neu,
                                         "ab": ab}) as lauf:
        sp = Speicher(eng, lauf, training(tage), neu, ab)
        with parallel.rechenpool():  # Rechenprozesse und Raumdaten über alle Stufen behalten
            prot = _modellbau(sp, lauf, raeume, tage, kerne, ausgabe, versuch)
        lauf.melde(f"fertig nach {prot['laufzeit_s']:.0f} s")
    return prot


def _modellbau(sp: Speicher, lauf, raeume: list[str], tage: int | None, kerne: int | None,
               ausgabe, versuch: str | None = None) -> dict:
    kerne = kerne or min(len(raeume), 8)
    t_start = time.perf_counter()
    train = training(tage)
    prot: dict = {"train": [str(t) for t in train], "raeume": raeume}
    R = len(raeume)

    # N: Verluste aus den Nächten (festgehalten für alle weiteren Stufen)
    _VERLUSTE.clear()
    if NACHT_VERLUSTE:
        n_ = sp.lade_oder_rechne(
            "N", raeume, "Stufe N: Verluste aus den Nächten (00:30 bis Pausenende)", ausgabe,
            lambda: {r["k"]: r for r in _parallel(_w_nacht, [(k, tage) for k in raeume],
                                                  kerne, ausgabe)})
        _VERLUSTE.update({k: n_[k]["verluste"] for k in raeume})
        prot["N"] = {k: {"tests": n_[k]["tests"], "gewaehlt": n_[k]["gewaehlt"],
                         "verluste": n_[k]["verluste"], "n_naechte": n_[k]["n_naechte"],
                         "abkuehlung": n_[k]["abkuehlung"]} for k in raeume}
        ausgabe("  " + "; ".join(f"{k}: {n_[k]['gewaehlt']}, τ_la = "
                                 f"{n_[k]['verluste']['tau_la']:.0f} min"
                                 + (f", τ_wa = {n_[k]['verluste']['tau_wa']:.0f} min"
                                    if "tau_wa" in n_[k]["verluste"] else "") for k in raeume))

    # A: Vorwärtsauswahl
    a = sp.lade_oder_rechne(
        "A", raeume, "Stufe A: Vorwärtsauswahl je Raum", ausgabe,
        lambda: {r["k"]: r for r in _parallel(_w_vorwaerts, [(k, tage) for k in raeume],
                                              kerne, ausgabe)})
    prot["A"] = {k: {"tests": a[k]["tests"], "gewaehlt": a[k]["gewaehlt"]} for k in raeume}
    basis = {k: next(FitErgebnis.aus_dict(e) for e in a[k]["ergebnisse"]
                     if e["struktur"] == a[k]["gewaehlt"]) for k in raeume}
    gew = dict(basis)

    # B: Totzeit (nur wenn LHW gewählt ist)
    b = _einzelstufe(sp, "B", "Stufe B: Totzeit Ventil → Heizkörper",
                     [(k, "LHWT", basis[k].werte, {}, tage, True) for k in raeume
                      if basis[k].struktur == "LHW"], raeume, kerne, ausgabe)
    prot["B"] = _pruefe_erweiterung(
        b, gew, "totzeit", lambda k, t: f"  {k}: Totzeit {t['wert']:.1f} min, "
                                        f"p = {t['p']:.2g} → {_ja(t)}", ausgabe)

    # B2: Fühler-Richtung
    b2 = _einzelstufe(sp, "B2", "Stufe B2: Fühler-Richtung (Meldung an der Stufengrenze)",
                      [(k, gew[k].struktur, gew[k].werte | {"fuehler_versatz": 0.05}, {}, tage,
                        True, ("fuehler_versatz",)) for k in raeume], raeume, kerne, ausgabe)
    prot["B2"] = _pruefe_erweiterung(
        b2, gew, "fuehler_versatz", lambda k, t: f"  {k}: Versatz {t['wert']:.3f} K, "
                                                 f"p = {t['p']:.2g} → {_ja(t)}", ausgabe)

    # V: Totbereich des Ventils
    v_ = _einzelstufe(sp, "V", "Stufe V: Totbereich des Ventils (u0)",
                      [(k, gew[k].struktur, gew[k].werte | {"u0": 0.1}, {}, tage, True,
                        (*zusatz_von(gew[k]), "u0")) for k in raeume], raeume, kerne, ausgabe)
    prot["V"] = _pruefe_erweiterung(
        v_, gew, "u0", lambda k, t: f"  {k}: Totbereich {t['wert'] * 100:.0f} %, "
                                    f"p = {t['p']:.2g} → {_ja(t)}", ausgabe)

    # B3: Austausch mit den Nachbarräumen (gemessene Temperatur der anderen Räume)
    b3 = _einzelstufe(sp, "B3", "Stufe B3: Austausch mit den Nachbarräumen",
                      [(k, gew[k].struktur, gew[k].werte | {"k_nb": 0.002}, {}, tage, True,
                        (*zusatz_von(gew[k]), "k_nb")) for k in raeume], raeume, kerne, ausgabe)
    prot["B3"] = _pruefe_erweiterung(
        b3, gew, "k_nb",
        lambda k, t: (f"  {k}: k_nb = {t['wert']:.4f}/min (τ {1 / max(t['wert'], 1e-9) / 60:.1f}"
                      f" h), p = {t['p']:.2g} → {_ja(t, nein='nicht übernommen')}"),
        ausgabe, uebernehmen=NACHBARN_UEBERNEHMEN)
    ll_einzeln = sum(gew[k].ll for k in raeume)
    n_einzeln = sum(gew[k].n_param for k in raeume)

    # C: Hausheizung gemeinsam
    fits_c, gem_c, ll_c = _gemeinsame_stufe(
        sp, "C", "Stufe C: Hausheizung gemeinsam für alle Räume", gew, rm.HAUSHEIZUNG,
        raeume, tage, kerne, ausgabe)
    t = lr_p(ll_c, ll_einzeln, 4 * (R - 1))
    t["gemeinsam_reicht"] = t["p"] >= SIGNIFIKANZ
    prot["C"] = t | {"gemeinsam": gem_c, "ll": ll_c, "ll_einzeln": ll_einzeln}
    ausgabe(f"  je Raum Σ log L = {ll_einzeln:.1f}, gemeinsam {ll_c:.1f}: p = {t['p']:.2g}")

    # C2: Steigleitung je Raum
    tau0 = float(np.clip(gem_c["tau_an"], 3.0, 300.0))
    fits_c2, gem_c2, ll_c2 = _gemeinsame_stufe(
        sp, "C2", "Stufe C2: Steigleitung je Raum (eigene Verzögerung/Anlauf), Pause gemeinsam",
        {k: fits_c[k].mit_werten({"steig_verz": 0.0, "tau_steig": tau0}) for k in raeume},
        rm.HAUSHEIZUNG, raeume, tage, kerne, ausgabe, zusatz_neu=("steig_verz", "tau_steig"))
    R_steig = len([k for k in raeume if k not in OHNE_STEIGLEITUNG])  # nur WZ und AZ
    t = lr_p(ll_c, ll_c2, 2 * R_steig)
    t["angenommen"] = t["p"] < SIGNIFIKANZ
    n_c2 = sum(f.n_param for f in fits_c2.values()) + len(rm.HAUSHEIZUNG)
    t["aic_c2"] = -2 * ll_c2 + 2 * n_c2
    t["aic_einzeln"] = -2 * ll_einzeln + 2 * n_einzeln
    prot["C2"] = t | {"gemeinsam": gem_c2, "ll": ll_c2}
    ausgabe(f"  Steigleitung je Raum: 2ΔlogL = {t['lr']:.1f}, df = {2 * R_steig}, "
            f"p = {t['p']:.2g}; "
            f"AIC {t['aic_c2']:.1f} (Hausheizung je Raum: {t['aic_einzeln']:.1f})")
    fits_ml, gem, ll_ml = (fits_c2, gem_c2, ll_c2) if t["angenommen"] else (fits_c, gem_c, ll_c)
    gem_namen: tuple[str, ...] = rm.HAUSHEIZUNG

    # D: Tagesgang
    fits_d, gem_d, ll_d = _gemeinsame_stufe(
        sp, "D", "Stufe D: Tagesgang der Hausheizung",
        {k: fits_ml[k].mit_werten({n: 0.0 for n in rm.TAGESGANG}) for k in raeume},
        rm.HAUSHEIZUNG + rm.TAGESGANG, raeume, tage, kerne, ausgabe)
    t = lr_p(ll_ml, ll_d, len(rm.TAGESGANG))
    t["angenommen"] = t["p"] < SIGNIFIKANZ
    prot["D"] = t | {"gemeinsam": gem_d, "ll": ll_d}
    ausgabe(f"  Tagesgang: 2ΔlogL = {t['lr']:.1f}, df = 4, p = {t['p']:.2g}")
    if t["angenommen"]:
        fits_ml, gem, gem_namen, ll_ml = (fits_d, gem_d, rm.HAUSHEIZUNG + rm.TAGESGANG, ll_d)

    # C3: Nachbarwohnungen über die Hausheizung – ein gemeinsamer Wert für alle Räume
    fits_c3, gem_c3, ll_c3 = _gemeinsame_stufe(
        sp, "C3", "Stufe C3: Nachbarwohnungen über die Hausheizung (gemeinsamer Wert)",
        {k: fits_ml[k].mit_werten({"k_nw": 0.002}) for k in raeume}, (*gem_namen, "k_nw"),
        raeume, tage, kerne, ausgabe)
    t = lr_p(ll_ml, ll_c3, 1)
    t["angenommen"] = t["p"] < SIGNIFIKANZ
    t["wert"] = gem_c3["k_nw"]
    prot["C3"] = t | {"gemeinsam": gem_c3, "ll": ll_c3}
    ausgabe(f"  Nachbarwohnungen: k_nw = {gem_c3['k_nw'] * 60:.2f} K/h, "
            f"2ΔlogL = {t['lr']:.1f}, df = 1, p = {t['p']:.2g} → {_ja(t)}")
    if t["angenommen"]:
        fits_ml, gem, gem_namen, ll_ml = fits_c3, gem_c3, (*gem_namen, "k_nw"), ll_c3
        # C4: reicht ein gemeinsamer Wert, oder braucht jeder Raum seinen eigenen?
        gem_ohne = tuple(n for n in gem_namen if n != "k_nw")
        fits_c4, gem_c4, ll_c4 = _gemeinsame_stufe(
            sp, "C4", "Stufe C4: Nachbarwohnungen je Raum", fits_c3, gem_ohne, raeume, tage,
            kerne, ausgabe, zusatz_neu=("k_nw",))
        t4 = lr_p(ll_ml, ll_c4, R - 1)
        t4["angenommen"] = t4["p"] < SIGNIFIKANZ
        t4["werte"] = {k: fits_c4[k].werte["k_nw"] for k in raeume}
        prot["C4"] = t4 | {"ll": ll_c4}
        ausgabe("  je Raum: " + ", ".join(f"{k} {v * 60:.2f}" for k, v in t4["werte"].items())
                + f" K/h, 2ΔlogL = {t4['lr']:.1f}, df = {R - 1}, p = {t4['p']:.2g} → "
                + _ja(t4, "je Raum nötig", "ein gemeinsamer Wert reicht"))
        if t4["angenommen"]:
            fits_ml, gem, gem_namen, ll_ml = fits_c4, gem_c4, gem_ohne, ll_c4

    # E: Endabstimmung + Kalibrierung
    zusatz = {k: zusatz_von(fits_ml[k], gem_namen) for k in raeume}
    e = sp.lade_oder_rechne(
        "E", raeume, "Stufe E: Endabstimmung auf die 30/60-min-Vorhersage, Kalibrierung",
        ausgabe, lambda: {r["k"]: r for r in _parallel(
            _w_mehrschritt, [(k, fits_ml[k].struktur, fits_ml[k].werte | gem,
                              gem_namen + NACHTRAINING_FEST, tage, zusatz[k])
                             for k in raeume], kerne, ausgabe)})
    for k in raeume:
        dbm.speichere_final(
            lauf.conn, lauf.id, k, fits_ml[k].struktur, e[k]["werte"], e[k]["c"],
            {"zusatz": list(zusatz[k]), "werte_ml": fits_ml[k].werte, "train": prot["train"]},
            train, versuch=versuch)
    prot["E"] = {k: {"c": e[k]["c"], **e[k].get("info", {})} for k in raeume}
    prot["final"] = {k: {"struktur": fits_ml[k].struktur, "zusatz": list(zusatz[k]),
                         "werte": e[k]["werte"], "werte_ml": fits_ml[k].werte,
                         "am_rand": fits_ml[k].am_rand}
                     for k in raeume}
    prot["gemeinsam"] = gem
    prot["laufzeit_s"] = time.perf_counter() - t_start
    dbm.speichere_protokoll(lauf.conn, lauf.id, prot, train)
    ausgabe(f"Modellbau fertig nach {prot['laufzeit_s']:.0f} s")
    return prot

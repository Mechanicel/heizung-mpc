"""Gesamter Modellbau für alle Räume, parallel auf mehreren CPU-Kernen.

Stufen (jede wird unter privat/data/modell/stufen/ zwischengespeichert):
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
      Situation (ruhig / mit Änderung)
  F   Vorhersagetest (vorhersagetest.py) auf Training und allen Testtagen

Gemeinsame Parameter werden abwechselnd geschätzt: erst die gemeinsamen bei festen
Raumparametern (Summe der log L aller Räume), dann die Räume parallel bei festen
gemeinsamen Parametern – bis sich die Summe um weniger als 0,5 verbessert.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2

from . import db
from . import dbmodell as dbm
from . import raummodell as rm
from . import schaetzung as sz

# Nachbarkopplung (Stufe B3) ist in KU/AZ signifikant, verschlechterte am Testtag 06.12. aber
# die 60-min-Vorhersage mit Änderung (65 % → 62 % innerhalb ±0,2 K). Erweiterungen müssen
# sich auch an Testtagen bewähren → vorerst nur geprüft, nicht übernommen.
NACHBARN_UEBERNEHMEN = False


def zusatz_von(f: sz.FitErgebnis, ohne: tuple[str, ...] = ()) -> tuple[str, ...]:
    """Frei geschätzte Parameter, die nicht zur Struktur gehören (z. B. Versatz, Steigleitung)."""
    s = rm.STRUKTUREN[f.struktur]
    return tuple(n for n in f.frei if n not in s.parameter and n not in ohne)


# ---------------------------------------------------------------- Arbeiter (je Prozess)


def _w_vorwaerts(k: str, tage: int | None) -> dict:
    prot: list[str] = []
    d = sz.lade_raumdaten(k)
    erg, tests, gew = sz.vorwaertsauswahl(d, train=sz.training(tage), ausgabe=prot.append)
    return {"k": k, "ergebnisse": [e.als_dict() for e in erg],
            "tests": [asdict(t) for t in tests], "gewaehlt": gew, "protokoll": prot}


def _w_schaetze(k: str, struktur: str, start: dict, fest: dict, tage: int | None,
                hesse: bool, zusatz: tuple = ()) -> dict:
    prot: list[str] = []
    d = sz.lade_raumdaten(k)
    e = sz.schaetze(d, struktur, start=start, fest=fest, hesse=hesse, powell=False,
                    train=sz.training(tage), zusatz=tuple(zusatz), ausgabe=prot.append)
    return {"k": k, "fit": e.als_dict(), "protokoll": prot}


def _w_mehrschritt(k: str, struktur: str, werte: dict, fest: tuple, tage: int | None,
                   zusatz: tuple) -> dict:
    from .mehrschritt import kalibriere, mehrschritt_fit

    prot: list[str] = []
    d = sz.lade_raumdaten(k)
    train = sz.training(tage)
    w, info = mehrschritt_fit(d, struktur, werte, tuple(fest), train, tuple(zusatz),
                              ausgabe=prot.append)
    c = kalibriere(sz.Modell(rm.STRUKTUREN[struktur], w), d, train)
    prot.append(f"  {k}: Kalibrierfaktor 60 min ruhig {c['ruhig'][1]:.2f}, mit Änderung "
                f"{c['Änderung'][1]:.2f} (1,96 = Modellunsicherheit passt genau)")
    return {"k": k, "werte": w, "c": c, "info": info, "protokoll": prot}


def _parallel(fn, auftraege: list[tuple], kerne: int, ausgabe) -> list[dict]:
    if kerne <= 1 or len(auftraege) <= 1:
        erg = [fn(*a) for a in auftraege]
    else:
        with ProcessPoolExecutor(max_workers=min(kerne, len(auftraege))) as pool:
            erg = list(pool.map(fn, *zip(*auftraege, strict=True)))
    for r in erg:
        for z in r.get("protokoll", []):
            ausgabe(z)
    return erg


# ---------------------------------------------------------------- Zwischenspeicher


class Speicher:
    """Zwischenstände des Modellbaus in der Datenbank (Tabelle `modelle`).

    Ohne `neu` werden vorhandene Ergebnisse mit gleichem Trainingszeitraum wiederverwendet
    (ein abgebrochener Lauf setzt dort fort); mit `neu` zählen nur Ergebnisse dieses Laufs.
    """

    def __init__(self, eng, lauf, train, neu: bool) -> None:
        self.eng, self.lauf, self.train, self.neu = eng, lauf, train, neu

    def lade(self, stufe: str, raeume: list[str]) -> dict[str, dict] | None:
        return dbm.lade_stufen(self.eng, stufe, raeume, self.train,
                               self.lauf.id if self.neu else None)

    def speichere(self, stufe: str, raum: str, inhalt: dict) -> None:
        dbm.speichere_stufe(self.lauf.conn, self.lauf.id, raum, stufe, inhalt, self.train)


# ---------------------------------------------------------------- gemeinsame Parameter


def _fit_gemeinsam(daten: dict[str, sz.RaumDaten], fits: dict[str, sz.FitErgebnis],
                   gem: dict[str, float], namen: tuple[str, ...], train) -> dict[str, float]:
    """Gemeinsame Parameter bei festen Raumparametern (Summe der log L)."""
    ausschnitte = {k: d.ausschnitt(train[0] - sz.VORLAUF, train[1]) for k, d in daten.items()}
    masken = {k: a.maske(*train) for k, a in ausschnitte.items()}

    def nll(z: np.ndarray) -> float:
        g = {n: rm.wert_aus_z(n, float(zi)) for n, zi in zip(namen, z, strict=True)}
        tot = 0.0
        for k, a in ausschnitte.items():
            m = sz.Modell(rm.STRUKTUREN[fits[k].struktur], fits[k].werte | g)
            tot -= m.log_likelihood(a, masken[k])
        return tot if np.isfinite(tot) else 1e12

    z = np.clip([rm.z_aus_wert(n, gem[n]) for n in namen], 0.0, 1.0)
    grenzen = [(0.0, 1.0)] * len(z)
    z = minimize(nll, z, method="Powell", bounds=grenzen,
                 options={"maxfev": 4000, "xtol": 1e-4, "ftol": sz.FTOL}).x
    res = minimize(nll, z, method="L-BFGS-B", bounds=grenzen,
                   options={"maxiter": 500, "eps": 1e-6, "ftol": sz.FTOL})
    z = res.x if res.fun <= nll(z) else z
    return {n: rm.wert_aus_z(n, float(zi)) for n, zi in zip(namen, z, strict=True)}


def gemeinsam_schaetzen(raeume: list[str], fits: dict[str, sz.FitErgebnis],
                        namen: tuple[str, ...], tage: int | None, kerne: int, ausgabe,
                        zusatz_neu: tuple[str, ...] = ()
                        ) -> tuple[dict[str, sz.FitErgebnis], dict[str, float]]:
    train = sz.training(tage)
    daten = {k: sz.lade_raumdaten(k) for k in raeume}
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
        fits = {r["k"]: sz.FitErgebnis.aus_dict(r["fit"]) for r in res}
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
    fits = {r["k"]: sz.FitErgebnis.aus_dict(r["fit"]) for r in res}
    return fits, gem


def _lr(ll_klein: float, ll_gross: float, df: int) -> dict:
    lr = 2 * (ll_gross - ll_klein)
    return {"lr": lr, "df": df, "p": float(chi2.sf(max(lr, 0.0), df))}


def _aus_stufe(st: dict[str, dict]) -> tuple[dict[str, sz.FitErgebnis], dict[str, float]]:
    fits = {k: sz.FitErgebnis.aus_dict(v["fit"]) for k, v in st.items()}
    return fits, next(iter(st.values()))["gemeinsam"]


# ---------------------------------------------------------------- Ablauf


def modellbau(eng, raeume: list[str], tage: int | None = None, kerne: int | None = None,
              neu: bool = False, ausgabe=print) -> dict:
    """Modellbau in Stufen. Läuft als Datenlauf (Sperre, Protokoll); Zwischenstände und
    Endmodelle landen in der Datenbank."""
    with db.lauf(eng, "modellbau", {"raeume": raeume, "tage": tage, "neu": neu}) as lauf:
        sp = Speicher(eng, lauf, sz.training(tage), neu)
        prot = _modellbau(sp, lauf, raeume, tage, kerne, ausgabe)
        lauf.melde(f"fertig nach {prot['laufzeit_s']:.0f} s")
    return prot


def _modellbau(sp: Speicher, lauf, raeume: list[str], tage: int | None, kerne: int | None,
               ausgabe) -> dict:
    kerne = kerne or min(len(raeume), 8)
    t_start = time.perf_counter()
    prot: dict = {"train": [str(t) for t in sz.training(tage)], "raeume": raeume}
    R = len(raeume)

    # A: Vorwärtsauswahl
    a = sp.lade("A", raeume)
    if a is None:
        ausgabe("Stufe A: Vorwärtsauswahl je Raum")
        for r in _parallel(_w_vorwaerts, [(k, tage) for k in raeume], kerne, ausgabe):
            sp.speichere("A", r["k"], r)
        a = sp.lade("A", raeume)
    prot["A"] = {k: {"tests": a[k]["tests"], "gewaehlt": a[k]["gewaehlt"]} for k in raeume}
    basis = {k: next(sz.FitErgebnis.aus_dict(e) for e in a[k]["ergebnisse"]
                     if e["struktur"] == a[k]["gewaehlt"]) for k in raeume}

    # B: Totzeit
    b = sp.lade("B", raeume)
    if b is None:
        ausgabe("Stufe B: Totzeit Ventil → Heizkörper")
        auftraege = [(k, "LHWT", basis[k].werte, {}, tage, True) for k in raeume
                     if basis[k].struktur == "LHW"]
        for r in _parallel(_w_schaetze, auftraege, kerne, ausgabe):
            sp.speichere("B", r["k"], r)
        for k in raeume:
            if basis[k].struktur != "LHW":
                sp.speichere("B", k, {"k": k, "fit": None})
        b = sp.lade("B", raeume)
    gew: dict[str, sz.FitErgebnis] = {}
    prot["B"] = {}
    for k in raeume:
        if b[k]["fit"] is None:
            gew[k] = basis[k]
            prot["B"][k] = {"geprueft": False, "grund": f"Struktur {basis[k].struktur}"}
            continue
        ft = sz.FitErgebnis.aus_dict(b[k]["fit"])
        t = _lr(basis[k].ll, ft.ll, 1) | {"wert": ft.werte["totzeit"]}
        t["angenommen"] = t["p"] < sz.SIGNIFIKANZ
        prot["B"][k] = t
        gew[k] = ft if t["angenommen"] else basis[k]
        ausgabe(f"  {k}: Totzeit {t['wert']:.1f} min, p = {t['p']:.2g} → "
                f"{'aufnehmen' if t['angenommen'] else 'nicht nötig'}")

    # B2: Fühler-Richtung
    b2 = sp.lade("B2", raeume)
    if b2 is None:
        ausgabe("Stufe B2: Fühler-Richtung (Meldung an der Stufengrenze)")
        auftraege = [(k, gew[k].struktur, gew[k].werte | {"fuehler_versatz": 0.05}, {}, tage,
                      True, ("fuehler_versatz",)) for k in raeume]
        for r in _parallel(_w_schaetze, auftraege, kerne, ausgabe):
            sp.speichere("B2", r["k"], r)
        b2 = sp.lade("B2", raeume)
    prot["B2"] = {}
    for k in raeume:
        fv = sz.FitErgebnis.aus_dict(b2[k]["fit"])
        t = _lr(gew[k].ll, fv.ll, 1) | {"wert": fv.werte["fuehler_versatz"]}
        t["angenommen"] = t["p"] < sz.SIGNIFIKANZ
        prot["B2"][k] = t
        if t["angenommen"]:
            gew[k] = fv
        ausgabe(f"  {k}: Versatz {t['wert']:.3f} K, p = {t['p']:.2g} → "
                f"{'aufnehmen' if t['angenommen'] else 'nicht nötig'}")
    # B3: Austausch mit den Nachbarräumen (gemessene Temperatur der anderen Räume)
    b3 = sp.lade("B3", raeume)
    if b3 is None:
        ausgabe("Stufe B3: Austausch mit den Nachbarräumen")
        auftraege = [(k, gew[k].struktur, gew[k].werte | {"k_nb": 0.002}, {}, tage, True,
                      (*zusatz_von(gew[k]), "k_nb")) for k in raeume]
        for r in _parallel(_w_schaetze, auftraege, kerne, ausgabe):
            sp.speichere("B3", r["k"], r)
        b3 = sp.lade("B3", raeume)
    prot["B3"] = {}
    for k in raeume:
        fn = sz.FitErgebnis.aus_dict(b3[k]["fit"])
        t = _lr(gew[k].ll, fn.ll, 1) | {"wert": fn.werte["k_nb"]}
        t["signifikant"] = t["p"] < sz.SIGNIFIKANZ
        t["angenommen"] = t["signifikant"] and NACHBARN_UEBERNEHMEN
        prot["B3"][k] = t
        if t["angenommen"]:
            gew[k] = fn
        ausgabe(f"  {k}: k_nb = {t['wert']:.4f}/min (τ {1 / max(t['wert'], 1e-9) / 60:.1f} h), "
                f"p = {t['p']:.2g} → {'aufnehmen' if t['angenommen'] else 'nicht übernommen'}")
    ll_einzeln = sum(gew[k].ll for k in raeume)
    n_einzeln = sum(gew[k].n_param for k in raeume)

    # C: Hausheizung gemeinsam
    c = sp.lade("C", raeume)
    if c is None:
        ausgabe("Stufe C: Hausheizung gemeinsam für alle Räume")
        fits, gem = gemeinsam_schaetzen(raeume, gew, rm.HAUSHEIZUNG, tage, kerne, ausgabe)
        for k in raeume:
            sp.speichere("C", k, {"fit": fits[k].als_dict(), "gemeinsam": gem})
        c = sp.lade("C", raeume)
    fits_c, gem_c = _aus_stufe(c)
    ll_c = sum(f.ll for f in fits_c.values())
    t = _lr(ll_c, ll_einzeln, 4 * (R - 1))
    t["gemeinsam_reicht"] = t["p"] >= sz.SIGNIFIKANZ
    prot["C"] = t | {"gemeinsam": gem_c, "ll": ll_c, "ll_einzeln": ll_einzeln}
    ausgabe(f"  je Raum Σ log L = {ll_einzeln:.1f}, gemeinsam {ll_c:.1f}: p = {t['p']:.2g}")

    # C2: Steigleitung je Raum
    c2 = sp.lade("C2", raeume)
    if c2 is None:
        ausgabe("Stufe C2: Steigleitung je Raum (eigene Verzögerung/Anlauf), Pause gemeinsam")
        tau0 = float(np.clip(gem_c["tau_an"], 3.0, 300.0))
        start = {k: sz.FitErgebnis(**{**fits_c[k].__dict__,
                                      "werte": fits_c[k].werte | {"steig_verz": 0.0,
                                                                  "tau_steig": tau0}})
                 for k in raeume}
        fits, gem = gemeinsam_schaetzen(raeume, start, rm.HAUSHEIZUNG, tage, kerne, ausgabe,
                                        zusatz_neu=("steig_verz", "tau_steig"))
        for k in raeume:
            sp.speichere("C2", k, {"fit": fits[k].als_dict(), "gemeinsam": gem})
        c2 = sp.lade("C2", raeume)
    fits_c2, gem_c2 = _aus_stufe(c2)
    ll_c2 = sum(f.ll for f in fits_c2.values())
    t = _lr(ll_c, ll_c2, 2 * R)
    t["angenommen"] = t["p"] < sz.SIGNIFIKANZ
    n_c2 = sum(f.n_param for f in fits_c2.values()) + len(rm.HAUSHEIZUNG)
    t["aic_c2"] = -2 * ll_c2 + 2 * n_c2
    t["aic_einzeln"] = -2 * ll_einzeln + 2 * n_einzeln
    prot["C2"] = t | {"gemeinsam": gem_c2, "ll": ll_c2}
    ausgabe(f"  Steigleitung je Raum: 2ΔlogL = {t['lr']:.1f}, df = {2 * R}, p = {t['p']:.2g}; "
            f"AIC {t['aic_c2']:.1f} (Hausheizung je Raum: {t['aic_einzeln']:.1f})")
    fits_ml, gem, ll_ml = (fits_c2, gem_c2, ll_c2) if t["angenommen"] else (fits_c, gem_c, ll_c)
    gem_namen: tuple[str, ...] = rm.HAUSHEIZUNG

    # D: Tagesgang
    d = sp.lade("D", raeume)
    if d is None:
        ausgabe("Stufe D: Tagesgang der Hausheizung")
        start = {k: sz.FitErgebnis(**{**fits_ml[k].__dict__,
                                      "werte": fits_ml[k].werte | {n: 0.0 for n in rm.TAGESGANG}})
                 for k in raeume}
        fits, gemd = gemeinsam_schaetzen(raeume, start, rm.HAUSHEIZUNG + rm.TAGESGANG, tage,
                                         kerne, ausgabe)
        for k in raeume:
            sp.speichere("D", k, {"fit": fits[k].als_dict(), "gemeinsam": gemd})
        d = sp.lade("D", raeume)
    fits_d, gem_d = _aus_stufe(d)
    ll_d = sum(f.ll for f in fits_d.values())
    t = _lr(ll_ml, ll_d, len(rm.TAGESGANG))
    t["angenommen"] = t["p"] < sz.SIGNIFIKANZ
    prot["D"] = t | {"gemeinsam": gem_d, "ll": ll_d}
    ausgabe(f"  Tagesgang: 2ΔlogL = {t['lr']:.1f}, df = 4, p = {t['p']:.2g}")
    if t["angenommen"]:
        fits_ml, gem, gem_namen = fits_d, gem_d, rm.HAUSHEIZUNG + rm.TAGESGANG

    # E: Endabstimmung + Kalibrierung
    e = sp.lade("E", raeume)
    if e is None:
        ausgabe("Stufe E: Endabstimmung auf die 30/60-min-Vorhersage, Kalibrierung")
        auftraege = [(k, fits_ml[k].struktur, fits_ml[k].werte | gem, gem_namen, tage,
                      zusatz_von(fits_ml[k], gem_namen)) for k in raeume]
        for r in _parallel(_w_mehrschritt, auftraege, kerne, ausgabe):
            sp.speichere("E", r["k"], r)
        e = sp.lade("E", raeume)
    train = sz.training(tage)
    for k in raeume:
        dbm.speichere_final(
            lauf.conn, lauf.id, k, fits_ml[k].struktur, e[k]["werte"], e[k]["c"],
            {"zusatz": list(zusatz_von(fits_ml[k], gem_namen)), "werte_ml": fits_ml[k].werte,
             "train": prot["train"]}, train)
    prot["E"] = {k: {"c": e[k]["c"], **e[k].get("info", {})} for k in raeume}
    prot["final"] = {k: {"struktur": fits_ml[k].struktur,
                         "zusatz": list(zusatz_von(fits_ml[k], gem_namen)),
                         "werte": e[k]["werte"], "am_rand": fits_ml[k].am_rand}
                     for k in raeume}
    prot["gemeinsam"] = gem
    prot["laufzeit_s"] = time.perf_counter() - t_start
    dbm.speichere_protokoll(lauf.conn, lauf.id, prot, train)
    ausgabe(f"Modellbau fertig nach {prot['laufzeit_s']:.0f} s")
    return prot


def importiere_modelle(eng, ordner: Path, ausgabe=print) -> int:
    """Modelle aus den alten JSON-Dateien (Zwischenstände, Endmodelle, Protokoll) einmalig in
    die Datenbank übernehmen, damit nicht neu gerechnet werden muss."""

    prot_datei = ordner / "modellbau.json"
    if not prot_datei.exists():
        raise RuntimeError(f"{prot_datei} fehlt – nichts zu übernehmen.")
    prot = json.loads(prot_datei.read_text(encoding="utf-8"))
    train = tuple(pd.Timestamp(t) for t in prot["train"])
    n = 0
    with db.lauf(eng, "import", {"quelle": "modelle-json"}) as lauf:
        stufen = ordner / "stufen"
        for stufe_dir in sorted(stufen.iterdir()) if stufen.exists() else []:
            for datei in sorted(stufe_dir.glob("*.json")):
                inhalt = json.loads(datei.read_text(encoding="utf-8"))
                dbm.speichere_stufe(lauf.conn, lauf.id, datei.stem, stufe_dir.name, inhalt,
                                    train)
                n += 1
        for datei in sorted((ordner / "final").glob("*.json")):
            j = json.loads(datei.read_text(encoding="utf-8"))
            dbm.speichere_final(lauf.conn, lauf.id, datei.stem, j["struktur"], j["werte"],
                                j["c"], {"zusatz": j.get("zusatz"), "werte_ml": j.get("werte_ml"),
                                         "train": j.get("train")}, train)
            n += 1
        dbm.speichere_protokoll(lauf.conn, lauf.id, prot, train)
        n += 1
        lauf.melde(f"{n} Einträge aus JSON übernommen")
    ausgabe(f"{n} Einträge in die Datenbank übernommen (Zwischenstände, Endmodelle, Protokoll)")
    return n


def neu_kalibrieren(eng, raeume: list[str], ausgabe=print) -> None:
    """Kalibrierfaktoren der aktiven Endmodelle neu berechnen (ohne neu zu schätzen)."""
    from sqlalchemy import text

    from .mehrschritt import kalibriere

    for k in raeume:
        fin = dbm.lade_final(eng, k)
        m = sz.Modell(rm.STRUKTUREN[fin["struktur"]], fin["werte"])
        c = kalibriere(m, sz.lade_raumdaten(k, eng=eng), fin["train"])
        with eng.begin() as conn:
            conn.execute(text("UPDATE modelle SET kalibrierung = CAST(:c AS jsonb) "
                              "WHERE id = :i"), {"c": dbm._j(c), "i": fin["id"]})
        ausgabe(f"  {k}: Kalibrierfaktor 60 min ruhig {c['ruhig'][1]:.2f}, "
                f"mit Änderung {c['Änderung'][1]:.2f}")


def lade_final(eng, k: str) -> tuple[sz.Modell, dict, int]:
    """Aktives Endmodell eines Raums: (Modell, Kalibrierfaktoren, modell_id)."""
    fin = dbm.lade_final(eng, k)
    if fin is None:
        raise RuntimeError(f"Kein Endmodell für {k} in der Datenbank – erst `fit`.")
    return sz.Modell(rm.STRUKTUREN[fin["struktur"]], fin["werte"]), fin["c"], fin["id"]


# ---------------------------------------------------------------- Bericht


def _bericht_modellbau(prot: dict, alle: pd.DataFrame) -> list[str]:
    z = ["## Modellbau (Training {} – {})".format(*[t[:10] for t in prot["train"]]), "",
         "| Stufe | Ergebnis |", "|---|---|"]
    for k, v in prot["A"].items():
        z.append(f"| A {k} | gewählt {v['gewaehlt']} |")
    for k, v in prot["B"].items():
        z.append(f"| B Totzeit {k} | " + (v.get("grund", "") if not v.get("geprueft", True)
                 else f"{v['wert']:.1f} min, p = {v['p']:.2g} → "
                      f"{'ja' if v['angenommen'] else 'nein'}") + " |")
    for k, v in prot["B2"].items():
        z.append(f"| B2 Fühler-Versatz {k} | {v['wert']:.3f} K, p = {v['p']:.2g} → "
                 f"{'ja' if v['angenommen'] else 'nein'} |")
    for k, v in prot.get("B3", {}).items():
        z.append(f"| B3 Nachbarräume {k} | k_nb = {v['wert']:.4f}/min, p = {v['p']:.2g} → "
                 + ("übernommen" if v["angenommen"] else
                    "signifikant, aber nicht übernommen (am Testtag schlechter)"
                    if v.get("signifikant") else "nein") + " |")
    c = prot["C"]
    z.append(f"| C Hausheizung gemeinsam | p = {c['p']:.2g} gegen je Raum → "
             f"{'gemeinsam reicht' if c['gemeinsam_reicht'] else 'Räume unterscheiden sich'} |")
    c2 = prot["C2"]
    z.append(f"| C2 Steigleitung je Raum | 2ΔlogL = {c2['lr']:.1f}, p = {c2['p']:.2g} → "
             f"{'ja' if c2['angenommen'] else 'nein'}; AIC {c2['aic_c2']:.0f} gegen "
             f"{c2['aic_einzeln']:.0f} (Hausheizung je Raum) |")
    dd = prot["D"]
    z.append(f"| D Tagesgang | 2ΔlogL = {dd['lr']:.1f}, p = {dd['p']:.2g} → "
             f"{'ja' if dd['angenommen'] else 'nein'} |")
    g = prot["gemeinsam"]
    z += ["", "Gemeinsame Hausheizung: " + ", ".join(f"{n} = {v:.3g}" for n, v in g.items()), ""]
    if "a_c1" in g:
        om = 2 * np.pi * np.arange(0, 24, 2) / 24
        f = (1 + g["a_c1"] * np.cos(om) + g["a_s1"] * np.sin(om) + g["a_c2"] * np.cos(2 * om)
             + g["a_s2"] * np.sin(2 * om))
        z += ["Tagesgang (Faktor): " + " · ".join(f"{h:02d} h {v:.2f}"
                                                  for h, v in zip(range(0, 24, 2), f,
                                                                  strict=True)), ""]
    z += [("| Raum | Struktur | Zusatz | Steigleitung (k, Verz., τ) | Sonne g (Grenze 0,05) | "
          "RMS 30/60 Training vorher → nachher | c ruhig / Änderung (60) | Rand |"),
          "|---|---|---|---|---|---|---|---|"]
    for k, v in prot["final"].items():
        w = v["werte"]
        st = (f"{w['k_steig']:.4f}, {w.get('steig_verz', 0):.0f} min, "
              f"{w.get('tau_steig', float('nan')):.0f} min")
        e = prot["E"][k]
        z.append(f"| {k} | {v['struktur']} | {', '.join(v['zusatz']) or '–'} | {st} | "
                 f"{w['g_sonne']:.4f} | {e.get('rms_vorher', float('nan')):.3f} → "
                 f"{e.get('rms_nachher', float('nan')):.3f} | {e['c']['ruhig'][1]:.2f} / "
                 f"{e['c']['Änderung'][1]:.2f} | {', '.join(v['am_rand']) or '–'} |")
    # Prüfpunkt: systematische Fehler nach Pulsen
    t = alle.copy()
    t["fehler"] = t["y60"] - t["m60"]
    t["teil"] = np.where(t["satz"] == "Training", "Training", "Test")
    tab = (t.groupby(["raum", "teil", "Puls"])["fehler"].mean().round(2)
           .unstack(["teil", "Puls"]))
    z += ["", "Fühler − Modell nach 60 min (Mittel; positiv = Raum wärmer als vorhergesagt):", "",
          tab.to_markdown(), ""]
    return z


def bewerten(eng, raeume: list[str], ausgabe=print) -> Path:
    """Vorhersagetest mit den aktiven Endmodellen auf Training und allen Testtagen (neue Tage
    kommen automatisch dazu, ohne neu zu schätzen). Ergebnisse: Tabellen `vorhersagen` und
    `bewertungen` sowie der Bericht unter privat/data/modell/."""
    from . import vorhersagetest as vt
    from .modell_plots import plot_vorhersage_tag

    zeilen = []
    modell_ids: dict[str, int] = {}
    with db.lauf(eng, "bewerten", {"raeume": raeume}) as lauf:
        for k in raeume:
            m, c, modell_id = lade_final(eng, k)
            modell_ids[k] = modell_id
            d = sz.lade_raumdaten(k, eng=eng)
            teile = []

            def sammle(v: pd.DataFrame, zeitraum: str, teile=teile) -> pd.DataFrame:
                if len(v):
                    v["zeitraum"] = zeitraum
                    teile.append(v)
                return v

            for real in (False, True):
                sammle(vt.vergleich(d, m, c, *sz.TRAIN, "Training", realistisch=real),
                       "Training")
            for von, bis in sz.testtage(d.index):
                tag = f"{von:%Y-%m-%d}"
                v = sammle(vt.vergleich(d, m, c, von, bis, f"Test {von:%d.%m.}"), tag)
                sammle(vt.vergleich(d, m, c, von, bis, f"Test {von:%d.%m.}", realistisch=True),
                       tag)
                plot_vorhersage_tag(d, m, v, von, bis, sz.MODELL_ORDNER / "plots"
                                    / f"{k}_vorhersage_{von:%Y-%m-%d}.png")
            wide = pd.concat(teile, ignore_index=True)
            n_v = dbm.schreibe_vorhersagen(lauf.conn, modell_id, k, wide)
            n_b = dbm.schreibe_bewertungen(
                lauf.conn, modell_id, dbm.bewertungen_berechnen(wide, modell_id, lauf.id))
            ausgabe(f"  {k}: {n_v} Vorhersagen, {n_b} Bewertungen in der Datenbank")
            zeilen.append(wide)
        lauf.melde(f"{len(raeume)} Räume bewertet")
    gesamt = pd.concat(zeilen, ignore_index=True)
    alle = gesamt[gesamt["auswahl"] == "bekannte Eingänge"]
    real = gesamt[gesamt["auswahl"] == "realistisch"]
    saetze = ["Training", *sorted(s for s in alle["satz"].unique() if s.startswith("Test")),
              "alle Testtage"]
    teile = ["# Vorhersagetest 60 min", "", vt.__doc__.split("\n\n", 1)[1].strip(), "",
             ("Kriterien-Spalte: ±0,2 ≥ 80 % · Intervall trifft 90–97 % · Intervall ≤ ±0,4 K · "
              "klar besser als beide Vergleiche."), ""]
    prot = dbm.lade_protokoll(eng)
    if prot:
        teile += _bericht_modellbau(prot, alle)
    teile += ["## Alle Räume zusammen – realistisch (Maßstab für den Betrieb)", "",
              vt.tabelle(real, saetze), "",
              "## Alle Räume zusammen – bekannte Eingänge (Modellvergleich)", "",
              vt.tabelle(alle, saetze), ""]
    for k in raeume:
        teile += [f"## {k} – realistisch", "", vt.tabelle(real[real["raum"] == k],
                                                          ["Training", "alle Testtage"]), ""]
    teile += ["## Fehlerbild (realistisch, 60 min)", "",
              "Abweichung = Fühler − Modell; positiv = Raum wärmer als vorhergesagt.", "",
              vt.fehlerbild(real), ""]
    teile += ["## 30 min (alle Räume)", "", vt.tabelle(alle, ["Training", "alle Testtage"], 30)]
    datei = sz.MODELL_ORDNER / "bericht_vorhersage.md"
    datei.parent.mkdir(parents=True, exist_ok=True)
    datei.write_text("\n".join(teile), encoding="utf-8")
    ausgabe(f"Bericht: {datei}")
    return datei

"""Gesamter Modellbau für alle Räume, parallel auf mehreren CPU-Kernen.

Stufen (jede wird unter privat/data/modell/stufen/ zwischengespeichert):
  A  Vorwärtsauswahl je Raum (L → LH → LHW → LHW+), Hausheizung je Raum
  B  Totzeit Ventil → Heizkörper (LHW → LHWT), LR-Test je Raum
  C  Hausheizung gemeinsam für alle Räume (Pausenbeginn/-ende, Abklingen, Anlauf);
     LR-Test gegen „je Raum“ (df = 4·(Räume − 1))
  D  zusätzlich Tagesgang der Hausheizung (4 Parameter), LR-Test gegen C
  E  Endabstimmung auf die 30/60-min-Vorhersage, Kalibrierung der Intervalle
  F  Vorhersagetest (siehe vorhersagetest.py) auf Training und allen Testtagen

Gemeinsame Parameter werden abwechselnd geschätzt: erst die gemeinsamen bei festen
Raumparametern (Summe der log L aller Räume), dann die Räume parallel bei festen
gemeinsamen Parametern – bis sich die Summe um weniger als 0,5 verbessert.
"""

from __future__ import annotations

import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2

from . import raummodell as rm
from . import schaetzung as sz

STUFEN = sz.MODELL_ORDNER / "stufen"
FINAL = sz.MODELL_ORDNER / "final"


# ---------------------------------------------------------------- Arbeiter (je Prozess)


def _w_vorwaerts(k: str, tage: int | None) -> dict:
    prot: list[str] = []
    d = sz.lade_raumdaten(k)
    erg, tests, gew = sz.vorwaertsauswahl(d, train=sz.training(tage), ausgabe=prot.append)
    return {"k": k, "ergebnisse": [e.als_dict() for e in erg],
            "tests": [asdict(t) for t in tests], "gewaehlt": gew, "protokoll": prot}


def _w_schaetze(k: str, struktur: str, start: dict, fest: dict, tage: int | None,
                hesse: bool) -> dict:
    prot: list[str] = []
    d = sz.lade_raumdaten(k)
    e = sz.schaetze(d, struktur, start=start, fest=fest, hesse=hesse, powell=False,
                    train=sz.training(tage), ausgabe=prot.append)
    return {"k": k, "fit": e.als_dict(), "protokoll": prot}


def _w_mehrschritt(k: str, struktur: str, werte: dict, fest: tuple, tage: int | None) -> dict:
    from .mehrschritt import kalibriere, mehrschritt_fit

    prot: list[str] = []
    d = sz.lade_raumdaten(k)
    train = sz.training(tage)
    w = mehrschritt_fit(d, struktur, werte, fest, train, ausgabe=prot.append)
    c = kalibriere(sz.Modell(rm.STRUKTUREN[struktur], w), d, train)
    prot.append(f"  {k}: Kalibrierfaktor 95 % (30/60 min): {c[0]:.2f} / {c[1]:.2f} "
                "(1,96 = Modellunsicherheit passt genau)")
    return {"k": k, "werte": w, "c": c, "protokoll": prot}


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


def _pfad(basis: Path, stufe: str, k: str) -> Path:
    return basis / stufe / f"{k}.json"


def _lade(basis: Path, stufe: str, raeume: list[str]) -> dict[str, dict] | None:
    if all(_pfad(basis, stufe, k).exists() for k in raeume):
        return {k: json.loads(_pfad(basis, stufe, k).read_text(encoding="utf-8"))
                for k in raeume}
    return None


def _speichere(basis: Path, stufe: str, k: str, inhalt: dict) -> None:
    p = _pfad(basis, stufe, k)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(inhalt, indent=1, ensure_ascii=False, default=float),
                 encoding="utf-8")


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
                        namen: tuple[str, ...], tage: int | None, kerne: int,
                        ausgabe) -> tuple[dict[str, sz.FitErgebnis], dict[str, float]]:
    train = sz.training(tage)
    daten = {k: sz.lade_raumdaten(k) for k in raeume}
    gem = {n: float(np.median([fits[k].werte[n] for k in raeume])) for n in namen}
    ll_alt = -np.inf
    for runde in range(1, 6):
        t0 = time.perf_counter()
        gem = _fit_gemeinsam(daten, fits, gem, namen, train)
        auftraege = [(k, fits[k].struktur, fits[k].werte | gem, gem, tage, False) for k in raeume]
        res = _parallel(_w_schaetze, auftraege, kerne, lambda s: None)
        fits = {r["k"]: sz.FitErgebnis.aus_dict(r["fit"]) for r in res}
        ll = sum(f.ll for f in fits.values())
        ausgabe(f"  Runde {runde}: Σ log L = {ll:.1f} ({time.perf_counter() - t0:.0f} s); "
                + ", ".join(f"{n} = {v:.3g}" for n, v in gem.items()))
        if ll - ll_alt < 0.5:
            break
        ll_alt = ll
    # Unsicherheiten der Raumparameter bei festen gemeinsamen Parametern
    auftraege = [(k, fits[k].struktur, fits[k].werte, gem, tage, True) for k in raeume]
    res = _parallel(_w_schaetze, auftraege, kerne, lambda s: None)
    fits = {r["k"]: sz.FitErgebnis.aus_dict(r["fit"]) for r in res}
    return fits, gem


def _lr(ll_klein: float, ll_gross: float, df: int) -> dict:
    lr = 2 * (ll_gross - ll_klein)
    return {"lr": lr, "df": df, "p": float(chi2.sf(max(lr, 0.0), df))}


# ---------------------------------------------------------------- Ablauf


def modellbau(raeume: list[str], tage: int | None = None, kerne: int | None = None,
              neu: bool = False, ausgabe=print) -> dict:
    kerne = kerne or min(len(raeume), 8)
    t_start = time.perf_counter()
    basis_dir = STUFEN if tage is None else sz.MODELL_ORDNER / f"stufen_{tage}tage"
    final_dir = FINAL if tage is None else sz.MODELL_ORDNER / f"final_{tage}tage"
    if neu and basis_dir.exists():
        shutil.rmtree(basis_dir)
    protokoll: dict = {"train": [str(t) for t in sz.training(tage)], "raeume": raeume}

    # A: Vorwärtsauswahl
    a = _lade(basis_dir, "A", raeume)
    if a is None:
        ausgabe("Stufe A: Vorwärtsauswahl je Raum")
        for r in _parallel(_w_vorwaerts, [(k, tage) for k in raeume], kerne, ausgabe):
            _speichere(basis_dir, "A", r["k"], r)
        a = _lade(basis_dir, "A", raeume)
    protokoll["A"] = {k: {"tests": a[k]["tests"], "gewaehlt": a[k]["gewaehlt"]} for k in raeume}
    fits_a = {k: {e["struktur"]: sz.FitErgebnis.aus_dict(e) for e in a[k]["ergebnisse"]}
              for k in raeume}
    basis = {k: fits_a[k][a[k]["gewaehlt"]] for k in raeume}

    # B: Totzeit
    b = _lade(basis_dir, "B", raeume)
    if b is None:
        ausgabe("Stufe B: Totzeit Ventil → Heizkörper")
        auftraege = [(k, "LHWT", basis[k].werte, {}, tage, True) for k in raeume
                     if basis[k].struktur == "LHW"]
        for r in _parallel(_w_schaetze, auftraege, kerne, ausgabe):
            _speichere(basis_dir, "B", r["k"], r)
        for k in raeume:
            if basis[k].struktur != "LHW":
                _speichere(basis_dir, "B", k, {"k": k, "fit": None})
        b = _lade(basis_dir, "B", raeume)
    gewaehlt: dict[str, sz.FitErgebnis] = {}
    protokoll["B"] = {}
    for k in raeume:
        if b[k]["fit"] is None:
            gewaehlt[k] = basis[k]
            continue
        ft = sz.FitErgebnis.aus_dict(b[k]["fit"])
        t = _lr(basis[k].ll, ft.ll, 1)
        t["totzeit"] = ft.werte["totzeit"]
        t["angenommen"] = t["p"] < sz.SIGNIFIKANZ
        protokoll["B"][k] = t
        gewaehlt[k] = ft if t["angenommen"] else basis[k]
        ausgabe(f"  {k}: Totzeit {ft.werte['totzeit']:.1f} min, 2ΔlogL = {t['lr']:.1f}, "
                f"p = {t['p']:.2g} → {'aufnehmen' if t['angenommen'] else 'nicht nötig'}")

    # C: Hausheizung gemeinsam
    c = _lade(basis_dir, "C", raeume)
    if c is None:
        ausgabe("Stufe C: Hausheizung gemeinsam für alle Räume")
        fits_c, gem_c = gemeinsam_schaetzen(raeume, gewaehlt, rm.HAUSHEIZUNG, tage, kerne,
                                            ausgabe)
        for k in raeume:
            _speichere(basis_dir, "C", k, {"fit": fits_c[k].als_dict(), "gemeinsam": gem_c})
        c = _lade(basis_dir, "C", raeume)
    fits_c = {k: sz.FitErgebnis.aus_dict(c[k]["fit"]) for k in raeume}
    gem_c = c[raeume[0]]["gemeinsam"]
    ll_einzeln = sum(gewaehlt[k].ll for k in raeume)
    ll_c = sum(fits_c[k].ll for k in raeume)
    t = _lr(ll_c, ll_einzeln, 4 * (len(raeume) - 1))
    t["gemeinsam_reicht"] = t["p"] >= sz.SIGNIFIKANZ
    protokoll["C"] = {**t, "gemeinsam": gem_c, "ll_einzeln": ll_einzeln, "ll_gemeinsam": ll_c}
    ausgabe(f"  je Raum Σ log L = {ll_einzeln:.1f}, gemeinsam = {ll_c:.1f}: 2ΔlogL = "
            f"{t['lr']:.1f}, df = {t['df']}, p = {t['p']:.2g} → "
            f"{'gemeinsam reicht' if t['gemeinsam_reicht'] else 'Räume unterscheiden sich'}")

    # D: Tagesgang
    d = _lade(basis_dir, "D", raeume)
    if d is None:
        ausgabe("Stufe D: Tagesgang der Hausheizung")
        start = {k: f.werte | {n: 0.0 for n in rm.TAGESGANG} for k, f in fits_c.items()}
        fits_start = {k: sz.FitErgebnis(**{**asdict_fit(fits_c[k]), "werte": start[k]})
                      for k in raeume}
        fits_d, gem_d = gemeinsam_schaetzen(raeume, fits_start, rm.HAUSHEIZUNG + rm.TAGESGANG,
                                            tage, kerne, ausgabe)
        for k in raeume:
            _speichere(basis_dir, "D", k, {"fit": fits_d[k].als_dict(), "gemeinsam": gem_d})
        d = _lade(basis_dir, "D", raeume)
    fits_d = {k: sz.FitErgebnis.aus_dict(d[k]["fit"]) for k in raeume}
    gem_d = d[raeume[0]]["gemeinsam"]
    ll_d = sum(fits_d[k].ll for k in raeume)
    t = _lr(ll_c, ll_d, len(rm.TAGESGANG))
    t["angenommen"] = t["p"] < sz.SIGNIFIKANZ
    protokoll["D"] = {**t, "gemeinsam": gem_d, "ll": ll_d}
    ausgabe(f"  Tagesgang: 2ΔlogL = {t['lr']:.1f}, df = 4, p = {t['p']:.2g} → "
            f"{'aufnehmen' if t['angenommen'] else 'nicht nötig'}")
    fits_ml, gem, gem_namen = ((fits_d, gem_d, rm.HAUSHEIZUNG + rm.TAGESGANG)
                               if t["angenommen"] else (fits_c, gem_c, rm.HAUSHEIZUNG))

    # E: Endabstimmung auf 30/60 min + Kalibrierung
    e = _lade(basis_dir, "E", raeume)
    if e is None:
        ausgabe("Stufe E: Endabstimmung auf die 30/60-min-Vorhersage, Kalibrierung")
        auftraege = [(k, fits_ml[k].struktur, fits_ml[k].werte | gem, gem_namen, tage)
                     for k in raeume]
        for r in _parallel(_w_mehrschritt, auftraege, kerne, ausgabe):
            _speichere(basis_dir, "E", r["k"], r)
        e = _lade(basis_dir, "E", raeume)
    final_dir.mkdir(parents=True, exist_ok=True)
    for k in raeume:
        (final_dir / f"{k}.json").write_text(json.dumps({
            "struktur": fits_ml[k].struktur, "werte": e[k]["werte"], "c": e[k]["c"],
            "werte_ml": fits_ml[k].werte, "train": protokoll["train"],
        }, indent=1, ensure_ascii=False), encoding="utf-8")
    protokoll["E"] = {k: {"c": e[k]["c"]} for k in raeume}
    protokoll["fits_ml"] = {k: fits_ml[k].als_dict() for k in raeume}
    protokoll["laufzeit_s"] = time.perf_counter() - t_start
    (sz.MODELL_ORDNER / "modellbau.json").write_text(
        json.dumps(protokoll, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    ausgabe(f"Modellbau fertig nach {protokoll['laufzeit_s']:.0f} s")
    return protokoll


def asdict_fit(f: sz.FitErgebnis) -> dict:
    return {"kuerzel": f.kuerzel, "struktur": f.struktur, "werte": f.werte, "frei": f.frei,
            "ll": f.ll, "n_mess": f.n_mess, "sigma": f.sigma, "korrelation": f.korrelation,
            "am_rand": f.am_rand, "hesse_ok": f.hesse_ok, "laufzeit_s": f.laufzeit_s}


def lade_final(k: str) -> tuple[sz.Modell, list[float]]:
    j = json.loads((FINAL / f"{k}.json").read_text(encoding="utf-8"))
    return sz.Modell(rm.STRUKTUREN[j["struktur"]], j["werte"]), j["c"]


def bewerten(raeume: list[str], ausgabe=print) -> Path:
    """Vorhersagetest mit den gespeicherten Endmodellen auf Training und allen Testtagen
    (neue Tage kommen automatisch dazu, ohne neu zu schätzen)."""
    from . import vorhersagetest as vt
    from .modell_plots import plot_vorhersage_tag

    zeilen = []
    for k in raeume:
        m, c = lade_final(k)
        d = sz.lade_raumdaten(k)
        zeilen.append(vt.vergleich(d, m, c, *sz.TRAIN, "Training"))
        for von, bis in sz.testtage(d.index):
            satz = f"Test {von:%d.%m.}"
            v = vt.vergleich(d, m, c, von, bis, satz)
            zeilen.append(v)
            plot_vorhersage_tag(d, m, v, von, bis,
                                sz.MODELL_ORDNER / "plots" / f"{k}_vorhersage_{von:%Y-%m-%d}.png")
    alle = pd.concat([z for z in zeilen if len(z)], ignore_index=True)
    alle.to_parquet(sz.MODELL_ORDNER / "vorhersagetest.parquet")
    saetze = ["Training", *sorted(s for s in alle["satz"].unique() if s.startswith("Test")),
              "alle Testtage"]
    teile = ["# Vorhersagetest 60 min", "",
             vt.__doc__.split("\n\n", 1)[1].strip(), "",
             ("Kriterien-Spalte: ±0,2 ≥ 80 % · Intervall trifft 90–97 % · Intervall ≤ ±0,4 K · "
             "klar besser als beide Vergleiche."), "",
             "## Alle Räume zusammen", "", vt.tabelle(alle, saetze), ""]
    for k in raeume:
        teile += [f"## {k}", "", vt.tabelle(alle[alle["raum"] == k],
                                            ["Training", "alle Testtage"]), ""]
    teile += ["## 30 min (alle Räume)", "", vt.tabelle(alle, ["Training", "alle Testtage"], 30)]
    datei = sz.MODELL_ORDNER / "bericht_vorhersage.md"
    datei.write_text("\n".join(teile), encoding="utf-8")
    ausgabe(f"Bericht: {datei}")
    return datei

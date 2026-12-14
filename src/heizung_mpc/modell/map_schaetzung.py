"""MAP-Schätzung aller Räume: log L + log Prior, mit gemeinsamen Größen über Räume hinweg.

Gemeinsam (ein Wert für mehrere Räume): Sonnenfaktor (alle Räume, je Raum × relative
Fensterfläche) und Steigleitung (alle Räume mit Steigleitung). Geschätzt wird abwechselnd:
erst die gemeinsamen Werte bei festen Raumparametern (Summe über die Räume), dann die Räume
parallel bei festen gemeinsamen Werten. Der gemeinsame Maßstab des Verlust-Priors wird dabei
aus den Räumen nachgeführt (siehe `prior.skala_aus_raeumen`).

Das Hausheizprofil bleibt fest (aus dem Rezept); es wird in `hausprofil` geprüft.

Mehrere Startpunkte (Arroyo et al. 2020): `lhs_starts` zieht je Raum Startwerte als Latin
Hypercube über den plausiblen Bereich und schätzt von jedem aus. Streuen die Lösungen, ist
die Schätzung nicht eindeutig.
"""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import qmc

from ..entitaeten import OHNE_STEIGLEITUNG
from . import prior
from . import raummodell as rm
from .parallel import abbilden, verteile
from .raumdaten import VORLAUF, Zeitraum, lade_raumdaten
from .schaetzung import FTOL, Modell, Parametrisierung, schaetze

# gemeinsame Größen mit Prior um null, die keine Wärme in K/min sind (Ausgabe ohne K/h)
OHNE_KH = ("s_vor", "a_schub", "k_sv", *rm.MORGEN)


def gemeinsam_standard(raeume: list[str]) -> dict[str, list[str]]:
    """Welche Größe für welche Räume gemeinsam gilt: Sonne für alle, Steigleitung für die
    Räume mit Steigleitung."""
    return {"g_sonne": list(raeume),
            "k_steig": [k for k in raeume if k not in OHNE_STEIGLEITUNG]}


def gem_fuer(k: str, gem: dict[str, float], gemeinsam: dict[str, list[str]] | None = None
             ) -> dict[str, float]:
    """Gemeinsame Werte, soweit sie für Raum k gelten."""
    if gemeinsam is None:
        return {n: v for n, v in gem.items()
                if not (n == "k_steig" and k in OHNE_STEIGLEITUNG)}
    return {n: v for n, v in gem.items() if k in gemeinsam.get(n, ())}


def _zeitraum(train_iso: tuple[str, str]) -> Zeitraum:
    return pd.Timestamp(train_iso[0]), pd.Timestamp(train_iso[1])


def _w_map(k: str, struktur: str, start: dict, fest: dict, train_iso: tuple[str, str],
           zusatz: tuple, skala: float | None, hesse: bool, powell: bool,
           grenzen: dict | None = None, skala_hk: float | None = None,
           tau_hk_gem: float | None = None, totbereich: str = "") -> dict:
    """Ein Raum: MAP-Fit mit weiten Grenzen und den Priors des Raums."""
    rm.setze_weite_grenzen(True)
    rm.GRENZEN_WEIT.update({n: (float(v[0]), float(v[1])) for n, v in (grenzen or {}).items()})
    prot: list[str] = []
    geb = prior.gebaeude().get(k)
    fest = fest | prior.raum_fest_aus_gebaeude(geb)
    # Priors nur für Größen, die in diesem Raum geschätzt werden: Der Prior einer gemeinsamen
    # Größe zählt einmal für alle Räume (`prior.strafe_gemeinsam`), nicht je Raum.
    pr = [p for p in prior.priors_raum(struktur, geb, skala, tuple(zusatz), skala_hk=skala_hk,
                                       tau_hk_gem=tau_hk_gem)
          if p.groesse not in fest]
    st_raum = prior.strafe(struktur, pr)
    d = lade_raumdaten(k)
    start, zusatz, _neu, st_tot = prior.totbereich_zusatz(
        totbereich, d, _zeitraum(train_iso), start, tuple(zusatz))
    st = st_raum if st_tot is None else (lambda w: st_raum(w) + st_tot(w))
    e = schaetze(d, struktur, start=start | fest, fest=fest, hesse=hesse,
                 powell=powell, train=_zeitraum(train_iso), zusatz=tuple(zusatz),
                 ausgabe=prot.append, strafe=st)
    return {"k": k, "fit": e.als_dict(), "log_prior": -st(e.werte),
            "priors": [asdict(p) for p in pr], "protokoll": prot}


def _fit_gemeinsam(daten: dict, strukturen: dict[str, str], werte: dict[str, dict],
                   gem: dict[str, float], gemeinsam: dict[str, list[str]], train: Zeitraum
                   ) -> dict[str, float]:
    """Gemeinsame Werte bei festen Raumparametern (Summe der log L; die Priors der Räume
    hängen nicht von ihnen ab)."""
    ausschnitte = {k: d.ausschnitt(train[0] - VORLAUF, train[1]) for k, d in daten.items()}
    masken = {k: a.maske(*train) for k, a in ausschnitte.items()}
    par = Parametrisierung(gem, list(gem))

    def nll(z: np.ndarray) -> float:
        g = par.werte_aus(z)

        def eines(k: str) -> float:
            m = Modell(rm.STRUKTUREN[strukturen[k]], werte[k] | gem_fuer(k, g, gemeinsam))
            return m.log_likelihood(ausschnitte[k], masken[k])

        tot = prior.strafe_gemeinsam(g)
        for ll in abbilden(eines, list(ausschnitte), threads=len(ausschnitte)):
            tot -= ll
        return tot if np.isfinite(tot) else 1e12

    z = minimize(nll, par.z0(), method="Powell", bounds=par.grenzen,
                 options={"maxfev": 1500, "xtol": 1e-4, "ftol": FTOL}).x
    res = minimize(nll, z, method="L-BFGS-B", bounds=par.grenzen,
                   options={"maxiter": 200, "eps": 1e-6, "ftol": FTOL})
    return par.werte_aus(res.x if res.fun <= nll(z) else z)


def map_alle(raeume: list[str], strukturen: dict[str, str], start: dict[str, dict],
             zusatz: dict[str, tuple], fest: dict[str, dict], train: Zeitraum,
             kerne: int = 4, ausgabe=print, runden: int = 4,
             gemeinsam: dict[str, list[str]] | None = None,
             skala: float | None = None, grenzen: dict | None = None,
             hk: tuple[str, ...] = (), totbereich: dict[str, str] | None = None) -> dict:
    """MAP für alle Räume. `fest[k]`: Werte, die im Raum k fest bleiben (Hausheizprofil,
    ggf. `hk_exp`, abgeschaltete Bausteine). `gemeinsam`: Größe → Räume, für die ein
    gemeinsamer Wert geschätzt wird (Standard: `gemeinsam_standard`). `skala`: Maßstab des
    Verlust-Priors; ohne Angabe wird er aus den Räumen nachgeführt.
    Rückgabe: Fits je Raum (mit Unsicherheiten), gemeinsame Werte, Maßstab, log Prior und
    Priors je Raum. `grenzen`: einzelne weite Grenzen ersetzen (z. B. Rauschgrenzen).
    `hk`: Heizkörper-Priors (PLAN.md): "groesse" = `r_h` nach Größe mit gemeinsamem Maßstab,
    "tau_gemeinsam" = gemeinsame Abkühlzeit mit schmaler Abweichung je Raum. Maßstab und
    gemeinsame Abkühlzeit werden wie der Verlust-Maßstab aus den Räumen nachgeführt.
    `totbereich`: je Raum "b" (Raumwert + Abweichung je Kalibrier-Abschnitt), "0" (Raumwert
    mit Prior um 0) oder nichts; siehe `prior.totbereich_zusatz`."""
    with rm.weite_grenzen(grenzen):
        geb = prior.gebaeude()
        gemeinsam = gemeinsam_standard(raeume) if gemeinsam is None else gemeinsam
        gemeinsam = {n: r for n, r in gemeinsam.items() if r}
        train_iso = (train[0].isoformat(), train[1].isoformat())
        daten = {k: lade_raumdaten(k) for k in raeume}
        gem = {n: float(np.mean([start[k][n] for k in r])) for n, r in gemeinsam.items()}
        werte = {k: dict(start[k]) | fest[k] | prior.raum_fest_aus_gebaeude(geb.get(k))
                 for k in raeume}
        skala_fest = skala is not None
        if not skala_fest and geb:
            skala = prior.skala_aus_raeumen(strukturen, werte, geb)

        def hk_werte() -> tuple[float | None, float | None]:
            return (prior.skala_hk_aus_raeumen(werte, geb) if "groesse" in hk else None,
                    prior.tau_hk_gemeinsam(werte) if "tau_gemeinsam" in hk else None)

        skala_hk, tau_gem = hk_werte()
        tot = totbereich or {}
        ziel_alt = -np.inf
        bestes = None
        for runde in range(1, (runden if gem else 1) + 1):
            if gem:
                gem = _fit_gemeinsam(daten, strukturen, werte, gem, gemeinsam, train)
            auftraege = [(k, strukturen[k], werte[k] | gem_fuer(k, gem, gemeinsam),
                          fest[k] | gem_fuer(k, gem, gemeinsam), train_iso, zusatz[k], skala,
                          False, False, grenzen, skala_hk, tau_gem, tot.get(k, ""))
                         for k in raeume]
            res = {r["k"]: r for r in verteile(_w_map, auftraege, kerne, lambda s: None)}
            werte = {k: res[k]["fit"]["werte"] for k in raeume}
            ziel = (sum(res[k]["fit"]["ll"] + res[k]["log_prior"] for k in raeume)
                    - prior.strafe_gemeinsam(gem) - prior.strafe_tau_gemeinsam(tau_gem))
            ausgabe(f"  Runde {runde}: Σ(log L + log Prior) = {ziel:.1f}; "
                    + ", ".join(f"{n} = {v * 60:.3f} K/h"
                                if n in prior.SD_UM_NULL and n not in OHNE_KH
                                else f"{n} = {v:.3g}" for n, v in gem.items())
                    + (f", Verlust-Maßstab {skala * 60:.4f} /h je Außenwand" if skala else "")
                    + (f", Heizkörper-Maßstab {skala_hk:.3g}" if skala_hk else "")
                    + (f", gemeinsame Abkühlzeit {tau_gem:.1f} min" if tau_gem else ""))
            if bestes is None or ziel > bestes[0]:
                bestes = (ziel, werte, gem, skala, skala_hk, tau_gem)
            if ziel - ziel_alt < 0.5:
                break
            ziel_alt = ziel
            if geb and not skala_fest:
                skala = prior.skala_aus_raeumen(strukturen, werte, geb)
            skala_hk, tau_gem = hk_werte()
        _ziel, werte, gem, skala, skala_hk, tau_gem = bestes
        auftraege = [(k, strukturen[k], werte[k], fest[k] | gem_fuer(k, gem, gemeinsam),
                      train_iso, zusatz[k], skala, True, False, grenzen, skala_hk, tau_gem,
                      tot.get(k, "")) for k in raeume]
        res = {r["k"]: r for r in verteile(_w_map, auftraege, kerne, lambda s: None)}
        return {"fits": {k: res[k]["fit"] for k in raeume}, "gemeinsam": gem, "skala": skala,
                "skala_hk": skala_hk, "tau_hk_gem": tau_gem,
                "gemeinsam_raeume": gemeinsam,
                "log_prior": {k: res[k]["log_prior"] for k in raeume},
                "priors": {k: res[k]["priors"] for k in raeume},
                "log_prior_gemeinsam": (-prior.strafe_gemeinsam(gem)
                                        - prior.strafe_tau_gemeinsam(tau_gem)),
                "ziel": (sum(res[k]["fit"]["ll"] + res[k]["log_prior"] for k in raeume)
                         - prior.strafe_gemeinsam(gem) - prior.strafe_tau_gemeinsam(tau_gem))}


# ---------------------------------------------------------------- mehrere Startpunkte


def lhs_punkte(struktur: str, zusatz: tuple, fest: dict, k: str, n: int, seed: int
               ) -> list[dict[str, float]]:
    """n Startwerte als Latin Hypercube über den plausiblen Bereich (die engen Grenzen der
    Parameterliste, logarithmisch wo dort so festgelegt)."""
    from .schaetzung import raum_fest

    fest = raum_fest(k) | fest
    frei = [x for x in (*rm.STRUKTUREN[struktur].parameter, *zusatz) if x not in fest]
    info = {p.name: p for p in rm.PARAMETER}
    proben = qmc.LatinHypercube(d=len(frei), seed=seed).random(n)
    punkte = []
    for zeile in proben:
        w = {}
        for name, z in zip(frei, zeile, strict=True):
            p = info[name]
            w[name] = float(np.exp(np.log(p.lo) + z * (np.log(p.hi) - np.log(p.lo)))
                            if p.log else p.lo + z * (p.hi - p.lo))
        punkte.append(w)
    return punkte


def lhs_starts(raeume: list[str], strukturen: dict[str, str], basis: dict[str, dict],
               zusatz: dict[str, tuple], fest: dict[str, dict], train: Zeitraum,
               skala: float | None, n: int = 20, kerne: int = 4, ausgabe=print) -> dict:
    """Je Raum n Schätzungen von Latin-Hypercube-Startpunkten aus (gemeinsame Werte fest).
    Rückgabe je Raum: Liste mit log L, log Prior und Werten je Start."""
    train_iso = (train[0].isoformat(), train[1].isoformat())
    auftraege = []
    for i, k in enumerate(raeume):
        for pkt in lhs_punkte(strukturen[k], zusatz[k], fest[k], k, n, seed=100 + i):
            auftraege.append((k, strukturen[k], basis[k] | pkt, fest[k], train_iso, zusatz[k],
                              skala, False, True))
    res = verteile(_w_map, auftraege, kerne, lambda s: None)
    erg: dict[str, list] = {k: [] for k in raeume}
    for r in res:
        erg[r["k"]].append({"ll": r["fit"]["ll"], "log_prior": r["log_prior"],
                            "werte": r["fit"]["werte"], "frei": r["fit"]["frei"],
                            "am_rand": r["fit"]["am_rand"]})
    for k in raeume:
        beste = max(x["ll"] + x["log_prior"] for x in erg[k])
        ausgabe(f"  {k}: {n} Starts, bestes Ziel {beste:.1f}, davon "
                f"{sum(1 for x in erg[k] if beste - x['ll'] - x['log_prior'] < 1.0)} innerhalb 1,0")
    return erg


def lhs_streuung(starts: list[dict], schwelle: float = 1.0) -> dict:
    """Auswertung der Starts eines Raums: wie viele erreichen (bis auf `schwelle`) das beste
    Ziel, und wie weit streuen deren Parameter (Verhältnis größter/kleinster Wert bzw.
    Spanne bei Größen, die 0 sein können)."""
    ziel = np.array([x["ll"] + x["log_prior"] for x in starts])
    gut = [x for x, z in zip(starts, ziel, strict=True) if ziel.max() - z < schwelle]
    info = {p.name: p for p in rm.PARAMETER}
    streu = {}
    for name in starts[0]["frei"]:
        w = np.array([x["werte"][name] for x in gut])
        if info[name].log:
            streu[name] = {"min": float(w.min()), "max": float(w.max()),
                           "faktor": float(w.max() / max(w.min(), 1e-300))}
        else:
            lo, hi = info[name].lo, info[name].hi
            streu[name] = {"min": float(w.min()), "max": float(w.max()),
                           "anteil": float((w.max() - w.min()) / (hi - lo))}
    return {"n": len(starts), "n_gut": len(gut), "bestes": float(ziel.max()),
            "abstand": sorted(float(ziel.max() - z) for z in ziel), "streuung": streu}

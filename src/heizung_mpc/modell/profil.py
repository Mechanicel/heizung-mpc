"""Profil-Likelihood (Brastein et al. 2020): Identifizierbarkeit der Parameter.

Ein Parameter wird auf einem Raster festgehalten, alle anderen werden neu optimiert (die
Hausheizung a(t) bleibt gemeinsam und fest). Δ(θ) = 2·(log L_max − log L(θ)); Δ > 3,84
liegt außerhalb des 95-%-Konfidenzintervalls. Einteilung:
  identifizierbar                 beide Seiten steigen über 3,84
  praktisch nicht identifizierbar nur eine Seite steigt (einseitig offen)
  strukturell nicht identifizierbar  Profil flach (weder links noch rechts über 3,84)
"""

from __future__ import annotations

import math

import numpy as np

from . import raummodell as rm
from .raumdaten import TRAIN, RaumDaten, Zeitraum
from .schaetzung import FitErgebnis, raum_fest, schaetze

SCHWELLE = 3.84  # χ²(1), 95 %
PUNKTE = 7
PARAM_PROFIL = ("tau_la", "k_steig", "g_sonne", "gamma", "u0", "totzeit", "r_h", "tau_lw",
                "r_w")
# Luftkapazität: im Modell ist die Luft die Bezugsgröße (Kapazität 1); r_h = Heizkörper/Luft
# ist der nächste Ersatz. Die Wand-Zeitkonstante = tau_lw · r_w wird zusätzlich als abgeleitete
# Größe profiliert (Nebenbedingung per Strafterm).
ABGELEITET = ("verlust_tag", "tau_wand")
PARAM_INFO = {p.name: p for p in rm.PARAMETER}


def gitter(name: str, ml: float, n: int = PUNKTE) -> list[float]:
    """Rasterpunkte über den erlaubten Bereich (log-Parameter: ±Faktor 4 um den Schätzwert,
    sonst der ganze Bereich); der Schätzwert gehört immer dazu."""
    p = PARAM_INFO[name]
    if p.log:
        pts = ml * 4.0 ** np.linspace(-1, 1, n)
        pts = np.clip(pts, p.lo, p.hi)
    else:
        pts = np.linspace(p.lo, p.hi, n)
    return sorted({float(x) for x in pts} | {float(ml)})


def klassifiziere(werte: list[float], delta: list[float], ml: float) -> dict:
    """Einteilung nach der Profilkurve; `rand` = Schätzwert liegt an einem Ende des Rasters."""
    links = [d for w, d in zip(werte, delta, strict=True) if w < ml]
    rechts = [d for w, d in zip(werte, delta, strict=True) if w > ml]
    ueber_l = any(d > SCHWELLE for d in links)
    ueber_r = any(d > SCHWELLE for d in rechts)
    rand = (not links) or (not rechts)
    if (ueber_l or not links) and (ueber_r or not rechts) and (ueber_l or ueber_r):
        klasse = "identifizierbar" if not rand else "einseitig begrenzt (Schätzwert am Rand)"
        if rand:
            klasse = "praktisch nicht identifizierbar (einseitig offen, am Rand)" \
                if not (ueber_l or ueber_r) else klasse
    elif ueber_l or ueber_r:
        klasse = "praktisch nicht identifizierbar (einseitig offen)"
    else:
        klasse = "strukturell nicht identifizierbar (flach)"
    return {"klasse": klasse, "links_ueber": ueber_l, "rechts_ueber": ueber_r, "rand": rand}


def _fest_basis(werte: dict, kuerzel: str) -> dict:
    return {n: werte[n] for n in rm.HAUSHEIZUNG if n in werte} | raum_fest(kuerzel)


def _fit(d: RaumDaten, struktur: str, werte: dict, fest: dict, zusatz: tuple,
         train: Zeitraum, strafe=None) -> FitErgebnis:
    return schaetze(d, struktur, start=werte | fest, fest=fest, hesse=False, powell=False,
                    train=train, zusatz=zusatz, ausgabe=lambda s: None, strafe=strafe,
                    polieren=False)


def profile_raum(d: RaumDaten, struktur: str, werte: dict, zusatz: tuple,
                 train: Zeitraum = TRAIN, ausgabe=print) -> dict:
    """Profile aller Parameter, die in diesem Raum in der Struktur frei sind, dazu die
    abgeleiteten Größen und (WZ/AZ) das 2D-Profil Verlust × Steigleitung."""
    from ..modelltabelle import abgeleitet  # Berechnung der abgeleiteten Größen

    basis = _fest_basis(werte, d.kuerzel)
    ref = _fit(d, struktur, werte, basis, zusatz, train)
    ll_ref = ref.ll
    w_ref = ref.werte
    ausgabe(f"  {d.kuerzel}: Referenz log L = {ll_ref:.1f}")
    erg: dict = {"ll_ref": ll_ref, "werte_ref": w_ref, "parameter": {}, "abgeleitet": {}}
    frei = set(ref.frei)
    for name in PARAM_PROFIL:
        if name not in frei and name not in basis:
            continue
        if name in basis:  # fest (z. B. k_steig in SZ/KU): nicht profilierbar
            continue
        pts = gitter(name, w_ref[name])
        deltas, lls = [], []
        for v in pts:
            e = _fit(d, struktur, w_ref, basis | {name: v}, zusatz, train)
            lls.append(e.ll)
            deltas.append(max(0.0, 2 * (ll_ref - e.ll)) if v != w_ref[name] else 0.0)
        erg["parameter"][name] = {"gitter": pts, "delta": deltas, "ll": lls, "ml": w_ref[name],
                                  **klassifiziere(pts, deltas, w_ref[name])}
        ausgabe(f"    {name}: {erg['parameter'][name]['klasse']}")
    for g in ABGELEITET:
        g0 = abgeleitet(struktur, w_ref).get(g)
        if g0 is None or not math.isfinite(g0):
            continue
        faktoren = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0]
        pts = [g0 * f for f in faktoren]
        deltas = []
        for f, ziel in zip(faktoren, pts, strict=True):
            if f == 1.0:
                deltas.append(0.0)
                continue
            sk = max(abs(ziel) * 0.02, 1e-3)

            def strafe(w: dict, ziel=ziel, sk=sk, g=g) -> float:
                return ((abgeleitet(struktur, w).get(g, ziel) - ziel) / sk) ** 2 * 5.0

            e = _fit(d, struktur, w_ref, basis, zusatz, train, strafe=strafe)
            deltas.append(max(0.0, 2 * (ll_ref - e.ll)))
        erg["abgeleitet"][g] = {"gitter": pts, "delta": deltas, "ml": g0,
                                **klassifiziere(pts, deltas, g0)}
        ausgabe(f"    {g}: {erg['abgeleitet'][g]['klasse']}")
    if "u0" not in frei:
        # Totbereich des Ventils: nicht Teil des Modells. Eigenes Profil gegen ein Modell,
        # in dem er frei mitgeschätzt wird (zeigt, ob die Daten einen Totbereich verlangen).
        ref_u = _fit(d, struktur, w_ref | {"u0": 0.05}, basis, (*zusatz, "u0"), train)
        pts = sorted({*np.linspace(0.0, 0.4, 9).round(3).tolist(), float(ref_u.werte["u0"])})
        deltas = []
        for v in pts:
            e = _fit(d, struktur, ref_u.werte, basis | {"u0": v}, zusatz, train)
            deltas.append(max(0.0, 2 * (ref_u.ll - e.ll)))
        erg["parameter"]["u0"] = {"gitter": pts, "delta": deltas, "ml": float(ref_u.werte["u0"]),
                                  "nicht_im_modell": True,
                                  **klassifiziere(pts, deltas, float(ref_u.werte["u0"]))}
        ausgabe(f"    u0 (nicht im Modell): {erg['parameter']['u0']['klasse']}")
    if "k_steig" in frei and "tau_la" in frei:
        a_pts = gitter("tau_la", w_ref["tau_la"], 5)
        b_pts = gitter("k_steig", w_ref["k_steig"], 5)
        feld = []
        for a in a_pts:
            zeile = []
            for b in b_pts:
                e = _fit(d, struktur, w_ref, basis | {"tau_la": a, "k_steig": b}, zusatz, train)
                zeile.append(max(0.0, 2 * (ll_ref - e.ll)))
            feld.append(zeile)
        erg["2d_verlust_steig"] = {"tau_la": a_pts, "k_steig": b_pts, "delta": feld}
    return erg

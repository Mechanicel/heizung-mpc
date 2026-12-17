"""Rezept eines Raummodells und sein Training.

Ein Rezept legt fest, was geschätzt wird: Struktur, Zusatzparameter, Startwerte, was fest
bleibt und ob mit Priors gerechnet wird. `trainiere_rezept` schätzt daraus die Parameter auf
einem Trainingszeitraum. Dieselbe Funktion nutzen das tägliche Nachtraining
(`aktive_modelle`), der Walk-Forward-Test und die Prüfungen im Labor – so wird überall
dasselbe Modell auf dieselbe Weise trainiert.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..entitaeten import RAUM_BEGINN
from . import prior
from . import raummodell as rm
from .mehrschritt import kalibriere, mehrschritt_fit
from .raumdaten import TRAIN
from .schaetzung import Modell, schaetze

BEGINN = TRAIN[0]  # ab hier wird trainiert


def beginn(kuerzel: str) -> pd.Timestamp:
    """Trainingsbeginn eines Raums: `BEGINN`, für später dazugekommene Räume ihr eigener."""
    return max(BEGINN, pd.Timestamp(RAUM_BEGINN.get(kuerzel, BEGINN)))


# gemeinsame Größen der Hausheizung: kommen fest aus den Startwerten des Rezepts
GEMEINSAM = (*rm.HAUSHEIZUNG, *rm.TAGESGANG)


@dataclass
class Rezept:
    name: str
    struktur: str
    zusatz: tuple[str, ...]
    start: dict[str, float]
    nachtraining_fest: tuple[str, ...]
    modell_id: int
    # Totbereich je Kalibrier-Abschnitt: "" = wie im Rezept (ein Wert je Raum oder keiner),
    # "b" = Raumwert + Abweichung je Abschnitt mit Normal-Prior (Teil-Pooling)
    totbereich: str = ""
    # Schätzung mit Priors und weiten Grenzen (MAP, siehe modell/prior.py); der gemeinsame
    # Maßstab des Verlust-Priors steht als `prior_skala_verlust` in den Startwerten
    prior: bool = False
    # weitere gemeinsame Größen, die wie das Hausheizprofil fest aus den Startwerten kommen
    # (z. B. gemeinsamer Sonnenfaktor, gemeinsame Steigleitung)
    fest: tuple[str, ...] = ()
    # Nachtraining auf die Mehrschritt-Vorhersage: Horizonte in Minuten; leer = keines
    nachtraining: tuple[int, ...] = (30, 60)
    # einzelne weite Grenzen ersetzen (nur mit `prior`), z. B. Rauschgrenzen: Name → [lo, hi]
    grenzen: dict | None = None
    # Störprofil (PLAN.md „Störprofil“): "" = keines, "alle" = eine Kurve für alle Tage,
    # "getrennt" = Werktag und Wochenende, "haus" = eine Kurve aus dem Median der Tage;
    # gelernt nach der Schätzung aus den Trainingstagen
    stoerprofil: str = ""


def mit_stoerprofil(d, r: Rezept, werte: dict[str, float],
                    train: tuple[pd.Timestamp, pd.Timestamp]) -> dict[str, float]:
    """Die geschätzten Werte um das Störprofil des Rezepts ergänzen (ohne Profil: unverändert).
    Die Größen des Modells bleiben, wie sie ohne Profil geschätzt wurden."""
    if not r.stoerprofil:
        return werte
    from . import stoergroesse as sg

    if r.stoerprofil not in rm.STOERPROFIL_GRUPPEN:
        raise ValueError(f"Unbekannte Art des Störprofils: {r.stoerprofil}")
    profil = sg.lerne_profil(d, Modell(rm.STRUKTUREN[r.struktur], werte), train,
                             art=r.stoerprofil)
    return werte | profil


def prior_tau_hk(start: dict[str, float]) -> dict:
    """Abweichender Prior für die Abkühlzeit des Heizkörpers aus den Startwerten eines
    Rezepts (Versuche im Labor): `prior_tau_hk_von`/`prior_tau_hk_bis` in Minuten oder
    `prior_tau_hk_frei` = 1. Ohne diese Einträge gilt der übliche Prior."""
    von, bis = start.get("prior_tau_hk_von"), start.get("prior_tau_hk_bis")
    return {"tau_hk_bereich": (float(von), float(bis)) if von and bis else None,
            "tau_hk_frei": start.get("prior_tau_hk_frei", 0.0) > 0.5}


def trainiere_rezept(d, r: Rezept, train: tuple[pd.Timestamp, pd.Timestamp]
                     ) -> tuple[dict[str, float], dict[str, float], dict]:
    """Parameter eines Rezepts auf `train` schätzen: Maximum-Likelihood (gemeinsame Parameter
    der Hausheizung fest), dann Nachtraining auf die 30/60-min-Vorhersage, dann Kalibrierung
    der Intervalle. Rückgabe: (Endwerte, ML-Werte, Kalibrierfaktoren)."""
    if r.prior:
        return _trainiere_map(d, r, train)
    gem = {n: r.start[n] for n in (*GEMEINSAM, *r.fest) if n in r.start}
    still = lambda s: None
    start, zusatz, fest_nach, strafe = dict(r.start), tuple(r.zusatz), r.nachtraining_fest, None
    if r.totbereich and d.abschnitt is not None:
        # Abschnitte, in denen das Ventil im Training offen war, bekommen eine Abweichung
        offen = d.maske(*train) & (d.u > 0) & d.fit_ok
        neu = [f"u0_d{j}" for j in np.unique(d.abschnitt[offen]) if j < rm.MAX_ABSCHNITTE]
        start |= {n: 0.0 for n in neu} | {"u0": max(start.get("u0", 0.0), 0.05)}
        zusatz = tuple(dict.fromkeys((*zusatz, "u0", *neu)))
        fest_nach = (*fest_nach, *neu)  # im Nachtraining fest (dort gibt es keinen Prior)
        strafe = rm.prior_totbereich
    fit = schaetze(d, r.struktur, start=start, fest=gem, hesse=False, powell=False,
                   train=train, zusatz=zusatz, ausgabe=still, strafe=strafe)
    werte = fit.werte
    if r.nachtraining:
        werte, _ = mehrschritt_fit(d, r.struktur, fit.werte, (*gem, *fest_nach), train,
                                   zusatz, ausgabe=still, horizonte=np.array(r.nachtraining))
    werte = mit_stoerprofil(d, r, werte, train)
    c = kalibriere(Modell(rm.STRUKTUREN[r.struktur], werte), d, train)
    return werte, fit.werte, c


def _trainiere_map(d, r: Rezept, train: tuple[pd.Timestamp, pd.Timestamp]
                   ) -> tuple[dict[str, float], dict[str, float], dict]:
    """Wie `trainiere_rezept`, aber mit Priors und weiten Grenzen (MAP). Die Priors gelten
    auch im Nachtraining (dort als Zusatz zur Fehlerquadratsumme)."""
    with rm.weite_grenzen(r.grenzen):
        geb = prior.gebaeude().get(d.kuerzel)
        fest = {n: r.start[n] for n in (*GEMEINSAM, *r.fest) if n in r.start}
        fest |= prior.raum_fest_aus_gebaeude(geb)
        # Totbereich je Kalibrier-Abschnitt ("b") bzw. mit Prior um 0 ("0")
        start, zusatz, neu, st_tot = prior.totbereich_zusatz(
            r.totbereich, d, train, dict(r.start), tuple(r.zusatz),
            r.start.get("prior_sd_u0_abschnitt"))
        # Maßstäbe der Priors stehen wie der Verlust-Maßstab in den Startwerten (aus der
        # gemeinsamen MAP-Schätzung aller Räume); fehlen sie, gelten die Priors aus Schritt 1
        st_raum = prior.strafe(r.struktur, [p for p in prior.priors_raum(
            r.struktur, geb, r.start.get("prior_skala_verlust"), zusatz,
            skala_hk=r.start.get("prior_skala_hk"), tau_hk_gem=r.start.get("prior_tau_hk_gem"),
            gamma_gem=r.start.get("prior_gamma_gem"), **prior_tau_hk(r.start))
            if p.groesse not in fest])
        st = st_raum if st_tot is None else (lambda w: st_raum(w) + st_tot(w))
        still = lambda s: None
        fit = schaetze(d, r.struktur, start=start | fest, fest=fest, hesse=False,
                       powell=False, train=train, zusatz=zusatz, ausgabe=still, strafe=st)
        werte = fit.werte
        if r.nachtraining:
            # die Abweichungen je Abschnitt bleiben im Nachtraining fest (wie ohne Priors)
            werte, _ = mehrschritt_fit(d, r.struktur, fit.werte,
                                       (*fest, *r.nachtraining_fest, *neu), train, zusatz,
                                       ausgabe=still, horizonte=np.array(r.nachtraining),
                                       strafe=st)
        werte = mit_stoerprofil(d, r, werte, train)
        c = kalibriere(Modell(rm.STRUKTUREN[r.struktur], werte), d, train)
        return werte, fit.werte, c

"""Verluste aus den Nächten (Stufe N) und die faire Prüfung „simulierte gegen gemessene
Nachtabkühlung“.

In der Nachtpause der Hausheizung (ab etwa 00:30 bis zum Pausenende) heizt niemand: kein
Ventil, keine Sonne, keine Steigleitung (die Hausheizung steht), keine Nachbarwärme. Der
Raum kühlt nur über Verluste aus. Dort lassen sich Verlust Luft → außen (`tau_la`), Wandkopplung
und Wandverlust → außen (`tau_wa`) am saubersten schätzen. Vor 00:30 sind die Heizkörper noch
warm und die Luft gleicht sich mit den Wänden aus.

Die Likelihood zählt nur die Messungen der Nachtfenster; der Filter läuft über alle Tage
(so ist der Zustand um 00:30 bekannt).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import raummodell as rm
from .raumdaten import TRAIN, RaumDaten, Zeitraum
from .schaetzung import FitErgebnis, Modell, lr_p, schaetze

NACHT_START = 30  # 00:30, Minuten seit Mitternacht
NACHT_ENDE = 190  # 03:10, kurz vor dem geschätzten Pausenende (≈ 03:12)
SIGNIFIKANZ = 0.01
TAU_HK_NACHT = 30.0  # Heizkörper in der Nacht nicht beobachtbar: Abkühlzeit physikalisch fest

# Heizen, Sonne, Steigleitung und Nachbarwärme sind in diesen Fenstern null bzw. unbestimmt
FEST_NACHT = ({"k_steig": 0.0, "g_sonne": 0.0, "gamma": 1.0, "tau_hk": TAU_HK_NACHT}
              | {n: p.start for p in rm.PARAMETER for n in [p.name]
                 if n in rm.HAUSHEIZUNG or n == "tau_lade"})
STRUKTUREN_NACHT = ("LH", "LHW", "LHW+")


def nacht_nummer(index: pd.DatetimeIndex) -> np.ndarray:
    """Nummer der Nacht (23:00 bis 04:00 gehört zum Kalendertag davor, +12 h verschoben)."""
    return np.asarray((index - pd.Timedelta(hours=12)).normalize().asi8)


def nachtmaske(d: RaumDaten, start: int = NACHT_START, ende: int = NACHT_ENDE) -> np.ndarray:
    """Minuten der Nachtfenster [start, ende) mit gültigen Daten, in Nächten, in denen von
    22:00 bis zum Fensterende das Ventil nie offen war."""
    mt = d.minute_tag
    im_fenster = (mt >= start) & (mt < ende)
    nacht = (mt >= 23 * 60) | (mt < ende)
    nr = nacht_nummer(d.index)
    offen = pd.Series((d.u > 0) & nacht).groupby(nr).transform("max").to_numpy(bool)
    return im_fenster & d.fit_ok & ~offen


def nacht_fit(d: RaumDaten, train: Zeitraum = TRAIN, start: int = NACHT_START,
              ende: int = NACHT_ENDE, ausgabe=print) -> dict:
    """LH → LHW → LHW+ nur auf den Nachtfenstern, ein Schritt zählt bei signifikantem LR-Test.
    Rückgabe: Ergebnisse, Tests, gewählte Struktur, `verluste` (feste Werte für die späteren
    Stufen: tau_la, und tau_wa mit Schalter wandverlust, wenn LHW+ gewählt wurde)."""
    def auswahl(x: RaumDaten) -> np.ndarray:
        return nachtmaske(x, start, ende)

    ergebnisse: list[FitErgebnis] = []
    tests = []
    gewaehlt = STRUKTUREN_NACHT[0]
    weiter = True
    st: dict[str, float] = {}
    for i, name in enumerate(STRUKTUREN_NACHT):
        e = schaetze(d, name, start=st, fest=FEST_NACHT, powell=i == 0, train=train,
                     ausgabe=ausgabe, auswahl=auswahl)
        if ergebnisse:
            t = lr_p(ergebnisse[-1].ll, e.ll, e.n_param - ergebnisse[-1].n_param)
            t |= {"klein": ergebnisse[-1].struktur, "gross": name}
            tests.append(t)
            ausgabe(f"    LR-Test {t['klein']} → {name}: 2ΔlogL = {t['lr']:.1f}, "
                    f"df = {t['df']}, p = {t['p']:.2g}")
            if weiter and t["p"] < SIGNIFIKANZ:
                gewaehlt = name
            else:
                weiter = False
        ergebnisse.append(e)
        st = e.werte
    gew = next(e for e in ergebnisse if e.struktur == gewaehlt)
    verluste = {"tau_la": gew.werte["tau_la"]}
    if gewaehlt == "LHW+":
        verluste |= {"tau_wa": gew.werte["tau_wa"], "wandverlust": 1.0}
    return {"ergebnisse": [e.als_dict() for e in ergebnisse], "tests": tests,
            "gewaehlt": gewaehlt, "verluste": verluste,
            "n_naechte": len(np.unique(nacht_nummer(d.index[auswahl(d)]))),
            "start": start, "ende": ende}


def abkuehlung_pruefung(d: RaumDaten, modell: Modell, start: int = NACHT_START,
                        ende: int = NACHT_ENDE, train: Zeitraum = TRAIN) -> pd.DataFrame:
    """Faire Prüfgröße: freie Simulation über die Nachtfenster ohne weitere Messungen,
    Start im gefilterten Zustand um `start`. Je Nacht: simulierte gegen gemessene
    Abkühlrate (K/h). Gemessen = Änderung des (gehaltenen) Fühlerwerts, Fehler ≈ ±0,1 K/Dauer."""
    maske = nachtmaske(d, start, ende)
    mt = d.minute_tag
    nr = nacht_nummer(d.index)
    zeilen = []
    (_ll, _n, xs, _ps, _i, _s), _a = modell.lauf(d, np.zeros(len(d.u), bool), True)
    ia = modell.struktur.luft
    dauer = ende - start
    for n in np.unique(nr[maske]):
        pos = np.flatnonzero((nr == n) & maske)
        if len(pos) < dauer - 5:
            continue  # Fenster unvollständig (Lüften, Lücken)
        i0 = pos[np.flatnonzero(mt[pos] == start)]
        if len(i0) == 0:
            continue
        i0 = int(i0[0])
        i1 = i0 + dauer - 1
        mess = d.fuehler[i1] - d.fuehler[i0]
        mean, _ = modell.vorhersage(d, np.array([i0]), False, np.array([dauer - 1]))
        sim = float(np.ravel(mean)[0]) - float(xs[i0, ia])
        t = d.index[i0]
        zeilen.append({"nacht": t.date(), "gemessen_Kh": mess / (dauer / 60),
                       "simuliert_Kh": sim / (dauer / 60),
                       "training": bool(train[0] <= t < train[1])})
    return pd.DataFrame(zeilen)

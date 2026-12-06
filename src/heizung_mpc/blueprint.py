"""Vorhersage des heutigen Modells (Blueprint „Raumheizung (TRVZB)“) als Vergleich.

Nachbildung der Schätzung te zwischen Fühlermeldungen (vorausschauendes Halten):
- Bei jeder neuen Fühlermeldung (Änderung > 0,05 K): te = Fühler.
- Sonst je Minute: te ← te + k · (freigesetzte Restwärme R)/100 − L(te)/60,
  L(te) = max(v17 + vpg · (te − 17), 0,02) K/h, freigesetzt = max(R_vorher − R_jetzt, 0).
- Begrenzt auf [Fühler − 0,19 (bzw. Fühler, wenn das Ventil offen ist), Fühler + 0,19].

Vorhersage über h Minuten ab te(t) mit dem tatsächlichen Verlauf von R (die
Restwärme-Automation rechnet R aus den tatsächlichen Ventilbefehlen – also dieselben
Befehle wie beim neuen Modell), ohne Begrenzung.

v17/vpg je Raum stehen in privat/config/blueprint.toml (Blueprint-Eingaben).
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
from numba import njit

from .aufbereitung import KONFIG_ORDNER


def lade_verlust(kuerzel: str, datei: Path | None = None) -> tuple[float, float]:
    datei = datei or KONFIG_ORDNER / "blueprint.toml"
    if not datei.exists():
        return 0.0, 0.0
    d = tomllib.loads(datei.read_text(encoding="utf-8")).get(kuerzel, {})
    return float(d.get("verlust_17", 0.0)), float(d.get("verlust_pro_grad", 0.0))


@njit(cache=True)
def te_verlauf(fuehler, restwaerme, faktor, ventil, v17, vpg):
    n = fuehler.shape[0]
    te = np.full(n, np.nan)
    t = np.nan
    tm_alt = np.nan
    for i in range(n):
        tm = fuehler[i]
        if np.isnan(tm):
            t = np.nan
            tm_alt = np.nan
            continue
        if np.isnan(t) or abs(tm - tm_alt) > 0.05:
            t = tm
        else:
            rel = 0.0
            if i > 0 and not np.isnan(restwaerme[i - 1]) and not np.isnan(restwaerme[i]):
                rel = max(restwaerme[i - 1] - restwaerme[i], 0.0)
            k = 0.0 if np.isnan(faktor[i]) else faktor[i]
            lv = max(v17 + vpg * (t - 17.0), 0.02)
            t = t + k * rel / 100.0 - lv / 60.0
            lo = tm if (not np.isnan(ventil[i]) and ventil[i] > 0) else tm - 0.19
            t = min(max(t, lo), tm + 0.19)
        tm_alt = tm
        te[i] = t
    return te


@njit(cache=True)
def vorhersage(te, restwaerme, faktor, v17, vpg, starts, horizonte):
    nh = horizonte.shape[0]
    n = te.shape[0]
    erg = np.full((starts.shape[0], nh), np.nan)
    for j in range(starts.shape[0]):
        s0 = starts[j]
        t = te[s0]
        hi = 0
        for k in range(1, horizonte[nh - 1] + 1):
            i = s0 + k
            if i >= n:
                break
            rel = 0.0
            if not np.isnan(restwaerme[i - 1]) and not np.isnan(restwaerme[i]):
                rel = max(restwaerme[i - 1] - restwaerme[i], 0.0)
            f = 0.0 if np.isnan(faktor[i]) else faktor[i]
            t = t + f * rel / 100.0 - max(v17 + vpg * (t - 17.0), 0.02) / 60.0
            if k == horizonte[hi]:
                erg[j, hi] = t
                hi += 1
                if hi >= nh:
                    break
    return erg

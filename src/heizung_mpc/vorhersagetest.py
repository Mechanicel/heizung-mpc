"""Vorhersagetest: neues Modell gegen „bleibt wie jetzt“ und das heutige Blueprint-Modell.

Gleiche Startzeitpunkte (alle 10 min, ganzer Vorhersageweg im Fit), gleiche Ventilbefehle.
Getrennt nach Situation:
- Puls: das Thermostat heizt zwischen 30 min vor dem Start und dem Ziel
- morgens: Start zwischen 03:30 und 09:00 (Anlauf der Hausheizung, Morgenprogramm)
- nach Lüften: Fenster offen, Lüften vermutet oder Thermostat aus in der Stunde vor dem Start
- Änderung = Puls oder morgens oder nach Lüften; ruhig = keins davon

Erfolgskriterien (60 min): ≥ 80 % innerhalb ±0,2 K; 95-%-Intervall trifft 90–97 % und ist
höchstens ±0,4 K breit; klar besser als „bleibt wie jetzt“ und Blueprint (MAE höchstens
80 % des besseren Vergleichs und ±0,2-Quote mindestens 10 Prozentpunkte höher).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import blueprint as bp
from .mehrschritt import HORIZONTE, startpunkte, vorhersage
from .schaetzung import VAR_STUFE, Modell, RaumDaten

KATEGORIEN = ("alle", "ruhig", "Änderung", "Puls", "morgens", "nach Lüften")


def situationen(d: RaumDaten, starts: np.ndarray) -> pd.DataFrame:
    df = d.df
    lueft = (df["fenster_offen"].fillna(False).to_numpy(dtype=bool)
             | df["lueften_vermutet"].to_numpy(dtype=bool)
             | df["thermostat_aus"].fillna(False).to_numpy(dtype=bool))
    stunde = (d.index.hour + d.index.minute / 60).to_numpy()
    puls = np.array([(d.u[max(s - 30, 0): s + 61] > 0).any() for s in starts])
    nach = np.array([lueft[max(s - 60, 0): s + 1].any() for s in starts])
    morgens = (stunde[starts] >= 3.5) & (stunde[starts] < 9.0)
    aend = puls | nach | morgens
    return pd.DataFrame({"Puls": puls, "morgens": morgens, "nach Lüften": nach,
                         "Änderung": aend, "ruhig": ~aend, "alle": True})


def vergleich(d: RaumDaten, m: Modell, c: list[float], von: pd.Timestamp, bis: pd.Timestamp,
              satz: str) -> pd.DataFrame:
    """Eine Zeile je Start mit Ziel, Modell (Mittel, 95-%-Halbbreite), Persistenz, Blueprint."""
    st = startpunkte(d, von, bis, schritt=10)
    if len(st) == 0:
        return pd.DataFrame()
    mu, var = vorhersage(m, d, st, True)
    hw = np.sqrt(var + VAR_STUFE) * np.asarray(c)[None, :]
    v17, vpg = bp.lade_verlust(d.kuerzel)
    df = d.df
    te = bp.te_verlauf(d.fuehler, df["restwaerme"].to_numpy(float),
                       df["nachheiz_faktor"].to_numpy(float), df["ventil"].to_numpy(float),
                       v17, vpg)
    bpv = bp.vorhersage(te, df["restwaerme"].to_numpy(float),
                        df["nachheiz_faktor"].to_numpy(float), v17, vpg, st, HORIZONTE)
    erg = pd.DataFrame({"raum": d.kuerzel, "satz": satz, "start": d.index[st]})
    for k, h in enumerate(HORIZONTE):
        erg[f"y{h}"] = d.fuehler[st + h]
        erg[f"m{h}"] = mu[:, k]
        erg[f"hw{h}"] = hw[:, k]
        erg[f"bp{h}"] = bpv[:, k]
    erg["pers"] = d.fuehler[st]
    return pd.concat([erg, situationen(d, st).reset_index(drop=True)], axis=1)


def kennzahlen(t: pd.DataFrame, h: int = 60) -> dict[str, float]:
    if len(t) == 0:
        return {"n": 0}
    y = t[f"y{h}"]
    fm = (t[f"m{h}"] - y).abs()
    fp = (t["pers"] - y).abs()
    fb = (t[f"bp{h}"] - y).abs()
    eps = 1e-9
    z = {
        "n": len(t),
        "Modell ±0,2": float((fm <= 0.2 + eps).mean()),
        "Modell MAE": float(fm.mean()),
        "Intervall trifft": float((fm <= t[f"hw{h}"]).mean()),
        "Intervall ±": float(t[f"hw{h}"].mean()),
        "bleibt ±0,2": float((fp <= 0.2 + eps).mean()),
        "bleibt MAE": float(fp.mean()),
        "Blueprint ±0,2": float((fb <= 0.2 + eps).mean()),
        "Blueprint MAE": float(fb.mean()),
    }
    besser_mae = min(z["bleibt MAE"], z["Blueprint MAE"])
    besser_band = max(z["bleibt ±0,2"], z["Blueprint ±0,2"])
    z["Kriterien"] = " ".join([
        "✔" if z["Modell ±0,2"] >= 0.8 else "✘",
        "✔" if 0.90 <= z["Intervall trifft"] <= 0.97 else "✘",
        "✔" if z["Intervall ±"] <= 0.4 else "✘",
        "✔" if (z["Modell MAE"] <= 0.8 * besser_mae
                and z["Modell ±0,2"] >= besser_band + 0.10) else "✘",
    ])
    return z


def tabelle(alle: pd.DataFrame, saetze: list[str], h: int = 60) -> str:
    zeilen = []
    for satz in saetze:
        t = alle[alle["satz"] == satz] if satz != "alle Testtage" else alle[
            alle["satz"].str.startswith("Test")]
        for kat in KATEGORIEN:
            k = kennzahlen(t[t[kat]], h)
            if k["n"] == 0:
                continue
            zeilen.append({"Zeitraum": satz, "Situation": kat, **k})
    if not zeilen:
        return "(keine Daten)"
    df = pd.DataFrame(zeilen)
    for c in df.columns:
        if c in ("Modell ±0,2", "Intervall trifft", "bleibt ±0,2", "Blueprint ±0,2"):
            df[c] = df[c].map(lambda v: f"{v:.0%}")
        elif c in ("Modell MAE", "Intervall ±", "bleibt MAE", "Blueprint MAE"):
            df[c] = df[c].map(lambda v: f"{v:.2f}")
    return df.to_markdown(index=False)

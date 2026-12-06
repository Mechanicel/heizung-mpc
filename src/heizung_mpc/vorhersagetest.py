"""Vorhersagetest: neues Modell gegen „bleibt wie jetzt“ und das heutige Blueprint-Modell.

Gleiche Startzeitpunkte (alle 10 min), gleiche Ventilbefehle. Zwei Auswahlen:
- bekannte Eingänge: ganzer Vorhersageweg im Fit (kein Fenster/Kochen in der nächsten Stunde)
- realistisch: nur was zum Start bekannt ist (Fenster und Kochen danach zählen mit);
  ausgelassen werden nur technisch kaputte Zeiten
Getrennt nach Situation:
- Puls: das Thermostat heizt zwischen 30 min vor dem Start und dem Ziel
- morgens: Start zwischen 03:30 und 09:00 (Anlauf der Hausheizung, Morgenprogramm)
- nach Lüften: Fenster offen, Thermostat aus oder Abfall ≥ 0,6 K/10 min ohne Heizen in der
  Stunde vor dem Start (nur Werte bis zum Start)
- Änderung = Puls oder morgens oder nach Lüften; ruhig = keins davon

Erfolgskriterien (60 min): ≥ 80 % innerhalb ±0,2 K; 95-%-Intervall trifft 90–97 % und ist
höchstens ±0,4 K breit; klar besser als „bleibt wie jetzt“ und Blueprint (MAE höchstens
80 % des besseren Vergleichs und ±0,2-Quote mindestens 10 Prozentpunkte höher).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import blueprint as bp
from .mehrschritt import HORIZONTE, situationen, startpunkte, vorhersage
from .schaetzung import VAR_STUFE, Modell, RaumDaten

KATEGORIEN = ("alle", "ruhig", "Änderung", "Puls", "morgens", "nach Lüften")


def vergleich(d: RaumDaten, m: Modell, c: dict[str, list[float]], von: pd.Timestamp,
              bis: pd.Timestamp, satz: str, realistisch: bool = False) -> pd.DataFrame:
    """Eine Zeile je Start mit Ziel, Modell (Mittel, 95-%-Halbbreite), Persistenz, Blueprint.
    Die Halbbreite nutzt den Kalibrierfaktor der Situation (ruhig / mit Änderung)."""
    st = startpunkte(d, von, bis, schritt=10, realistisch=realistisch)
    if len(st) == 0:
        return pd.DataFrame()
    mu, var = vorhersage(m, d, st, True)
    sit = situationen(d, st)
    if isinstance(c, list):  # ältere Modelle: ein Faktor für alle Situationen
        c = {"ruhig": c, "Änderung": c}
    fak = np.where(sit["Änderung"].to_numpy()[:, None], np.asarray(c["Änderung"])[None, :],
                   np.asarray(c["ruhig"])[None, :])
    hw = np.sqrt(var + VAR_STUFE) * fak
    v17, vpg = bp.lade_verlust(d.kuerzel)
    df = d.df
    te = bp.te_verlauf(d.fuehler, df["restwaerme"].to_numpy(float),
                       df["nachheiz_faktor"].to_numpy(float), df["ventil"].to_numpy(float),
                       v17, vpg)
    bpv = bp.vorhersage(te, df["restwaerme"].to_numpy(float),
                        df["nachheiz_faktor"].to_numpy(float), v17, vpg, st, HORIZONTE)
    erg = pd.DataFrame({"raum": d.kuerzel, "satz": satz, "start": d.index[st],
                        "auswahl": "realistisch" if realistisch else "bekannte Eingänge"})
    for k, h in enumerate(HORIZONTE):
        erg[f"y{h}"] = d.fuehler[st + h]
        erg[f"m{h}"] = mu[:, k]
        erg[f"hw{h}"] = hw[:, k]
        erg[f"bp{h}"] = bpv[:, k]
    erg["pers"] = d.fuehler[st]
    return pd.concat([erg, sit.reset_index(drop=True)], axis=1)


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

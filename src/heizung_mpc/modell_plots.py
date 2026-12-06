"""Plots zum Raummodell: Testtage mit 60-min-Vorhersage und freiem Lauf, Gesamtverlauf."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .export import TZ
from .plots import NAMEN, _flaechen
from .schaetzung import RaumDaten


def plot_vorhersage_tag(d: RaumDaten, m, v: pd.DataFrame, von: pd.Timestamp, bis: pd.Timestamp,
                        datei: Path) -> None:
    """Ein Testtag: Fühler, Filter, 60-min-Vorhersagen (Modell mit kalibriertem
    95-%-Intervall, Blueprint) am Zielzeitpunkt, Ventil und Hausheizung."""
    mask = d.maske(von, bis)
    if not mask.any():
        return
    st = m.struktur
    (_ll, _n, xs, _ps, _i, _s), a_arr = m.lauf(d, np.zeros(len(d.u), bool), True)
    x = d.index[mask]
    df = d.df[mask]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(16, 8), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1]})
    fig.suptitle(f"{NAMEN[d.kuerzel]} ({d.kuerzel}) – Modell {st.name} – Testtag "
                 f"{von:%a %d.%m.} (nicht im Training)", fontsize=13)
    _flaechen(a1, x, ~df["fit_ok"], color="0.85", label="nicht im Fit")
    a1.step(x, d.fuehler[mask], where="post", color="k", lw=1.6, label="Fühler")
    a1.plot(x, xs[mask, st.luft], color="tab:blue", lw=0.8, alpha=0.7, label="Filter: Luft")
    if len(v):
        ziel = v["start"] + pd.Timedelta(minutes=60)
        drin = (v["m60"] - v["y60"]).abs() <= v["hw60"]
        for sel, farbe, text in ((drin, "tab:green", "Modell 60 min, Fühler im 95-%-Intervall"),
                                 (~drin, "red", "Modell 60 min, Fühler außerhalb")):
            a1.errorbar(ziel[sel], v["m60"][sel], yerr=v["hw60"][sel], fmt="o", ms=3, lw=0.7,
                        color=farbe, label=text)
        a1.scatter(ziel, v["bp60"], marker="x", s=14, color="0.45", label="Blueprint 60 min")
    a1.step(x, df["soll"].where(~df["thermostat_aus"].fillna(False)), where="post",
            color="tab:red", lw=0.8, alpha=0.6, label="Soll")
    w = pd.Series(d.fuehler[mask]).dropna()
    if len(w):
        a1.set_ylim(w.min() - 1.0, w.max() + 1.0)
    a1.set_ylabel("°C")
    a1.grid(alpha=0.3)
    a1.legend(loc="upper left", fontsize=7, ncol=3)
    a2.step(x, d.u[mask] * 100, where="post", color="tab:green", lw=1, label="Ventil bei Heizen %")
    a2.plot(x, a_arr[mask] * 100, color="0.3", lw=1, label="Hausheizung a(t) %")
    a2.set_ylim(-3, 130)
    a2.grid(alpha=0.3)
    a2.legend(loc="upper left", fontsize=7)
    a2.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 2), tz=TZ))
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=TZ))
    a2.set_xlim(von, bis)
    fig.tight_layout()
    datei.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(datei, dpi=110)
    plt.close(fig)

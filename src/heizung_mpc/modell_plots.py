"""Plots zum Raummodell: Testtage mit 60-min-Vorhersage und freiem Lauf, Gesamtverlauf."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import raummodell as rm
from .export import TZ
from .plots import NAMEN, _flaechen
from .schaetzung import HEUTE, TEST, TRAIN, Bewertung, RaumDaten


def plot_test(d: RaumDaten, b: Bewertung, datei: Path) -> None:
    m = d.maske(*TEST)
    x = d.index[m]
    df = d.df[m]
    st = rm.STRUKTUREN[b.struktur]
    ia = st.luft
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(16, 10), sharex=True,
                                     gridspec_kw={"height_ratios": [3, 1.4, 1.2]})
    fig.suptitle(f"{NAMEN[d.kuerzel]} ({d.kuerzel}) – Modell {b.struktur} ({st.text}) – "
                 "Testtage (nicht im Training)", fontsize=13)
    _flaechen(a1, x, ~df["fit_ok"], color="0.85", label="nicht im Fit / keine Messung")
    a1.step(x, d.fuehler[m], where="post", color="k", lw=1.6, label="Fühler")
    ta = b.xs[m, ia]
    sd = np.sqrt(b.ps[m, ia])
    a1.plot(x, ta, color="tab:blue", lw=1, label="Filter: Luft")
    a1.fill_between(x, ta - 2 * sd, ta + 2 * sd, color="tab:blue", alpha=0.15, lw=0)
    if "w" in st.zustaende:
        a1.plot(x, b.xs[m, st.zustaende.index("w")], color="tab:brown", lw=1,
                label="Filter: Wände")
    frei = b.freilauf[: m.sum(), ia]
    a1.plot(x[: len(frei)], frei, color="tab:purple", lw=1, ls="--",
            label="freier Lauf ab 04.12. 00:00 (ohne Messungen)")
    vh = b.vorhersage[b.vorhersage["satz"] == "test"] if len(b.vorhersage) else b.vorhersage
    if len(vh):
        fehler = (vh["vorhersage"] - vh["fuehler"]).abs()
        farbe = np.where(fehler <= 0.1, "tab:green", np.where(fehler <= 0.2, "orange", "red"))
        a1.scatter(vh["ziel"], vh["vorhersage"], s=10, c=farbe, zorder=5,
                   label="60-min-Vorhersage (grün ≤0,1 / orange ≤0,2 / rot >0,2 K)")
    a1.step(x, df["soll"].where(~df["thermostat_aus"].fillna(False)), where="post",
            color="tab:red", lw=0.8, alpha=0.6, label="Soll")
    w = pd.concat([pd.Series(d.fuehler[m]), pd.Series(ta)]).dropna()
    a1.set_ylim(w.min() - 1.0, w.max() + 1.0)
    a1.set_ylabel("°C")
    a1.grid(alpha=0.3)
    a1.legend(loc="upper left", fontsize=7, ncol=3)

    if "h" in st.zustaende:
        a2.plot(x, b.xs[m, st.zustaende.index("h")], color="tab:orange", lw=1,
                label="Filter: Heizkörper (Maßstab: Vorlauf 50 °C)")
    a2.set_ylabel("°C")
    a2.grid(alpha=0.3)
    a2.legend(loc="upper left", fontsize=7)

    a3.step(x, d.u[m] * 100, where="post", color="tab:green", lw=1, label="Ventil bei Heizen %")
    a3.plot(x, b.a_arr[m] * 100, color="0.3", lw=1, label="Hausheizung a(t) %")
    a3.plot(x, d.sonne[m] * 100, color="goldenrod", lw=1, label="Sonne ×100")
    a3.set_ylim(-3, 103)
    a3.grid(alpha=0.3)
    a3.legend(loc="upper left", fontsize=7, ncol=3)
    a3.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 3), tz=TZ))
    a3.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m %H:%M", tz=TZ))
    fig.tight_layout()
    datei.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(datei, dpi=110)
    plt.close(fig)


def plot_gesamt(d: RaumDaten, b: Bewertung, datei: Path) -> None:
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(18, 8), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1.2]})
    st = rm.STRUKTUREN[b.struktur]
    fig.suptitle(f"{NAMEN[d.kuerzel]} ({d.kuerzel}) – Modell {b.struktur} – Kalman-Filter "
                 "über alle Tage", fontsize=13)
    x = d.index
    _flaechen(a1, x, ~d.df["fit_ok"], color="0.88", label="nicht im Fit")
    a1.axvspan(*TRAIN, color="tab:green", alpha=0.04, label="Training")
    a1.axvspan(*TEST, color="tab:red", alpha=0.04, label="Test")
    a1.step(x, d.fuehler, where="post", color="k", lw=1.0, label="Fühler")
    a1.plot(x, b.xs[:, st.luft], color="tab:blue", lw=0.8, label="Filter: Luft")
    if "w" in st.zustaende:
        a1.plot(x, b.xs[:, st.zustaende.index("w")], color="tab:brown", lw=0.8,
                label="Filter: Wände")
    a1.set_ylabel("°C")
    a1.grid(alpha=0.3)
    a1.legend(loc="upper left", fontsize=7, ncol=5)
    mess = ~np.isnan(b.innov)
    a2.scatter(x[mess], b.innov[mess], s=3, color="tab:blue")
    a2.axhline(0, color="k", lw=0.5)
    a2.set_ylabel("Innovation K")
    a2.set_ylim(-0.8, 0.8)
    a2.grid(alpha=0.3)
    a2.xaxis.set_major_locator(mdates.DayLocator(tz=TZ))
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m", tz=TZ))
    fig.tight_layout()
    datei.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(datei, dpi=100)
    plt.close(fig)


def plot_heute(d: RaumDaten, b: Bewertung, datei: Path) -> None:
    """Heutiger Tag (nie gesehen): 60-min-Vorhersagen mit 95-%-Intervall und freier Lauf."""
    m = d.maske(*HEUTE)
    if not m.any():
        return
    x = d.index[m]
    df = d.df[m]
    rm.STRUKTUREN[b.struktur]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(15, 8), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1]})
    fig.suptitle(f"{NAMEN[d.kuerzel]} ({d.kuerzel}) – Modell {b.struktur} – heute "
                 f"{HEUTE[0]:%d.%m.} (nie gesehen)", fontsize=13)
    _flaechen(a1, x, ~df["fit_ok"], color="0.85", label="nicht im Fit")
    a1.step(x, d.fuehler[m], where="post", color="k", lw=1.6, label="Fühler")
    fh = b.freilauf_heute
    a1.plot(x[: len(fh)], fh[:, 0], color="tab:purple", lw=1.2, ls="--",
            label="freier Lauf ab 00:00 (nur Ventilbefehle, keine Messung)")
    a1.fill_between(x[: len(fh)], fh[:, 0] - fh[:, 1], fh[:, 0] + fh[:, 1], color="tab:purple",
                    alpha=0.12, lw=0, label="95-%-Band freier Lauf")
    vh = b.vorhersage[b.vorhersage["satz"] == "heute"] if len(b.vorhersage) else b.vorhersage
    if len(vh):
        drin = (vh["vorhersage"] - vh["fuehler"]).abs() <= vh["sd95"]
        for maske, farbe, text in ((drin, "tab:green", "60-min-Vorhersage, Fühler im 95-%-Intervall"),
                                   (~drin, "red", "60-min-Vorhersage, Fühler außerhalb")):
            t = vh[maske]
            a1.errorbar(t["ziel"], t["vorhersage"], yerr=t["sd95"], fmt="o", ms=3, lw=0.8,
                        color=farbe, label=text)
    a1.step(x, df["soll"].where(~df["thermostat_aus"].fillna(False)), where="post",
            color="tab:red", lw=0.8, alpha=0.6, label="Soll")
    w = pd.Series(d.fuehler[m]).dropna()
    a1.set_ylim(w.min() - 1.5, w.max() + 1.5)
    a1.set_ylabel("°C")
    a1.grid(alpha=0.3)
    a1.legend(loc="upper left", fontsize=7, ncol=2)
    a2.step(x, d.u[m] * 100, where="post", color="tab:green", lw=1, label="Ventil bei Heizen %")
    a2.plot(x, b.a_arr[m] * 100, color="0.3", lw=1, label="Hausheizung a(t) %")
    a2.set_ylim(-3, 103)
    a2.grid(alpha=0.3)
    a2.legend(loc="upper left", fontsize=7)
    a2.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 1), tz=TZ))
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=TZ))
    fig.tight_layout()
    datei.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(datei, dpi=110)
    plt.close(fig)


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

"""Übersichtsplot je Raum und Tag aus den aufbereiteten Daten.

Ablage: privat/data/plots/<KÜRZEL>/<YYYY-MM-DD>.png (nicht committen).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .entitaeten import RAEUME
from .export import TZ
from .konfig import lade_konfig

PLOT_ORDNER = lade_konfig().data_dir / "plots"
NAMEN = {"WZ": "Wohnzimmer", "SZ": "Schlafzimmer", "KU": "Küche", "AZ": "Arbeitszimmer"}


def _flaechen(ax, x: pd.DatetimeIndex, maske: np.ndarray, **kw) -> None:
    """Zusammenhängende True-Bereiche als senkrechte Bänder einfärben."""
    m = np.asarray(pd.Series(maske).fillna(False), dtype=bool)
    if not m.any():
        return
    d = np.diff(np.r_[0, m.astype(int), 0])
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True):
        ax.axvspan(x[a], x[min(b, len(x) - 1)], lw=0, **kw)
        kw.pop("label", None)


def plot_tag(df: pd.DataFrame, kuerzel: str, tag: pd.Timestamp, datei: Path) -> None:
    x = df.index
    fig, (a1, a2, a3) = plt.subplots(
        3, 1, figsize=(15, 9), sharex=True, gridspec_kw={"height_ratios": [3, 1.6, 1.2]}
    )
    fig.suptitle(f"{NAMEN[kuerzel]} ({kuerzel}) – {tag:%a %d.%m.%Y}", fontsize=13)

    # Hintergründe (in allen Feldern gleich)
    for ax in (a1, a2, a3):
        _flaechen(ax, x, df["hausheizung_pause_annahme"], color="0.92",
                  label="Hausheizung Pause (Annahme 23–4)")
        _flaechen(ax, x, df["ausschluss"], color="0.6", alpha=0.35, hatch="//",
                  label="Ausschluss")
    _flaechen(a1, x, df["fenster_offen"], color="tab:blue", alpha=0.3, label="Fenster offen")
    _flaechen(a1, x, df["nach_lueften"], color="tab:blue", alpha=0.1,
              label="nach Lüften 30 min (im Fit)")
    _flaechen(a1, x, df["lueften_vermutet"], color="tab:cyan", alpha=0.35,
              label="Lüften vermutet")
    _flaechen(a1, x, df["kochen"], color="tab:olive", alpha=0.25, label="Kochen")
    _flaechen(a1, x, df["thermostat_aus"], color="tab:red", alpha=0.12,
              label="Thermostat aus (Frostschutz 7 °C)")
    _flaechen(a1, x, ~df["fit_ok"], color="tab:red", alpha=0.7, ymin=0.97, ymax=1.0,
              label="nicht im Fit")

    # 1) Temperaturen
    a1.step(x, df["fuehler_korr"], where="post", color="k", lw=1.6, label="Fühler (korr.)")
    if (df["kalibrierung"] != 0).any():
        a1.step(x, df["fuehler"], where="post", color="0.4", lw=0.8, ls=":",
                label="Fühler gemeldet")
    a1.step(x, df["soll"], where="post", color="tab:red", lw=1.3, label="Soll")
    a1.step(x, df["extern"], where="post", color="tab:orange", lw=0.8, alpha=0.8,
            label="an TRV gesendet")
    a1.plot(x, df["fuehler"] + df["nachwaerme_erwartet"], color="tab:purple", lw=0.8, ls="--",
            label="Fühler + Nachwärme (heute)")
    soll_an = df["soll"].where(~df["thermostat_aus"].fillna(False))
    werte = pd.concat([df["fuehler_korr"], soll_an]).dropna()
    if len(werte):
        a1.set_ylim(werte.min() - 0.8, werte.max() + 0.8)
    a1.set_ylabel("°C")
    a1.grid(alpha=0.3)
    a1.legend(loc="upper left", fontsize=7, ncol=4)

    # 2) Ventil, Heizen, Restwärme
    _flaechen(a2, x, df["heizt"], color="tab:green", alpha=0.3, label="hvac_action = heating")
    a2.step(x, df["ventil"], where="post", color="tab:green", lw=1.2, label="Ventil %")
    a2.plot(x, df["restwaerme"], color="tab:purple", lw=1, label="Restwärme %")
    a2.set_ylim(-3, 103)
    a2.set_ylabel("%")
    a2.grid(alpha=0.3)
    a2.legend(loc="upper left", fontsize=7, ncol=3)

    # 3) Außen, Feuchte, Sonne
    a3.plot(x, df["aussen"], color="tab:cyan", lw=1.2, label="Außen °C")
    a3.set_ylabel("Außen °C")
    a3.grid(alpha=0.3)
    b3 = a3.twinx()
    b3.plot(x, df["feuchte"], color="tab:gray", lw=0.8, label="Feuchte %")
    b3.plot(x, df["sonne"] * 100, color="goldenrod", lw=1.0,
            label="Sonne: sin(Höhe)·(1−Bewölkung) ×100")
    b3.set_ylabel("%")
    h1, l1 = a3.get_legend_handles_labels()
    h2, l2 = b3.get_legend_handles_labels()
    a3.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7, ncol=3)

    a3.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 2), tz=TZ))
    a3.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=TZ))
    a3.set_xlim(tag, tag + pd.Timedelta(days=1))
    fig.tight_layout()
    datei.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(datei, dpi=110)
    plt.close(fig)


def erstelle_plots(eng=None, ausgabe=print) -> int:
    """Übersichtsplots je Raum und Tag aus dem Minutenraster der Datenbank."""
    from . import dbdaten
    from .db import engine

    eng = eng or engine()
    n = 0
    for k in RAEUME:
        df = dbdaten.lade_minuten(eng, k)
        if df.empty:
            continue
        for tag, teil in df.groupby(df.index.date):
            if teil["fuehler"].notna().sum() == 0:
                continue
            t0 = pd.Timestamp(tag).tz_localize(TZ)
            plot_tag(teil, k, t0, PLOT_ORDNER / k / f"{tag}.png")
            n += 1
    ausgabe(f"{n} Plots unter {PLOT_ORDNER}")
    return n

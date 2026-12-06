"""Plots (nur unter privat/data, nie committen).

- `plot_tag`: Übersicht je Raum und Tag aus dem Minutenraster
  → <daten_ordner>/plots/<KÜRZEL>/<YYYY-MM-DD>.png (Befehl `plots`)
- `plot_vorhersage_tag`: Testtag mit 60-min-Vorhersagen des Modells und des Blueprints
  → <daten_ordner>/modell/plots/ (beim Befehl `bewerten`)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .entitaeten import RAEUME, RAUMNAMEN
from .konfig import TZ, daten_ordner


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
    fig.suptitle(f"{RAUMNAMEN[kuerzel]} ({kuerzel}) – {tag:%a %d.%m.%Y}", fontsize=13)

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
    from .db import engine, rohwerte

    eng = eng or engine()
    ordner = daten_ordner() / "plots"
    n = 0
    for k in RAEUME:
        df = rohwerte.lade_minuten(eng, k)
        if df.empty:
            continue
        for tag, teil in df.groupby(df.index.date):
            if teil["fuehler"].notna().sum() == 0:
                continue
            t0 = pd.Timestamp(tag).tz_localize(TZ)
            plot_tag(teil, k, t0, ordner / k / f"{tag}.png")
            n += 1
    ausgabe(f"{n} Plots unter {ordner}")
    return n


def plot_vorhersage_tag(d, m, v: pd.DataFrame, von: pd.Timestamp, bis: pd.Timestamp,
                        datei: Path) -> None:
    """Ein Testtag: Fühler, Filter, 60-min-Vorhersagen (Modell mit kalibriertem
    95-%-Intervall, Blueprint) am Zielzeitpunkt, Ventil und Hausheizung.
    `d`: RaumDaten, `m`: Modell, `v`: Zeilen des Vorhersagetests für diesen Tag."""
    mask = d.maske(von, bis)
    if not mask.any():
        return
    st = m.struktur
    (_ll, _n, xs, _ps, _i, _s), a_arr = m.lauf(d, np.zeros(len(d.u), bool), True)
    x = d.index[mask]
    df = d.df[mask]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(16, 8), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1]})
    fig.suptitle(f"{RAUMNAMEN[d.kuerzel]} ({d.kuerzel}) – Modell {st.name} – Testtag "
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

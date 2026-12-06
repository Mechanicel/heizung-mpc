"""Plotly-Abbildungen für die Oberfläche (ohne NiceGUI, daher testbar)."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..entitaeten import RAUMNAMEN
from ..konfig import TZ

# Markierungen als Bänder im Temperaturfeld: (Spalte, Name, Farbe)
BAENDER = (
    ("fenster_offen", "Fenster offen", "rgba(31,119,180,0.30)"),
    ("nach_lueften", "nach Lüften (30 min)", "rgba(31,119,180,0.10)"),
    ("lueften_vermutet", "Lüften vermutet", "rgba(23,190,207,0.35)"),
    ("kochen", "Kochen", "rgba(188,189,34,0.30)"),
    ("thermostat_aus", "Thermostat aus", "rgba(214,39,40,0.12)"),
    ("ausschluss", "Ausschluss", "rgba(127,127,127,0.30)"),
)


def phasen(index: pd.DatetimeIndex, maske) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Zusammenhängende True-Bereiche als (Beginn, Ende)."""
    m = np.asarray(pd.Series(maske).fillna(False), dtype=bool)
    if not m.any():
        return []
    d = np.diff(np.r_[0, m.astype(int), 0])
    an, aus = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    letzte = len(index) - 1
    return [(index[a], index[min(b, letzte)]) for a, b in zip(an, aus, strict=True)]


def _band(fig: go.Figure, index, maske, name: str, farbe: str) -> None:
    """Bänder als gefüllte Fläche über das ganze Temperaturfeld (Achse y4 = 0..1, über y
    gelegt); eine Legenden-Zeile je Markierung, per Klick ein-/ausblendbar."""
    xs: list = []
    for a, b in phasen(index, maske):
        xs += [a, a, b, b, None]
    if not xs:
        return
    ys = [0, 1, 1, 0, None] * (len(xs) // 5)
    fig.add_trace(go.Scatter(x=xs, y=ys, fill="toself", fillcolor=farbe, line={"width": 0},
                             mode="lines", name=name, hoverinfo="skip", xaxis="x",
                             yaxis="y4", legendgroup=name))


def tag_figur(df: pd.DataFrame, raum: str, datum: date) -> go.Figure:
    """Tagesansicht: Temperaturen mit Markierungen, Ventil und Heizen, Außen und Sonne."""
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        row_heights=[0.55, 0.27, 0.18])
    x = df.index
    if len(df):
        nicht_fit = ~df["fit_ok"].astype(bool)
        soll = df["soll"].where(~df["thermostat_aus"].fillna(False).astype(bool))
        fig.add_trace(go.Scatter(x=x, y=df["fuehler_korr"], name="Fühler", mode="lines",
                                 line={"color": "black", "width": 2, "shape": "hv"}), row=1, col=1)
        fig.add_trace(go.Scatter(x=x, y=soll, name="Soll", mode="lines",
                                 line={"color": "#d62728", "width": 1.5, "shape": "hv"}),
                      row=1, col=1)
        fig.add_trace(go.Scatter(x=x, y=df["extern"], name="an Thermostat gesendet",
                                 mode="lines", visible="legendonly",
                                 line={"color": "#ff7f0e", "width": 1, "shape": "hv"}),
                      row=1, col=1)
        # Markierungen auf eigener (unsichtbarer) Achse 0..1 über das ganze Temperaturfeld
        fig.update_layout(yaxis4={"overlaying": "y", "range": [0, 1], "visible": False,
                                  "fixedrange": True})
        for spalte, name, farbe in BAENDER:
            if spalte in df:
                _band(fig, x, df[spalte], name, farbe)
        _band(fig, x, nicht_fit, "nicht im Fit", "rgba(214,39,40,0.05)")

        fig.add_trace(go.Scatter(x=x, y=df["ventil"], name="Ventil %", mode="lines",
                                 line={"color": "#2ca02c", "width": 1.5, "shape": "hv"}),
                      row=2, col=1)
        fig.add_trace(go.Scatter(x=x, y=df["heizt"].fillna(False).astype(float) * 100,
                                 name="Thermostat heizt", mode="lines", fill="tozeroy",
                                 fillcolor="rgba(44,160,44,0.15)", line={"width": 0},
                                 hoverinfo="skip"), row=2, col=1)
        fig.add_trace(go.Scatter(x=x, y=df["restwaerme"], name="Restwärme % (Blueprint)",
                                 mode="lines", visible="legendonly",
                                 line={"color": "#9467bd", "width": 1}), row=2, col=1)
        fig.add_trace(go.Scatter(x=x, y=df["aussen"], name="Außen °C", mode="lines",
                                 line={"color": "#17becf", "width": 1.5}), row=3, col=1)
        fig.add_trace(go.Scatter(x=x, y=df["sonne"] * 100, name="Sonne ×100", mode="lines",
                                 visible="legendonly", line={"color": "goldenrod", "width": 1}),
                      row=3, col=1)
    von = datetime.combine(datum, time(0), tzinfo=TZ)
    fig.update_xaxes(range=[von, von + timedelta(days=1)], tickformat="%H:%M")
    fig.update_yaxes(title_text="°C", row=1, col=1)
    fig.update_yaxes(title_text="%", range=[-3, 103], row=2, col=1)
    fig.update_yaxes(title_text="Außen °C", row=3, col=1)
    fig.update_layout(
        title=f"{RAUMNAMEN.get(raum, raum)} – {datum:%d.%m.%Y}", height=720,
        margin={"l": 60, "r": 20, "t": 50, "b": 30}, hovermode="x unified",
        legend={"orientation": "h", "y": -0.08}, template="plotly_white",
    )
    return fig

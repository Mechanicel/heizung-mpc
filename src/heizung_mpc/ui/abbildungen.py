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


def _band(fig: go.Figure, index, maske, name: str, farbe: str, achse: str = "y4") -> None:
    """Bänder als gefüllte Fläche über das ganze Temperaturfeld (Achse `achse` = 0..1, über y
    gelegt); eine Legenden-Zeile je Markierung, per Klick ein-/ausblendbar."""
    xs: list = []
    for a, b in phasen(index, maske):
        xs += [a, a, b, b, None]
    if not xs:
        return
    ys = [0, 1, 1, 0, None] * (len(xs) // 5)
    fig.add_trace(go.Scatter(x=xs, y=ys, fill="toself", fillcolor=farbe, line={"width": 0},
                             mode="lines", name=name, hoverinfo="skip", xaxis="x",
                             yaxis=achse, legendgroup=name))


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


FARBEN = {"WZ": "#1f77b4", "SZ": "#2ca02c", "KU": "#ff7f0e", "AZ": "#9467bd", "BD": "#17a589",
          "alle": "#111111"}


def verlauf_figur(bew: pd.DataFrame) -> go.Figure:
    """±0,2-Quote des Modells je Testtag (ruhig / mit Änderung), mit 80-%-Ziel."""
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True,
                        subplot_titles=("ruhig", "mit Änderung"), horizontal_spacing=0.05)
    test = bew[~bew["zeitraum"].isin(["Training", "alle Testtage"])]
    for spalte, sit in enumerate(("ruhig", "Änderung"), start=1):
        t = test[test["situation"] == sit]
        for raum in [*[r for r in RAUMNAMEN if r in set(t["raum"])], "alle"]:
            r = t[t["raum"] == raum].sort_values("zeitraum")
            if r.empty:
                continue
            fig.add_trace(go.Scatter(
                x=r["zeitraum"], y=r["Modell ±0,2"] * 100, mode="lines+markers",
                name="alle Räume" if raum == "alle" else RAUMNAMEN[raum], legendgroup=raum,
                showlegend=spalte == 1, line={"color": FARBEN[raum],
                                              "width": 3 if raum == "alle" else 1.5},
                customdata=r["n"], hovertemplate="%{x}: %{y:.0f} % (n = %{customdata})"),
                row=1, col=spalte)
        alle = t[t["raum"] == "alle"].sort_values("zeitraum")
        for spalte_name, name, strich in (("bleibt ±0,2", "„bleibt wie jetzt“ (alle)", "dot"),
                                          ("Blueprint ±0,2", "Blueprint (alle)", "dash")):
            if len(alle):
                fig.add_trace(go.Scatter(
                    x=alle["zeitraum"], y=alle[spalte_name] * 100, mode="lines", name=name,
                    legendgroup=name, showlegend=spalte == 1,
                    line={"color": "#888888", "dash": strich, "width": 1.5}), row=1, col=spalte)
        ziel = {"annotation_text": "Ziel 80 %"} if spalte == 1 else {}  # None zeigt „new text“
        fig.add_hline(y=80, line={"color": "#d62728", "dash": "dash", "width": 1}, row=1,
                      col=spalte, **ziel)
    fig.update_yaxes(title_text="Treffer innerhalb ±0,2 K (%)", range=[0, 102], row=1, col=1)
    fig.update_xaxes(type="category")
    fig.update_layout(height=380, margin={"l": 60, "r": 20, "t": 40, "b": 30},
                      template="plotly_white", legend={"orientation": "h", "y": -0.15})
    return fig


def vorhersage_figur(erg: dict, raum: str) -> go.Figure:
    """Vorhersage ab einem Zeitpunkt mit Intervall, Blueprint, „bleibt wie jetzt“ und dem
    tatsächlichen Verlauf; darunter Ventil und Heizphasen im selben Zeitfenster."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        row_heights=[0.7, 0.3])
    f, v, start = erg["fenster"], erg["verlauf"], erg["start"]
    fig.add_trace(go.Scatter(x=f.index, y=f["fuehler_korr"], name="Fühler (tatsächlich)",
                             mode="lines", line={"color": "black", "width": 2, "shape": "hv"}),
                  row=1, col=1)
    soll = f["soll"].where(~f["thermostat_aus"].fillna(False).astype(bool))
    fig.add_trace(go.Scatter(x=f.index, y=soll, name="Soll", mode="lines",
                             line={"color": "#d62728", "width": 1, "shape": "hv"}), row=1, col=1)
    fig.add_trace(go.Scatter(x=list(v.index) + list(v.index[::-1]),
                             y=list(v["oben"]) + list(v["unten"][::-1]), fill="toself",
                             fillcolor="rgba(31,119,180,0.15)", line={"width": 0},
                             name="95-%-Intervall", hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=v.index, y=v["modell"], name="Modell", mode="lines",
                             line={"color": "#1f77b4", "width": 2.5}), row=1, col=1)
    sim = erg.get("simulation")
    if sim:  # simulierter Puls ab dem Zeitpunkt: eigene Kurve mit Intervall
        fig.add_trace(go.Scatter(x=list(v.index) + list(v.index[::-1]),
                                 y=list(v["puls_oben"]) + list(v["puls_unten"][::-1]),
                                 fill="toself", fillcolor="rgba(255,127,14,0.15)",
                                 line={"width": 0}, name="95-%-Intervall mit Puls",
                                 hoverinfo="skip"), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=v.index, y=v["puls"], mode="lines",
            name=f"Modell mit simuliertem Puls ({sim['oeffnung']:.0f} % für "
                 f"{sim['dauer_s']:.0f} s)",
            line={"color": "#ff7f0e", "width": 2.5}), row=1, col=1)
        fig.add_trace(go.Scatter(x=sim["ventil"].index, y=sim["ventil"],
                                 name="Ventil % (simuliert)", mode="lines",
                                 line={"color": "#ff7f0e", "width": 1.5, "shape": "hv",
                                       "dash": "dash"}), row=2, col=1)
    fig.add_trace(go.Scatter(x=v.index, y=v["blueprint"], name="Blueprint", mode="lines",
                             line={"color": "#7f7f7f", "dash": "dash", "width": 1.5}),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=v.index, y=v["bleibt"], name="„bleibt wie jetzt“", mode="lines",
                             line={"color": "#bcbd22", "dash": "dot", "width": 1.5}),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=f.index, y=f["ventil"], name="Ventil %", mode="lines",
                             line={"color": "#2ca02c", "width": 1.5, "shape": "hv"}), row=2, col=1)
    fig.add_trace(go.Scatter(x=f.index, y=f["heizt"].fillna(False).astype(float) * 100,
                             name="Thermostat heizt", mode="lines", fill="tozeroy",
                             fillcolor="rgba(44,160,44,0.15)", line={"width": 0},
                             hoverinfo="skip"), row=2, col=1)
    for zeile in (1, 2):
        fig.add_vline(x=start, line={"color": "#555", "dash": "dot", "width": 1}, row=zeile,
                      col=1)
        if v.index[-1] > erg["daten_ende"]:  # Zukunft: ab hier gibt es keine Daten mehr
            fig.add_vrect(x0=erg["daten_ende"], x1=v.index[-1], fillcolor="rgba(0,0,0,0.04)",
                          line_width=0, row=zeile, col=1)
    werte = pd.concat([f["fuehler_korr"], v["unten"], v["oben"],
                       *((v["puls_unten"], v["puls_oben"]) if sim else ())]).dropna()
    if len(werte):
        fig.update_yaxes(range=[werte.min() - 0.3, werte.max() + 0.3], row=1, col=1)
    fig.update_yaxes(title_text="°C", row=1, col=1)
    fig.update_yaxes(title_text="%", range=[-3, 103], row=2, col=1)
    fig.update_xaxes(tickformat="%H:%M")
    fig.update_layout(
        title=f"{RAUMNAMEN.get(raum, raum)} – Vorhersage ab {start:%d.%m.%Y %H:%M}",
        height=560, margin={"l": 60, "r": 20, "t": 50, "b": 30}, hovermode="x unified",
        template="plotly_white", legend={"orientation": "h", "y": -0.12})
    return fig


def tagesgang_figur(faktor: pd.Series) -> go.Figure:
    fig = go.Figure(go.Scatter(x=faktor.index, y=faktor.to_numpy(), mode="lines",
                               line={"color": "#1f77b4", "width": 2}))
    fig.add_hline(y=1, line={"color": "#888", "dash": "dot", "width": 1})
    fig.update_xaxes(title_text="Uhrzeit (h)", tickvals=list(range(0, 25, 3)), range=[0, 24])
    fig.update_yaxes(title_text="Faktor (1 = Mittel)")
    fig.update_layout(height=260, margin={"l": 60, "r": 20, "t": 20, "b": 40},
                      template="plotly_white", showlegend=False)
    return fig


FARBEN_RAUM = {"WZ": "#1f77b4", "SZ": "#2ca02c", "KU": "#d62728", "AZ": "#9467bd",
               "BD": "#17a589"}
SCHWELLE = 3.84  # 95 % (χ², 1 Freiheitsgrad)


def profil_figur(profile: dict[str, dict], name: str, titel: str, faktor: float = 1.0,
                 einheit: str = "", logx: bool = False) -> go.Figure:
    """Profil-Likelihood einer Größe: Δ = 2·(log L_max − log L) über dem festgehaltenen Wert,
    eine Kurve je Raum, Linie bei 3,84 (95-%-Grenze)."""
    fig = go.Figure()
    for k, pr in profile.items():
        p = (pr["parameter"] | pr["abgeleitet"]).get(name)
        if p is None:
            continue
        x = [v * faktor for v in p["gitter"]]
        fig.add_trace(go.Scatter(x=x, y=p["delta"], mode="lines+markers",
                                 name=f"{RAUMNAMEN.get(k, k)}: {p['klasse'].split(' (')[0]}",
                                 line={"color": FARBEN_RAUM.get(k)}))
        fig.add_trace(go.Scatter(x=[p["ml"] * faktor], y=[0], mode="markers", showlegend=False,
                                 marker={"symbol": "diamond", "size": 11,
                                         "color": FARBEN_RAUM.get(k)}))
    fig.add_hline(y=SCHWELLE, line_dash="dash", line_color="gray",
                  annotation_text="95 %", annotation_position="top left")
    fig.update_layout(title=titel, height=300, margin={"l": 50, "r": 10, "t": 40, "b": 40},
                      xaxis={"title": einheit, "type": "log" if logx else "linear"},
                      yaxis={"title": "Δ = 2·ΔlogL", "range": [-1, 30]},
                      legend={"orientation": "h", "y": -0.3})
    return fig


def profil2d_figur(pr: dict, raum: str) -> go.Figure:
    """2D-Profil Verlustzeit × Steigleitung (Δ-Werte); die 95-%-Region ist hervorgehoben."""
    d2 = pr["2d_verlust_steig"]
    fig = go.Figure(go.Heatmap(
        z=d2["delta"], x=[f"{b * 60:.2f}" for b in d2["k_steig"]],
        y=[f"{a:.0f}" for a in d2["tau_la"]], zmin=0, zmax=15, colorscale="Viridis_r",
        colorbar={"title": "Δ"}))
    fig.update_layout(title=f"{RAUMNAMEN.get(raum, raum)}: Verlustzeit × Steigleitung "
                            "(dunkel = gut, Δ ≤ 3,84 = 95-%-Region)",
                      xaxis={"title": "Steigleitung k_steig [K/h]"},
                      yaxis={"title": "Verlustzeit τ_la [min]"}, height=340,
                      margin={"l": 60, "r": 10, "t": 40, "b": 40})
    return fig


def acf_figur(diag: dict[str, dict], phase: str = "alle") -> go.Figure:
    """Autokorrelation der Ein-Schritt-Residuen (Lag 1–30) je Raum mit 95-%-Band (±1,96/√n)."""
    fig = go.Figure()
    for k, dd in diag.items():
        a = dd["acf"].get(phase)
        if a is None:
            continue
        fig.add_trace(go.Bar(x=list(range(1, len(a) + 1)), y=a, name=RAUMNAMEN.get(k, k),
                             marker={"color": FARBEN_RAUM.get(k)}))
    n = min((dd["n_residuen"] for dd in diag.values()), default=100)
    fig.add_hline(y=1.96 / np.sqrt(n), line_dash="dash", line_color="gray")
    fig.add_hline(y=-1.96 / np.sqrt(n), line_dash="dash", line_color="gray")
    fig.update_layout(title=f"Autokorrelation der Residuen, Phase: {phase}", height=300,
                      barmode="group", xaxis={"title": "Lag (Messungen)"},
                      yaxis={"title": "ACF"}, margin={"l": 50, "r": 10, "t": 40, "b": 40})
    return fig


# ---------------------------------------------------------------- Störfaktor


def stoer_raster_figur(tab: pd.DataFrame, titel: str, einheit: str = "K/h",
                       markiert: pd.DataFrame | None = None) -> go.Figure:
    """Farbraster (Zeilen × Spalten, z. B. Datum × Uhrzeit) mit 0 in der Mitte der Skala.
    `markiert`: gleiche Form, True = Zelle mit bekanntem Ereignis (als Kreuz eingezeichnet)."""
    z = tab.to_numpy(dtype=float)
    grenze = max(float(np.nanpercentile(np.abs(z), 98)) if np.isfinite(z).any() else 0.0, 0.2)
    fig = go.Figure(go.Heatmap(
        z=z, x=[str(c) for c in tab.columns], y=[str(i) for i in tab.index],
        colorscale="RdBu_r", zmid=0.0, zmin=-grenze, zmax=grenze,
        colorbar={"title": einheit}, hoverongaps=False,
        hovertemplate="%{y} %{x}: %{z:.2f} " + einheit + "<extra></extra>"))
    if markiert is not None:
        m = markiert.reindex(index=tab.index, columns=tab.columns).fillna(False)
        zeilen, spalten = np.nonzero(m.to_numpy(dtype=bool))
        if len(zeilen):
            fig.add_trace(go.Scatter(
                x=[str(tab.columns[j]) for j in spalten], y=[str(tab.index[i]) for i in zeilen],
                mode="markers", name="bekanntes Ereignis", hoverinfo="skip",
                marker={"symbol": "x-thin", "size": 7, "color": "rgba(0,0,0,0.55)",
                        "line": {"width": 1, "color": "rgba(0,0,0,0.55)"}}))
    fig.update_layout(title=titel, height=140 + 24 * max(len(tab), 4),
                      margin={"l": 70, "r": 20, "t": 50, "b": 40},
                      yaxis={"autorange": "reversed", "type": "category"},
                      xaxis={"type": "category"}, showlegend=markiert is not None,
                      legend={"orientation": "h", "y": -0.15})
    return fig


def stoer_tag_figur(s: pd.DataFrame, df: pd.DataFrame, raum: str, datum: date) -> go.Figure:
    """Tagesansicht: Störgröße gefiltert und geglättet mit Band (±1 Standardabweichung),
    darunter Fühler und Soll, Ventil, Hausheizung und Sonne, Außentemperatur und Feuchte.
    `s`: Reihen des Störfaktors, `df`: Minutenraster des Tages."""
    fig = make_subplots(rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.34, 0.22, 0.14, 0.14, 0.16],
                        specs=[[{}], [{}], [{}], [{}], [{"secondary_y": True}]])
    if len(s):
        x = s.index
        for name, farbe, mitte, sd in (
                ("geglättet", "31,119,180", "geglaettet", "sd_geglaettet"),
                ("gefiltert (nur Vergangenheit)", "255,127,14", "gefiltert", "sd_gefiltert")):
            fig.add_trace(go.Scatter(x=x, y=s[mitte] + s[sd], mode="lines", line={"width": 0},
                                     showlegend=False, hoverinfo="skip", legendgroup=name),
                          row=1, col=1)
            fig.add_trace(go.Scatter(x=x, y=s[mitte] - s[sd], mode="lines", line={"width": 0},
                                     fill="tonexty", fillcolor=f"rgba({farbe},0.15)",
                                     showlegend=False, hoverinfo="skip", legendgroup=name),
                          row=1, col=1)
            fig.add_trace(go.Scatter(x=x, y=s[mitte], name=name, mode="lines",
                                     line={"color": f"rgb({farbe})", "width": 1.8},
                                     legendgroup=name), row=1, col=1)
        fig.add_hline(y=0.0, line={"color": "#888", "width": 1}, row=1, col=1)
        fig.add_trace(go.Scatter(x=x, y=s["a"], name="Hausheizung a(t) laut Modell",
                                 mode="lines", line={"color": "#8c564b", "width": 1.5}),
                      row=4, col=1)
    if len(df):
        x = df.index
        soll = df["soll"].where(~df["thermostat_aus"].fillna(False).astype(bool))
        fig.update_layout(yaxis7={"overlaying": "y", "range": [0, 1], "visible": False,
                                  "fixedrange": True})
        for spalte, name, farbe in BAENDER:
            if spalte in df:
                _band(fig, x, df[spalte], name, farbe, achse="y7")
        fig.add_trace(go.Scatter(x=x, y=df["fuehler_korr"], name="Fühler", mode="lines",
                                 line={"color": "black", "width": 1.8, "shape": "hv"}),
                      row=2, col=1)
        fig.add_trace(go.Scatter(x=x, y=soll, name="Soll", mode="lines",
                                 line={"color": "#d62728", "width": 1.2, "shape": "hv"}),
                      row=2, col=1)
        fig.add_trace(go.Scatter(x=x, y=df["ventil"], name="Ventil %", mode="lines",
                                 line={"color": "#2ca02c", "width": 1.5, "shape": "hv"}),
                      row=3, col=1)
        fig.add_trace(go.Scatter(x=x, y=df["heizt"].fillna(False).astype(float) * 100,
                                 name="Thermostat heizt", mode="lines", fill="tozeroy",
                                 fillcolor="rgba(44,160,44,0.15)", line={"width": 0}),
                      row=3, col=1)
        fig.add_trace(go.Scatter(x=x, y=df["sonne"], name="Sonne (Modell-Eingang)",
                                 mode="lines", line={"color": "#e6a700", "width": 1.5}),
                      row=4, col=1)
        fig.add_trace(go.Scatter(x=x, y=df["aussen"], name="Außen °C", mode="lines",
                                 line={"color": "#1f77b4", "width": 1.5}), row=5, col=1)
        fig.add_trace(go.Scatter(x=x, y=df["feuchte"], name="Feuchte %", mode="lines",
                                 line={"color": "#9467bd", "width": 1.2}),
                      row=5, col=1, secondary_y=True)
    fig.update_yaxes(title_text="Störgröße K/h", row=1, col=1)
    fig.update_yaxes(title_text="°C", row=2, col=1)
    fig.update_yaxes(title_text="%", row=3, col=1)
    fig.update_yaxes(title_text="0…1", row=4, col=1)
    fig.update_yaxes(title_text="°C", row=5, col=1)
    fig.update_layout(title=f"{RAUMNAMEN.get(raum, raum)} – {datum:%d.%m.%Y}", height=900,
                      hovermode="x unified", margin={"l": 60, "r": 30, "t": 50, "b": 30},
                      legend={"orientation": "h", "y": -0.05})
    return fig


def stoer_kurven_figur(zeit, kurven: dict[str, np.ndarray], titel: str) -> go.Figure:
    """Ereignisgemittelter Verlauf je Raum (x = Minuten nach dem Heizende)."""
    fig = go.Figure()
    for name, werte in kurven.items():
        fig.add_trace(go.Scatter(x=list(zeit), y=list(werte), name=name, mode="lines"))
    fig.add_vline(x=0, line={"color": "#888", "width": 1})
    fig.add_hline(y=0, line={"color": "#888", "width": 1})
    fig.update_layout(title=titel, height=360, xaxis_title="Minuten nach dem Heizende",
                      yaxis_title="Änderung seit Heizbeginn (K/h)",
                      margin={"l": 60, "r": 20, "t": 50, "b": 40})
    return fig


def stoer_rueckprall_figur(rp: pd.DataFrame) -> go.Figure:
    """Rückprall-Test: je positiver Phase ihre Fläche und die negative Fläche danach (K)."""
    fig = go.Figure()
    if len(rp):
        x = list(rp["zeit"])
        fig.add_trace(go.Bar(x=x, y=list(rp["positiv"]), name="positive Phase",
                             marker_color="#c0392b"))
        fig.add_trace(go.Bar(x=x, y=list(-rp["negativ"]), name="negativ in den 6 h danach",
                             marker_color="#2e6da4"))
    fig.update_layout(barmode="relative", height=340, yaxis_title="Fläche (K)",
                      xaxis={"type": "category"}, margin={"l": 60, "r": 20, "t": 20, "b": 80},
                      legend={"orientation": "h", "y": 1.1})
    return fig

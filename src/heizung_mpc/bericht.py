"""Plausibilitätsbericht über die Rohdaten: Werte je Entität und Tag, Lücken, Einheiten."""

from __future__ import annotations

import pandas as pd

from .entitaeten import alle_entitaeten
from .export import TZ


def groesste_luecken(df: pd.DataFrame) -> pd.DataFrame:
    """Größte Zeit zwischen zwei echten Meldungen je Entität (über Tagesgrenzen hinweg)."""
    echt = df[~df["startwert"]].sort_values(["entity_id", "zeit"])
    echt = echt.drop_duplicates(["entity_id", "zeit"])
    echt["abstand"] = echt.groupby("entity_id")["zeit"].diff()
    idx = echt.dropna(subset=["abstand"]).groupby("entity_id")["abstand"].idxmax()
    l = echt.loc[idx, ["entity_id", "zeit", "abstand"]].copy()
    l["luecke_bis"] = l["zeit"].dt.tz_convert(TZ).dt.strftime("%d.%m. %H:%M")
    l["luecke_h"] = (l["abstand"].dt.total_seconds() / 3600).round(1)
    return l.set_index("entity_id")[["luecke_h", "luecke_bis"]]


def erstelle_bericht(df: pd.DataFrame, einheiten: dict[str, str] | None = None) -> str:
    """Bericht über Rohwerte (Spalten entity_id, state, zeit, tag, startwert)."""
    einheiten = einheiten or {}
    if df.empty:
        return "Keine Rohdaten gefunden."
    echt = df[~df["startwert"]]
    tabelle = (
        echt.pivot_table(index="entity_id", columns="tag", values="state", aggfunc="size")
        .reindex(alle_entitaeten())
        .fillna(0)
        .astype(int)
    )
    tabelle.columns = [c[8:10] + "." + c[5:7] + "." for c in tabelle.columns]

    uebersicht = pd.DataFrame(index=alle_entitaeten())
    uebersicht["einheit"] = [
        (einheiten[e] or "–") if e in einheiten else "?" for e in uebersicht.index
    ]
    uebersicht["meldungen"] = tabelle.sum(axis=1)
    uebersicht["tage_ohne"] = (tabelle == 0).sum(axis=1)
    uebersicht = uebersicht.join(groesste_luecken(df))
    ohne_daten = [e for e in alle_entitaeten() if e not in set(df["entity_id"])]

    teile = [
        "# Export-Bericht",
        "",
        (
            f"Tage: {tabelle.columns[0]} bis {tabelle.columns[-1]} ({len(tabelle.columns)}), "
            f"Zeilen gesamt: {len(df)}, davon echte Meldungen: {len(echt)}"
        ),
        "",
        "Einheit „?“ = Entität aktuell nicht in HA gefunden.",
        "",
        "## Entitäten ohne jede Daten",
        "",
        "\n".join(f"- `{e}`" for e in ohne_daten) or "(keine)",
        "",
        "## Übersicht je Entität",
        "",
        uebersicht.to_markdown(),
        "",
        "## Meldungen je Entität und Tag (ohne Startwert zum Tagesbeginn)",
        "",
        tabelle.to_markdown(),
        "",
    ]
    return "\n".join(teile)


def bericht_aus_db(eng) -> str:
    """Export-Bericht aus der Datenbank (Meldungen je Entität und Tag, Lücken, Einheiten)."""
    from sqlalchemy import text

    from . import dbdaten

    start = dbdaten.erster_rohwert(eng)
    if start is None:
        return "Keine Rohdaten in der Datenbank."
    df = dbdaten.lade_roh(eng, None, pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=1))
    einheiten = {z.entity_id: z.einheit or "" for z in eng.connect().execute(
        text("SELECT entity_id, einheit FROM entitaeten WHERE einheit IS NOT NULL"))}
    return erstelle_bericht(df, einheiten)

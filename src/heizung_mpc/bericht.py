"""Plausibilitätsbericht über die Rohdaten: Werte je Entität und Tag, Lücken, Einheiten."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .entitaeten import alle_entitaeten
from .export import RAW_ORDNER, TZ


def lade_rohdaten(ziel: Path = RAW_ORDNER) -> pd.DataFrame:
    """Alle Tage einlesen. Spalte `startwert` markiert den von HA mitgelieferten
    Zustand zum Tagesbeginn (keine echte Meldung)."""
    teile = []
    for ordner in sorted(p for p in ziel.iterdir() if p.is_dir()):
        datei = ordner / "zustaende.parquet"
        if not datei.exists():
            continue
        meta = json.loads((ordner / "meta.json").read_text(encoding="utf-8"))
        df = pd.read_parquet(datei)
        df["tag"] = ordner.name
        # last_updated: ändert sich auch, wenn nur Attribute wechseln (z. B. hvac_action)
        df["zeit"] = pd.to_datetime(df["last_updated"], utc=True, format="ISO8601")
        start = pd.Timestamp(meta["start_utc"])
        df["startwert"] = df["zeit"] <= start
        teile.append(df)
    if not teile:
        return pd.DataFrame()
    return pd.concat(teile, ignore_index=True)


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


def erstelle_bericht(ziel: Path = RAW_ORDNER) -> str:
    df = lade_rohdaten(ziel)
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

    einheiten: dict[str, str] = {}
    aktuell = ziel / "zustand_aktuell.json"
    if aktuell.exists():
        for eid, s in json.loads(aktuell.read_text(encoding="utf-8")).items():
            einheiten[eid] = s.get("attributes", {}).get("unit_of_measurement", "")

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

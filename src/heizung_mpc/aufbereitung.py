"""Rohdaten je Raum in ein 1-Minuten-Raster bringen und Störungen markieren.

Jede Spalte zeigt den letzten bekannten Wert zu Beginn der Minute. Nichts wird
gelöscht: Störungen (Lüften, Kochen, Sonne) und harte Ausschlüsse sind Spalten.

Ergebnis: privat/data/aufbereitet/<KÜRZEL>.parquet
"""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .bericht import lade_rohdaten
from .entitaeten import FENSTER, MIT_VERLUST_KORREKTUR, RAEUME
from .export import RAW_ORDNER, TZ
from .settings import PROJEKT_ORDNER
from .sonne import sonnenhoehe

KONFIG_ORDNER = PROJEKT_ORDNER / "privat" / "config"
AUFBEREITET_ORDNER = PROJEKT_ORDNER / "privat" / "data" / "aufbereitet"


@dataclass(frozen=True)
class Regeln:
    """Schwellen für die Markierungen. Bewusst einfach und sichtbar."""

    lueften_nachlauf_min: float = 30.0  # nach Fenster zu: Raum erholt sich ~20 min
    kochen_feuchte_spanne: float = 5.0  # wie Feuchte-Filter im Blueprint (KU)
    sonne_min_hoehe: float = 5.0  # Grad
    sonne_max_bewoelkung: float = 60.0  # Prozent
    sonne_raeume: tuple[str, ...] = ("WZ",)
    hausheizung_pause_von: int = 23  # Uhr (lokal)
    hausheizung_pause_bis: int = 4
    verlust_referenz: float = 17.0  # °C, wie im Blueprint
    blueprint_pause_unter: float = 10.0  # Soll darunter = Lüft-Pause des Blueprints


@dataclass(frozen=True)
class Ausschluss:
    raeume: tuple[str, ...]
    von: pd.Timestamp
    bis: pd.Timestamp
    grund: str


def lade_ausschluesse(datei: Path | None = None) -> list[Ausschluss]:
    datei = datei or KONFIG_ORDNER / "ausschluesse.toml"
    if not datei.exists():
        return []
    daten = tomllib.loads(datei.read_text(encoding="utf-8"))
    erg = []
    for a in daten.get("ausschluss", []):
        raeume = tuple(RAEUME) if "alle" in a["raeume"] else tuple(a["raeume"])
        unbekannt = set(raeume) - set(RAEUME)
        if unbekannt:
            raise ValueError(f"Unbekannte Räume in {datei.name}: {unbekannt}")
        von, bis = (pd.Timestamp(_lokal(a[k])) for k in ("von", "bis"))
        erg.append(Ausschluss(raeume, von, bis, a.get("grund", "")))
    return erg


def _lokal(t: datetime) -> datetime:
    return t.replace(tzinfo=TZ) if t.tzinfo is None else t


def lade_standort(datei: Path | None = None) -> tuple[float, float]:
    datei = datei or KONFIG_ORDNER / "standort.toml"
    d = tomllib.loads(datei.read_text(encoding="utf-8"))
    return float(d["breite"]), float(d["laenge"])


# ---------------------------------------------------------------- Raster-Hilfen


def raster(start: pd.Timestamp, ende: pd.Timestamp) -> pd.DatetimeIndex:
    """Minuten-Raster in lokaler Zeit (UTC-basiert, daher ohne Lücken bei Zeitumstellung)."""
    return pd.date_range(
        start.tz_convert("UTC").ceil("min"), ende.tz_convert("UTC").floor("min"), freq="min"
    ).tz_convert(TZ)


def _verlauf(roh: pd.DataFrame, entity_id: str, attribut: str | None = None) -> pd.Series:
    """Zeitreihe einer Entität (Index: Zeit, sortiert, eindeutig; letzter Wert gewinnt)."""
    d = roh[roh["entity_id"] == entity_id]
    if attribut is None:
        werte = d["state"]
    else:
        werte = d["attributes"].map(
            lambda a: json.loads(a).get(attribut) if isinstance(a, str) else None
        )
    s = pd.Series(werte.to_numpy(), index=d["zeit"].to_numpy())
    s.index = pd.DatetimeIndex(s.index).tz_convert(TZ) if len(s) else pd.DatetimeIndex([], tz=TZ)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def _zahl(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def auf_raster(s: pd.Series, gitter: pd.DatetimeIndex, nur_gueltige: bool = True) -> pd.Series:
    """Letzter Wert zu jedem Rasterpunkt. `nur_gueltige`: NaN/unavailable überspringen."""
    if nur_gueltige:
        s = s.dropna()
    if s.empty:
        return pd.Series(np.nan, index=gitter)
    return s.reindex(gitter, method="ffill")


def letzte_aenderung(s: pd.Series, gitter: pd.DatetimeIndex) -> pd.Series:
    """Zeitpunkt der letzten Wertänderung (gültige Werte) zu jedem Rasterpunkt."""
    s = s.dropna()
    s = s[s != s.shift()]
    zeiten = pd.Series(s.index, index=s.index)
    return zeiten.reindex(gitter, method="ffill")


def _bool(s: pd.Series, wahr: str = "on") -> pd.Series:
    return s.map(lambda v: np.nan if v in (None, "unavailable", "unknown") else v == wahr)


def zeitraeume_maske(gitter: pd.DatetimeIndex, an: pd.Series, nachlauf_min: float) -> np.ndarray:
    """True, solange `an` gilt, und noch `nachlauf_min` Minuten danach."""
    an = an.fillna(False).astype(bool)
    zuletzt_an = pd.Series(np.where(an, gitter, pd.NaT), index=gitter, dtype=f"datetime64[ns, {TZ}]")
    zuletzt_an = zuletzt_an.ffill()
    abstand = (gitter.to_series() - zuletzt_an).dt.total_seconds() / 60
    return (abstand <= nachlauf_min).fillna(False).to_numpy()


# ---------------------------------------------------------------- Aufbereitung


def bereite_raum_auf(
    roh: pd.DataFrame,
    kuerzel: str,
    gitter: pd.DatetimeIndex,
    standort: tuple[float, float] | None,
    ausschluesse: list[Ausschluss],
    regeln: Regeln = Regeln(),
) -> pd.DataFrame:
    r = RAEUME[kuerzel]
    df = pd.DataFrame(index=gitter)
    df.index.name = "zeit"

    def num(eid: str, attribut: str | None = None) -> pd.Series:
        return auf_raster(_zahl(_verlauf(roh, eid, attribut)), gitter)

    # Raumfühler
    f_roh = _verlauf(roh, f"sensor.temperatursensor_{r}_temperature")
    f = _zahl(f_roh)
    df["fuehler"] = auf_raster(f, gitter)
    df["kalibrierung"] = num(f"number.temperatursensor_{r}_temperature_calibration").fillna(0.0)
    # gemeldet = roh + Kalibrierung  ->  einheitliches Raster: gemeldet - Kalibrierung
    df["fuehler_korr"] = (df["fuehler"] - df["kalibrierung"]).round(2)
    t_letzte = letzte_aenderung(f, gitter)
    df["fuehler_alter_min"] = ((gitter.to_series() - t_letzte).dt.total_seconds() / 60).round(1)
    verfuegbar = ~f_roh.isin(["unavailable", "unknown"])
    df["fuehler_verfuegbar"] = auf_raster(verfuegbar, gitter, False).fillna(False).astype(bool)
    df["feuchte"] = num(f"sensor.temperatursensor_{r}_humidity")

    # Thermostat
    klima = f"climate.thermostat_{r}"
    modus = _verlauf(roh, klima)
    df["modus"] = auf_raster(modus, gitter, nur_gueltige=False).astype("string")
    df["thermostat_verfuegbar"] = ~df["modus"].isin(["unavailable", "unknown"]).fillna(False)
    df["soll"] = num(klima, "temperature")
    aktion = _verlauf(roh, klima, "hvac_action")
    df["hvac_action"] = auf_raster(aktion, gitter, nur_gueltige=False).astype("string")
    df["heizt"] = (df["hvac_action"] == "heating").fillna(False).astype(bool)
    df["ventil"] = num(f"number.thermostat_{r}_valve_opening_degree")
    df["extern"] = num(f"number.thermostat_{r}_external_temperature_input")
    df["trv_lokal"] = num(f"sensor.thermostat_{r}_local_temperature")

    # Umgebung
    df["fenster"] = auf_raster(_bool(_verlauf(roh, FENSTER[kuerzel])), gitter).fillna(False)
    df["fenster"] = df["fenster"].astype(bool)
    df["aussen"] = num("sensor.aussentemperatur")
    df["bewoelkung"] = num("weather.forecast_home", "cloud_coverage")
    if standort is not None:
        df["sonnenhoehe"] = sonnenhoehe(gitter, *standort).round(2)
    else:
        df["sonnenhoehe"] = np.nan
    stunde = gitter.hour
    df["hausheizung_pause"] = (stunde >= regeln.hausheizung_pause_von) | (
        stunde < regeln.hausheizung_pause_bis
    )

    # heutiges Modell (Blueprint)
    df["restwaerme"] = num(f"input_number.{r}_heizkorper_restwarme")
    df["nachheiz_faktor"] = num(f"input_number.{r}_nachheiz_faktor")
    if kuerzel in MIT_VERLUST_KORREKTUR:
        df["verlust_korrektur"] = num(f"input_number.{r}_verlust_korrektur").fillna(0.0)
    else:
        df["verlust_korrektur"] = 0.0
    df["nachwaerme_erwartet"] = (
        df["nachheiz_faktor"] * df["restwaerme"] / 100
        - df["verlust_korrektur"] * (df["fuehler"] - regeln.verlust_referenz)
    ).round(3)

    # Lüft-Pause des Blueprints: Soll wird auf Frostschutz (7 °C) gesetzt
    df["blueprint_pause"] = (df["soll"] < regeln.blueprint_pause_unter).to_numpy()

    # Störungen markieren
    df["stoer_lueften"] = zeitraeume_maske(gitter, df["fenster"], regeln.lueften_nachlauf_min)
    if kuerzel == "KU":
        df["feuchte_spanne"] = num("sensor.kuche_feuchte_spanne_90_min")
        df["stoer_kochen"] = (df["feuchte_spanne"] > regeln.kochen_feuchte_spanne).to_numpy()
    else:
        df["stoer_kochen"] = False
    if kuerzel in regeln.sonne_raeume:
        df["stoer_sonne"] = (
            (df["sonnenhoehe"] > regeln.sonne_min_hoehe)
            & (df["bewoelkung"].fillna(100) < regeln.sonne_max_bewoelkung)
        ).to_numpy()
    else:
        df["stoer_sonne"] = False

    # harte Ausschlüsse
    df["ausschluss"] = False
    df["ausschluss_grund"] = pd.Series(pd.NA, index=gitter, dtype="string")
    for a in ausschluesse:
        if kuerzel not in a.raeume:
            continue
        m = (gitter >= a.von) & (gitter < a.bis)
        df.loc[m, "ausschluss"] = True
        alt = df.loc[m, "ausschluss_grund"]
        df.loc[m, "ausschluss_grund"] = alt.where(alt.isna(), alt + "; " + a.grund).fillna(a.grund)
    return df


def export_ende(ziel: Path = RAW_ORDNER) -> pd.Timestamp:
    enden = [
        pd.Timestamp(json.loads((p / "meta.json").read_text(encoding="utf-8"))["ende_utc"])
        for p in ziel.iterdir()
        if (p / "meta.json").exists()
    ]
    return max(enden)


def bereite_auf(ausgabe=print) -> dict[str, pd.DataFrame]:
    from .export import ERSTER_TAG, zeitraum

    roh = lade_rohdaten()
    gitter = raster(pd.Timestamp(zeitraum(ERSTER_TAG).start), export_ende())
    try:
        standort = lade_standort()
    except FileNotFoundError:
        ausgabe("Hinweis: privat/config/standort.toml fehlt – Sonnenhöhe bleibt leer.")
        standort = None
    ausschluesse = lade_ausschluesse()
    AUFBEREITET_ORDNER.mkdir(parents=True, exist_ok=True)
    erg = {}
    for k in RAEUME:
        df = bereite_raum_auf(roh, k, gitter, standort, ausschluesse)
        df.to_parquet(AUFBEREITET_ORDNER / f"{k}.parquet")
        erg[k] = df
        ausgabe(
            f"{k}: {len(df)} Minuten, Fühler vorhanden {df['fuehler'].notna().mean():.0%}, "
            f"heizt {df['heizt'].mean():.0%}, Lüften {df['stoer_lueften'].mean():.1%}, "
            f"Ausschluss {df['ausschluss'].mean():.1%}"
        )
    return erg

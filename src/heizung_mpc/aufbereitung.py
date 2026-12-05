"""Rohdaten je Raum in ein 1-Minuten-Raster bringen und Störungen markieren.

Grundsätze:
- Jede Spalte zeigt den letzten bekannten Wert zu Beginn der Minute.
- Messwerte: `unavailable`/`unknown` sind Lücken (NaN) bis zur nächsten gültigen
  Meldung. Ein fehlendes Ventil ist NaN, nicht 0. Nur Einstellungen (input_number,
  Kalibrierung) werden über solche Lücken hinweg weitergeführt.
- Nichts wird gelöscht. Markierungen sind Spalten; `fit_ok` fasst zusammen, welche
  Minuten in den Modell-Fit dürfen.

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
UNGUELTIG = ("unavailable", "unknown", "", "None")


@dataclass(frozen=True)
class Regeln:
    """Schwellen für die Markierungen. Bewusst einfach und sichtbar."""

    nach_lueften_min: float = 30.0  # nach Fenster zu: Luft kalt, Wände warm (bleibt im Fit)
    # Lüften vermutet: Abfall ohne Heizen in `lueften_fenster_min` Minuten, entweder
    lueften_fenster_min: int = 10
    lueften_abfall_stark: float = 0.6  # K (angezeigt; real etwa ≥ 0,4 K wegen 0,2-K-Raster)
    # ... oder ab 0,4 K, wenn die Luft danach ohne Heizen wieder steigt (warme Wände)
    lueften_abfall_mit_erholung: float = 0.4
    erholung_anstieg: float = 0.2  # K
    erholung_min: int = 30
    kochen_feuchte_spanne: float = 5.0  # wie Feuchte-Filter im Blueprint (KU)
    # Startwert für die Nachtpause der Hausheizung; das echte Ende (03:35–04:40)
    # und den Anlauf schätzt das Modell selbst.
    hausheizung_pause_von: int = 23
    hausheizung_pause_bis: int = 4
    verlust_referenz: float = 17.0  # °C, wie im Blueprint
    # Fühler gilt als ausgefallen, wenn das Lebenszeichen (last_seen) länger fehlt.
    # Normal sind bis ~60 min; Router-Ausfall 01.12. ~5,5 h.
    lebenszeichen_max_min: float = 90.0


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


def verlauf(roh: pd.DataFrame, entity_id: str, attribut: str | None = None) -> pd.Series:
    """Zeitreihe einer Entität (Index: Zeit, sortiert, eindeutig; letzter Wert gewinnt).

    Ungültige Zustände (`unavailable`, `unknown`) werden zu None – auch bei Attributen.
    """
    d = roh[roh["entity_id"] == entity_id]
    ungueltig = d["state"].isin(UNGUELTIG).to_numpy()
    if attribut is None:
        werte = d["state"].astype(object).to_numpy()
    else:
        werte = d["attributes"].map(
            lambda a: json.loads(a).get(attribut) if isinstance(a, str) else None
        ).to_numpy()
    werte = np.where(ungueltig, None, werte)
    idx = pd.DatetimeIndex(d["zeit"]).tz_convert(TZ) if len(d) else pd.DatetimeIndex([], tz=TZ)
    s = pd.Series(werte, index=idx, dtype=object)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def zahl(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def auf_raster(s: pd.Series, gitter: pd.DatetimeIndex, luecken: bool = True) -> pd.Series:
    """Letzter Wert zu jedem Rasterpunkt.

    luecken=True: ein ungültiger Wert (NaN/None) gilt bis zur nächsten Meldung (Messwerte).
    luecken=False: ungültige Werte überspringen (Einstellungen).
    """
    if not luecken:
        s = s.dropna()
    if s.empty:
        return pd.Series(np.nan, index=gitter, dtype=object if s.dtype == object else float)
    return s.reindex(gitter, method="ffill")


def letzte_aenderung(s: pd.Series, gitter: pd.DatetimeIndex) -> pd.Series:
    """Zeitpunkt der letzten Wertänderung (gültige Werte) zu jedem Rasterpunkt."""
    s = s.dropna()
    s = s[s != s.shift()]
    zeiten = pd.Series(s.index, index=s.index)
    return zeiten.reindex(gitter, method="ffill")


def _bool_text(s: pd.Series, wahr: str) -> pd.Series:
    """Text -> nullable bool (None bleibt <NA>)."""
    return s.map(lambda v: pd.NA if v is None or pd.isna(v) else v == wahr).astype("boolean")


def nachlauf_maske(gitter: pd.DatetimeIndex, an: pd.Series, minuten: float) -> np.ndarray:
    """True in den `minuten` nach dem Ende einer True-Phase (nicht während der Phase)."""
    an = an.fillna(False).astype(bool).to_numpy()
    zeit = pd.Series(gitter, index=gitter)
    zuletzt_an = zeit.where(an).ffill()
    abstand = (zeit - zuletzt_an).dt.total_seconds() / 60
    return ((abstand > 0) & (abstand <= minuten)).fillna(False).to_numpy() & ~an


def abfall_ohne_heizen(
    fuehler: pd.Series, heizt: pd.Series, abfall: float, fenster_min: int
) -> np.ndarray:
    """Raum fällt in `fenster_min` Minuten um ≥ `abfall` K, ohne dass geheizt wurde.

    Markiert wird das ganze Zeitfenster, in dem der Abfall passiert.
    """
    n = fenster_min + 1
    hoechst = fuehler.rolling(n, min_periods=2).max()
    heizte = heizt.fillna(False).astype(float).rolling(n, min_periods=1).max()
    ende = ((hoechst - fuehler) >= abfall - 1e-6) & (heizte == 0)
    # rückwärts ausdehnen: Minute t markiert, wenn ein Fensterende in [t, t+fenster_min] liegt
    markiert = ende[::-1].astype(float).rolling(n, min_periods=1).max()[::-1]
    return (markiert > 0).to_numpy()


def abfall_mit_erholung(
    fuehler: pd.Series,
    heizt: pd.Series,
    abfall: float,
    fenster_min: int,
    anstieg: float,
    erholung_min: int,
) -> np.ndarray:
    """Abfall ≥ `abfall` in `fenster_min` ohne Heizen, und innerhalb von `erholung_min`
    danach steigt die Temperatur ohne Heizen wieder um ≥ `anstieg` (typisch nach Lüften:
    warme Wände heizen die Luft nach; beim nächtlichen Abkühlen passiert das nicht).

    Markiert wird das Zeitfenster des Abfalls.
    """
    n = fenster_min + 1
    f = fuehler.to_numpy(dtype=float)
    h = heizt.fillna(False).to_numpy(dtype=bool)
    hoechst = fuehler.rolling(n, min_periods=2).max().to_numpy()
    heizte = pd.Series(h.astype(float)).rolling(n, min_periods=1).max().to_numpy()
    kandidaten = np.flatnonzero((hoechst - f >= abfall - 1e-6) & (heizte == 0))
    markiert = np.zeros(len(f), dtype=bool)
    for t in kandidaten:
        ende = min(len(f), t + erholung_min + 1)
        heiz = np.flatnonzero(h[t:ende])
        if len(heiz):
            ende = t + heiz[0]  # nur bis zum ersten Heizen
        if ende > t + 1 and np.nanmax(f[t + 1 : ende]) >= f[t] + anstieg - 1e-6:
            markiert[max(0, t - fenster_min) : t + 1] = True
    return markiert


# ---------------------------------------------------------------- Aufbereitung


def bereite_raum_auf(
    roh: pd.DataFrame,
    kuerzel: str,
    gitter: pd.DatetimeIndex,
    standort: tuple[float, float] | None,
    ausschluesse: list[Ausschluss],
    regeln: Regeln | None = None,
) -> pd.DataFrame:
    regeln = regeln or Regeln()
    r = RAEUME[kuerzel]
    df = pd.DataFrame(index=gitter)
    df.index.name = "zeit"

    def mess(eid: str, attribut: str | None = None) -> pd.Series:
        return auf_raster(zahl(verlauf(roh, eid, attribut)), gitter)

    def einst(eid: str) -> pd.Series:
        return auf_raster(zahl(verlauf(roh, eid)), gitter, luecken=False)

    # Raumfühler; Kalibrierung wirkt erst ab der nächsten Meldung nach der Änderung
    f = zahl(verlauf(roh, f"sensor.temperatursensor_{r}_temperature"))
    kal = zahl(verlauf(roh, f"number.temperatursensor_{r}_temperature_calibration")).dropna()
    kal_bei_meldung = (
        kal.reindex(f.index, method="ffill").fillna(0.0) if len(kal) else pd.Series(0.0, f.index)
    )
    df["fuehler"] = auf_raster(f, gitter)
    df["kalibrierung"] = auf_raster(kal_bei_meldung.where(f.notna()), gitter, luecken=False)
    df["kalibrierung"] = df["kalibrierung"].fillna(0.0)
    df["fuehler_korr"] = (df["fuehler"] - df["kalibrierung"]).round(2)
    t_letzte = letzte_aenderung(f, gitter)
    df["fuehler_alter_min"] = ((gitter.to_series() - t_letzte).dt.total_seconds() / 60).round(1)
    df["feuchte"] = mess(f"sensor.temperatursensor_{r}_humidity")
    # Lebenszeichen: Zustand von last_seen ist der Zeitpunkt der letzten Funkmeldung
    ls = verlauf(roh, f"sensor.temperatursensor_{r}_last_seen")
    gesehen = pd.to_datetime(ls.dropna(), errors="coerce", utc=True, format="ISO8601").dropna()
    if len(gesehen):
        zeiten = pd.Series(pd.DatetimeIndex(gesehen).tz_convert(TZ), index=gesehen.index)
        zuletzt = zeiten.reindex(gitter, method="ffill")
        df["lebenszeichen_alter_min"] = (
            (gitter.to_series() - zuletzt).dt.total_seconds() / 60
        ).round(1)
    else:
        df["lebenszeichen_alter_min"] = np.nan
    # vor dem ersten Lebenszeichen (Entität erst ab 28.11.) nur über unavailable urteilen
    df["fuehler_lebt"] = df["fuehler"].notna() & (
        df["lebenszeichen_alter_min"].isna()
        | (df["lebenszeichen_alter_min"] <= regeln.lebenszeichen_max_min)
    )

    # Thermostat
    klima = f"climate.thermostat_{r}"
    df["modus"] = auf_raster(verlauf(roh, klima), gitter).astype("string")
    df["thermostat_aus"] = (df["modus"] == "off").astype("boolean")
    df["soll"] = mess(klima, "temperature")
    df["hvac_action"] = auf_raster(verlauf(roh, klima, "hvac_action"), gitter).astype("string")
    # Im Modus off meldet das TRVZB teils weiter hvac_action=heating -> nur bei heat werten
    df["heizt"] = ((df["hvac_action"] == "heating") & (df["modus"] == "heat")).astype("boolean")
    df["ventil"] = mess(f"number.thermostat_{r}_valve_opening_degree")
    df["extern"] = mess(f"number.thermostat_{r}_external_temperature_input")
    # spiegelt nur den externen Wert, kein Ersatz für die Heizkörpertemperatur
    df["trv_lokal"] = mess(f"sensor.thermostat_{r}_local_temperature")

    # Fenster (WZ/AZ: kein eigener Kontakt, alle_fenster_offen nur als grober Hinweis)
    df["fenster_offen"] = auf_raster(_bool_text(verlauf(roh, FENSTER[kuerzel]), "on"), gitter)
    df["fenster_offen"] = df["fenster_offen"].astype("boolean")
    stark = abfall_ohne_heizen(
        df["fuehler_korr"], df["heizt"], regeln.lueften_abfall_stark, regeln.lueften_fenster_min
    )
    mit_erholung = abfall_mit_erholung(
        df["fuehler_korr"], df["heizt"], regeln.lueften_abfall_mit_erholung,
        regeln.lueften_fenster_min, regeln.erholung_anstieg, regeln.erholung_min,
    )
    df["lueften_vermutet"] = stark | mit_erholung
    gelueftet = df["fenster_offen"].fillna(False) | df["lueften_vermutet"]
    df["nach_lueften"] = nachlauf_maske(gitter, gelueftet, regeln.nach_lueften_min)

    # Umgebung
    df["aussen"] = mess("sensor.aussentemperatur")
    df["bewoelkung"] = mess("weather.forecast_home", "cloud_coverage")
    if standort is not None:
        df["sonnenhoehe"] = sonnenhoehe(gitter, *standort).round(2)
    else:
        df["sonnenhoehe"] = np.nan
    # Modell-Eingang Sonne: sin(Höhe) (Einstrahlung auf horizontale Fläche) × (1 − Bewölkung)
    df["sonne"] = (
        np.clip(np.sin(np.radians(df["sonnenhoehe"])), 0, None)
        * (1 - df["bewoelkung"] / 100)
    ).round(4)
    stunde = gitter.hour
    df["hausheizung_pause_annahme"] = (stunde >= regeln.hausheizung_pause_von) | (
        stunde < regeln.hausheizung_pause_bis
    )

    # heutiges Modell (Blueprint)
    df["restwaerme"] = einst(f"input_number.{r}_heizkorper_restwarme")
    df["nachheiz_faktor"] = einst(f"input_number.{r}_nachheiz_faktor")
    if kuerzel in MIT_VERLUST_KORREKTUR:
        df["verlust_korrektur"] = einst(f"input_number.{r}_verlust_korrektur").fillna(0.0)
    else:
        df["verlust_korrektur"] = 0.0
    df["nachwaerme_erwartet"] = (
        df["nachheiz_faktor"] * df["restwaerme"] / 100
        - df["verlust_korrektur"] * (df["fuehler"] - regeln.verlust_referenz)
    ).round(3)

    # Kochen (KU)
    if kuerzel == "KU":
        df["feuchte_spanne"] = mess("sensor.kuche_feuchte_spanne_90_min")
        df["kochen"] = (df["feuchte_spanne"] > regeln.kochen_feuchte_spanne).to_numpy()
    else:
        df["kochen"] = False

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

    # Was darf in den Fit?
    df["fit_ok"] = (
        ~df["ausschluss"]
        & ~df["fenster_offen"].fillna(False)
        & ~df["lueften_vermutet"]
        & ~df["kochen"]
        & df["fuehler_lebt"]
        & df["modus"].notna()
        & df["ventil"].notna()
        & df["heizt"].notna()
    ).astype(bool)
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
        mit_daten = df["fuehler"].notna()
        ausgabe(
            f"{k}: {mit_daten.sum()} Minuten mit Fühler, davon im Fit {df['fit_ok'].sum()} "
            f"({df['fit_ok'].sum() / mit_daten.sum():.0%}); Ausschluss "
            f"{(df['ausschluss'] & mit_daten).mean() / mit_daten.mean():.1%}, Fenster offen "
            f"{df['fenster_offen'].fillna(False).mean():.1%}, Lüften vermutet "
            f"{df['lueften_vermutet'].mean():.1%}, Kochen {df['kochen'].mean():.1%}"
        )
    return erg

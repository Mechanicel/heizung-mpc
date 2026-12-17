"""Rohdaten je Raum in ein 1-Minuten-Raster bringen und Störungen markieren.

Grundsätze:
- Jede Spalte zeigt den letzten bekannten Wert zu Beginn der Minute. Ausnahme: der
  Öffnungsanteil (`offen_anteil`, `offen_ventil`) – wie lange das Ventil in der Minute offen
  war und mit welcher Öffnung, sekundengenau aus den Zeitstempeln der Meldungen. Ein Puls
  innerhalb einer Minute fehlte sonst ganz, alle anderen wären auf ganze Minuten gerundet.
- Messwerte: `unavailable`/`unknown` sind Lücken (NaN) bis zur nächsten gültigen
  Meldung. Ein fehlendes Ventil ist NaN, nicht 0. Nur Einstellungen (input_number,
  Kalibrierung) werden über solche Lücken hinweg weitergeführt.
- Nichts wird gelöscht. Markierungen sind Spalten; `fit_ok` fasst zusammen, welche
  Minuten in den Modell-Fit dürfen.

Ergebnis: Tabelle `minuten` (je Raum und Minute), inkrementell aus `rohwerte`.
Private Eingaben aus privat/config/: standort.toml (für die Sonnenhöhe) und
ausschluesse.toml (Zeiten, die nicht in den Fit dürfen).
"""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .. import db
from ..db import rohwerte
from ..entitaeten import (
    FENSTER,
    MIT_VERLUST_KORREKTUR,
    RAEUME,
    RAUM_BEGINN,
    eigene_fensterkontakte,
    regler_schalter,
)
from ..konfig import KONFIG_ORDNER, TZ
from .sonne import sonnenhoehe
from .ventil import offen_je_minute

UNGUELTIG = ("unavailable", "unknown", "", "None")
# Ab hier steht der Öffnungsanteil im Raster: der Beginn der direkten Steuerung mit dem
# Modell (Entscheidung des Nutzers vom 10.12.). Davor bleibt es beim Zustand zum Minutenbeginn.
GENAU_AB = pd.Timestamp("2026-12-09 21:32", tz=TZ)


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
    kochen_fenster_min: int = 90  # Fenster für Spanne/Hub und „Fenster wird danach geöffnet“
    kochen_anstieg_30: float = 3.0  # Feuchte steigt um so viele Punkte in 30 min
    kochen_nachlauf_min: int = 30  # so lange danach gilt noch „Kochen“
    duschen_anstieg_30: float = 5.0  # Bad: Feuchte steigt um so viele Punkte in 30 min
    duschen_nach_fenster_min: int = 60  # so lange nach dem Lüften ist das nur Erholung
    # Neukalibrierung des Thermostats: Das Ventil fährt ganz auf, ohne dass die gemeldete
    # Öffnung das zeigt → von kurz davor bis 2 h danach nicht in den Fit
    kalibrier_vorlauf_min: int = 10
    kalibrier_fenster_min: int = 120
    # Startwert für die Nachtpause der Hausheizung; das echte Ende (03:35–04:40)
    # und den Anlauf schätzt das Modell selbst.
    hausheizung_pause_von: int = 23
    hausheizung_pause_bis: int = 4
    verlust_referenz: float = 17.0  # °C, wie im Blueprint
    # Fühler gilt als ausgefallen, wenn das Lebenszeichen (last_seen) länger fehlt.
    # Normal sind bis ~60 min; Router-Ausfall 01.12. ~5,5 h.
    lebenszeichen_max_min: float = 90.0


def kochen_erkennen(feuchte: pd.Series, fuehler: pd.Series, ventil: pd.Series,
                    heizt: pd.Series, fenster: pd.Series, ha_spanne: pd.Series,
                    regeln: Regeln) -> tuple[pd.Series, pd.Series]:
    """Kochen in der Küche je Minute und die selbst gerechnete Feuchte-Spanne (90 min).

    Kochen, wenn eines zutrifft:
    - Feuchte-Spanne des HA-Sensors über der Schwelle (wie im Blueprint), falls vorhanden
    - Feuchte liegt mehr als die Schwelle über ihrem Tiefstwert der letzten 90 min
      (nur der Anstieg zählt – der Abfall beim Lüften ist kein Kochen)
    - Feuchte steigt um ≥ 3 Punkte in 30 min (beides nicht in der Stunde nach dem Lüften,
      dort erholt sich die Feuchte von selbst)
    - der Raum wird ohne Heizen deutlich wärmer (≥ 0,8 K in 30 min) und das Fenster wird innerhalb von 90 min geöffnet
      (Ofen: wenig Feuchte, danach Lüften)
    Die Markierung hält 30 min nach."""
    n = regeln.kochen_fenster_min
    f = feuchte.ffill(limit=30)
    spanne = f.rolling(n, min_periods=2).max() - f.rolling(n, min_periods=2).min()
    hub = f - f.rolling(n, min_periods=2).min()
    anstieg = f - f.shift(30)
    ohne_heizen = ((ventil.fillna(0.0).rolling(30, min_periods=1).max() == 0)
                   & (heizt.fillna(False).astype(float).rolling(30, min_periods=1).max() == 0))
    waermer = fuehler >= fuehler.shift(30) + 0.8 - 1e-9  # deutlich: ≥ 0,8 K in 30 min
    offen = fenster.fillna(False).astype(float)
    fenster_bald = offen[::-1].rolling(n, min_periods=1).max()[::-1] > 0  # in den nächsten n min
    # in der Stunde nach dem Lüften erholt sich die Feuchte von selbst – kein Kochen
    erholung = offen.rolling(60, min_periods=1).max() > 0
    k = ((ha_spanne > regeln.kochen_feuchte_spanne).fillna(False)
         | ((hub > regeln.kochen_feuchte_spanne).fillna(False) & ~erholung)
         | ((anstieg >= regeln.kochen_anstieg_30).fillna(False) & ~erholung)
         | (ohne_heizen & waermer & fenster_bald & (offen == 0)).fillna(False))
    k = k.astype(float).rolling(regeln.kochen_nachlauf_min, min_periods=1).max() > 0
    return k.astype(bool), spanne


def duschen_erkennen(feuchte: pd.Series, fenster: pd.Series, regeln: Regeln) -> pd.Series:
    """Duschen im Bad je Minute: Die Feuchte steigt in 30 min um mindestens 5 Punkte, ohne
    dass in der Stunde davor das Fenster offen war (nach dem Lüften erholt sie sich von
    selbst). Schaut nur zurück; die Markierung hält wie beim Kochen 30 min nach."""
    f = feuchte.ffill(limit=30)
    offen = fenster.fillna(False).astype(float)
    gelueftet = offen.rolling(regeln.duschen_nach_fenster_min + 1, min_periods=1).max() > 0
    sprung = (f - f.rolling(31, min_periods=1).min() >= regeln.duschen_anstieg_30) & ~gelueftet
    return sprung.astype(float).rolling(
        regeln.kochen_nachlauf_min + 1, min_periods=1).max() > 0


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


def steuert_verlauf(roh: pd.DataFrame, kuerzel: str, gitter: pd.DatetimeIndex,
                    schalter: str | None = None) -> pd.Series:
    """Wer hat gesteuert? Je Minute True, wenn der Schalter „Modell steuert“ des Raums an war
    (dann die direkte Steuerung mit dem Modell), sonst False (der Blueprint). Ohne Schalter in
    der privaten Konfiguration, vor seiner ersten Meldung und bei unbekanntem Zustand: False."""
    schalter = schalter or regler_schalter().get(kuerzel)
    if not schalter:
        return pd.Series(False, index=gitter)
    an = auf_raster(_bool_text(verlauf(roh, schalter), "on"), gitter).astype("boolean")
    return an.fillna(False).astype(bool)


def _sekunden(zeit: pd.DatetimeIndex | pd.Timestamp):
    """Sekunden seit 1970 (für das Rechnen mit Zeitspannen)."""
    return (zeit - pd.Timestamp(0, tz="UTC")).total_seconds()


def stellung_verlauf(roh: pd.DataFrame, kuerzel: str) -> pd.Series:
    """Wirksame Ventilstellung als Stufenfunktion aus den Rohmeldungen: zu jeder Meldung der
    Ventilöffnung oder des Thermostats die Öffnung in Prozent, solange das Thermostat im
    Modus heat heizt, sonst 0. NaN, wo der Zustand des Thermostats unbekannt ist oder beim
    Heizen die Öffnung fehlt (eine Lücke ist keine geschlossene Stellung)."""
    r = RAEUME[kuerzel]
    klima = f"climate.thermostat_{r}"
    ventil = zahl(verlauf(roh, f"number.thermostat_{r}_valve_opening_degree"))
    modus, aktion = verlauf(roh, klima), verlauf(roh, klima, "hvac_action")
    zeiten = ventil.index.union(modus.index)
    if len(zeiten) == 0:
        return pd.Series(dtype=float)
    v = ventil.reindex(zeiten, method="ffill").to_numpy(dtype=float)
    mo = modus.reindex(zeiten, method="ffill")
    ak = aktion.reindex(zeiten, method="ffill")
    bekannt = (mo.notna() & ak.notna()).to_numpy()
    heizt = ((mo == "heat") & (ak == "heating")).fillna(False).to_numpy(dtype=bool)
    return pd.Series(np.where(bekannt, np.where(heizt, v, 0.0), np.nan), index=zeiten)


def oeffnungsanteil(roh: pd.DataFrame, kuerzel: str, gitter: pd.DatetimeIndex,
                    daten_ende: pd.Timestamp | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Je Minute des Rasters: Anteil der Minute mit offenem Ventil (0 … 1) und die mittlere
    Öffnung in dieser Zeit (Prozent), ab `GENAU_AB`; davor und bei unbekanntem Zustand NaN.
    `daten_ende`: bis hierhin reichen die Rohwerte (die laufende Minute ist noch nicht
    vorbei; was von ihr fehlt, gilt bis zum nächsten Lauf als zu)."""
    stellung = stellung_verlauf(roh, kuerzel)
    leer = np.full(len(gitter), np.nan)
    if stellung.empty or len(gitter) == 0:
        return leer, leer.copy()
    anteil, mittel = offen_je_minute(
        np.asarray(_sekunden(stellung.index)), stellung.to_numpy(dtype=float),
        np.asarray(_sekunden(gitter)),
        None if daten_ende is None else float(_sekunden(pd.Timestamp(daten_ende))))
    davor = np.asarray(gitter < GENAU_AB)
    return np.where(davor, np.nan, anteil), np.where(davor, np.nan, mittel)


def fenster_verlauf(roh: pd.DataFrame, kuerzel: str, gitter: pd.DatetimeIndex,
                    eigene: tuple[str, ...] | None = None) -> pd.Series:
    """Fenster offen je Minute (nullable bool). Grundlage ist der Eintrag des Raums in
    `FENSTER`. Hat der Raum eigene Kontakte in der privaten Konfiguration (`eigene`; Standard:
    `eigene_fensterkontakte`), gelten sie ab ihrer ersten Meldung statt dessen: offen, wenn
    mindestens einer offen ist; zu, wenn alle „zu“ melden; unbekannt, wenn keiner offen ist
    und einer fehlt (unavailable). Davor bleibt es beim bisherigen Eingang."""
    offen = lambda eid: auf_raster(_bool_text(verlauf(roh, eid), "on"), gitter).astype("boolean")
    grundlage = offen(FENSTER[kuerzel])
    if eigene is None:
        eigene = eigene_fensterkontakte().get(kuerzel, ())
    if not eigene:
        return grundlage
    t = pd.concat([offen(e) for e in eigene], axis=1)
    einer_offen = t.fillna(False).any(axis=1)
    alle_bekannt = t.notna().all(axis=1)
    eigen = pd.Series(pd.NA, index=gitter, dtype="boolean")
    eigen[einer_offen.to_numpy()] = True
    eigen[(alle_bekannt & ~einer_offen).to_numpy()] = False
    # „ab der ersten Meldung“: sobald irgendein eigener Kontakt einmal etwas gemeldet hat
    gemeldet = t.notna().any(axis=1).cummax().to_numpy()
    return eigen.where(gemeldet, grundlage)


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
    daten_ende: pd.Timestamp | None = None,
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
    anteil, offen = oeffnungsanteil(roh, kuerzel, gitter, daten_ende)
    df["offen_anteil"], df["offen_ventil"] = np.round(anteil, 4), np.round(offen, 2)
    df["extern"] = mess(f"number.thermostat_{r}_external_temperature_input")
    # spiegelt nur den externen Wert, kein Ersatz für die Heizkörpertemperatur
    df["trv_lokal"] = mess(f"sensor.thermostat_{r}_local_temperature")

    df["modell_steuert"] = steuert_verlauf(roh, kuerzel, gitter)

    # Fenster (WZ/AZ: vor dem eigenen Kontakt ist alle_fenster_offen nur ein grober Hinweis)
    df["fenster_offen"] = fenster_verlauf(roh, kuerzel, gitter)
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

    # Kochen (KU). Der HA-Sensor für die Feuchte-Spanne existiert erst seit Anfang Dezember;
    # davor (und zur Sicherheit immer) wird aus der gemessenen Feuchte selbst gerechnet.
    if kuerzel == "KU":
        ha_spanne = mess("sensor.kuche_feuchte_spanne_90_min")
        df["kochen"], eigen = kochen_erkennen(
            df["feuchte"], df["fuehler_korr"], df["ventil"], df["heizt"], df["fenster_offen"],
            ha_spanne, regeln)
        df["feuchte_spanne"] = ha_spanne.fillna(eigen)
    elif kuerzel == "BD":
        # Duschen wirkt wie Kochen (Wärme und Feuchte von außen): dieselbe Spalte, damit es
        # nicht in den Fit geht und nicht als Überschwingen zählt
        df["kochen"] = duschen_erkennen(df["feuchte"], df["fenster_offen"], regeln)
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

    # Kalibrier-Fenster des Ventils (Schließ-Spannung, Leerweg oder Schließweg ändern sich)
    kal_werte = pd.concat([einst(f"sensor.thermostat_{r}_{g}") for g in
                           ("valve_closing_limit_voltage", "idle_steps", "closing_steps")],
                          axis=1)
    kal_werte = kal_werte.where(kal_werte > 0).ffill()
    wechsel = ((kal_werte != kal_werte.shift()) & kal_werte.shift().notna()
               & kal_werte.notna()).any(axis=1).astype(float)
    kal_fenster = ((wechsel.rolling(regeln.kalibrier_fenster_min, min_periods=1).max() > 0)
                   | (wechsel[::-1].rolling(regeln.kalibrier_vorlauf_min, min_periods=1).max()[::-1]
                      > 0)).to_numpy()
    grund_kal = "Kalibrier-Fenster des Ventils (bis 2 h nach der Neukalibrierung)"
    alt = df.loc[kal_fenster, "ausschluss_grund"]
    df.loc[kal_fenster, "ausschluss_grund"] = alt.where(alt.isna(),
                                                        alt + "; " + grund_kal).fillna(grund_kal)
    df.loc[kal_fenster, "ausschluss"] = True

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


# Inkrementell: ab der letzten geschriebenen Minute minus NEU_BERECHNEN neu schreiben
# (Rückschau-Markierungen wie „Lüften vermutet“ sind in den letzten ~40 min noch unvollständig),
# gerechnet wird WARMUP früher, geladen wird LOOKBACK früher (+ letzter Wert vor dem Fenster).
NEU_BERECHNEN = pd.Timedelta(hours=3)
WARMUP = pd.Timedelta(hours=3)
LOOKBACK = pd.Timedelta(hours=24)


def bereite_auf(eng, voll: bool = False, ausgabe=print, aus_dateien: bool = True,
                warten: bool | float = False, ab: pd.Timestamp | None = None) -> dict[str, int]:
    """Rohwerte aus der Datenbank → Minutenraster je Raum (Tabelle `minuten`).

    Inkrementell: nur der neue Zeitraum plus Vorlauf wird neu berechnet und geschrieben.
    `voll=True` rechnet alles neu (z. B. nach geänderten Ausschlüssen oder Regeln), `ab`
    alles ab diesem Zeitpunkt (z. B. nach einer neuen Spalte).
    `aus_dateien=False` ignoriert Standort und Ausschlüsse aus privat/config (Tests).
    `warten`: so viele Sekunden auf die Sperre warten, wenn ein anderer Datenlauf läuft.
    """
    ende = rohwerte.export_ende(eng)
    if ende is None:
        raise RuntimeError("Keine Rohdaten in der Datenbank – erst `export` oder `db-import`.")
    start_daten = rohwerte.erster_rohwert(eng).ceil("min")
    with db.lauf(eng, "aufbereiten", {"voll": voll}, warten=warten) as lauf:
        schreib: dict[str, pd.Timestamp] = {}
        for k in RAEUME:
            beginn = max(start_daten, pd.Timestamp(RAUM_BEGINN.get(k, start_daten)))
            letzte = None if voll else rohwerte.letzte_minute(eng, k)
            schreib[k] = beginn if letzte is None else max(beginn, letzte - NEU_BERECHNEN)
            if ab is not None:
                schreib[k] = max(beginn, min(schreib[k], pd.Timestamp(ab)))
        rechne_ab = max(start_daten, min(schreib.values()) - WARMUP)
        roh = rohwerte.lade_roh(eng, rechne_ab - LOOKBACK, ende + pd.Timedelta(minutes=1))
        gitter = raster(rechne_ab, ende)
        standort, ausschluesse = None, []
        if aus_dateien:
            try:
                standort = lade_standort()
            except FileNotFoundError:
                ausgabe("Hinweis: privat/config/standort.toml fehlt – Sonnenhöhe bleibt leer.")
            ausschluesse = lade_ausschluesse()
        geschrieben: dict[str, int] = {}
        for k in RAEUME:
            df = bereite_raum_auf(roh, k, gitter, standort, ausschluesse, daten_ende=ende)
            geschrieben[k] = rohwerte.schreibe_minuten(lauf.conn, k, df, lauf.id, schreib[k])
            neu = df[df.index >= schreib[k]]
            mit = neu["fuehler"].notna()
            ausgabe(
                f"{k}: {geschrieben[k]} Minuten geschrieben "
                f"(ab {schreib[k].tz_convert(TZ):%d.%m. %H:%M} Uhr)"
                + (f", im Fit {neu['fit_ok'].sum() / max(mit.sum(), 1):.0%}" if mit.any() else "")
            )
        lauf.melde(", ".join(f"{k} {n}" for k, n in geschrieben.items()))
    return geschrieben

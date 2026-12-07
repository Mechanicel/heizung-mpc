"""Eingänge und Messungen eines Raums für das Modell, Trainings- und Testzeiträume.

Messmodell:
- Eine Messung nur, wenn der Fühler einen neuen Wert meldet (σ = SIGMA_MELDUNG).
- Zwischen Meldungen höchstens alle STUFE_INTERVALL Minuten eine schwache Messung
  „noch in der Stufe“ (σ = SIGMA_STUFE) mit dem gehaltenen Wert.
- Nur in Minuten mit fit_ok; sonst läuft das Modell ohne Messung weiter.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..entitaeten import RAEUME
from ..konfig import TZ

FILTER_START = pd.Timestamp("2026-11-27 12:00", tz=TZ)
# Training 28.11. bis einschließlich 05.12.; jeder spätere Tag ist automatisch Testtag
TRAIN = (pd.Timestamp("2026-11-28", tz=TZ), pd.Timestamp("2026-12-06", tz=TZ))
VORLAUF = pd.Timedelta(hours=12)  # Einschwingzeit des Filters vor dem Training

SIGMA_MELDUNG = 0.07
SIGMA_STUFE = 0.12
STUFE_INTERVALL = 30
VAR_STUFE = 0.2**2 / 12  # gehaltener Fühlerwert: echte Temperatur ±0,1 K (gleichverteilt)

Zeitraum = tuple[pd.Timestamp, pd.Timestamp]


def training(tage: int | None = None) -> Zeitraum:
    """Trainingszeitraum; `tage` = nur die letzten n Tage (schnelle Entwicklungsläufe)."""
    if tage is None:
        return TRAIN
    return (TRAIN[1] - pd.Timedelta(days=tage), TRAIN[1])


def testtage(index: pd.DatetimeIndex, ab: pd.Timestamp | None = None) -> list[Zeitraum]:
    """Alle Kalendertage nach dem Training (`ab`, Standard: Ende von TRAIN), für die Daten
    vorliegen (auch der laufende)."""
    tage = []
    t = ab if ab is not None else TRAIN[1]
    while t <= index[-1]:
        tage.append((t, t + pd.Timedelta(days=1)))
        t = t + pd.Timedelta(days=1)
    return tage


class Arbeitsspeicher:
    """Zwischenergebnisse und Arbeitsfelder für wiederholte Filterläufe über dieselben Daten
    (eine Schätzung wertet das Modell tausendfach auf demselben `RaumDaten` aus). Gehört zu
    genau einem `RaumDaten`. Was hier liegt, ändert kein Ergebnis: Es spart nur, dasselbe
    noch einmal zu rechnen oder Felder neu anzulegen (siehe `schaetzung.Modell`).

    - `zuletzt`: je Name der zuletzt gerechnete Wert samt seinem Schlüssel (z. B. a(t) zu den
      Parametern der Hausheizung). Die Werte sind Felder, die niemand verändern darf.
    - `fg`, `felder`: Stützstellen der Diskretisierung und Arbeitsfelder des Filters. In sie
      wird geschrieben; `leihen()` gibt sie deshalb höchstens einem Rechenfaden gleichzeitig.
      Wer sie nicht bekommt, rechnet mit frischen Feldern."""

    def __init__(self) -> None:
        self._sperre = threading.Lock()
        self._zuletzt: dict[str, tuple] = {}
        self.fg_schluessel: bytes | None = None  # A₀, A₁, zu denen `fg` gehört
        self.fg: tuple | None = None  # Stützstellen für F, G (raummodell._neuer_cache)
        self.felder: dict = {}

    def zuletzt(self, name: str, schluessel: object, rechne: Callable[[], object]) -> object:
        """Wert zu `schluessel`; gerechnet wird nur, wenn der Schlüssel ein anderer ist als
        beim vorigen Aufruf mit diesem Namen."""
        eintrag = self._zuletzt.get(name)
        if eintrag is not None and eintrag[0] == schluessel:
            return eintrag[1]
        wert = rechne()
        self._zuletzt[name] = (schluessel, wert)
        return wert

    def leihen(self) -> bool:
        return self._sperre.acquire(blocking=False)

    def zurueck(self) -> None:
        self._sperre.release()

    def __reduce__(self):  # beim Übertragen in einen anderen Prozess leer neu anlegen
        return (Arbeitsspeicher, ())


@dataclass
class RaumDaten:
    kuerzel: str
    index: pd.DatetimeIndex
    u: np.ndarray
    t_aussen: np.ndarray
    sonne: np.ndarray
    minute_tag: np.ndarray
    y: np.ndarray
    sigma: np.ndarray
    fit_ok: np.ndarray
    fuehler: np.ndarray
    df: pd.DataFrame = field(repr=False)
    richtung: np.ndarray | None = None  # +1 steigende, −1 fallende Meldung, 0 sonst
    t_nb: np.ndarray | None = None  # mittlere gemessene Temperatur der anderen Räume
    # Ventil-Kalibrierung: Nummer des Abschnitts (0 = vor der ersten Neukalibrierung im
    # Datenbestand) und Leerweg des Thermostats je Minute – für den Totbereich je Abschnitt
    abschnitt: np.ndarray | None = None
    leerweg: np.ndarray | None = None
    # nicht Teil des Konstruktors: jede Kopie (ausschnitt, dataclasses.replace) beginnt leer
    speicher: Arbeitsspeicher = field(default_factory=Arbeitsspeicher, init=False, repr=False,
                                      compare=False)

    def maske(self, von: pd.Timestamp, bis: pd.Timestamp) -> np.ndarray:
        return np.asarray((self.index >= von) & (self.index < bis))

    def ausschnitt(self, von: pd.Timestamp, bis: pd.Timestamp) -> RaumDaten:
        """Nur die Minuten in [von, bis) – der Filter muss nicht über alle Tage laufen."""
        m = self.maske(von, bis)
        return RaumDaten(self.kuerzel, self.index[m], self.u[m], self.t_aussen[m],
                         self.sonne[m], self.minute_tag[m], self.y[m], self.sigma[m],
                         self.fit_ok[m], self.fuehler[m], self.df[m],
                         None if self.richtung is None else self.richtung[m],
                         None if self.t_nb is None else self.t_nb[m],
                         None if self.abschnitt is None else self.abschnitt[m],
                         None if self.leerweg is None else self.leerweg[m])

    def verlaengere(self, minuten: int) -> RaumDaten:
        """Eingänge über das Datenende hinaus fortschreiben, um in die Zukunft zu rechnen.

        Annahmen: kein weiteres Heizen (Ventil 0), Außen- und Nachbartemperatur wie zuletzt,
        keine Sonne, keine Messungen. Das Ergebnis dient nur der Modellrechnung; `df` bleibt
        das Original (ohne die angehängten Minuten).
        """
        n = len(self.u)
        neu = pd.DatetimeIndex(self.index[-1] + pd.to_timedelta(np.arange(1, minuten + 1),
                                                                unit="min"))
        rand = lambda a: np.concatenate([a, np.full(minuten, a[-1])])
        index = self.index.append(neu)
        return RaumDaten(
            self.kuerzel, index,
            np.concatenate([self.u, np.zeros(minuten)]), rand(self.t_aussen),
            np.concatenate([self.sonne, np.zeros(minuten)]),
            (index.hour * 60 + index.minute).to_numpy(dtype=float),
            np.concatenate([self.y, np.full(minuten, np.nan)]),
            np.concatenate([self.sigma, np.full(minuten, np.nan)]),
            np.concatenate([self.fit_ok, np.ones(minuten, bool)]),
            np.concatenate([self.fuehler, np.full(minuten, np.nan)]), self.df,
            None if self.richtung is None else np.concatenate([self.richtung, np.zeros(minuten)]),
            rand(self.nachbarn()) if n else None,
            None if self.abschnitt is None else rand(self.abschnitt),
            None if self.leerweg is None else rand(self.leerweg))

    def nachbarn(self) -> np.ndarray:
        if self.t_nb is not None:
            return self.t_nb
        return np.nan_to_num(self.fuehler, nan=self.t0)

    @property
    def t0(self) -> float:
        """Erster Fühlerwert (Startwert des Filters)."""
        return self.speicher.zuletzt(
            "t0", None, lambda: float(self.fuehler[~np.isnan(self.fuehler)][0]))


def messungen(fuehler: pd.Series, fit_ok: pd.Series, mit_richtung: bool = False):
    """Messzeitpunkte nach dem Messmodell (siehe Moduldoku). Mit `mit_richtung` auch die
    Richtung jeder echten Meldung (+1 gestiegen, −1 gefallen; 0 für Stufen-Messungen)."""
    f = fuehler.to_numpy(dtype=float)
    ok = fit_ok.to_numpy(dtype=bool)
    y = np.full(len(f), np.nan)
    sig = np.full(len(f), np.nan)
    richtung = np.zeros(len(f))
    letzte_messung = -(10**9)
    vorher = np.nan
    for i in range(len(f)):
        neu = not np.isnan(f[i]) and (np.isnan(vorher) or f[i] != vorher)
        rtg = 0.0 if (not neu or np.isnan(vorher)) else float(np.sign(f[i] - vorher))
        if not np.isnan(f[i]):
            vorher = f[i]
        if not ok[i] or np.isnan(f[i]):
            continue
        if neu:
            y[i], sig[i] = f[i], SIGMA_MELDUNG
            richtung[i] = rtg
            letzte_messung = i
        elif i - letzte_messung >= STUFE_INTERVALL:
            y[i], sig[i] = f[i], SIGMA_STUFE
            letzte_messung = i
    if mit_richtung:
        return y, sig, richtung
    return y, sig


# Geladene Daten je Prozess, solange eingeschaltet (sonst None): Ein Lauf lädt dieselben Räume
# viele Male (jeder Raum braucht auch die Fühler der anderen; der Modellbau lädt je Stufe
# neu). Eingeschaltet wird nur für die Dauer eines Laufs (`zwischenspeicher`) bzw. in
# Rechenprozessen, die nur für einen Lauf leben (`zwischenspeicher_ein`): In dieser Zeit
# ändern sich die Daten nicht. Die gespeicherten `RaumDaten` werden mehrfach herausgegeben
# und dürfen nicht verändert werden (das gilt ohnehin).
_ZWISCHEN: dict | None = None


def zwischenspeicher_ein() -> None:
    """Geladene Daten in diesem Prozess behalten (für Rechenprozesse eines Laufs)."""
    global _ZWISCHEN
    if _ZWISCHEN is None:
        _ZWISCHEN = {}


@contextmanager
def zwischenspeicher() -> Iterator[None]:
    """Für die Dauer des Blocks geladene Daten behalten (verschachtelt erlaubt)."""
    global _ZWISCHEN
    if _ZWISCHEN is not None:
        yield
        return
    _ZWISCHEN = {}
    try:
        yield
    finally:
        _ZWISCHEN = None


def _aus_zwischenspeicher(schluessel: tuple, lade: Callable[[], object]) -> object:
    if _ZWISCHEN is None:
        return lade()
    if schluessel not in _ZWISCHEN:
        _ZWISCHEN[schluessel] = lade()
    return _ZWISCHEN[schluessel]


def _minuten(kuerzel: str, eng) -> pd.DataFrame | None:
    return _aus_zwischenspeicher(("minuten", kuerzel), lambda: _lade_minuten(kuerzel, eng))


def minuten(kuerzel: str, eng=None) -> pd.DataFrame | None:
    """Minutenraster eines Raums, wie die Aufbereitung es abgelegt hat (Datenbank oder
    eingefrorener Datenstand). Nicht verändern: Das Feld kann im Zwischenspeicher liegen."""
    return _minuten(kuerzel, eng)


def _lade_minuten(kuerzel: str, eng) -> pd.DataFrame | None:
    from ..db import datenstand, engine, rohwerte

    if (o := datenstand.ordner()) is not None:  # eingefrorener Datenstand (Messläufe)
        df = datenstand.lade_minuten(o, kuerzel)
    else:
        df = rohwerte.lade_minuten(eng or engine(), kuerzel)
    return df if df is not None and len(df) else None


def nachbar_temperatur(kuerzel: str, index: pd.DatetimeIndex, eigene: pd.Series,
                       eng=None) -> np.ndarray:
    """Mittel der gemessenen Temperaturen der anderen Räume (fehlende Werte: eigener Raum,
    dann wirkt der Austausch nicht)."""
    andere = []
    for k in RAEUME:
        if k == kuerzel:
            continue
        m = _minuten(k, eng)
        if m is not None:
            andere.append(m["fuehler_korr"].reindex(index))
    if not andere:
        return eigene.ffill().bfill().to_numpy(dtype=float)
    mittel = pd.concat(andere, axis=1).mean(axis=1)
    return mittel.fillna(eigene).ffill().bfill().to_numpy(dtype=float)


def lade_raumdaten(kuerzel: str, eng=None) -> RaumDaten:
    """Raumdaten für das Modell aus der Datenbank (Tabelle `minuten`)."""
    return _aus_zwischenspeicher(("raum", kuerzel), lambda: _lade_raumdaten(kuerzel, eng))


def _lade_raumdaten(kuerzel: str, eng) -> RaumDaten:
    df = _minuten(kuerzel, eng)
    if df is None:
        raise RuntimeError(f"Keine aufbereiteten Daten für {kuerzel} – erst `aufbereiten`.")
    df = df[df.index >= FILTER_START]
    heizt = df["heizt"].fillna(False).astype(bool)
    u = (df["ventil"] / 100).where(heizt, 0.0).fillna(0.0).clip(0, 1)
    y, sig, richtung = messungen(df["fuehler_korr"], df["fit_ok"], mit_richtung=True)
    idx = df.index
    return RaumDaten(
        kuerzel=kuerzel,
        index=idx,
        u=u.to_numpy(dtype=float),
        t_aussen=df["aussen"].ffill().bfill().to_numpy(dtype=float),
        sonne=df["sonne"].fillna(0.0).to_numpy(dtype=float),
        minute_tag=(idx.hour * 60 + idx.minute).to_numpy(dtype=float),
        y=y,
        sigma=sig,
        fit_ok=df["fit_ok"].to_numpy(dtype=bool),
        fuehler=df["fuehler_korr"].to_numpy(dtype=float),
        df=df,
        richtung=richtung,
        t_nb=nachbar_temperatur(kuerzel, idx, df["fuehler_korr"], eng),
        **_kalibrier_abschnitte(kuerzel, idx, eng),
    )


def _kalibrier_abschnitte(kuerzel: str, idx: pd.DatetimeIndex, eng) -> dict:
    """Abschnittsnummer und Leerweg je Minute aus den Kalibrierungen des Thermostats."""
    from ..db import datenstand, engine, rohwerte

    o = datenstand.ordner()
    kal = (datenstand.kalibrierungen(o, kuerzel) if o is not None
           else rohwerte.kalibrierungen(eng or engine(), kuerzel))
    if len(kal) == 0:
        return {}
    pos = np.searchsorted(kal.index, idx, side="right") - 1
    nr = np.clip(pos, 0, None)
    erste = int(nr[0])  # Abschnitt am Datenbeginn bekommt die Nummer 0
    leerweg = kal["leerweg"].to_numpy(float)[nr]
    return {"abschnitt": (nr - erste).astype(np.int64), "leerweg": leerweg}

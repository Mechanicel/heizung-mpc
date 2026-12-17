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

from ..entitaeten import LUEFTEN_BEZUG, RAEUME, RAUM_BEGINN, raeume_mit_kontakt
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
        self.fg: tuple | None = None  # Stützstellen für F, G (kern.neuer_cache)
        # dasselbe für die Matrizen bei offenem Fenster (Lüften, das dem Zustand folgt)
        self.fg_offen_schluessel: bytes | None = None
        self.fg_offen: tuple | None = None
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
    # Öffnungsanteil: Anteil der Minute, in dem das Ventil offen war (0 … 1); `u` ist dann die
    # Öffnung in dieser Zeit. None: `u` gilt für die ganze Minute (Zustand zum Minutenbeginn)
    anteil: np.ndarray | None = None
    # `y`, `sigma` und `richtung` gelten, wie sie hier stehen: Auch ein Modell, das sonst
    # zusätzliche Minuten als Messung nimmt (Lüften, Kalibrier-Stoß), bildet sie nicht neu aus
    # dem Minutenraster. Für Messungen, die es im Raster nicht gibt (gehaltener Wert im Regler).
    messung_fest: bool = False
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
                         None if self.leerweg is None else self.leerweg[m],
                         None if self.anteil is None else self.anteil[m], self.messung_fest)

    @property
    def u_mittel(self) -> np.ndarray:
        """Mittlere Öffnung je Minute über die ganze Minute (Öffnung × Öffnungsanteil) – für
        Kennzahlen wie „Prozent mal Minuten“."""
        return self.u if self.anteil is None else self.u * self.anteil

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
            None if self.leerweg is None else rand(self.leerweg),
            None if self.anteil is None else np.concatenate([self.anteil, np.zeros(minuten)]),
            self.messung_fest)

    def nachbarn(self) -> np.ndarray:
        if self.t_nb is not None:
            return self.t_nb
        return np.nan_to_num(self.fuehler, nan=self.t0)

    def messung(self, fenster: bool = False, kalibrierung: bool = False,
                lueften: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """(Messwerte, Messrauschen, Richtung der Meldung). Ohne Angabe die Messungen nach den
        üblichen Ausschlüssen. Mit `fenster` zählen auch die Minuten mit offenem Fenster, mit
        `kalibrierung` die des Kalibrier-Fensters – jeweils nur, wenn sie allein deshalb
        ausgeschlossen sind (für Modelle, die Lüften bzw. den Kalibrier-Stoß selbst abbilden).
        Mit `lueften` zählen alle Minuten mit Lüften (Fensterkontakt, „Lüften vermutet“) als
        Messung: für Modelle, die das Lüften nur aus dem eigenen Fühler erkennen (ohne
        Kontakt lässt sich im Betrieb keine Minute ausnehmen)."""
        if self.messung_fest or not (fenster or kalibrierung or lueften):
            return self.y, self.sigma, self.richtung
        return self.speicher.zuletzt(
            f"messung{int(fenster)}{int(kalibrierung)}{int(lueften)}", None,
            lambda: _messung_erweitert(self, fenster, kalibrierung, lueften))

    def kalibrier_minuten(self) -> np.ndarray:
        """Minuten (Positionen), in denen ein neuer Kalibrier-Abschnitt des Ventils beginnt."""
        if self.abschnitt is None:
            return np.empty(0, dtype=np.int64)
        return self.speicher.zuletzt(
            "kalibrier_minuten", None,
            lambda: (np.flatnonzero(np.diff(self.abschnitt) != 0) + 1).astype(np.int64))

    def offene_minuten(self) -> tuple:
        """Die Minuten mit offenem Ventil (u > 0): (Positionen, Öffnung, Kalibrier-Abschnitt,
        Öffnungsanteil), die beiden letzten None, wenn der Datensatz sie nicht hat. Nur dort
        ist die wirksame Öffnung nicht null (`schaetzung.Modell.u_wirksam`)."""
        def auswahl() -> tuple:
            wo = np.flatnonzero(self.u > 0)
            return (wo, self.u[wo], None if self.abschnitt is None else self.abschnitt[wo],
                    None if self.anteil is None else self.anteil[wo])

        return self.speicher.zuletzt("offene_minuten", None, auswahl)

    def fenster_antrieb(self, erkannt: bool = False, lang: bool = False) -> np.ndarray:
        """Je Minute mit offenem Fenster: Raumtemperatur beim Öffnen (letzte Meldung davor)
        minus Außentemperatur, mindestens 0; sonst 0. Der zusätzliche Verlust beim Lüften ist
        im Modell proportional dazu – ohne Blick auf spätere Meldungen. Mit `erkannt` statt
        des Fensterkontakts nur „Lüften erkannt“ aus dem eigenen Fühler (`lueften_erkannt`);
        mit `lang` der verlängerte gemeinsame Eingang (`fenster_lang`)."""
        if erkannt:
            return self.lueften_erkannt()[1]
        if lang:
            return self.speicher.zuletzt(
                "fenster_antrieb_lang", None,
                lambda: _fenster_antrieb(self, self.fenster_lang()))
        return self.speicher.zuletzt("fenster_antrieb", None, lambda: _fenster_antrieb(self))

    def fenster_offen(self) -> np.ndarray:
        """Fensterkontakt je Minute (offen = True); ohne Minutenraster überall zu."""
        return self.speicher.zuletzt(
            "fenster_offen", None,
            lambda: (_spalte(self.df, "fenster_offen", False) if len(self.df) == len(self.u)
                     else np.zeros(len(self.u), dtype=bool)))

    def fenster_lang(self) -> np.ndarray:
        """Fenster offen in der verlängerten Form für Räume ohne eigenen Kontakt: ab „alle
        Fenster offen“, bis der Kontakt des Bezugsraums wieder zu ist (Spalte `fenster_lang`,
        beim Laden gebildet). Ohne diese Spalte (Räume mit eigenem Kontakt, Daten ohne
        Bezugsraum) der Fensterkontakt selbst."""
        return self.speicher.zuletzt("fenster_lang", None, lambda: _fenster_lang(self))

    def lueften_erkannt(self) -> tuple[np.ndarray, np.ndarray]:
        """(Lüften erkannt je Minute, Antrieb je Minute) nur aus dem Fühler des Raums und nur
        aus Werten bis zur jeweiligen Minute: Fällt der Fühler in `ERKANNT_FENSTER_MIN` Minuten
        um mindestens `ERKANNT_ABFALL` K, ohne dass geheizt wurde, gilt ab dieser Minute
        Lüften – bis zur ersten steigenden Meldung, höchstens `ERKANNT_MAX_MIN` Minuten.
        Antrieb: höchster Fühlerwert des Zeitfensters beim Auslösen minus Außentemperatur."""
        return self.speicher.zuletzt("lueften_erkannt", None, lambda: _lueften_erkannt(self))

    @property
    def t0(self) -> float:
        """Erster Fühlerwert (Startwert des Filters)."""
        return self.speicher.zuletzt(
            "t0", None, lambda: float(self.fuehler[~np.isnan(self.fuehler)][0]))


GRUND_KALIBRIERUNG = "Kalibrier-Fenster"  # Beginn des Ausschluss-Grunds der Aufbereitung
# „Lüften erkannt“ (PLAN.md „Bausteine je Raum“): Abfall in K, Zeitfenster und längste Dauer
ERKANNT_ABFALL = 0.4
ERKANNT_FENSTER_MIN = 10
ERKANNT_MAX_MIN = 30


def _spalte(df: pd.DataFrame, name: str, ersatz: bool) -> np.ndarray:
    if name not in df.columns:
        return np.full(len(df), ersatz, dtype=bool)
    return df[name].fillna(False).to_numpy(dtype=bool)


def _messung_erweitert(d: RaumDaten, fenster: bool, kalibrierung: bool, lueften: bool = False):
    """Messungen wie in `_lade_raumdaten`, aber auch in Minuten, die nur wegen des offenen
    Fensters bzw. nur wegen des Kalibrier-Fensters ausgeschlossen sind; mit `lueften` auch
    die Minuten mit „Lüften vermutet“."""
    df = d.df
    if len(df) != len(d.u) or "fuehler_korr" not in df.columns:
        return d.y, d.sigma, d.richtung  # ohne Minutenraster (Tests, verlängerte Daten)
    fenster = fenster or lueften
    sonst = ((~_spalte(df, "lueften_vermutet", False) | lueften)
             & ~_spalte(df, "kochen", False)
             & _spalte(df, "fuehler_lebt", True) & df["modus"].notna().to_numpy()
             & df["ventil"].notna().to_numpy() & df["heizt"].notna().to_numpy())
    ausschluss = _spalte(df, "ausschluss", False)
    offen = _spalte(df, "fenster_offen", False)
    nur_kal = np.zeros(len(df), dtype=bool)
    if kalibrierung and "ausschluss_grund" in df.columns:
        nur_kal = (ausschluss & df["ausschluss_grund"].fillna("").astype(str)
                   .str.startswith(GRUND_KALIBRIERUNG).to_numpy())
    ok = sonst & (~ausschluss | nur_kal) & (~offen | fenster)
    ok |= d.fit_ok  # nie weniger als die üblichen Messungen
    return messungen(df["fuehler_korr"], pd.Series(ok, index=df.index), mit_richtung=True)


def fenster_bis_bezug(gemeinsam: np.ndarray, bezug: np.ndarray) -> np.ndarray:
    """Gemeinsamer Eingang („alle Fenster offen“), verlängert bis der Kontakt des Bezugsraums
    wieder zu ist: offen ab der ersten Minute mit dem gemeinsamen Eingang innerhalb einer
    Phase, in der der Bezugskontakt offen ist, bis zum Ende dieser Phase. Der gemeinsame
    Eingang selbst bleibt immer erhalten. Jede Minute nutzt nur Werte bis zu dieser Minute."""
    gemeinsam = np.asarray(gemeinsam, dtype=bool)
    bezug = np.asarray(bezug, dtype=bool)
    if not len(gemeinsam):
        return gemeinsam.copy()
    treffer = gemeinsam & bezug
    zahl = np.cumsum(treffer)
    beginn = bezug & ~np.r_[False, bezug[:-1]]
    # Zahl der Treffer vor dem Beginn der laufenden Phase des Bezugskontakts
    davor = np.maximum.accumulate(np.where(beginn, zahl - treffer, 0))
    return gemeinsam | (bezug & (zahl > davor))


def _fenster_lang(d: RaumDaten) -> np.ndarray:
    if len(d.df) != len(d.u):
        return np.zeros(len(d.u), dtype=bool)
    spalte = "fenster_lang" if "fenster_lang" in d.df.columns else "fenster_offen"
    return _spalte(d.df, spalte, False)


def _fenster_antrieb(d: RaumDaten, offen: np.ndarray | None = None) -> np.ndarray:
    if offen is None:
        offen = _spalte(d.df, "fenster_offen", False) if len(d.df) == len(d.u) else None
    erg = np.zeros(len(d.u))
    if offen is None or not offen.any():
        return erg
    letzte = pd.Series(d.fuehler).ffill().to_numpy()  # letzte Meldung bis zu jeder Minute
    beginn = np.flatnonzero(offen & ~np.r_[False, offen[:-1]])
    ende = np.flatnonzero(offen & ~np.r_[offen[1:], False]) + 1
    for a, e in zip(beginn, ende, strict=True):
        t_raum = letzte[a - 1] if a > 0 else letzte[a]
        if np.isfinite(t_raum):
            erg[a:e] = np.clip(t_raum - d.t_aussen[a:e], 0.0, None)
    return erg


def _lueften_erkannt(d: RaumDaten) -> tuple[np.ndarray, np.ndarray]:
    n = len(d.u)
    f = pd.Series(d.fuehler).ffill()  # letzte Meldung bis zu jeder Minute
    if len(d.df) == n and "heizt" in d.df.columns:
        # auch ein Puls innerhalb einer Minute zählt als Heizen (Öffnungsanteil)
        heizt = d.df["heizt"].fillna(False).to_numpy(dtype=bool) | (d.u > 0)
    else:
        heizt = d.u > 0
    fenster = ERKANNT_FENSTER_MIN + 1
    hoechst = f.rolling(fenster, min_periods=2).max().to_numpy()
    geheizt = pd.Series(heizt.astype(float)).rolling(fenster, min_periods=1).max().to_numpy() > 0
    werte = f.to_numpy()
    ausloeser = (hoechst - werte >= ERKANNT_ABFALL - 1e-6) & ~geheizt
    erkannt = np.zeros(n, dtype=bool)
    antrieb = np.zeros(n)
    i = 0
    while i < n:
        if not ausloeser[i]:
            i += 1
            continue
        t_raum = hoechst[i]
        j = i
        while j < n and j - i < ERKANNT_MAX_MIN and not (j > i and werte[j] > werte[j - 1]):
            erkannt[j] = True
            antrieb[j] = max(t_raum - d.t_aussen[j], 0.0)
            j += 1
        i = max(j, i + 1)
    return erkannt, antrieb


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
    dann wirkt der Austausch nicht). Später dazugekommene Räume zählen nicht mit: Sonst
    änderte sich der Eingang der übrigen Räume mitten im Verlauf."""
    andere = []
    for k in RAEUME:
        if k == kuerzel or k in RAUM_BEGINN:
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
    lang = _lang_aus_bezug(kuerzel, df, eng)
    if lang is not None:
        df = df.assign(fenster_lang=pd.array(lang, dtype="boolean"))
    u, anteil = ventil_eingang(df)
    y, sig, richtung = messungen(df["fuehler_korr"], df["fit_ok"], mit_richtung=True)
    idx = df.index
    return RaumDaten(
        kuerzel=kuerzel,
        index=idx,
        u=u,
        anteil=anteil,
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


def _lang_aus_bezug(kuerzel: str, df: pd.DataFrame, eng) -> np.ndarray | None:
    """Verlängerter gemeinsamer Eingang eines Raums ohne eigenen Fensterkontakt
    (`fenster_bis_bezug` mit dem Kontakt des Bezugsraums); None für Räume mit eigenem Kontakt
    und wenn der Bezugsraum keine Daten hat. Ändert nichts an `fenster_offen`: Nur Modelle
    mit `lueften_lang` rechnen damit."""
    if kuerzel == LUEFTEN_BEZUG or kuerzel in raeume_mit_kontakt():
        return None
    if "fenster_offen" not in df.columns:
        return None
    bezug = _minuten(LUEFTEN_BEZUG, eng)
    if bezug is None or "fenster_offen" not in bezug.columns:
        return None
    offen = bezug["fenster_offen"].reindex(df.index).fillna(False).to_numpy(dtype=bool)
    return fenster_bis_bezug(_spalte(df, "fenster_offen", False), offen)


def ventil_eingang(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
    """Ventil-Eingang des Modells aus dem Minutenraster: (Öffnung 0 … 1, Öffnungsanteil der
    Minute). Wo das Raster den Öffnungsanteil kennt (`offen_anteil`, `offen_ventil`), gilt er
    – sekundengenau, auch für Pulse innerhalb einer Minute. Sonst (ältere Minuten, Lücken) der
    Zustand zum Minutenbeginn: Öffnung, wenn das Thermostat heizt, für die ganze Minute. Kennt
    das Raster den Anteil nirgends, ist das zweite Feld None."""
    heizt = df["heizt"].fillna(False).astype(bool)
    u = (df["ventil"] / 100).where(heizt, 0.0).fillna(0.0).clip(0, 1)
    if "offen_anteil" not in df.columns or "offen_ventil" not in df.columns:
        return u.to_numpy(dtype=float), None
    genau = (df["offen_anteil"].notna() & df["offen_ventil"].notna()).to_numpy()
    if not genau.any():
        return u.to_numpy(dtype=float), None
    anteil = np.where(genau, df["offen_anteil"].clip(0, 1).fillna(0.0).to_numpy(dtype=float),
                      (u.to_numpy(dtype=float) > 0).astype(float))
    oeffnung = np.where(genau, (df["offen_ventil"] / 100).clip(0, 1).fillna(0.0)
                        .to_numpy(dtype=float), u.to_numpy(dtype=float))
    # ohne offene Zeit gibt es keine Öffnung (und umgekehrt)
    offen = (anteil > 0) & (oeffnung > 0)
    return np.where(offen, oeffnung, 0.0), np.where(offen, anteil, 0.0)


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

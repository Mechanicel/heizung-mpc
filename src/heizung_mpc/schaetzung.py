"""Raummodelle schätzen (Maximum-Likelihood über Kalman-Innovationen), schrittweise
auswählen (Likelihood-Quotienten-Test) und bewerten (Ein-Schritt-Innovationen,
60-min-Vorhersage, freier Lauf).

Messmodell:
- Eine Messung nur, wenn der Fühler einen neuen Wert meldet (σ = SIGMA_MELDUNG).
- Zwischen Meldungen höchstens alle STUFE_INTERVALL Minuten eine schwache Messung
  „noch in der Stufe“ (σ = SIGMA_STUFE) mit dem gehaltenen Wert.
- Nur in Minuten mit fit_ok; sonst läuft das Modell ohne Messung weiter.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2

from . import raummodell as rm
from .export import TZ
from .konfig import lade_konfig

MODELL_ORDNER = lade_konfig().data_dir / "modell"  # nur Berichte und Plots; Daten in der DB
FILTER_START = pd.Timestamp("2026-11-27 12:00", tz=TZ)
# Training 28.11. bis einschließlich 05.12.; jeder spätere Tag ist automatisch Testtag
TRAIN = (pd.Timestamp("2026-11-28", tz=TZ), pd.Timestamp("2026-12-06", tz=TZ))
FTOL = 1e-7  # relative Abbruchschwelle; Unterschiede < 0,01 in log L sind bedeutungslos


def testtage(index: pd.DatetimeIndex) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Alle Kalendertage nach dem Training, für die Daten vorliegen (auch der laufende)."""
    tage = []
    t = TRAIN[1]
    while t <= index[-1]:
        tage.append((t, t + pd.Timedelta(days=1)))
        t = t + pd.Timedelta(days=1)
    return tage


def training(tage: int | None = None) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Trainingszeitraum; `tage` = nur die letzten n Tage (schnelle Entwicklungsläufe)."""
    if tage is None:
        return TRAIN
    return (TRAIN[1] - pd.Timedelta(days=tage), TRAIN[1])
TEST = (TRAIN[1], TRAIN[1] + pd.Timedelta(days=1))  # erster Testtag (für Plots)
HEUTE = TEST
VAR_STUFE = 0.2**2 / 12  # gehaltener Fühlerwert: echte Temperatur ±0,1 K (gleichverteilt)
Z95 = 1.96
SIGMA_MELDUNG = 0.07
SIGMA_STUFE = 0.12
STUFE_INTERVALL = 30
HORIZONT = 60
VORLAUF = pd.Timedelta(hours=12)  # Einschwingzeit des Filters vor dem Training
SIGNIFIKANZ = 0.05
REIHENFOLGE = ("L", "LH", "LHW", "LHW+")  # Vorwärtsauswahl; LHWr nur zum Vergleich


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

    def maske(self, von: pd.Timestamp, bis: pd.Timestamp) -> np.ndarray:
        return np.asarray((self.index >= von) & (self.index < bis))

    def ausschnitt(self, von: pd.Timestamp, bis: pd.Timestamp) -> RaumDaten:
        """Nur die Minuten in [von, bis) – der Filter muss nicht über alle Tage laufen."""
        m = self.maske(von, bis)
        return RaumDaten(self.kuerzel, self.index[m], self.u[m], self.t_aussen[m],
                         self.sonne[m], self.minute_tag[m], self.y[m], self.sigma[m],
                         self.fit_ok[m], self.fuehler[m], self.df[m],
                         None if self.richtung is None else self.richtung[m],
                         None if self.t_nb is None else self.t_nb[m])

    def nachbarn(self) -> np.ndarray:
        if self.t_nb is not None:
            return self.t_nb
        return np.nan_to_num(self.fuehler, nan=self.t0)

    @property
    def t0(self) -> float:
        return float(self.fuehler[~np.isnan(self.fuehler)][0])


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


def _minuten(kuerzel: str, ordner: Path | None, eng) -> pd.DataFrame | None:
    """Minutenraster eines Raums: aus der Datenbank, oder (Tests) aus einem Parquet-Ordner."""
    if ordner is not None:
        datei = ordner / f"{kuerzel}.parquet"
        return pd.read_parquet(datei) if datei.exists() else None
    from . import dbdaten
    from .db import engine

    df = dbdaten.lade_minuten(eng or engine(), kuerzel)
    return df if len(df) else None


def nachbar_temperatur(kuerzel: str, index: pd.DatetimeIndex, eigene: pd.Series,
                       ordner: Path | None = None, eng=None) -> np.ndarray:
    """Mittel der gemessenen Temperaturen der anderen Räume (fehlende Werte: eigener Raum,
    dann wirkt der Austausch nicht)."""
    from .entitaeten import RAEUME

    andere = []
    for k in RAEUME:
        if k == kuerzel:
            continue
        m = _minuten(k, ordner, eng)
        if m is not None:
            andere.append(m["fuehler_korr"].reindex(index))
    if not andere:
        return eigene.ffill().bfill().to_numpy(dtype=float)
    mittel = pd.concat(andere, axis=1).mean(axis=1)
    return mittel.fillna(eigene).ffill().bfill().to_numpy(dtype=float)


def lade_raumdaten(kuerzel: str, ordner: Path | None = None, eng=None) -> RaumDaten:
    """Raumdaten für das Modell aus der Datenbank (Tabelle `minuten`); mit `ordner` aus einem
    Parquet-Ordner (nur für Vergleiche und Tests)."""
    df = _minuten(kuerzel, ordner, eng)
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
        t_nb=nachbar_temperatur(kuerzel, idx, df["fuehler_korr"], ordner, eng),
    )


# ---------------------------------------------------------------- Modell auswerten


@dataclass
class Modell:
    """Struktur + Parameterwerte, mit bequemen Aufrufen des numba-Kerns."""

    struktur: rm.Struktur
    werte: dict[str, float]

    def kern(self):
        return rm.matrizen(self.struktur, self.werte)

    def a_verlauf(self, d: RaumDaten) -> np.ndarray:
        return rm.hausheizung(d.minute_tag, self.werte)

    def a_steig(self, d: RaumDaten, a_arr: np.ndarray) -> np.ndarray:
        return rm.steigleitung(d.minute_tag, self.werte, a_arr)

    def y(self, d: RaumDaten) -> np.ndarray:
        """Messwerte; bei geschätztem Versatz liegt die echte Temperatur bei einer
        steigenden Meldung um den Versatz darunter, bei einer fallenden darüber."""
        dv = self.werte.get("fuehler_versatz", 0.0)
        if dv == 0.0 or d.richtung is None:
            return d.y
        return d.y - d.richtung * dv

    def u(self, d: RaumDaten) -> np.ndarray:
        if "totzeit" in self.struktur.parameter:
            return rm.verzoegert(d.u, self.werte["totzeit"])
        return d.u

    def lauf(self, d: RaumDaten, maske: np.ndarray, speichern: bool):
        a0, a1, b = self.kern()
        s = self.struktur
        a_arr = self.a_verlauf(d)
        x0 = np.full(len(s.zustaende), d.t0)
        erg = rm.kalman_lauf(a0, a1, b, s.luft, self.werte["gamma"], self.u(d), a_arr,
                             self.a_steig(d, a_arr), d.t_aussen, d.sonne, d.nachbarn(),
                             self.y(d), d.sigma,
                             maske, x0, rm.anfangs_kovarianz(s),
                             rm.rauschen(s, self.werte), speichern)
        return erg, a_arr

    def log_likelihood(self, d: RaumDaten, maske: np.ndarray) -> float:
        (ll, *_), _ = self.lauf(d, maske, False)
        return ll


@dataclass
class FitErgebnis:
    kuerzel: str
    struktur: str
    werte: dict[str, float]
    frei: list[str]
    ll: float
    n_mess: int
    sigma: dict[str, float]
    korrelation: pd.DataFrame
    am_rand: list[str]
    hesse_ok: bool
    laufzeit_s: float

    @property
    def n_param(self) -> int:
        return len(self.frei)

    def als_dict(self) -> dict:
        return {"kuerzel": self.kuerzel, "struktur": self.struktur, "werte": self.werte,
                "frei": self.frei, "ll": self.ll, "n_mess": self.n_mess, "sigma": self.sigma,
                "korrelation": self.korrelation.to_dict(), "am_rand": self.am_rand,
                "hesse_ok": self.hesse_ok, "laufzeit_s": self.laufzeit_s}

    @classmethod
    def aus_dict(cls, d: dict) -> FitErgebnis:
        from .dbmodell import zahl  # jsonb kennt kein NaN/inf: null bzw. "inf"

        korr = pd.DataFrame(d["korrelation"]).apply(pd.to_numeric, errors="coerce")
        return cls(d["kuerzel"], d["struktur"], d["werte"], d["frei"], d["ll"], d["n_mess"],
                   {k: zahl(v) for k, v in d["sigma"].items()}, korr, d["am_rand"],
                   d["hesse_ok"], d["laufzeit_s"])

    @property
    def aic(self) -> float:
        return -2 * self.ll + 2 * self.n_param

    @property
    def bic(self) -> float:
        return -2 * self.ll + np.log(self.n_mess) * self.n_param


def schaetze(
    d: RaumDaten,
    struktur: str,
    start: dict[str, float] | None = None,
    fest: dict[str, float] | None = None,
    hesse: bool = True,
    powell: bool = True,
    train: tuple[pd.Timestamp, pd.Timestamp] = TRAIN,
    zusatz: tuple[str, ...] = (),
    ausgabe=print,
) -> FitErgebnis:
    """Maximum-Likelihood-Fit einer Struktur auf den Trainingstagen.

    Ablauf: optional Powell (robust, ohne Ableitungen; nur nötig bei schlechten
    Startwerten), dann L-BFGS-B mit Neustarts, bis keine Verbesserung mehr.
    Unsicherheiten aus der Hesse-Matrix.
    """
    s = rm.STRUKTUREN[struktur]
    fest = fest or {}
    werte = rm.startwerte() | (start or {}) | fest
    frei = [n for n in (*s.parameter, *zusatz) if n not in fest]
    # Filter nur über Training + Vorlauf (Einschwingen) rechnen
    d = d.ausschnitt(train[0] - VORLAUF, train[1])
    maske = d.maske(*train)

    def modell(z: np.ndarray) -> Modell:
        w = dict(werte)
        for n, zi in zip(frei, z, strict=True):
            w[n] = rm.wert_aus_z(n, float(zi))
        return Modell(s, w)

    def nll(z: np.ndarray) -> float:
        v = -modell(z).log_likelihood(d, maske)
        return v if np.isfinite(v) else 1e12

    z = np.clip([rm.z_aus_wert(n, werte[n]) for n in frei], 0.0, 1.0)
    grenzen = [(0.0, 1.0)] * len(z)
    t0 = time.perf_counter()
    if powell:
        z = minimize(nll, z, method="Powell", bounds=grenzen,
                     options={"maxfev": 30000, "xtol": 1e-4, "ftol": FTOL}).x

    def lbfgsb(z: np.ndarray) -> tuple[np.ndarray, float]:
        f_alt = nll(z)
        for _ in range(10):
            res = minimize(nll, z, method="L-BFGS-B", bounds=grenzen,
                           options={"maxiter": 3000, "maxfun": 300000, "eps": 1e-6,
                                    "ftol": FTOL})
            if res.fun < f_alt:
                z = res.x
            if f_alt - res.fun < 0.01:
                return z, min(f_alt, res.fun)
            f_alt = res.fun
        return z, f_alt

    z, f = lbfgsb(z)
    # kurzes Nachpolieren ohne Ableitungen: L-BFGS-B bleibt in flachen Senken hängen
    for _ in range(3):
        pol = minimize(nll, z, method="Powell", bounds=grenzen,
                       options={"maxfev": 3000, "xtol": 1e-4, "ftol": FTOL})
        if f - pol.fun < 0.01:
            break
        z, f = lbfgsb(pol.x)
    laufzeit = time.perf_counter() - t0

    m = modell(z)
    (ll, n_mess, *_), _ = m.lauf(d, maske, False)
    ausgabe(f"  {d.kuerzel} {struktur:5s}: log L = {ll:9.1f}, {len(frei)} Parameter, "
            f"{laufzeit:.0f} s")

    innen = [i for i, zi in enumerate(z) if 0.01 < zi < 0.99]
    am_rand = [frei[i] for i in range(len(frei)) if i not in innen]
    sigma = {n: float("nan") for n in frei}
    korr = pd.DataFrame()
    hesse_ok = False
    flach: list[str] = []
    if hesse and innen:
        cov, hesse_ok, flach_idx = _kovarianz(nll, np.asarray(z), innen)
        flach = [frei[i] for i in flach_idx]
        namen = [frei[i] for i in innen if i not in flach_idx]
        for n in flach:
            sigma[n] = float("inf")
        for k, n in enumerate(namen):
            sigma[n] = float(np.sqrt(max(cov[k, k], 0.0))
                             * abs(rm.ableitung_wert_nach_z(n, m.werte[n])))
        dg = np.sqrt(np.clip(np.diag(cov), 1e-300, None))
        korr = pd.DataFrame(cov / np.outer(dg, dg), index=namen, columns=namen)
    return FitErgebnis(d.kuerzel, struktur, m.werte, frei, ll, n_mess, sigma, korr, am_rand,
                       hesse_ok, laufzeit)


def _kovarianz(f, z: np.ndarray, innen: list[int], h: float = 1e-3):
    """Inverse der numerischen Hesse-Matrix der −log L (in normierten Koordinaten).

    Richtungen, in denen die Likelihood flach ist (Krümmung ≈ 0), sind aus den Daten
    nicht bestimmbar; sie werden gemeldet und nicht mit invertiert.
    Rückgabe: (Kovarianz der übrigen, positiv definit?, Indizes der flachen)."""
    n = len(innen)
    hm = np.zeros((n, n))
    f0 = f(z)

    def fz(delta: dict[int, float]) -> float:
        zz = z.copy()
        for i, dlt in delta.items():
            zz[i] += dlt
        return f(zz)

    for a in range(n):
        ia = innen[a]
        hm[a, a] = (fz({ia: h}) - 2 * f0 + fz({ia: -h})) / h**2
        for b in range(a + 1, n):
            ib = innen[b]
            v = (fz({ia: h, ib: h}) - fz({ia: h, ib: -h}) - fz({ia: -h, ib: h})
                 + fz({ia: -h, ib: -h})) / (4 * h * h)
            hm[a, b] = hm[b, a] = v
    flach_pos = [a for a in range(n) if hm[a, a] <= 1e-3]
    behalten = [a for a in range(n) if a not in flach_pos]
    hb = hm[np.ix_(behalten, behalten)]
    flach = [innen[a] for a in flach_pos]
    try:
        np.linalg.cholesky(hb)
        return np.linalg.inv(hb), True, flach
    except np.linalg.LinAlgError:
        return np.linalg.pinv(hb), False, flach


# ---------------------------------------------------------------- Vorwärtsauswahl


@dataclass
class LrTest:
    klein: str
    gross: str
    lr: float
    df: int
    p: float

    @property
    def angenommen(self) -> bool:
        return self.p < SIGNIFIKANZ


def lr_test(klein: FitErgebnis, gross: FitErgebnis) -> LrTest:
    lr = 2 * (gross.ll - klein.ll)
    df = gross.n_param - klein.n_param
    p = float(chi2.sf(max(lr, 0.0), df)) if df > 0 else float("nan")
    return LrTest(klein.struktur, gross.struktur, lr, df, p)


def vorwaertsauswahl(
    d: RaumDaten, train: tuple[pd.Timestamp, pd.Timestamp] = TRAIN, ausgabe=print
) -> tuple[list[FitErgebnis], list[LrTest], str]:
    """L → LH → LHW → LHW+; ein Schritt zählt nur, wenn der LR-Test signifikant ist.
    Alle Stufen werden geschätzt (zum Vergleich), gewählt wird die letzte signifikante.
    Jede Stufe startet bei den Werten der vorigen. LHWr läuft zusätzlich zum Vergleich."""
    ergebnisse: list[FitErgebnis] = []
    tests: list[LrTest] = []
    gewaehlt = REIHENFOLGE[0]
    weiter = True
    start: dict[str, float] = {}
    for name in REIHENFOLGE:
        # Powell nur für die erste Stufe; danach Start bei den Werten der vorigen
        e = schaetze(d, name, start=start, powell=not ergebnisse, train=train,
                     ausgabe=ausgabe)
        if ergebnisse:
            t = lr_test(ergebnisse[-1], e)
            tests.append(t)
            ausgabe(f"    LR-Test {t.klein} → {t.gross}: 2ΔlogL = {t.lr:.1f}, df = {t.df}, "
                    f"p = {t.p:.2g} → {'ja' if t.angenommen else 'nein'}")
            if weiter and t.angenommen:
                gewaehlt = name
            else:
                weiter = False
        ergebnisse.append(e)
        start = e.werte
    # Vergleich: Wände in Reihe (nicht geschachtelt), Start bei LHW
    lhw = next(e for e in ergebnisse if e.struktur == "LHW")
    ergebnisse.append(schaetze(d, "LHWr", start=lhw.werte, powell=False, train=train,
                               ausgabe=ausgabe))
    return ergebnisse, tests, gewaehlt


# ---------------------------------------------------------------- Abgeleitete Größen


def abgeleitet(e: FitErgebnis, t_aussen: float) -> dict[str, float]:
    """Verständliche Größen. Verlust: Luft auf 17 °C gehalten, übrige Speicher im
    Gleichgewicht, ohne Sonne (≈ Abkühlrate ohne Heizen, vergleichbar mit L des
    heutigen Modells; positiv = kühlt ab). Heizwirkung: zusätzliche Erwärmung der Luft
    bei Ventil 30 % im Gleichgewicht des Heizkörpers."""
    s = rm.STRUKTUREN[e.struktur]
    a0, a1, b = rm.matrizen(s, e.werte)
    ia = s.luft
    andere = [i for i in range(len(s.zustaende)) if i != ia]

    def ableitung_luft(v: float, a: float) -> float:
        w = np.array([t_aussen, 0.0, a, 1.0, v, 17.0])  # Nachbarn bei 17 °C
        amat = a0 + v * a1
        c = b @ w
        x = np.zeros(len(s.zustaende))
        x[ia] = 17.0
        if andere:
            aa = amat[np.ix_(andere, andere)]
            rhs = -(c[andere] + amat[np.ix_(andere, [ia])][:, 0] * 17.0)
            x[andere] = np.linalg.solve(aa, rhs)
        return float((amat @ x + c)[ia])

    erg = {}
    for name, a in (("tag", 1.0), ("nacht", 0.0)):
        erg[f"verlust_17_{name}_K_h"] = -60 * ableitung_luft(0.0, a)
    v30 = 0.3 ** e.werte["gamma"]
    erg["heizwirkung_u30_K_h"] = 60 * (ableitung_luft(v30, 1.0) - ableitung_luft(0.0, 1.0))
    if "h" in s.zustaende:
        ih = s.zustaende.index("h")
        erg["ladezeit_u30_min"] = -1 / (a0 + v30 * a1)[ih, ih]
        erg["abkuehlzeit_hk_min"] = e.werte["tau_hk"]
    if "w" in s.zustaende:
        iw = s.zustaende.index("w")
        erg["zeitkonstante_waende_h"] = -1 / a0[iw, iw] / 60
    return erg

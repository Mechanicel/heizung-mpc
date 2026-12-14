"""Diagnose eines Modells: Residuen (nach Bacher & Madsen 2011) und Informationsgehalt der Daten.

Residuen = standardisierte Innovationen des Kalman-Filters (Ein-Schritt-Vorhersagefehler an
den Messzeitpunkten, geteilt durch ihre Standardabweichung). Bei gleichmäßig abgetasteten,
unquantisierten Messungen wären sie bei passender Struktur weiß mit Streuung 1.

ACHTUNG: Das gilt hier nicht. Der Fühler meldet nur bei einer Änderung um eine 0,2-K-Stufe;
die Messzeitpunkte hängen also vom Verlauf selbst ab, dazu kommen die „noch in der Stufe“-
Messungen. Dadurch sind die Residuen auch bei exakt richtigem Modell korreliert (ACF(1) ≈
0,4–0,5) und der Test gegen „weiß“ schlägt immer an. Maßstab ist deshalb die Referenz aus
`referenz_simulation`: Daten aus dem Modell selbst erzeugt, wie der Fühler quantisiert und
genauso ausgewertet. Auffällig ist nur, was außerhalb dieser Referenz liegt.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import chi2

from . import raummodell as rm
from .nacht import NACHT_ENDE, NACHT_START
from .raumdaten import TRAIN, VORLAUF, RaumDaten, Zeitraum, messungen
from .schaetzung import Modell

MAX_LAG = 30
PHASEN = ("alle", "Ventil offen", "Nachwärme", "Ventil zu", "Sonne", "Nacht",
          "Pause Hausheizung", "Rampe Hausheizung", "nach Kochen")
NACHWAERME_MIN = 90  # so lange nach dem letzten Heizen zählt eine Messung als „Nachwärme“


def standardisierte_residuen(d: RaumDaten, m: Modell, train: Zeitraum = TRAIN) -> pd.DataFrame:
    """Je Messung im Training: z = Innovation/√Varianz und die Phase der Messung."""
    (_ll, _n, _xs, _ps, innov, svar), a_arr = m.lauf(d, np.zeros(len(d.u), bool), True)
    z = innov / np.sqrt(svar)
    im_train = d.maske(*train) & np.isfinite(z)
    u = pd.Series(d.u)
    kuerzlich = (u.rolling(10, min_periods=1).max() > 0).to_numpy()  # Ventil in den letzten 10 min
    davor = (u.rolling(NACHWAERME_MIN, min_periods=1).max() > 0).to_numpy()
    kochen = (pd.Series(d.df["kochen"].fillna(False).to_numpy(dtype=float))
              .rolling(NACHWAERME_MIN, min_periods=1).max().to_numpy() > 0
              if "kochen" in d.df.columns else np.zeros(len(d.u), dtype=bool))
    mt = d.minute_tag
    df = pd.DataFrame({
        "z": z, "Ventil offen": kuerzlich, "Nachwärme": davor & ~kuerzlich, "Ventil zu": ~davor,
        "nach Kochen": kochen, "Sonne": d.sonne > 0.05,
        "Nacht": (mt >= NACHT_START) & (mt < NACHT_ENDE),
        "Pause Hausheizung": a_arr < 0.1,
        "Rampe Hausheizung": (a_arr >= 0.1) & (a_arr < 0.9),
        "a": a_arr}, index=d.index)
    return df[im_train]


def acf(x: np.ndarray, max_lag: int = MAX_LAG) -> np.ndarray:
    """Autokorrelation der Folge x (Lag 1…max_lag); Folge = Messungen hintereinander."""
    x = np.asarray(x, float)
    x = x - x.mean()
    v = float(np.dot(x, x))
    if len(x) <= max_lag + 1 or v == 0:
        return np.full(max_lag, np.nan)
    return np.array([np.dot(x[:-k], x[k:]) / v for k in range(1, max_lag + 1)])


def ljung_box(x: np.ndarray, max_lag: int = MAX_LAG) -> float:
    """p-Wert des Ljung-Box-Tests (weiß, Lags 1…max_lag)."""
    n = len(x)
    r = acf(x, max_lag)
    if not np.all(np.isfinite(r)):
        return float("nan")
    q = n * (n + 2) * float(np.sum(r**2 / (n - np.arange(1, max_lag + 1))))
    return float(chi2.sf(q, max_lag))


def kumuliertes_periodogramm(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Frequenzen (0…0,5), kumuliertes normiertes Periodogramm, 95-%-Band (1,36/√q).
    Weißes Rauschen liegt auf der Diagonalen innerhalb des Bandes."""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    if n < 8:
        return np.array([]), np.array([]), float("nan")
    p = np.abs(np.fft.rfft(x)[1:]) ** 2
    q = len(p)
    c = np.cumsum(p) / p.sum()
    return np.arange(1, q + 1) / n, c, 1.36 / np.sqrt(q)


@dataclass
class Phasenbefund:
    phase: str
    n: int
    mittel: float
    streuung: float
    acf1: float
    ljung_box_p: float
    periodogramm_abw: float  # größte Abweichung von der Diagonalen
    weiss: bool


def phasenbefunde(res: pd.DataFrame) -> list[Phasenbefund]:
    """Befund je Phase. „Weiß“ nur, wenn Ljung-Box p ≥ 0,05 und das kumulierte Periodogramm im
    95-%-Band liegt; Phasen mit weniger als 30 Messungen werden mit n angezeigt, aber nicht
    bewertet."""
    erg = []
    for ph in PHASEN:
        if ph != "alle" and ph not in res.columns:
            continue
        z = res["z"].to_numpy() if ph == "alle" else res.loc[res[ph], "z"].to_numpy()
        if len(z) < 30:
            erg.append(Phasenbefund(ph, len(z), float(np.mean(z)) if len(z) else np.nan,
                                    float(np.std(z)) if len(z) else np.nan, np.nan, np.nan,
                                    np.nan, False))
            continue
        f, c, band = kumuliertes_periodogramm(z)
        abw = float(np.max(np.abs(c - f / 0.5))) if len(f) else float("nan")
        p = ljung_box(z)
        erg.append(Phasenbefund(ph, len(z), float(z.mean()), float(z.std()), float(acf(z)[0]),
                                p, abw, bool(p >= 0.05 and abw <= band)))
    return erg


def informationsgehalt(d: RaumDaten, train: Zeitraum = TRAIN) -> dict:
    """Wie viel Anregung enthalten die Trainingsdaten? Anteil Zeit mit Ventil > 0, Spannweite
    (5.–95. Perzentil) und Streuung von Raum − Außen und Raum − Nachbarn."""
    m = d.maske(*train) & d.fit_ok
    raum = pd.Series(d.fuehler).ffill().to_numpy()
    out = d.t_aussen
    nb = d.nachbarn()

    def spanne(x: np.ndarray) -> dict:
        x = x[m & np.isfinite(x)]
        return {"p5": float(np.percentile(x, 5)), "p95": float(np.percentile(x, 95)),
                "streuung": float(np.std(x))}

    return {"ventil_offen_anteil": float((d.u[m] > 0).mean()),
            "ventil_mittel_wenn_offen": float(d.u[m][d.u[m] > 0].mean()) if (d.u[m] > 0).any()
            else 0.0, "raum_minus_aussen": spanne(raum - out),
            "raum_minus_nachbar": spanne(raum - nb),
            "raum": spanne(raum), "aussen": spanne(out), "minuten": int(m.sum())}


def modell_aus_final(fin: dict, ml: bool = True) -> Modell:
    """Modell aus einem Endmodell-Datensatz (mit `ml` die Werte vor dem Nachtraining, auf
    denen die Likelihood beruht)."""
    werte = {**fin["werte"], **((fin.get("zusatz") or {}).get("werte_ml") or {})} if ml \
        else fin["werte"]
    return Modell(rm.STRUKTUREN[fin["struktur"]], werte)


def simulierte_daten(d: RaumDaten, m: Modell, seed: int) -> RaumDaten:
    """Daten, wie sie der Fühler liefern würde, wenn das Modell exakt stimmte: Lauf mit den
    echten Eingängen und dem Prozessrauschen des Modells, auf das 0,2-K-Raster gerundet,
    Messungen nach demselben Messmodell wie bei den echten Daten."""
    a0, a1, b = m.kern()
    s = m.struktur
    a_arr = m.a_verlauf(d)
    q = rm.rauschen(s, m.werte)
    rausch = np.random.default_rng(seed).normal(size=(len(d.u), len(q)))
    if m._zustandsabhaengig():
        luft = _simuliere_mit_fenster(d, m, a0, a1, b, a_arr, q, rausch)
    else:
        luft = rm.simuliere_rauschen(a0, a1, b, s.mess, m.werte["gamma"], m.u(d), a_arr,
                                     m.a_steig(d, a_arr), m.t_aussen(d), d.sonne, m.nachbarn(d),
                                     rm.anfangszustand(s, d.t0), q, rausch, m.hk_exp, s.luft)
    # Meldung liegt an der Stufengrenze: steigend um den Versatz zu hoch gemeldet (Rundung)
    fuehler = pd.Series(np.round(luft / 0.2) * 0.2, index=d.index)
    y, sig, rtg = messungen(fuehler, pd.Series(d.fit_ok, index=d.index), mit_richtung=True)
    # auch im Minutenraster ersetzen: Modelle, die Lüften oder den Kalibrier-Stoß abbilden,
    # lesen ihre zusätzlichen Messungen von dort (`RaumDaten.messung`)
    df = (d.df.assign(fuehler_korr=fuehler.to_numpy())
          if "fuehler_korr" in d.df.columns and len(d.df) == len(d.u) else d.df)
    return dataclasses.replace(d, y=y, sigma=sig, richtung=rtg, fuehler=fuehler.to_numpy(),
                               df=df)


def _simuliere_mit_fenster(d: RaumDaten, m: Modell, a0, a1, b, a_arr, q, rausch) -> np.ndarray:
    """Erzeugter Verlauf der gemessenen Größe, wenn das Lüften dem Zustand folgt: Abschnitte
    mit offenem Fenster rechnen mit `rm.matrizen_offen`, jeder beginnt mit dem Zustand am Ende
    des vorigen."""
    s = m.struktur
    a0_o, b_o = rm.matrizen_offen(s, m.werte, a0, b)
    v = rm.stellgroesse(m.werte["gamma"], m.u(d), a_arr)
    a_st, nb, offen = m.a_steig(d, a_arr), m.nachbarn(d), m.fenster(d)
    ta_zu, ta_offen = m.t_aussen(d), m.t_aussen_offen(d, b_o)
    x = rm.anfangszustand(s, d.t0)
    luft = np.empty(len(d.u))
    for von, bis in rm.abschnitte_gleicher_art(offen):
        t = slice(von, bis + 1)
        m_a0, m_b = (a0_o, b_o) if offen[von] else (a0, b)
        ta = ta_offen if offen[von] else ta_zu
        xs = rm.simuliere_rauschen_zustand(m_a0, a1, m_b, v[t], a_st[t], ta[t],
                                           d.sonne[t], nb[t], x, q, rausch[t])
        luft[t] = xs[:, s.mess]
        x = xs[-1].copy()
    return luft


def referenz_simulation(d: RaumDaten, m: Modell, train: Zeitraum = TRAIN, n: int = 20) -> dict:
    """Spannweite (kleinster/größter Wert aus n Läufen) von ACF(1), Streuung und Mittel der
    Residuen je Phase, wenn das Modell exakt stimmt. Echte Werte außerhalb sind auffällig
    (bei n = 20 entspricht das etwa einem zweiseitigen 10-%-Test)."""
    d = d.ausschnitt(train[0] - VORLAUF, train[1])
    werte: dict[str, dict[str, list[float]]] = {}
    for seed in range(n):
        res = standardisierte_residuen(simulierte_daten(d, m, seed), m, train)
        for b in phasenbefunde(res):
            if b.n >= 30:
                w = werte.setdefault(b.phase, {"acf1": [], "streuung": [], "mittel": [],
                                               "n": []})
                w["acf1"].append(b.acf1)
                w["streuung"].append(b.streuung)
                w["mittel"].append(b.mittel)
                w["n"].append(b.n)
    return {ph: {k: [float(np.min(v)), float(np.max(v))] for k, v in w.items()}
            for ph, w in werte.items() if len(w["acf1"]) >= n // 2}


def auffaellig(befund: dict, ref: dict | None) -> list[str]:
    """Welche Kennzahlen der echten Residuen liegen außerhalb der Referenz?"""
    if ref is None or befund["n"] < 30:
        return []
    erg = []
    for name, schluessel in (("ACF(1)", "acf1"), ("Streuung", "streuung"), ("Mittel", "mittel")):
        lo, hi = ref[schluessel]
        v = befund[schluessel]
        if v is not None and not (lo <= v <= hi):
            erg.append(f"{name} {'über' if v > hi else 'unter'} der Referenz")
    return erg

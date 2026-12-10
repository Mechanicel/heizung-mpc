"""Ventil-Zustände: Öffnungsanteil je Minute, Kalibrierungen der Thermostate und
Undicht-Phasen.

Öffnungsanteil: Das Minutenraster zeigt Ventil und „heizt“ nur zum Minutenbeginn – ein Puls
innerhalb einer Minute fehlt dort, alle anderen sind auf ganze Minuten gerundet.
`offen_je_minute` rechnet stattdessen aus den Zeitstempeln der Meldungen, wie lange das Ventil
in jeder Minute offen war. Dieselbe Funktion legt die geplanten Pulse des Reglers auf die
Minuten (`puls_je_minute`): Raster und Planer rechnen angebrochene Minuten gleich.

Kalibrierungen: Das Thermostat meldet Schließ-Spannung (`valve_closing_limit_voltage`),
Leerweg (`idle_steps`) und Schließweg (`closing_steps`). Ändert sich einer dieser Werte, wurde
das Ventil neu kalibriert – danach kann die Kennlinie (Totbereich) anders sein.

Undicht-Phasen: Der Raum wird wärmer, obwohl das Ventil seit mindestens einer Stunde zu ist.
Dann heißt „Ventil 0“ nicht „keine Wärme“, und die Daten verfälschen Steigleitung, Zusatzwärme
und Totbereich. Erkennung mit derselben Regel wie die Warnung in Home Assistant.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..db.rohwerte import kalibrierungen  # noqa: F401  (hier weiter verfügbar)


def offen_je_minute(zeit_s: np.ndarray, stellung: np.ndarray, gitter_s: np.ndarray,
                    ende_s: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Öffnungsanteil je Minute aus dem sekundengenauen Verlauf der wirksamen Ventilstellung.

    `stellung[i]` gilt ab `zeit_s[i]` (Sekunden, aufsteigend) bis zur nächsten Meldung: eine
    Stufenfunktion mit 0 = zu und NaN = unbekannt. Die letzte Meldung gilt bis `ende_s` (das
    Datenende; ohne Angabe bis zum Ende der letzten Minute); danach gilt das Ventil als zu,
    denn die laufende Minute ist noch nicht vorbei. Je Minute [gitter_s[k], gitter_s[k] + 60):

    - Anteil der Minute, in dem die Stellung über 0 lag (0 … 1),
    - mittlere Stellung in dieser Zeit (0, wenn das Ventil nie offen war).

    Minuten, in denen die Stellung auch nur zeitweise unbekannt ist oder die vor der ersten
    Meldung beginnen, bekommen in beiden Feldern NaN."""
    t = np.asarray(zeit_s, dtype=float)
    u = np.asarray(stellung, dtype=float)
    g0 = np.asarray(gitter_s, dtype=float)
    leer = np.full(len(g0), np.nan)
    if len(t) == 0 or len(g0) == 0:
        return leer, leer.copy()
    ende = float(g0[-1] + 60.0) if ende_s is None else float(ende_s)
    stuetz = np.r_[t, max(ende, t[-1])]
    dauer = np.diff(stuetz)  # so lange gilt jede Stufe
    offen = np.nan_to_num(u) > 0
    summe = lambda je_stufe: np.r_[0.0, np.cumsum(je_stufe * dauer)]
    # Integrale bis zu jeder Stützstelle; dazwischen linear, weil die Stufen konstant sind
    in_minute = lambda s: np.interp(g0 + 60.0, stuetz, s) - np.interp(g0, stuetz, s)
    sekunden = in_minute(summe(offen))
    gewichtet = in_minute(summe(np.where(offen, u, 0.0)))
    unbekannt = (in_minute(summe(np.isnan(u))) > 1e-9) | (g0 < t[0])
    with np.errstate(invalid="ignore", divide="ignore"):
        mittel = np.where(sekunden > 1e-9, gewichtet / sekunden, 0.0)
    anteil = np.clip(sekunden / 60.0, 0.0, 1.0)
    return np.where(unbekannt, np.nan, anteil), np.where(unbekannt, np.nan, mittel)


def puls_je_minute(beginn_s: float, dauer_s: float) -> np.ndarray:
    """Anteil je Minute, in dem ein Puls offen ist, der `beginn_s` Sekunden nach dem Beginn
    der ersten Minute anfängt und `dauer_s` Sekunden dauert – mit derselben Funktion gerechnet
    wie das Minutenraster. Das erste Feld gehört zur Minute, in der `beginn_s` = 0 liegt."""
    ende = max(beginn_s + dauer_s, beginn_s)
    n = max(math.ceil(ende / 60.0 - 1e-9), 1)
    anteil, _ = offen_je_minute(np.array([0.0, beginn_s, ende]), np.array([0.0, 1.0, 0.0]),
                                60.0 * np.arange(n), ende_s=60.0 * n)
    return anteil


ZU_MINUTEN = 60  # Ventil und Fenster so lange zu
UEBER_SOLL = 0.6  # K über dem Soll
ANSTIEG_FENSTER = 30  # min: „steigend“ = wärmer als vor so vielen Minuten
FEUCHTE_SPANNE_MAX = 5.0  # Küche: darüber wird gekocht
SPANNUNG_GRENZE = 2500.0  # mV, Vermutung: darunter schließt das Ventil nicht sicher


def spannung_verlauf(kal: pd.DataFrame, index: pd.DatetimeIndex) -> np.ndarray:
    """Schließ-Spannung je Minute (gültig ab der jeweiligen Kalibrierung)."""
    if len(kal) == 0:
        return np.full(len(index), np.nan)
    return kal["spannung_mv"].reindex(index.union(kal.index)).ffill().reindex(index).to_numpy()


def regel_undicht(df: pd.DataFrame, raum: str) -> pd.Series:
    """Je Minute: Regel der Undicht-Warnung erfüllt?
    Ventil ≥ 60 min auf 0 und nicht heizend, Fenster ≥ 60 min zu, Fühler ≥ Soll + 0,6 K und
    steigend; Küche ohne Kochen (Feuchte-Spanne ≤ 5)."""
    ventil = df["ventil"].fillna(0.0)
    heizt = df["heizt"].fillna(False).astype(float)
    fenster = df["fenster_offen"].fillna(False).astype(float)
    zu = ((ventil.rolling(ZU_MINUTEN, min_periods=ZU_MINUTEN).max() == 0)
          & (heizt.rolling(ZU_MINUTEN, min_periods=ZU_MINUTEN).max() == 0)
          & (fenster.rolling(ZU_MINUTEN, min_periods=ZU_MINUTEN).max() == 0))
    f = df["fuehler_korr"]
    soll = df["soll"].where(~df["thermostat_aus"].fillna(False).astype(bool))
    warm = f >= soll + UEBER_SOLL - 1e-9
    steigend = f > f.shift(ANSTIEG_FENSTER) + 1e-9
    regel = zu & warm & steigend & df["fuehler_lebt"].fillna(False).astype(bool)
    if raum == "KU":
        regel &= df["feuchte_spanne"].fillna(0.0) <= FEUCHTE_SPANNE_MAX
    return regel.fillna(False)


def undicht_phasen(df: pd.DataFrame, raum: str, kal: pd.DataFrame) -> pd.DataFrame:
    """Undicht-Phasen: Beginn = Regel wird wahr (zurückgesetzt auf den Beginn des Anstiegs),
    Ende = nächste Kalibrierung oder der Raum fällt wieder (0,4 K unter dem Höchstwert der
    Phase) oder das Ventil öffnet. `ausschluss_bis` = danach normales Abkühlen erreicht
    (Fühler ≤ Soll + 0,2 K oder wieder Heizen, höchstens 4 h nach dem Ende)."""
    regel = regel_undicht(df, raum).to_numpy()
    f = df["fuehler_korr"].to_numpy(float)
    soll = df["soll"].to_numpy(float)
    ventil = df["ventil"].fillna(0.0).to_numpy(float)
    idx = df.index
    kal_pos = np.searchsorted(idx, kal.index) if len(kal) else np.array([], dtype=int)
    sonne = df["sonne"].fillna(0.0).to_numpy(float)
    aus = []
    i, n = 0, len(df)
    while i < n:
        if not regel[i]:
            i += 1
            continue
        # Beginn des Anstiegs: zurück bis zum letzten Minimum in der Stunde davor
        s = i - int(np.nanargmin(f[max(i - ZU_MINUTEN, 0): i + 1][::-1]))
        hoch = f[i]
        j = i
        grund = "Datenende"
        naechste = kal_pos[kal_pos > i]
        while j < n - 1:
            j += 1
            if len(naechste) and j >= naechste[0]:
                grund = "Kalibrierung"
                break
            if ventil[j] > 0:
                grund = "Ventil öffnet"
                break
            if not np.isnan(f[j]):
                hoch = max(hoch, f[j])
                if f[j] <= hoch - 0.4 + 1e-9:
                    grund = "Raum fällt"
                    break
        e = j
        while e < n - 1 and e - j < 240 and ventil[e] == 0 and not (
                not np.isnan(f[e]) and not np.isnan(soll[e]) and f[e] <= soll[e] + 0.2 + 1e-9):
            e += 1
        aus.append({"raum": raum, "von": idx[s], "erkannt": idx[i], "bis": idx[j],
                    "ende_durch": grund, "ausschluss_bis": idx[e],
                    "anstieg_k": float(hoch - f[s]), "hoechstwert": float(hoch),
                    "soll": float(soll[i]), "sonne_mittel": float(np.mean(sonne[s: j + 1])),
                    "dauer_min": int(j - s)})
        i = e + 1
    return pd.DataFrame(aus)


def ruhe_abschnitte(df: pd.DataFrame, raum: str, kal: pd.DataFrame) -> pd.DataFrame:
    """Alle Minuten mit Ventil und Fenster seit ≥ 60 min zu (ohne Kochen in der Küche), dazu
    die Änderung des Fühlers über die folgenden 60 min und die gültige Schließ-Spannung –
    Grundlage für den Vergleich „Spannung unter/über 2500 mV“."""
    ventil = df["ventil"].fillna(0.0)
    heizt = df["heizt"].fillna(False).astype(float)
    fenster = df["fenster_offen"].fillna(False).astype(float)
    zu = ((ventil.rolling(ZU_MINUTEN, min_periods=ZU_MINUTEN).max() == 0)
          & (heizt.rolling(ZU_MINUTEN, min_periods=ZU_MINUTEN).max() == 0)
          & (fenster.rolling(ZU_MINUTEN, min_periods=ZU_MINUTEN).max() == 0))
    # auch die folgenden 60 min zu
    zu_danach = zu.shift(-ZU_MINUTEN).fillna(False)
    f = df["fuehler_korr"]
    erg = pd.DataFrame({"aenderung_60": f.shift(-ZU_MINUTEN) - f,
                        "spannung": spannung_verlauf(kal, df.index),
                        "sonne": df["sonne"].fillna(0.0), "ueber_soll": f - df["soll"],
                        "stunde": df.index.hour}, index=df.index)
    ok = zu & zu_danach & df["fit_ok"].fillna(False).astype(bool)
    if raum == "KU":
        ok &= df["feuchte_spanne"].fillna(0.0) <= FEUCHTE_SPANNE_MAX
    return erg[ok].iloc[::30]  # alle 30 min ein Wert (überlappende Fenster ausdünnen)

"""Ventil-Zustände: Kalibrierungen der Thermostate und Undicht-Phasen.

Kalibrierungen: Das Thermostat meldet Schließ-Spannung (`valve_closing_limit_voltage`),
Leerweg (`idle_steps`) und Schließweg (`closing_steps`). Ändert sich einer dieser Werte, wurde
das Ventil neu kalibriert – danach kann die Kennlinie (Totbereich) anders sein.

Undicht-Phasen: Der Raum wird wärmer, obwohl das Ventil seit mindestens einer Stunde zu ist.
Dann heißt „Ventil 0“ nicht „keine Wärme“, und die Daten verfälschen Steigleitung, Zusatzwärme
und Totbereich. Erkennung mit derselben Regel wie die Warnung in Home Assistant.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text

from ..entitaeten import RAEUME
from ..konfig import TZ

GROESSEN = {"valve_closing_limit_voltage": "spannung_mv", "idle_steps": "leerweg",
            "closing_steps": "schliessweg"}
ZU_MINUTEN = 60  # Ventil und Fenster so lange zu
UEBER_SOLL = 0.6  # K über dem Soll
ANSTIEG_FENSTER = 30  # min: „steigend“ = wärmer als vor so vielen Minuten
FEUCHTE_SPANNE_MAX = 5.0  # Küche: darüber wird gekocht
SPANNUNG_GRENZE = 2500.0  # mV, Vermutung: darunter schließt das Ventil nicht sicher


def kalibrierungen(eng: Engine, raum: str) -> pd.DataFrame:
    """Kalibrierungen eines Thermostats: je Zeile der Zeitpunkt und die Werte danach.
    Aussetzer (unavailable, 0 während des Kalibrierens) zählen nicht; Änderungen innerhalb
    von 10 Minuten gehören zu einer Kalibrierung."""
    r = RAEUME[raum]
    teile = []
    for groesse, name in GROESSEN.items():
        with eng.connect() as c:
            d = pd.read_sql(text("SELECT ts, wert_num FROM rohwerte WHERE entity_id = :e "
                                 "AND wert_num > 0 ORDER BY ts"), c,
                            params={"e": f"sensor.thermostat_{r}_{groesse}"})
        s = pd.Series(d["wert_num"].to_numpy(float),
                      index=pd.DatetimeIndex(pd.to_datetime(d["ts"], utc=True)).tz_convert(TZ),
                      name=name)
        teile.append(s[~s.index.duplicated(keep="last")])
    alle = pd.concat(teile, axis=1).sort_index().ffill().dropna()
    wechsel = alle[(alle != alle.shift()).any(axis=1)]
    if len(wechsel) == 0:
        return wechsel
    # Änderungen kurz hintereinander zusammenfassen: letzter Stand der Gruppe zählt
    gruppe = (wechsel.index.to_series().diff() > pd.Timedelta(minutes=10)).cumsum()
    erg = wechsel.groupby(gruppe.to_numpy()).tail(1).copy()
    erg["spannung_vorher"] = erg["spannung_mv"].shift()
    return erg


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

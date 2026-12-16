"""Erfundene Räume für Tests und die Vorführung der Oberfläche (`scripts/ui_demo.py`): ein kleines
Raummodell mit Fühlerstufen, Pulsen auf die Sekunde, Lüften und Kochen. Keine echten Daten."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from heizung_mpc.daten.ventil import puls_je_minute
from heizung_mpc.db import rohwerte
from heizung_mpc.konfig import TZ
from heizung_mpc.modell import raummodell as rm
from heizung_mpc.modell.raumdaten import RaumDaten, messungen
from heizung_mpc.modell.schaetzung import Modell

KALIBRIERUNG = {"ruhig": [1.5, 1.5], "Änderung": [2.0, 2.0], "alle": [1.8, 1.8]}


@dataclass
class Beispiel:
    df: pd.DataFrame
    pulse: list[dict] = field(default_factory=list)  # ts, oeffnung, dauer_s, soll, temperatur …


def modell(**werte) -> Modell:
    return Modell(rm.STRUKTUREN["LHW"], rm.startwerte() | {"u0": 0.12} | werte)


def raum(ende: pd.Timestamp, tage: int = 3, soll: tuple[tuple[int, float], ...] = (
        (0, 17.0), (9 * 60, 20.0), (22 * 60, 17.0)), leistung: float = 5.0, verlust: float = 0.30,
        fenster: tuple[int, int] | None = None, kochen: tuple[int, int] | None = None,
        blueprint_ab: pd.Timestamp | None = None, saat: int = 1) -> Beispiel:
    """Minutenraster bis `ende` (ausschließlich). `soll`: (Minute des Tages, Wert); `fenster`,
    `kochen`: tägliche Minuten des Tages; ab `blueprint_ab` steuert der Blueprint."""
    ende = ende.tz_convert(TZ).floor("min")
    idx = pd.date_range(ende - pd.Timedelta(days=tage), ende, freq="min", inclusive="left")
    n, rng = len(idx), np.random.default_rng(saat)
    tagmin = (idx.hour * 60 + idx.minute).to_numpy()
    s = np.full(n, soll[0][1])
    for ab, wert in soll:
        s[tagmin >= ab] = wert
    offen = np.zeros(n, bool) if fenster is None else (tagmin >= fenster[0]) & (tagmin < fenster[1])
    koch = np.zeros(n, bool) if kochen is None else (tagmin >= kochen[0]) & (tagmin < kochen[1])
    anteil, oeffnung = np.zeros(n), np.zeros(n)
    t, h, wahr, stufe = s[0] + 0.3, 0.0, np.zeros(n), np.zeros(n)
    pulse, frei = [], 5
    for i in range(n):
        u = anteil[i] * oeffnung[i]
        h += (u - h) / (4.0 if u > h else 14.0)
        t += (leistung * h - verlust * (1 + 0.1 * (t - 18)) + 1.2 * koch[i] - 5.0 * offen[i]) / 60
        t += rng.normal(0, 0.002)
        wahr[i] = t
        stufe[i] = round(round(t / 0.2) * 0.2, 1)
        if i < frei or offen[i] or not 240 <= tagmin[i] < 1380 or i + 2 >= n:
            continue
        fehlt = s[i] - t
        if stufe[i] <= s[i] - 0.15 and fehlt > 0.08:  # ein Puls, grob passend zum Rückstand
            o = 85 if fehlt > 1.5 else 55 if fehlt > 0.6 else int(rng.choice([30, 35, 35, 45]))
            dauer = float(np.clip(round(fehlt / (leistung * o / 100) * 3600 * 1.15 / 5) * 5, 40, 1800))
            sek = float(rng.integers(8, 14))
            a = puls_je_minute(sek, dauer)[:n - i]
            anteil[i:i + len(a)], oeffnung[i:i + len(a)] = a, np.where(a > 0, o / 100, 0.0)
            spitze_min = int(dauer / 60 + 16)
            spitze = min(t + fehlt, s[i]) + 0.02
            pulse.append({"ts": idx[i] + pd.Timedelta(seconds=sek), "oeffnung": o,
                          "dauer_s": int(dauer), "soll": float(s[i]), "temperatur": float(t),
                          "spitze": float(spitze), "spitze_min": spitze_min,
                          "oben": float(spitze + 0.2), "versuch": "",
                          "verlauf": [float(t + (spitze - t) * min(1, k / spitze_min))
                                      for k in range(90)]})
            frei = i + spitze_min + 12
    df = pd.DataFrame(index=idx)
    for c in rohwerte.ZAHLEN:
        df[c] = np.nan
    for c in rohwerte.BOOLS:
        df[c] = False
    for c in rohwerte.TEXTE:
        df[c] = pd.array([None] * n, dtype="string")
    ventil = np.where(anteil > 0, 100 * oeffnung, 0.0)
    df["fuehler"] = df["fuehler_korr"] = stufe
    df["soll"], df["ventil"], df["extern"] = np.where(offen, 7.0, s), ventil, stufe
    df["aussen"] = 3.0 + 2.5 * np.sin((tagmin - 540) / 1440 * 2 * np.pi)
    df["sonne"] = np.clip(np.sin((tagmin - 500) / 440 * np.pi), 0, 1) * (tagmin >= 500) * (
        tagmin < 940) * 0.3
    df["feuchte"] = 52.0 + 14.0 * pd.Series(koch.astype(float)).rolling(25, min_periods=1).mean(
        ).to_numpy()
    df["restwaerme"], df["nachheiz_faktor"], df["lebenszeichen_alter_min"] = 0.0, 0.3, 2.0
    df["offen_anteil"], df["offen_ventil"] = anteil, 100 * oeffnung
    df["heizt"] = pd.array(anteil > 0, dtype="boolean")
    df["thermostat_aus"] = pd.array(offen, dtype="boolean")
    df["fenster_offen"] = pd.array(offen, dtype="boolean")
    nach = pd.Series(offen).rolling(31, min_periods=1).max().to_numpy() > 0
    df["nach_lueften"], df["kochen"] = nach & ~offen, koch
    df["fit_ok"], df["fuehler_lebt"] = ~offen & ~koch, True
    df["modus"] = pd.array(np.where(offen, "off", "heat"), dtype="string")
    df["modell_steuert"] = np.ones(n, bool) if blueprint_ab is None else np.asarray(
        idx < blueprint_ab)
    return Beispiel(df, pulse)


def raumdaten(kuerzel: str, df: pd.DataFrame) -> RaumDaten:
    """Wie `modell.raumdaten._lade_raumdaten`, aber ohne Datenbank."""
    from heizung_mpc.modell.raumdaten import ventil_eingang

    u, anteil = ventil_eingang(df)
    y, sigma, richtung = messungen(df["fuehler_korr"], df["fit_ok"], True)
    idx = df.index
    return RaumDaten(
        kuerzel, idx, u, df["aussen"].to_numpy(float), df["sonne"].to_numpy(float),
        (idx.hour * 60 + idx.minute).to_numpy(float), y, sigma, df["fit_ok"].to_numpy(bool),
        df["fuehler_korr"].to_numpy(float), df, richtung, None, np.zeros(len(df), np.int64), None,
        anteil)

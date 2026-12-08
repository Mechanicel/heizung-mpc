"""Vorhersagetest: neues Modell gegen „bleibt wie jetzt“ und das heutige Blueprint-Modell.

Gleiche Startzeitpunkte (alle 10 min), gleiche Ventilbefehle. Zwei Auswahlen:
- bekannte Eingänge: ganzer Vorhersageweg im Fit (kein Fenster/Kochen in der nächsten Stunde)
- realistisch: nur was zum Start bekannt ist (Fenster und Kochen danach zählen mit);
  ausgelassen werden nur technisch kaputte Zeiten
Getrennt nach Situation:
- Puls: das Thermostat heizt zwischen 30 min vor dem Start und dem Ziel
- morgens: Start zwischen 03:30 und 09:00 (Anlauf der Hausheizung, Morgenprogramm)
- nach Lüften: Fenster offen, Thermostat aus oder Abfall ≥ 0,6 K/10 min ohne Heizen in der
  Stunde vor dem Start (nur Werte bis zum Start)
- Änderung = Puls oder morgens oder nach Lüften; ruhig = keins davon

Erfolgskriterien (60 min): ≥ 80 % innerhalb ±0,2 K; 95-%-Intervall trifft 90–97 % und ist
höchstens ±0,4 K breit; klar besser als „bleibt wie jetzt“ und Blueprint (MAE höchstens
80 % des besseren Vergleichs und ±0,2-Quote mindestens 10 Prozentpunkte höher).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..modell import blueprint as bp
from ..modell.mehrschritt import faktoren, situationen, startpunkte, ziele
from ..modell.raumdaten import VAR_STUFE, RaumDaten
from ..modell.schaetzung import HORIZONTE_TEST as HORIZONTE
from ..modell.schaetzung import Modell

KATEGORIEN = ("alle", "ruhig", "Änderung", "Puls", "morgens", "nach Lüften")


def vergleich(d: RaumDaten, m: Modell, c: dict[str, list[float]], von: pd.Timestamp,
              bis: pd.Timestamp, satz: str, realistisch: bool = False,
              zusaetzlich: bool = False) -> pd.DataFrame:
    """Eine Zeile je Start mit Ziel, Modell (Mittel, 95-%-Halbbreite), Persistenz, Blueprint.
    Die Halbbreite nutzt den Kalibrierfaktor der Situation (ruhig / mit Änderung).
    Mit `zusaetzlich` außerdem: Vorhersage ohne Kenntnis der künftigen Ventilbefehle
    (`mh…` = Ventil bleibt wie beim Start, `mz…` = Ventil ab dem Start zu) und je Horizont,
    ob bis zum Ziel Kochen erkannt wird (`kochen…`), das Fenster aufgeht (`fenster…`),
    Lüften vermutet wird (`lueften…`, rückblickende Markierung) oder „Lüften erkannt“ gilt
    (`erkannt…`, nur aus dem Fühler bis zur jeweiligen Minute; `RaumDaten.lueften_erkannt`),
    und ob in den 90 min vor dem Start gekocht wurde (`kochen_vor`)."""
    st = startpunkte(d, von, bis, schritt=10, realistisch=realistisch)
    if len(st) == 0:
        return pd.DataFrame()
    mu, var = m.vorhersage(d, st, True, HORIZONTE)
    sit = situationen(d, st)
    nh = len(HORIZONTE)
    fak = np.where(sit["Änderung"].to_numpy()[:, None], faktoren(c, "Änderung", nh)[None, :],
                   faktoren(c, "ruhig", nh)[None, :])
    ist = ziele(d, st, HORIZONTE)
    hw = np.sqrt(var + VAR_STUFE) * fak
    v17, vpg = bp.lade_verlust(d.kuerzel)
    df = d.df
    te = bp.te_verlauf(d.fuehler, df["restwaerme"].to_numpy(float),
                       df["nachheiz_faktor"].to_numpy(float), df["ventil"].to_numpy(float),
                       v17, vpg)
    bpv = bp.vorhersage(te, df["restwaerme"].to_numpy(float),
                        df["nachheiz_faktor"].to_numpy(float), v17, vpg, st, HORIZONTE)
    erg = pd.DataFrame({"raum": d.kuerzel, "satz": satz, "start": d.index[st],
                        "auswahl": "realistisch" if realistisch else "bekannte Eingänge"})
    for k, h in enumerate(HORIZONTE):
        erg[f"y{h}"] = ist[:, k]
        erg[f"m{h}"] = mu[:, k]
        erg[f"hw{h}"] = hw[:, k]
        erg[f"bp{h}"] = bpv[:, k]
    if zusaetzlich:
        mh, _ = m.vorhersage(d, st, False, HORIZONTE, zukunft="halten")
        mz, _ = m.vorhersage(d, st, False, HORIZONTE, zukunft="zu")
        n = len(d.u)
        kochen = np.r_[0, np.cumsum(_spalte(df, "kochen"))]
        fenster = np.r_[0, np.cumsum(_spalte(df, "fenster_offen"))]
        lueften = np.r_[0, np.cumsum(_spalte(df, "lueften_vermutet"))]
        erkannt = np.r_[0, np.cumsum(d.lueften_erkannt()[0].astype(np.int64))]
        for k, h in enumerate(HORIZONTE):
            erg[f"mh{h}"] = mh[:, k]
            erg[f"mz{h}"] = mz[:, k]
            bis_ziel = np.minimum(st + int(h) + 1, n)
            erg[f"kochen{h}"] = kochen[bis_ziel] - kochen[st + 1] > 0
            erg[f"fenster{h}"] = fenster[bis_ziel] - fenster[st + 1] > 0
            erg[f"lueften{h}"] = lueften[bis_ziel] - lueften[st + 1] > 0
            erg[f"erkannt{h}"] = erkannt[bis_ziel] - erkannt[st + 1] > 0
        erg["kochen_vor"] = kochen[st + 1] - kochen[np.maximum(st - 90, 0)] > 0
    erg["pers"] = d.fuehler[st]
    erg["soll"] = df["soll"].where(~df["thermostat_aus"].fillna(False)).to_numpy()[st]
    erg["stunde"] = (d.index.hour + d.index.minute / 60).to_numpy()[st]
    return pd.concat([erg, sit.reset_index(drop=True)], axis=1)


def _spalte(df: pd.DataFrame, name: str) -> np.ndarray:
    if name not in df.columns:
        return np.zeros(len(df), dtype=np.int64)
    return df[name].fillna(False).to_numpy(dtype=bool).astype(np.int64)


def kennzahlen(t: pd.DataFrame, h: int = 60) -> dict[str, float]:
    t = t[t[f"y{h}"].notna() & t[f"m{h}"].notna()]  # Horizont reicht über das Datenende
    if len(t) == 0:
        return {"n": 0}
    y = t[f"y{h}"]
    fm = (t[f"m{h}"] - y).abs()
    fp = (t["pers"] - y).abs()
    fb = (t[f"bp{h}"] - y).abs()
    eps = 1e-9
    z = {
        "n": len(t),
        "Modell ±0,2": float((fm <= 0.2 + eps).mean()),
        # gleiche Messlatte wie „bleibt wie jetzt“ (dessen Fehler ist immer ein Vielfaches
        # von 0,2 K): Vorhersage auf das 0,2-K-Raster gerundet höchstens eine Stufe daneben
        "Modell Stufe ±1": float((fm < 0.3).mean()),
        "Modell MAE": float(fm.mean()),
        "Intervall trifft": float((fm <= t[f"hw{h}"]).mean()),
        "Intervall ±": float(t[f"hw{h}"].mean()),
        "bleibt ±0,2": float((fp <= 0.2 + eps).mean()),
        "bleibt MAE": float(fp.mean()),
        "Blueprint ±0,2": float((fb <= 0.2 + eps).mean()),
        "Blueprint MAE": float(fb.mean()),
    }
    besser_mae = min(z["bleibt MAE"], z["Blueprint MAE"])
    besser_band = max(z["bleibt ±0,2"], z["Blueprint ±0,2"])
    z["Kriterien"] = " ".join([
        "✔" if z["Modell ±0,2"] >= 0.8 else "✘",
        "✔" if 0.90 <= z["Intervall trifft"] <= 0.97 else "✘",
        "✔" if z["Intervall ±"] <= 0.4 else "✘",
        "✔" if (z["Modell MAE"] <= 0.8 * besser_mae
                and z["Modell ±0,2"] >= besser_band + 0.10) else "✘",
    ])
    return z


def tabelle(alle: pd.DataFrame, saetze: list[str], h: int = 60) -> str:
    zeilen = []
    for satz in saetze:
        t = alle[alle["satz"] == satz] if satz != "alle Testtage" else alle[
            alle["satz"].str.startswith("Test")]
        for kat in KATEGORIEN:
            k = kennzahlen(t[t[kat]], h)
            if k["n"] == 0:
                continue
            zeilen.append({"Zeitraum": satz, "Situation": kat, **k})
    if not zeilen:
        return "(keine Daten)"
    df = pd.DataFrame(zeilen)
    for c in df.columns:
        if c in ("Modell ±0,2", "Modell Stufe ±1", "Intervall trifft", "bleibt ±0,2",
                 "Blueprint ±0,2"):
            df[c] = df[c].map(lambda v: f"{v:.0%}")
        elif c in ("Modell MAE", "Intervall ±", "bleibt MAE", "Blueprint MAE"):
            df[c] = df[c].map(lambda v: f"{v:.2f}")
    return df.to_markdown(index=False)


TAGESZEITEN = (("Nacht 23–4", 23, 4), ("Morgen 4–9", 4, 9), ("Vormittag 9–12", 9, 12),
               ("Mittag 12–15", 12, 15), ("Nachmittag 15–18", 15, 18), ("Abend 18–23", 18, 23))


def _tageszeit(h: pd.Series) -> pd.Series:
    erg = pd.Series("", index=h.index)
    for name, von, bis in TAGESZEITEN:
        m = (h >= von) & (h < bis) if von < bis else (h >= von) | (h < bis)
        erg[m] = name
    return erg


def fehlerbild(t: pd.DataFrame, h: int = 60) -> str:
    """Fehler nach Tageszeit, Soll und Situation je Raum (Training und Testtage getrennt).
    Abweichung = Fühler − Modell (positiv: Raum wärmer als vorhergesagt)."""
    t = t.copy()
    t["abw"] = t[f"y{h}"] - t[f"m{h}"]
    t["teil"] = np.where(t["satz"] == "Training", "Training", "Test")
    t["Tageszeit"] = _tageszeit(t["stunde"])
    t["Soll"] = pd.cut(t["soll"], [0, 17.5, 18.5, 30], labels=["≤17,5", "17,5–18,5", "≥18,5"])
    t["Situation"] = np.select([t["nach Lüften"], t["Puls"], t["morgens"]],
                               ["nach Lüften", "Puls", "morgens"], "ruhig")

    def agg(g: pd.DataFrame) -> pd.Series:
        return pd.Series({"n": len(g), "Abw. Mittel": g["abw"].mean(),
                          "MAE": g["abw"].abs().mean(),
                          "±0,2": (g["abw"].abs() <= 0.2 + 1e-9).mean()})

    teile = []
    for spalte in ("Tageszeit", "Soll", "Situation"):
        tab = (t.groupby(["raum", "teil", spalte], observed=True)[["abw"]].apply(agg)
               .reset_index())
        tab = tab[tab["n"] >= 5]
        tab["n"] = tab["n"].astype(int)
        tab["±0,2"] = tab["±0,2"].map(lambda v: f"{v:.0%}")
        tab["Abw. Mittel"] = tab["Abw. Mittel"].map(lambda v: f"{v:+.2f}")
        tab["MAE"] = tab["MAE"].map(lambda v: f"{v:.2f}")
        teile += [f"### nach {spalte}", "", tab.to_markdown(index=False), ""]
    return "\n".join(teile)


def bewertungen_berechnen(wide: pd.DataFrame, modell_id: int, lauf_id: int) -> pd.DataFrame:
    """Kennzahlen je Zeitraum, Situation, Auswahl und Horizont für ein Modell (ein Raum) –
    Zeilen für die Tabelle `bewertungen`."""
    zeilen = []
    for (auswahl, zeitraum), g in wide.groupby(["auswahl", "zeitraum"]):
        for sit in KATEGORIEN:
            t = g[g[sit]]
            if len(t) == 0:
                continue
            for h in HORIZONTE:
                k = kennzahlen(t, int(h))
                if k["n"] == 0:  # Horizont reicht für alle Starts über das Datenende
                    continue
                zeilen.append({
                    "lauf_id": lauf_id, "modell_id": modell_id, "raum": wide["raum"].iloc[0],
                    "zeitraum": zeitraum, "situation": sit, "auswahl": auswahl,
                    "horizont": int(h), "n": k["n"], "band_02": k["Modell ±0,2"],
                    "mae": k["Modell MAE"], "intervall_trifft": k["Intervall trifft"],
                    "intervall_halb": k["Intervall ±"], "bleibt_band": k["bleibt ±0,2"],
                    "bleibt_mae": k["bleibt MAE"], "blueprint_band": k["Blueprint ±0,2"],
                    "blueprint_mae": k["Blueprint MAE"],
                })
    return pd.DataFrame(zeilen)

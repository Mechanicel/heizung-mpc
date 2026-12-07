"""Rollierendes Testen (Walk-Forward) und gepaarter Vergleich zweier Modellvarianten.

Regel: PLAN.md, „Rollierendes Testen“. Für jeden Testtag d wird mit allen Tagen vor d
trainiert und auf d bewertet. Eine Variante ist ein „Rezept“: Struktur, Zusatzparameter und
Startwerte eines gespeicherten Endmodells; je Testtag neu geschätzt werden die Raumparameter
(Maximum-Likelihood, dann Nachtraining auf die 30/60-min-Vorhersage) und die Kalibrierung.

Einschränkung: Strukturauswahl und die gemeinsamen Parameter der Hausheizung stammen aus dem
Rezept (geschätzt mit Daten bis 05.12.) und werden nicht je Testtag neu bestimmt. Für die
Testtage 04. und 05.12. ist das ein kleiner Blick in die Zukunft, der alle Varianten gleich
betrifft.

Ergebnisse liegen als Parquet unter privat/data/modell/walkforward/ (eine Datei je Variante).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..db import modelle as dbm
from ..konfig import TZ
from ..modell import raummodell as rm
from ..modell.mehrschritt import kalibriere, mehrschritt_fit
from ..modell.modellbau import _parallel
from ..modell.raumdaten import lade_raumdaten
from ..modell.schaetzung import Modell, schaetze
from . import vorhersagetest as vt

BEGINN = pd.Timestamp("2026-11-28", tz=TZ)
ERSTER_TESTTAG = pd.Timestamp("2026-12-04", tz=TZ)
KURZES_TRAINING = 7  # Tage; darunter gekennzeichnet (Arroyo et al. 2020)
GEMEINSAM = (*rm.HAUSHEIZUNG, *rm.TAGESGANG)


@dataclass
class Rezept:
    name: str
    struktur: str
    zusatz: tuple[str, ...]
    start: dict[str, float]
    nachtraining_fest: tuple[str, ...]
    modell_id: int
    # Totbereich je Kalibrier-Abschnitt: "" = wie im Rezept (ein Wert je Raum oder keiner),
    # "b" = Raumwert + Abweichung je Abschnitt mit Normal-Prior (Teil-Pooling)
    totbereich: str = ""


def rezept_aus_modell(eng, raum: str, name: str, nachtraining_fest: tuple[str, ...],
                      versuch: bool = False, modell_id: int | None = None) -> Rezept:
    """Rezept aus dem aktiven Endmodell, dem neuesten Versuch oder einem bestimmten Modell."""
    if modell_id is None:
        fin = dbm.lade_final(eng, raum, versuch=versuch)
    else:
        fin = dbm.lade_modell(eng, modell_id)
    zus = fin["zusatz"]
    return Rezept(name, fin["struktur"], tuple(zus.get("zusatz", [])),
                  {**fin["werte"], **(zus.get("werte_ml") or {})}, tuple(nachtraining_fest),
                  fin["id"])


def testtage(eng, raum: str = "WZ") -> list[pd.Timestamp]:
    """Kalendertage ab dem ersten Testtag, für die mindestens 18 Stunden Daten vorliegen
    (der laufende Tag zählt erst, wenn er fast vollständig ist)."""
    ende = lade_raumdaten(raum, eng=eng).index[-1]
    tage, t = [], ERSTER_TESTTAG
    while t + pd.Timedelta(hours=18) <= ende:
        tage.append(t)
        t += pd.Timedelta(days=1)
    return tage


def trainiere_rezept(d, r: Rezept, train: tuple[pd.Timestamp, pd.Timestamp]
                     ) -> tuple[dict[str, float], dict[str, float], dict]:
    """Parameter eines Rezepts auf `train` schätzen: Maximum-Likelihood (gemeinsame Parameter
    der Hausheizung fest), dann Nachtraining auf die 30/60-min-Vorhersage, dann Kalibrierung
    der Intervalle. Rückgabe: (Endwerte, ML-Werte, Kalibrierfaktoren)."""
    gem = {n: r.start[n] for n in GEMEINSAM if n in r.start}
    still = lambda s: None
    start, zusatz, fest_nach, strafe = dict(r.start), tuple(r.zusatz), r.nachtraining_fest, None
    if r.totbereich and d.abschnitt is not None:
        # Abschnitte, in denen das Ventil im Training offen war, bekommen eine Abweichung
        offen = d.maske(*train) & (d.u > 0) & d.fit_ok
        neu = [f"u0_d{j}" for j in np.unique(d.abschnitt[offen]) if j < rm.MAX_ABSCHNITTE]
        start |= {n: 0.0 for n in neu} | {"u0": max(start.get("u0", 0.0), 0.05)}
        zusatz = tuple(dict.fromkeys((*zusatz, "u0", *neu)))
        fest_nach = (*fest_nach, *neu)  # im Nachtraining fest (dort gibt es keinen Prior)
        strafe = rm.prior_totbereich
    fit = schaetze(d, r.struktur, start=start, fest=gem, hesse=False, powell=False,
                   train=train, zusatz=zusatz, ausgabe=still, strafe=strafe)
    werte, _ = mehrschritt_fit(d, r.struktur, fit.werte, (*gem, *fest_nach), train,
                               zusatz, ausgabe=still)
    c = kalibriere(Modell(rm.STRUKTUREN[r.struktur], werte), d, train)
    return werte, fit.werte, c


def _w_tag(k: str, rezept: dict, tag_iso: str, verluste: dict | None = None) -> dict:
    """Ein Raum, ein Testtag: trainieren bis zum Vortag, bewerten am Testtag."""
    r = Rezept(**rezept)
    tag = pd.Timestamp(tag_iso)
    train = (BEGINN, tag)
    d = lade_raumdaten(k)
    werte, _ml, c = trainiere_rezept(d, r, train)
    m = Modell(rm.STRUKTUREN[r.struktur], werte)
    wide = vt.vergleich(d, m, c, tag, tag + pd.Timedelta(days=1), f"Test {tag:%d.%m.}",
                        realistisch=True)
    wide["testtag"] = tag_iso[:10]
    wide["trainingstage"] = (tag - BEGINN).days
    wide["variante"] = r.name
    u0 = rm.totbereich_verlauf(werte, d.abschnitt)
    je_abschnitt = ""
    if np.ndim(u0):
        m_tr, m_te = d.maske(*train), d.maske(tag, tag + pd.Timedelta(days=1))
        je_abschnitt = (" | je Abschnitt im Training: " + ", ".join(
            f"{u0[m_tr & (d.abschnitt == j)][0] * 100:.0f}" for j in np.unique(d.abschnitt[m_tr]))
            + f"; am Testtag {np.mean(u0[m_te]) * 100:.0f} %")
    return {"k": k, "tag": tag_iso, "wide": wide, "werte": werte,
            "protokoll": [(f"  {k} {tag:%d.%m.}: {len(wide)} Starts, "
                          f"u0 = {werte.get('u0', 0.0) * 100:.0f} %{je_abschnitt}")]}


def ordner() -> Path:
    from .bewerten import modell_ordner

    return modell_ordner() / "walkforward"


def walkforward(eng, raeume: list[str], rezepte: dict[str, Rezept], kerne: int | None = None,
                ausgabe=print) -> pd.DataFrame:
    """Alle Räume × Testtage für eine Variante rechnen und als Parquet ablegen."""
    tage = testtage(eng)
    name = next(iter(rezepte.values())).name
    ausgabe(f"Walk-Forward „{name}“: {len(tage)} Testtage "
            f"({', '.join(f'{t:%d.%m.}' for t in tage)}), {len(raeume)} Räume")
    auftraege = [(k, asdict(rezepte[k]), t.isoformat()) for t in tage for k in raeume]
    erg = _parallel(_w_tag, auftraege, kerne or 8, ausgabe)
    alle = pd.concat([e["wide"] for e in erg if len(e["wide"])], ignore_index=True)
    ziel = ordner()
    ziel.mkdir(parents=True, exist_ok=True)
    alle.to_parquet(ziel / f"{_dateiname(name)}.parquet")
    werte = pd.DataFrame([{"raum": e["k"], "testtag": e["tag"][:10], **e["werte"]} for e in erg])
    werte.to_parquet(ziel / f"{_dateiname(name)}_werte.parquet")
    return alle


def _dateiname(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name.lower())


def lade(name: str) -> pd.DataFrame:
    return pd.read_parquet(ordner() / f"{_dateiname(name)}.parquet")


# ---------------------------------------------------------------- Kennzahlen und Vergleich


def kennzahlen_tabelle(alle: pd.DataFrame, h: int = 60) -> pd.DataFrame:
    """Kennzahlen je Raum und Situation: je Testtag und gepoolt (dazu „kurzes Training“
    getrennt). Auswahl: realistisch, Horizont h."""
    zeilen = []

    def zeile(t: pd.DataFrame, raum: str, sit: str, was: str, tage: str) -> None:
        if len(t) == 0:
            return
        k = vt.kennzahlen(t, h)
        zeilen.append({"Raum": raum, "Situation": sit, "Testtag": was, "Trainingstage": tage,
                       "n": k["n"], "±0,2 K": k["Modell ±0,2"], "±1 Stufe": k["Modell Stufe ±1"],
                       "Abweichung": k["Modell MAE"], "Intervall trifft": k["Intervall trifft"],
                       "Intervall ±": k["Intervall ±"], "bleibt ±0,2 K": k["bleibt ±0,2"],
                       "bleibt Abweichung": k["bleibt MAE"],
                       "Vorsprung": k["bleibt MAE"] - k["Modell MAE"]})

    for raum, g in [*alle.groupby("raum"), ("alle", alle)]:
        for sit in ("ruhig", "Änderung"):
            s = g[g[sit]]
            for tag, t in s.groupby("testtag"):
                n = int(t["trainingstage"].iloc[0])
                zeile(t, raum, sit, tag, f"{n}{' (kurz)' if n < KURZES_TRAINING else ''}")
            zeile(s, raum, sit, "gepoolt", "alle")
            zeile(s[s["trainingstage"] >= KURZES_TRAINING], raum, sit, "gepoolt",
                  f"≥ {KURZES_TRAINING}")
    return pd.DataFrame(zeilen)


def gepaarter_vergleich(alt: pd.DataFrame, neu: pd.DataFrame, h: int = 60, ziehungen: int = 2000,
                        seed: int = 0) -> pd.DataFrame:
    """Aktivierungsregel (PLAN.md): Differenz der mittleren Abweichung (neu − alt) auf
    denselben Startpunkten, je Raum und Situation; 90-%-Intervall per Block-Bootstrap über
    Halbtage. „nicht schlechter“: (Mittel ≤ 0 oder Intervall enthält 0) und obere Grenze
    ≤ +0,02 K; „besser“: ganzes Intervall unter 0."""
    spalten = ["raum", "start", f"m{h}", f"y{h}", "ruhig", "Änderung"]
    p = alt[spalten].merge(neu[["raum", "start", f"m{h}"]], on=["raum", "start"],
                           suffixes=("_alt", "_neu"))
    p["diff"] = (p[f"m{h}_neu"] - p[f"y{h}"]).abs() - (p[f"m{h}_alt"] - p[f"y{h}"]).abs()
    p = p[p["diff"].notna()]  # Horizont reicht über das Datenende
    start = pd.to_datetime(p["start"], utc=True).dt.tz_convert(TZ)
    p["block"] = start.dt.strftime("%Y-%m-%d") + np.where(start.dt.hour < 12, " a", " b")
    rng = np.random.default_rng(seed)
    zeilen = []
    for raum, g in [*p.groupby("raum"), ("alle", p)]:
        for sit in ("ruhig", "Änderung"):
            s = g[g[sit]]
            if len(s) == 0:
                continue
            bl = s.groupby("block")["diff"].agg(["sum", "count"])
            summen, anzahl = bl["sum"].to_numpy(), bl["count"].to_numpy()
            idx = rng.integers(0, len(bl), size=(ziehungen, len(bl)))
            mittel = summen[idx].sum(axis=1) / anzahl[idx].sum(axis=1)
            lo, hi = np.quantile(mittel, [0.05, 0.95])
            m = float(s["diff"].mean())
            nicht_schlechter = (m <= 0 or lo <= 0 <= hi) and hi <= 0.02
            zeilen.append({"Raum": raum, "Situation": sit, "n": len(s), "Blöcke": len(bl),
                           "Differenz": m, "90 % von": float(lo), "90 % bis": float(hi),
                           "nicht schlechter": bool(nicht_schlechter), "besser": bool(hi < 0)})
    return pd.DataFrame(zeilen)


def bericht(basis: str, varianten: list[str], horizonte: tuple[int, ...] = (60, 120)) -> Path:
    """Vergleichsbericht der gerechneten Varianten gegen `basis` (Markdown im Walk-Forward-
    Ordner): Kennzahlen gepoolt und je Testtag, gepaarter Vergleich nach der Regel aus PLAN.md
    (60 min); längere Horizonte zusätzlich als Prüfung der langsamen Physik."""
    from .. import db

    b = lade(basis)
    z = [f"# Walk-Forward: {', '.join([basis, *varianten])}", "", db.stand_zeile(), "",
         "Auswahl: realistisch. Testtage: " + ", ".join(sorted(b["testtag"].unique())) + ".", ""]
    for h in horizonte:
        if f"y{h}" not in b.columns:
            continue
        for name in [basis, *varianten]:
            t = kennzahlen_tabelle(lade(name), h)
            z += [f"## {name}: Kennzahlen, Horizont {h} min", "",
                  t.round(3).to_markdown(index=False), ""]
        for name in varianten:
            z += [(f"## {name} gegen {basis}: gepaarter Vergleich, Horizont {h} min "
                  "(Differenz der mittleren Abweichung)"), "",
                  gepaarter_vergleich(b, lade(name), h).round(4).to_markdown(index=False), ""]
    ziel = "_".join(varianten) if varianten else "allein"
    datei = ordner() / f"bericht_{_dateiname(basis)}_gegen_{_dateiname(ziel)[:60]}.md"
    datei.write_text(chr(10).join(z), encoding="utf-8")
    return datei

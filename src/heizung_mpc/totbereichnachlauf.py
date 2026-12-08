"""Totbereich nach einer Kalibrierung (nur Labor; Regeln: PLAN.md „Bausteine je Raum“,
Schritt 2).

Nach jeder Kalibrierung des Ventils ist der Totbereich neu. Zwei Fragen:

1. Lässt er sich aus den Werten der Kalibrierung (Leerweg, Schließschritte, Schließ-Spannung)
   vorhersagen? Über alle geschätzten Abschnitte wird je einer weggelassen und vorhergesagt:
   mit dem Raumwert (Mittel der übrigen Abschnitte des Raums) und mit einer Regression auf die
   Kalibrierwerte um diesen Raumwert.
2. Wie schnell lässt er sich aus den Daten seit der Kalibrierung neu schätzen? Alle übrigen
   Größen bleiben wie im Training bis zum Tagesbeginn der Kalibrierung; einzige freie Größe ist
   der Totbereich des neuen Abschnitts. Geschätzt wird auf einem Raster (Wahrscheinlichkeit der
   Daten seit der Kalibrierung, Normal-Prior um den Startwert), im Takt „nächtlich“ (04:30) und
   „häufig“ (30 min nach jedem beendeten Heizpuls). Dazu die Vorhersagegüte in den ersten 48 h
   für: Raumwert ohne Nachschätzen, nächtlich, häufig und den nachträglichen Abschnittswert.

Grundlage ist das Rezept „E1“ (Totbereich je Kalibrier-Abschnitt). Ergebnis als JSON unter
<daten>/modell/kandidaten/.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import heizkoerperpruefung as hp
from .bewertung.vorhersagetest import _spalte
from .konfig import modell_ordner
from .modell import raummodell as rm
from .modell.mehrschritt import situationen, startpunkte
from .modell.parallel import verteile
from .modell.raumdaten import VORLAUF, lade_raumdaten
from .modell.rezept import BEGINN, Rezept, trainiere_rezept
from .modell.schaetzung import Modell

REZEPT = "E1"
RASTER = np.round(np.arange(0.0, 0.4001, 0.01), 2)
SD_PRIOR = rm.PRIOR_SD_U0  # 5 Prozentpunkte
MIN_OFFEN = 60  # Minuten mit offenem Ventil nach der Kalibrierung
MIN_TRAININGSTAGE = 3
NACH_PULS_MIN = 30  # so lange nach dem Schließen wird neu geschätzt
MAX_STUNDEN = 72  # so lange wird das Einschwingen verfolgt
GUETE_STUNDEN = 48  # Vorhersagegüte über diese Zeit nach der Kalibrierung
SICHER_SD, SICHER_ABSTAND = 0.02, 0.03
H = 60
KALIBRIERWERTE = ("leerweg", "schliessweg", "spannung_mv")
STRATEGIEN = ("Raumwert", "nächtlich", "häufig", "häufig (Start aus Kalibrierwerten)",
              "nachträglich")


def datei() -> Path:
    o = modell_ordner() / "kandidaten"
    o.mkdir(parents=True, exist_ok=True)
    return o / "totbereich.json"


# ---------------------------------------------------------------- Abschnitte und Vorhersage


def _kalibrierwerte(k: str) -> pd.DataFrame:
    from .db import datenstand, engine, rohwerte

    o = datenstand.ordner()
    return datenstand.kalibrierungen(o, k) if o is not None else rohwerte.kalibrierungen(
        engine(), k)


def _w_abschnitte(k: str, rezept: dict) -> dict:
    """Ein Raum: Totbereich je Abschnitt mit allen Daten bis heute (nachträgliche Werte) und
    die Kalibrierwerte dazu."""
    d = lade_raumdaten(k)
    if d.abschnitt is None:
        return {"k": k, "zeilen": []}
    r = Rezept(**rezept)
    train = (BEGINN, d.index[-1] + pd.Timedelta(minutes=1))
    werte, _ml, _c = trainiere_rezept(d, r, train)
    kal = _kalibrierwerte(k)
    offen = (d.u > 0) & d.fit_ok & d.maske(*train)
    zeilen = []
    for j in np.unique(d.abschnitt):
        i0 = int(np.flatnonzero(d.abschnitt == j)[0])
        pos = int(np.searchsorted(kal.index, d.index[i0], side="right")) - 1
        w = kal.iloc[max(pos, 0)] if len(kal) else {}
        zeilen.append({"raum": k, "abschnitt": int(j), "beginn": d.index[i0].isoformat(),
                       **{n: float(w.get(n, np.nan)) for n in KALIBRIERWERTE},
                       "offen_min": int((offen & (d.abschnitt == j)).sum()),
                       "geschaetzt": f"u0_d{int(j)}" in werte,
                       "totbereich": float(werte.get("u0", 0.0)
                                           + werte.get(f"u0_d{int(j)}", 0.0))})
    return {"k": k, "zeilen": zeilen, "raumwert": float(werte.get("u0", 0.0))}


def vorhersage_aus_kalibrierwerten(zeilen: list[dict]) -> dict:
    """Je geschätztem Abschnitt eine Vorhersage ohne ihn: Raumwert (Mittel der übrigen
    Abschnitte des Raums; gibt es keine, das Mittel aller übrigen) und Regressionen auf die
    Kalibrierwerte um den Raumwert (Steigungen über alle Räume gemeinsam). Rückgabe: mittlerer
    Betrag des Fehlers je Verfahren und die Vorhersagen je Abschnitt."""
    t = pd.DataFrame([z for z in zeilen if z["geschaetzt"]
                      and all(np.isfinite(z[n]) for n in KALIBRIERWERTE)])
    verfahren = {"Raumwert": (), **{n: (n,) for n in KALIBRIERWERTE},
                 "alle drei": KALIBRIERWERTE}
    if len(t) < 4:
        return {"n": len(t), "fehler": {}, "je_abschnitt": [], "vorhersagbar": False}
    vorhersagen = {v: np.full(len(t), np.nan) for v in verfahren}
    for i in range(len(t)):
        rest = t.drop(t.index[i])
        raum = rest[rest["raum"] == t["raum"].iloc[i]]
        bezug = raum if len(raum) else rest  # Raum ohne weiteren Abschnitt: alle übrigen
        mitte_y = float(bezug["totbereich"].mean())
        vorhersagen["Raumwert"][i] = mitte_y
        # Abweichungen vom Mittel des jeweiligen Raums (nur Räume mit mindestens zwei
        # Abschnitten tragen zur Steigung bei)
        gruppen = rest.groupby("raum")
        y_c = (rest["totbereich"] - gruppen["totbereich"].transform("mean")).to_numpy()
        for name, spalten in verfahren.items():
            if not spalten:
                continue
            x_c = np.column_stack([(rest[s] - gruppen[s].transform("mean")).to_numpy()
                                   for s in spalten])
            steigung = np.linalg.lstsq(x_c, y_c, rcond=None)[0]
            x_neu = np.array([t[s].iloc[i] - float(bezug[s].mean()) for s in spalten])
            vorhersagen[name][i] = float(np.clip(mitte_y + x_neu @ steigung, 0.0, 0.4))
    ist = t["totbereich"].to_numpy()
    fehler = {v: float(np.mean(np.abs(p - ist))) for v, p in vorhersagen.items()}
    beste = min((v for v in verfahren if v != "Raumwert"), key=lambda v: fehler[v])
    korrelation = {n: float(np.corrcoef(t[n], t["totbereich"])[0, 1]) for n in KALIBRIERWERTE}
    return {"n": len(t), "fehler": fehler, "beste_regression": beste,
            "vorhersagbar": bool(fehler[beste] <= 0.8 * fehler["Raumwert"]),
            "korrelation": korrelation,
            "je_abschnitt": [{"raum": t["raum"].iloc[i], "abschnitt": int(t["abschnitt"].iloc[i]),
                              "ist": float(ist[i]),
                              **{v: float(p[i]) for v, p in vorhersagen.items()}}
                             for i in range(len(t))]}


# ---------------------------------------------------------------- Einschwingen


def posterior(ll: np.ndarray, start: float) -> tuple[float, float]:
    """Mittel und Standardabweichung des Totbereichs auf dem Raster aus der log-Likelihood je
    Rasterpunkt und dem Normal-Prior um `start`."""
    lp = ll - 0.5 * ((RASTER - start) / SD_PRIOR) ** 2
    p = np.exp(lp - np.nanmax(lp))
    p = np.where(np.isfinite(p), p, 0.0)
    p /= p.sum()
    mitte = float((RASTER * p).sum())
    return mitte, float(np.sqrt(((RASTER - mitte) ** 2 * p).sum()))


def sicher_ab(mittel: np.ndarray, sd: np.ndarray, endwert: float) -> int | None:
    """Erste Schätzung, ab der alle weiteren „sicher“ sind (Standardabweichung höchstens
    `SICHER_SD`, Abstand zum Endwert höchstens `SICHER_ABSTAND`)."""
    ok = (sd <= SICHER_SD + 1e-9) & (np.abs(mittel - endwert) <= SICHER_ABSTAND + 1e-9)
    if not len(ok) or not ok[-1]:
        return None
    falsch = np.flatnonzero(~ok)
    return int(falsch[-1] + 1) if len(falsch) else 0


def _w_kalibrierung(k: str, j: int, rezept: dict, start_kal: float | None) -> dict:
    """Ein Raum, eine Kalibrierung: Einschwingen des Totbereichs und Vorhersagegüte."""
    d = lade_raumdaten(k)
    i0 = int(np.flatnonzero(d.abschnitt == j)[0])
    t_c = d.index[i0]
    kopf = {"k": k, "abschnitt": int(j), "kalibrierung": t_c.isoformat()}
    tag = t_c.normalize()
    if (tag - BEGINN).days < MIN_TRAININGSTAGE:
        return kopf | {"entfaellt": "weniger als drei Trainingstage davor"}
    spaeter = np.flatnonzero(d.abschnitt > j)
    i_ende = int(min(spaeter[0] if len(spaeter) else len(d.u),
                     i0 + MAX_STUNDEN * 60, len(d.u)))
    offen = (d.u > 0) & d.fit_ok
    if offen[i0:i_ende].sum() < MIN_OFFEN:
        return kopf | {"entfaellt": f"Ventil danach weniger als {MIN_OFFEN} min offen"}
    werte, _ml, _c = trainiere_rezept(d, Rezept(**rezept), (BEGINN, tag))
    raumwert = float(werte.get("u0", 0.0))
    s = rm.STRUKTUREN[rezept["struktur"]]
    name = f"u0_d{int(j)}"
    modell = lambda v: Modell(s, werte | {name: float(v) - raumwert})

    def log_l(bis: int) -> np.ndarray:
        aus = d.ausschnitt(t_c - VORLAUF, d.index[bis - 1] + pd.Timedelta(minutes=1))
        maske = aus.maske(t_c, d.index[bis - 1] + pd.Timedelta(minutes=1))
        return np.array([modell(v).log_likelihood(aus, maske) for v in RASTER])

    # Zeitpunkte des Nachschätzens: 30 min nach jedem beendeten Puls; jede Nacht um 04:30
    auf = d.u[i0:i_ende] > 0
    puls_ende = np.flatnonzero(auf[:-1] & ~auf[1:]) + 1 + i0
    haeufig = [int(e + NACH_PULS_MIN) for e in puls_ende if e + NACH_PULS_MIN < i_ende]
    zeit = d.index[i0:i_ende]
    naechtlich = [int(i0 + i) for i in np.flatnonzero((zeit.hour == 4) & (zeit.minute == 30))]
    ll = {i: log_l(i) for i in sorted({*haeufig, *naechtlich, i_ende})}
    endwert, end_sd = posterior(ll[i_ende], raumwert)
    starts = {"Raumwert": raumwert} | ({"Kalibrierwerte": start_kal}
                                       if start_kal is not None else {})

    def verlauf(punkte: list[int], start: float) -> list[dict]:
        zeilen = []
        for n_puls, i in enumerate(punkte, start=1):
            m, sd = posterior(ll[i], start)
            zeilen.append({"stunden": (i - i0) / 60.0, "offen_h": float(offen[i0:i].sum()) / 60,
                           "pulse": int((puls_ende < i).sum()), "nr": n_puls,
                           "mittel": m, "sd": sd})
        return zeilen

    einschwingen = {}
    for takt, punkte in (("häufig", haeufig), ("nächtlich", naechtlich)):
        for start_name, start in starts.items():
            v = verlauf(punkte, start)
            ab = sicher_ab(np.array([z["mittel"] for z in v]), np.array([z["sd"] for z in v]),
                           endwert)
            einschwingen[f"{takt} | {start_name}"] = {
                "verlauf": v, "sicher": None if ab is None else v[ab]}

    # Vorhersagegüte in den ersten 48 h: Hauptkennzahl je Strategie
    i_guete = int(min(i_ende, i0 + GUETE_STUNDEN * 60))
    aus = d.ausschnitt(t_c - VORLAUF, d.index[min(i_guete + H, len(d.u) - 1)]
                       + pd.Timedelta(minutes=1))
    st = startpunkte(aus, t_c, d.index[i_guete - 1] + pd.Timedelta(minutes=1), schritt=10,
                     hmax=H, realistisch=True)
    guete: dict[str, dict] = {}
    if len(st):
        df = aus.df
        gestoert = np.zeros(len(st), dtype=bool)
        for marke in (_spalte(df, "kochen"), _spalte(df, "fenster_offen"),
                      _spalte(df, "lueften_vermutet"), aus.lueften_erkannt()[0].astype(np.int64)):
            summe = np.r_[0, np.cumsum(marke)]
            gestoert |= summe[np.minimum(st + H + 1, len(aus.u))] - summe[st + 1] > 0
        wahl = situationen(aus, st)["Änderung"].to_numpy() & ~gestoert
        st = st[wahl]
    if len(st):
        ist = aus.fuehler[st + H]
        versatz = int(aus.index.get_loc(t_c)) - i0  # Position im Ausschnitt − Position in d
        vorhersage_zu: dict[float, np.ndarray] = {}

        def fehler(wert_je_start: np.ndarray) -> np.ndarray:
            erg = np.full(len(st), np.nan)
            for v in np.unique(wert_je_start):
                if v not in vorhersage_zu:
                    vorhersage_zu[v] = modell(v).vorhersage(
                        aus, st, False, np.array([H], dtype=np.int64))[0][:, 0]
                m = wert_je_start == v
                erg[m] = np.abs(vorhersage_zu[v][m] - ist[m])
            return erg

        def stufen(punkte: list[int], start: float) -> np.ndarray:
            """Gültiger Totbereich je Start: der Startwert, ab jedem Schätzzeitpunkt der
            dort geschätzte Wert (auf das Raster gerundet)."""
            wert = np.full(len(st), round(start, 2))
            for i in punkte:
                wert[st >= i + versatz] = round(posterior(ll[i], start)[0], 2)
            return wert

        fest = lambda v: np.full(len(st), round(float(v), 2))
        je_strategie = {"Raumwert": fest(raumwert), "nächtlich": stufen(naechtlich, raumwert),
                        "häufig": stufen(haeufig, raumwert), "nachträglich": fest(endwert)}
        if start_kal is not None:
            je_strategie["häufig (Start aus Kalibrierwerten)"] = stufen(haeufig, start_kal)
        guete = {n: {"fehler": [float(x) for x in fehler(w)]} for n, w in je_strategie.items()}
    return kopf | {"raumwert": raumwert, "endwert": endwert, "endwert_sd": end_sd,
                   "start_kal": start_kal, "stunden": (i_ende - i0) / 60.0,
                   "offen_h": float(offen[i0:i_ende].sum()) / 60,
                   "pulse": len(puls_ende), "einschwingen": einschwingen, "guete": guete,
                   "starts": len(st),
                   "protokoll": [(f"  {k} Abschnitt {j} ({t_c:%d.%m. %H:%M}): Raumwert "
                                  f"{raumwert * 100:.0f} %, Endwert {endwert * 100:.0f} % "
                                  f"± {end_sd * 100:.0f}, {len(puls_ende)} Pulse, "
                                  f"{len(st)} Starts")]}


def guete_tabelle(kalibrierungen: list[dict]) -> dict[str, dict]:
    """Mittlere Abweichung je Strategie über die Starts aller Kalibrierungen (nur Starts, für
    die jede vorhandene Strategie einen Wert hat) und je Raum."""
    erg: dict[str, dict] = {}
    for gruppe in ("alle", *dict.fromkeys(e["k"] for e in kalibrierungen)):
        teile = [e for e in kalibrierungen if e.get("guete")
                 and (gruppe == "alle" or e["k"] == gruppe)]
        erg[gruppe] = {}
        for s in STRATEGIEN:
            f = [x for e in teile if s in e["guete"] for x in e["guete"][s]["fehler"]]
            if f:
                erg[gruppe][s] = {"abweichung": float(np.nanmean(f)), "n": len(f),
                                  "kalibrierungen": sum(1 for e in teile if s in e["guete"])}
    return erg


def rechne(kerne: int = 4, ausgabe=print) -> Path:
    rezepte = hp.rezepte(REZEPT)
    raeume = [k for k, r in rezepte.items() if r.totbereich == "b"]
    res = verteile(_w_abschnitte, [(k, asdict(rezepte[k])) for k in raeume], kerne,
                   lambda s: None)
    zeilen = [z for r in res for z in r["zeilen"]]
    vorhersage = vorhersage_aus_kalibrierwerten(zeilen)
    ausgabe(f"Abschnitte: {len(zeilen)}, davon geschätzt {vorhersage['n']}; Fehler der "
            "Vorhersage ohne den Abschnitt: " + ", ".join(
                f"{v} {f * 100:.1f}" for v, f in vorhersage["fehler"].items())
            + " Prozentpunkte")
    # Startwert aus den Kalibrierwerten: die beste Regression, ohne den Abschnitt angepasst
    beste = vorhersage.get("beste_regression")
    start_kal = {(z["raum"], z["abschnitt"]): z[beste] for z in vorhersage["je_abschnitt"]} \
        if beste else {}
    auftraege = [(z["raum"], z["abschnitt"], asdict(rezepte[z["raum"]]),
                  start_kal.get((z["raum"], z["abschnitt"])))
                 for z in zeilen if z["abschnitt"] > 0]
    ausgabe(f"Einschwingen: {len(auftraege)} Kalibrierungen")
    kal = sorted(verteile(_w_kalibrierung, auftraege, kerne, ausgabe),
                 key=lambda e: (e["k"], e["abschnitt"]))
    for e in kal:
        e.pop("protokoll", None)
    erg = {"rezept": REZEPT, "abschnitte": zeilen, "vorhersage": vorhersage,
           "kalibrierungen": kal,
           "guete": guete_tabelle([e for e in kal if "entfaellt" not in e])}
    datei().write_text(json.dumps(erg), encoding="utf-8")
    return datei()


def lade() -> dict | None:
    return json.loads(datei().read_text(encoding="utf-8")) if datei().exists() else None

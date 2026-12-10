"""Pulsantwort: Wie genau sagt das Modell die Spitze nach einer Heizphase vorher?

Das Regelziel (PLAN.md, „Zielkennzahl“) verlangt, vor dem Heizen zu wissen, wie hoch der Raum
danach steigt: eine Öffnung für eine berechnete Dauer, dann schließen, und die Nachwärme
trägt den Raum genau aufs Soll. Geprüft wird das hier für jede Heizphase im Verlauf, nicht nur
für einzelne Prüffälle (`nachwaerme.py`).

- **Heizereignis:** zusammenhängendes Heizen; Pausen bis 10 min zählen dazu (das Thermostat
  taktet). Das Fenster reicht bis zum nächsten Heizen, höchstens 180 min nach dem Ende.
  Ereignisse mit weniger als 20 min Fenster nach dem Ende entfallen.
- **Training ohne den Tag:** Je Raum und Kalendertag wird das Rezept auf allen anderen Tagen
  trainiert; der Tag liefert keine Messung und keinen Startpunkt. Vorhergesagt wird dann mit
  dem Filterstand bis zum Start.
- **Ab Pulsbeginn:** Vorhersage vor dem Heizen mit den tatsächlichen Ventilbefehlen – so
  müsste ein Regler planen. **Ab Pulsende:** nur die Nachwärme bei geschlossenem Ventil.
- **Zeitfehler auf dem Raster:** Der Fühler erreicht seine höchste Stufe, sobald die
  Temperatur die Stufengrenze überschreitet – früher als der stufenlose Höchstwert der
  Vorhersage. Für den fairen Vergleich der Lage wird deshalb auch die Vorhersage auf das
  0,2-K-Raster gelegt und die erste Minute ihrer höchsten Stufe genommen.
- **Fehler der Spitze:** höchster vorhergesagter Wert minus höchste Fühlermeldung im Fenster.
  Der Fühler meldet in 0,2-K-Stufen: Ein Fehler bis 0,1 K heißt „dieselbe Stufe“, bis 0,3 K
  „höchstens eine Stufe daneben“.
- Zum Vergleich: „bleibt wie jetzt“ (kein Anstieg) und das heutige Blueprint-Modell ab
  Pulsende.
- **Gestört** ist ein Ereignis, wenn im Fenster gelüftet oder gekocht wurde oder der Fühler
  fehlte (Minuten ohne `fit_ok`); es zählt nicht in die Kennzahlen.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .. import db
from ..konfig import modell_ordner
from ..modell import blueprint as bp
from ..modell import raummodell as rm
from ..modell.parallel import verteile
from ..modell.raumdaten import RaumDaten, lade_raumdaten
from ..modell.rezept import BEGINN, Rezept, trainiere_rezept
from ..modell.schaetzung import Modell
from .nachwaerme import ohne_tag

PAUSE_MIN = 10  # so lange Pausen gehören noch zum selben Heizereignis
FENSTER_MIN = 180  # längstes Fenster nach dem Ende des Heizens
MINDEST_FENSTER = 20
KURZ_MIN = 5  # weniger Minuten offen: „kurzer Puls“ (Halten), sonst „langer Puls“ (Aufheizen)


def ereignisse(u: np.ndarray, von: int, bis: int) -> list[tuple[int, int, int]]:
    """Heizereignisse, die in [von, bis) beginnen: (erste Minute, erste Minute danach,
    Ende des Fensters). `u` = wirksame Ventilöffnung je Minute."""
    offen = np.flatnonzero(u > 0)
    if len(offen) == 0:
        return []
    neu = np.r_[True, np.diff(offen) > PAUSE_MIN + 1]
    starts = offen[neu]
    enden = np.r_[offen[np.flatnonzero(neu)[1:] - 1], offen[-1]] + 1
    erg = []
    for j, (a, e) in enumerate(zip(starts, enden, strict=True)):
        if not von <= a < bis:
            continue
        naechstes = starts[j + 1] if j + 1 < len(starts) else len(u)
        ende_fenster = int(min(e + FENSTER_MIN, naechstes, len(u) - 2))
        if ende_fenster - e >= MINDEST_FENSTER:
            erg.append((int(a), int(e), ende_fenster))
    return erg


def werte_ereignis(d: RaumDaten, m: Modell, start: int, ende: int, bis: int,
                   blueprint: tuple[np.ndarray, np.ndarray, np.ndarray, float, float] | None
                   ) -> dict:
    """Kennzahlen eines Heizereignisses (das Modell `m` kennt den Tag nicht)."""
    hor_s = np.arange(1, bis - start + 1, dtype=np.int64)
    hor_e = np.arange(1, bis - ende + 1, dtype=np.int64)
    mu_s = m.vorhersage(d, np.array([start]), False, hor_s)[0][0]
    mu_e = m.vorhersage(d, np.array([ende]), False, hor_e)[0][0]
    ist_s, ist_e = d.fuehler[start + hor_s], d.fuehler[ende + hor_e]
    t_start, t_ende = float(d.fuehler[start]), float(d.fuehler[ende])
    u = d.u[start:ende]
    gestoert = bool((~d.fit_ok[start:bis + 1]).any() or np.isnan(ist_s).any()
                    or np.isnan(t_start))
    z = {
        "raum": d.kuerzel, "beginn": d.index[start], "puls_min": int(ende - start),
        "offen_min": int((u > 0).sum()), "oeffnung": float(u[u > 0].mean() * 100.0),
        "staerke": float(d.u_mittel[start:ende].sum() * 100.0),  # Prozent mal Minuten
        "fenster_min": int(bis - ende), "gestoert": gestoert, "t_start": t_start,
        "soll": float(d.df["soll"].iloc[start]) if "soll" in d.df else np.nan,
    }
    if gestoert or np.isnan(ist_s).all():
        return z
    i_ist, i_mod = int(np.nanargmax(ist_s)), int(np.nanargmax(mu_s))
    spitze = float(ist_s[i_ist])
    z |= {
        "hub": spitze - t_start, "spitze": spitze,
        "spitze_nach_min": int(hor_s[i_ist]) - (ende - start),  # Minuten nach dem Pulsende
        "fehler_beginn": float(mu_s[i_mod]) - spitze,
        "spitze_modell_nach_min": int(hor_s[i_mod]) - (ende - start),
        # Vorhersage auf dem 0,2-K-Raster des Fühlers: erste Minute der höchsten Stufe
        "spitze_modell_raster_nach_min": int(hor_s[int(np.nanargmax(
            np.round(mu_s / 0.2)))]) - (ende - start),
        "mae_beginn": float(np.nanmean(np.abs(mu_s - ist_s))),
        "fehler_bleibt": t_start - spitze,
    }
    if not np.isnan(ist_e).all():
        spitze_e = float(np.nanmax(ist_e))
        z["fehler_ende"] = float(np.nanmax(mu_e)) - spitze_e
        z["mae_ende"] = float(np.nanmean(np.abs(mu_e - ist_e)))
        z["fehler_bleibt_ende"] = t_ende - spitze_e
        if blueprint is not None:
            te, rest, faktor, v17, vpg = blueprint
            bpv = bp.vorhersage(te, rest, faktor, v17, vpg, np.array([ende]), hor_e)[0]
            if not np.isnan(bpv).all():
                z["fehler_blueprint_ende"] = float(np.nanmax(bpv)) - spitze_e
    return z


def _blueprint(d: RaumDaten) -> tuple | None:
    """Verläufe des heutigen Modells (Schätzung te, Restwärme, Nachheiz-Faktor) oder None,
    wenn die Spalten oder die private Verlustkurve fehlen."""
    spalten = ("restwaerme", "nachheiz_faktor", "ventil")
    if any(s not in d.df for s in spalten):
        return None
    v17, vpg = bp.lade_verlust(d.kuerzel)
    rest = d.df["restwaerme"].to_numpy(float)
    faktor = d.df["nachheiz_faktor"].to_numpy(float)
    te = bp.te_verlauf(d.fuehler, rest, faktor, d.df["ventil"].to_numpy(float), v17, vpg)
    return te, rest, faktor, v17, vpg


def _w_tag(k: str, rezept: dict, tag_iso: str) -> dict:
    """Ein Raum, ein Kalendertag: ohne den Tag trainieren, seine Heizereignisse bewerten."""
    r = Rezept(**rezept)
    tag = pd.Timestamp(tag_iso)
    d = lade_raumdaten(k)
    von = int(d.index.searchsorted(tag))
    bis = int(d.index.searchsorted(tag + pd.Timedelta(days=1)))
    liste = ereignisse(d.u, von, bis)
    if not liste:
        return {"k": k, "tag": tag_iso, "zeilen": [],
                "protokoll": [f"  {k} {tag:%d.%m.}: kein Heizereignis"]}
    ende_training = d.index[-1].normalize()  # alle vollständigen Tage außer diesem
    werte, _ml, _c = trainiere_rezept(ohne_tag(d, tag), r, (BEGINN, ende_training))
    m = Modell(rm.STRUKTUREN[r.struktur], werte)
    blueprint = _blueprint(d)
    zeilen = [werte_ereignis(d, m, *e, blueprint) for e in liste]
    for z in zeilen:
        z["variante"] = r.name
    sauber = sum(not z["gestoert"] for z in zeilen)
    return {"k": k, "tag": tag_iso, "zeilen": zeilen,
            "protokoll": [(f"  {k} {tag:%d.%m.}: {len(zeilen)} Heizereignisse, {sauber} "
                          "ungestört")]}


def tage(d: RaumDaten) -> list[pd.Timestamp]:
    """Kalendertage ab Trainingsbeginn, für die Daten vorliegen (auch der laufende)."""
    erg, t = [], BEGINN
    while t <= d.index[-1]:
        erg.append(t)
        t += pd.Timedelta(days=1)
    return erg


def ordner() -> Path:
    return modell_ordner() / "pulsantwort"


def datei(name: str | None = None) -> Path:
    """Ablage der Ereignisse: ohne Namen die der aktiven Rezepte, sonst je Variante."""
    if not name:
        return ordner() / "ereignisse.parquet"
    sauber = "".join(c if c.isalnum() else "_" for c in name).strip("_").lower()
    return ordner() / f"ereignisse_{sauber}.parquet"


def rechne(eng, rezepte: dict[str, Rezept], kerne: int = 4, ausgabe=print,
           name: str | None = None) -> pd.DataFrame:
    """Alle Räume × Tage rechnen; eine Zeile je Heizereignis, abgelegt als Parquet (`name`:
    eigene Datei je Variante)."""
    auftraege = [(k, asdict(r), t.isoformat())
                 for k, r in rezepte.items() for t in tage(lade_raumdaten(k, eng=eng))]
    ausgabe(f"Pulsantwort: {len(rezepte)} Räume, {len(auftraege)} Trainings (je Tag ohne den "
            "Tag)")
    erg = verteile(_w_tag, auftraege, kerne, ausgabe)
    alle = pd.DataFrame([z for e in erg for z in e["zeilen"]])
    ordner().mkdir(parents=True, exist_ok=True)
    alle.to_parquet(datei(name))
    return alle


# ---------------------------------------------------------------- Auswertung


def klasse(alle: pd.DataFrame) -> pd.Series:
    return pd.Series(np.where(alle["offen_min"] < KURZ_MIN, "kurz", "lang"), index=alle.index)


def kennzahlen(alle: pd.DataFrame) -> pd.DataFrame:
    """Je Raum und Pulsklasse (kurz/lang/alle): Zahl der Ereignisse, mittlerer Hub, Fehler der
    Spitze ab Pulsbeginn (Mittel, mittlerer Betrag, Anteile in derselben Stufe und höchstens
    eine Stufe daneben) und die mittleren Beträge der Vergleiche."""
    if alle.empty:
        return pd.DataFrame()
    alle = alle.assign(klasse=klasse(alle))
    zeilen = []
    for raum, g_raum in alle.groupby("raum", sort=False):
        for kl in ("kurz", "lang", "alle"):
            g = g_raum if kl == "alle" else g_raum[g_raum["klasse"] == kl]
            s = g[~g["gestoert"].astype(bool)]
            if s.empty or "fehler_beginn" not in s:
                zeilen.append({"raum": raum, "klasse": kl, "n": len(g), "ungestoert": 0})
                continue
            f = s["fehler_beginn"].dropna()

            def betrag(spalte: str, s=s) -> float:
                return float(s[spalte].abs().mean()) if spalte in s else np.nan

            zeilen.append({
                "raum": raum, "klasse": kl, "n": len(g), "ungestoert": len(s),
                "hub": float(s["hub"].mean()), "fehler_mittel": float(f.mean()),
                "fehler_betrag": float(f.abs().mean()),
                "gleiche_stufe": float((f.abs() <= 0.1 + 1e-9).mean()),
                "eine_stufe": float((f.abs() <= 0.3 + 1e-9).mean()),
                "betrag_bleibt": betrag("fehler_bleibt"), "betrag_ende": betrag("fehler_ende"),
                "betrag_bleibt_ende": betrag("fehler_bleibt_ende"),
                "betrag_blueprint_ende": betrag("fehler_blueprint_ende"),
                "spitze_spaeter_min": float((s["spitze_modell_nach_min"]
                                             - s["spitze_nach_min"]).median()),
                # Zeitfehler: Lage der vorhergesagten Spitze minus Lage der gemessenen (min)
                "zeitfehler_mittel": float((s["spitze_modell_nach_min"]
                                            - s["spitze_nach_min"]).mean()),
                "zeitfehler_betrag": float((s["spitze_modell_nach_min"]
                                            - s["spitze_nach_min"]).abs().mean()),
                **({"zeitfehler_raster_mittel": float(
                    (s["spitze_modell_raster_nach_min"] - s["spitze_nach_min"]).mean()),
                    "zeitfehler_raster_betrag": float(
                    (s["spitze_modell_raster_nach_min"] - s["spitze_nach_min"]).abs().mean())}
                   if "spitze_modell_raster_nach_min" in s else {}),
            })
    return pd.DataFrame(zeilen)


def _z(v, stellen: int = 2, einheit: str = "", vorzeichen: bool = False) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    form = f"{{:{'+' if vorzeichen else ''}.{stellen}f}}"
    return form.format(v).replace(".", ",") + einheit


def bericht(alle: pd.DataFrame) -> Path:
    """Bericht in Markdown unter `<daten>/modell/pulsantwort/`."""
    kz = kennzahlen(alle)
    name = alle["variante"].iloc[0] if len(alle) and "variante" in alle else "–"
    t = ["# Pulsantwort: Spitze nach dem Heizen, vorhergesagt gegen gemessen", "",
         db.stand_zeile(), "", f"Variante „{name}“. " + __doc__.split("\n\n", 2)[1].strip(), "",
         ("Je Raum und Tag wurde ohne den Tag trainiert. „kurz“: weniger als "
          f"{KURZ_MIN} min offen (Halten), „lang“: mehr (Aufheizen). Fehler = Vorhersage minus "
          "Messung; negativ heißt, das Modell sagt zu wenig Anstieg vorher."), "",
         "## Ab Pulsbeginn (so müsste ein Regler planen)", "",
         ("| Raum | Puls | Ereignisse | ungestört | Hub gemessen | Fehler der Spitze (Mittel) "
         "| mittlerer Betrag | dieselbe Stufe | höchstens eine Stufe daneben | „bleibt wie "
         "jetzt“ (Betrag) | Spitze im Modell später |"),
         "|" + "---|" * 11]
    for z in kz.itertuples():
        if not z.ungestoert:
            t.append(f"| {z.raum} | {z.klasse} | {z.n} | 0 |" + " – |" * 7)
            continue
        t.append(
            f"| {z.raum} | {z.klasse} | {z.n} | {z.ungestoert} | {_z(z.hub, 2, ' K', True)} | "
            f"{_z(z.fehler_mittel, 2, ' K', True)} | {_z(z.fehler_betrag, 2, ' K')} | "
            f"{_z(100 * z.gleiche_stufe, 0, ' %')} | {_z(100 * z.eine_stufe, 0, ' %')} | "
            f"{_z(z.betrag_bleibt, 2, ' K')} | {_z(z.spitze_spaeter_min, 0, ' min', True)} |")
    t += ["", "## Ab Pulsende (nur die Nachwärme)", "",
          ("| Raum | Puls | ungestört | Modell (Betrag) | Blueprint (Betrag) | „bleibt wie "
          "jetzt“ (Betrag) |"), "|" + "---|" * 6]
    for z in kz.itertuples():
        if z.ungestoert:
            t.append(f"| {z.raum} | {z.klasse} | {z.ungestoert} | {_z(z.betrag_ende, 2, ' K')} "
                     f"| {_z(z.betrag_blueprint_ende, 2, ' K')} | "
                     f"{_z(z.betrag_bleibt_ende, 2, ' K')} |")
    s = alle[~alle["gestoert"].astype(bool)] if len(alle) else alle
    if len(s) and "fehler_beginn" in s:
        t += ["", "## Hängt der Fehler an der Stärke des Pulses?", "",
              ("Ungestörte Ereignisse aller Räume, nach der Stärke (Öffnung in Prozent mal "
               "Minuten) in vier gleich große Gruppen geteilt."), "",
              ("| Stärke (% · min) | Ereignisse | Hub gemessen | Fehler der Spitze (Mittel) | "
              "mittlerer Betrag |"), "|" + "---|" * 5]
        gruppe = pd.qcut(s["staerke"], 4, duplicates="drop")
        for intervall, g in s.groupby(gruppe, observed=True):
            t.append(f"| {_z(intervall.left, 0)} bis {_z(intervall.right, 0)} | {len(g)} | "
                     f"{_z(g['hub'].mean(), 2, ' K', True)} | "
                     f"{_z(g['fehler_beginn'].mean(), 2, ' K', True)} | "
                     f"{_z(g['fehler_beginn'].abs().mean(), 2, ' K')} |")
        t += ["", "## Je Tag (alle Räume, ungestört)", "",
              "| Tag | Ereignisse | Fehler der Spitze (Mittel) | mittlerer Betrag |",
              "|" + "---|" * 4]
        for tag, g in s.groupby(s["beginn"].dt.normalize()):
            t.append(f"| {tag:%d.%m.} | {len(g)} | {_z(g['fehler_beginn'].mean(), 2, ' K', True)}"
                     f" | {_z(g['fehler_beginn'].abs().mean(), 2, ' K')} |")
    ordner().mkdir(parents=True, exist_ok=True)
    datei = ordner() / "bericht_pulsantwort.md"
    datei.write_text("\n".join(t) + "\n", encoding="utf-8")
    return datei

"""Schritt 4 des Literatur-Plans: Was brächte ein Anregungsexperiment? (nur Simulation, Labor)

Es wird nichts in Home Assistant geändert. Mit dem aktiven Modell jedes Raums werden zwei
Wochen simuliert, beide mit demselben Wetter (die letzten sieben Tage der Daten), demselben
Prozessrauschen des Modells und demselben Fühler (0,2-K-Stufen, Meldung nur bei Änderung):
  „Normalbetrieb“  Soll 20 °C von 07:00 bis 23:00, sonst 17 °C
  „Experiment“     pseudozufällige Sollwerte im Band 18–21 °C, Wechsel alle 1–3 h, je Wechsel
                   höchstens 1 K, Räume um je 30 min versetzt, rund um die Uhr
Auf beiden wird dieselbe Profil-Likelihood wie in Schritt 0 gerechnet. Das Verhältnis der
95-%-Bereiche zeigt, wie viel schärfer die Parameter mit Anregung bestimmbar wären.

Vereinfachungen (im Bericht genannt): Das Thermostat heizt, sobald der Fühler ≤ Soll − 0,2 K
meldet, bis er das Soll erreicht; die Ventilöffnung folgt einer festen Regel
(30 % + 50 %-Punkte je Kelvin unter Soll, 20–100 %). Der Regler des Nutzers ist feiner.
Die Simulation setzt voraus, dass das Modell stimmt; sie zeigt, was die Daten hergäben,
nicht, ob das Modell richtig ist.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import db
from .db import modelle as dbm
from .entitaeten import RAEUME_MIT_VERLAUF as RAEUME
from .entitaeten import RAUMNAMEN
from .konfig import modell_ordner
from .modell import profil as pf
from .modell import raummodell as rm
from .modell.diagnose import modell_aus_final
from .modell.kenngroessen import abgeleitet
from .modell.parallel import verteile
from .modell.raumdaten import RaumDaten, lade_raumdaten, messungen
from .modell.schaetzung import Modell

TAGE = 7
SOLL_BAND = (18.0, 21.0)
VERSATZ_MIN = 30  # Räume zeitversetzt


def ordner() -> Path:
    o = modell_ordner() / "anregung"
    o.mkdir(parents=True, exist_ok=True)
    return o


def soll_normal(minute_tag: np.ndarray) -> np.ndarray:
    return np.where((minute_tag >= 7 * 60) & (minute_tag < 23 * 60), 20.0, 17.0)


def soll_experiment(n: int, versatz: int, seed: int) -> np.ndarray:
    """Pseudozufällige Sollwerte: Wechsel alle 1–3 h (ganze Stunden), je Wechsel höchstens
    1 K, im Band 18–21 °C, auf 0,5 K gerundet; `versatz` Minuten gegen die anderen Räume."""
    rng = np.random.default_rng(seed)
    soll = np.empty(n)
    wert, i = 19.5, 0
    erster = True
    while i < n:
        dauer = int(rng.choice([60, 120, 180])) + (versatz if erster else 0)
        erster = False
        soll[i: i + dauer] = wert
        i += dauer
        lo, hi = max(SOLL_BAND[0], wert - 1.0), min(SOLL_BAND[1], wert + 1.0)
        neu = np.round(rng.uniform(lo, hi) * 2) / 2
        wert = float(neu if neu != wert else np.clip(wert + rng.choice([-0.5, 0.5]), lo, hi))
    return soll


def simuliere(d: RaumDaten, m: Modell, soll: np.ndarray, seed: int) -> RaumDaten:
    """Geschlossener Kreis: Modell + einfaches Thermostat + Fühler mit 0,2-K-Stufen, mit den
    Eingängen (Wetter, Nachbarn, Uhrzeit) aus `d`. Rückgabe: Daten wie aus der Aufbereitung."""
    a0, a1, b = m.kern()
    s = m.struktur
    ia, nz = s.luft, len(s.zustaende)
    w = m.werte
    a_arr = m.a_verlauf(d)
    a_st = m.a_steig(d, a_arr)
    q = rm.rauschen(s, w)
    n = len(d.u)
    rng = np.random.default_rng(seed)
    rausch = rng.normal(size=(n, nz))
    cache = rm._neuer_cache(nz)
    tz = w["totzeit"] if "totzeit" in s.parameter else 0.0
    k_tz, f_tz = int(np.floor(tz)), tz - np.floor(tz)
    x = np.full(nz, float(soll[0]))
    u = np.zeros(n)
    luft = np.empty(n)
    fuehler = np.empty(n)
    heizt = False
    nb = d.nachbarn()
    for i in range(n):
        luft[i] = x[ia]
        fuehler[i] = np.round(x[ia] / 0.2) * 0.2
        heizt = fuehler[i] <= soll[i] - 0.2 + (0.2 if heizt else 0.0) - 1e-9
        u[i] = float(np.clip(0.3 + 0.5 * (soll[i] - fuehler[i]), 0.2, 1.0)) if heizt else 0.0
        u_w = rm.totbereich(u[: i + 1], w.get("u0", 0.0))
        u1 = u_w[i - k_tz] if i - k_tz >= 0 else 0.0
        u2 = u_w[i - k_tz - 1] if i - k_tz - 1 >= 0 else 0.0
        ud = (1 - f_tz) * u1 + f_tz * u2
        v = ud ** w["gamma"] * a_arr[i] if ud > 0 else 0.0
        f, g = rm._fg(a0, a1, v, cache)
        ein = np.array([d.t_aussen[i], d.sonne[i], a_st[i], 1.0, v, nb[i]])
        x = f @ x + g @ (b @ ein) + q * rausch[i]
    fs = pd.Series(fuehler, index=d.index)
    y, sig, rtg = messungen(fs, pd.Series(True, index=d.index), mit_richtung=True)
    df = pd.DataFrame({"fuehler_korr": fuehler, "soll": soll, "heizt": u > 0,
                       "ventil": u * 100.0, "kochen": False, "fenster_offen": False},
                      index=d.index)
    return RaumDaten(d.kuerzel, d.index, u, d.t_aussen, d.sonne, d.minute_tag, y, sig,
                     np.ones(n, bool), fuehler, df, rtg, d.t_nb)


def _w_raum(k: str) -> dict:
    prot: list[str] = []
    eng = db.engine()
    fin = dbm.lade_final(eng, k)
    m = modell_aus_final(fin, ml=True)
    d_alle = lade_raumdaten(k, eng=eng)
    ende = d_alle.index[-1].normalize()
    d = d_alle.ausschnitt(ende - pd.Timedelta(days=TAGE, hours=12), ende)
    train = (d.index[0] + pd.Timedelta(hours=12), ende)
    i = list(RAEUME).index(k)
    szenarien = {"Normalbetrieb": soll_normal(d.minute_tag),
                 "Experiment": soll_experiment(len(d.u), i * VERSATZ_MIN, seed=40 + i)}
    erg: dict = {"k": k, "struktur": fin["struktur"], "modell_id": fin["id"], "szenario": {}}
    zusatz = tuple(fin["zusatz"]["zusatz"])
    for name, soll in szenarien.items():
        sim = simuliere(d, m, soll, seed=7 + i)
        mt = sim.maske(*train)
        pr = pf.profile_raum(sim, fin["struktur"], m.werte, zusatz, train=train,
                             ausgabe=prot.append)
        erg["szenario"][name] = {
            "profil": pr,
            "info": {"ventil_offen": float((sim.u[mt] > 0).mean()),
                     "meldungen": int(np.isfinite(sim.y[mt]).sum()),
                     "raum_min": float(sim.fuehler[mt].min()),
                     "raum_max": float(sim.fuehler[mt].max()),
                     "raum_streuung": float(sim.fuehler[mt].std()),
                     "soll_wechsel": int((np.diff(soll[mt]) != 0).sum())}}
        prot.append(f"  {k} {name}: fertig")
    return erg | {"protokoll": prot}


def rechne(kerne: int = 4, ausgabe=print, raeume: list[str] | None = None) -> dict:
    res = verteile(_w_raum, [(k,) for k in (raeume or list(RAEUME))], kerne, ausgabe)
    erg = {r["k"]: {n: v for n, v in r.items() if n != "protokoll"} for r in res}
    (ordner() / "anregung.json").write_text(json.dumps(erg), encoding="utf-8")
    return erg


def _breite(p: dict) -> tuple[float | None, float | None, float | None]:
    """95-%-Bereich und seine Breite (Verhältnis bei positiven Größen, sonst Differenz);
    None = mindestens eine Seite offen."""
    from .bericht_identifizierbarkeit import konfidenzbereich

    lo, hi = konfidenzbereich(p)
    if lo is None or hi is None:
        return lo, hi, None
    return lo, hi, (hi / lo if lo > 0 else hi - lo)


def wahre_werte(k: str) -> dict[str, float]:
    """Werte des Modells, mit dem simuliert wurde (aktives Modell, ML-Werte), samt der
    abgeleiteten Größen; der Totbereich ist dort 0, wenn er nicht zum Modell gehört."""
    fin = dbm.lade_final(db.engine(), k)
    w = modell_aus_final(fin, ml=True).werte
    zahlen = {n: float(v) for n, v in w.items() if isinstance(v, (int, float))}
    return {"u0": 0.0} | zahlen | abgeleitet(fin["struktur"], w)


def bericht() -> Path:
    from .bericht_identifizierbarkeit import EINHEIT_FAKTOR, PARAM_NAMEN

    erg = json.loads((ordner() / "anregung.json").read_text(encoding="utf-8"))
    z = ["# Schritt 4: erwarteter Nutzen eines Anregungsexperiments (Simulation)", "",
         db.stand_zeile(), "",
         ("Zwei simulierte Wochen je Raum mit dem aktiven Modell, gleichem Wetter und gleichem "
          "Fühler: Normalbetrieb (20 °C von 07 bis 23 Uhr, sonst 17 °C) gegen das Experiment "
          "(pseudozufällige Sollwerte 18–21 °C, Wechsel alle 1–3 h, höchstens 1 K je Wechsel, "
          "Räume um 30 min versetzt). Auf beiden dieselbe Profil-Likelihood wie in Schritt 0. "
          "Die Simulation setzt voraus, dass das Modell stimmt: Sie zeigt, wie viel Information "
          "die Daten enthielten, nicht, ob die Struktur richtig ist. Thermostat und Ventil "
          "sind vereinfacht nachgebildet. Je Szenario gibt es nur einen simulierten Verlauf: "
          "Unterschiede der Bereiche unter etwa Faktor 1,5 sind Zufall. „Faktor“ über 1 = der "
          "Bereich wird mit dem Experiment schmaler, unter 1 = breiter."), ""]

    def f(name: str, x: float | None) -> str:
        return "offen" if x is None else f"{x * EINHEIT_FAKTOR.get(name, 1.0):.3g}".replace(".", ",")

    zusammen = []
    for k, r in erg.items():
        no, ex = r["szenario"]["Normalbetrieb"], r["szenario"]["Experiment"]
        z += [f"## {RAUMNAMEN[k]} ({r['struktur']})", "",
              "| | Ventil offen | Meldungen | Raumtemperatur | Streuung | Sollwechsel |",
              "|---|---|---|---|---|---|"]
        for name, sz in (("Normalbetrieb", no), ("Experiment", ex)):
            i = sz["info"]
            z.append(f"| {name} | {i['ventil_offen'] * 100:.0f} % | {i['meldungen']} | "
                     f"{i['raum_min']:.1f}–{i['raum_max']:.1f} °C | {i['raum_streuung']:.2f} K | "
                     f"{i['soll_wechsel']} |")
        wahr = wahre_werte(k)
        z += ["", ("| Größe | wahrer Wert (Modell der Simulation) | Normalbetrieb: Schätzung | "
              "95-%-Bereich | Einteilung | Experiment: Schätzung | 95-%-Bereich | Einteilung | "
              "Bereich schrumpft um Faktor |"), "|---|---|---|---|---|---|---|---|---|"]
        for gruppe in ("parameter", "abgeleitet"):
            for name, pn in no["profil"][gruppe].items():
                pe = ex["profil"][gruppe].get(name)
                if pe is None:
                    continue
                lo_n, hi_n, b_n = _breite(pn)
                lo_e, hi_e, b_e = _breite(pe)
                if b_n and b_e and lo_n and lo_n > 0 and lo_e and lo_e > 0:
                    faktor = f"{np.log(b_n) / max(np.log(b_e), 1e-9):.1f}"
                elif b_e and not b_n:
                    faktor = "vorher offen, jetzt begrenzt"
                elif b_n and not b_e:
                    faktor = "wird offen"
                else:
                    faktor = "–"
                kurz = lambda p: ("ja" if p["klasse"] == "identifizierbar" else
                                  "einseitig" if "einseitig" in p["klasse"] else "flach")
                z.append(f"| {PARAM_NAMEN.get(name, name).split(' (')[0]} | "
                         f"{f(name, wahr.get(name))} | {f(name, pn['ml'])} | "
                         f"{f(name, lo_n)} … {f(name, hi_n)} | {kurz(pn)} | {f(name, pe['ml'])} | "
                         f"{f(name, lo_e)} … {f(name, hi_e)} | {kurz(pe)} | {faktor} |")
                zusammen.append((k, name, kurz(pn), kurz(pe), faktor))
        for name, sz in (("Normalbetrieb", no), ("Experiment", ex)):
            d2 = sz["profil"].get("2d_verlust_steig")
            if d2:
                innen = sum(1 for zeile in d2["delta"] for v in zeile if v <= pf.SCHWELLE)
                z.append("")
                z.append(f"2D-Profil Verlust × Steigleitung, {name}: {innen} von "
                         f"{len(d2['tau_la']) * len(d2['k_steig'])} Rasterpunkten in der "
                         "95-%-Region.")
        z.append("")
    neu = [(k, n) for k, n, a, b, _ in zusammen if a != "ja" and b == "ja"]
    verloren = [(k, n) for k, n, a, b, _ in zusammen if a == "ja" and b != "ja"]
    z += ["## Zusammenfassung", "",
          "- Mit dem Experiment zusätzlich identifizierbar: "
          + (", ".join(f"{k} {n}" for k, n in neu) or "keine Größe") + ".",
          "- Im Experiment nicht mehr beidseitig begrenzt: "
          + (", ".join(f"{k} {n}" for k, n in verloren) or "keine Größe") + ".", ""]
    datei = ordner() / "bericht_anregung.md"
    datei.write_text("\n".join(z), encoding="utf-8")
    return datei


def lauf(schritte: list[str], kerne: int = 4, ausgabe=print,
         raeume: list[str] | None = None) -> None:
    for s in schritte:
        ausgabe(f"== Schritt {s}")
        if s == "rechnen":
            rechne(kerne, ausgabe, raeume)
        elif s != "bericht":
            raise ValueError(f"Unbekannter Schritt: {s}")
        ausgabe(f"Bericht: {bericht()}")


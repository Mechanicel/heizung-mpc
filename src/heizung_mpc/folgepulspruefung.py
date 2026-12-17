"""Folgepulse: Warum wird ein Raum nach einem Folgepuls wärmer als vorhergesagt? (nur Labor;
Regeln und Ergebnisse: PLAN.md, „Folgepulse im Wohnzimmer“)

Geprüft werden drei Erklärungen:

  a) Der Nachlauf des Heizkörpers ist im Modell zu kurz. Varianten zu den aktiven Rezepten:
       Basis+T1   Abkühlzeit des Heizkörpers ohne Prior (es gelten nur die weiten Grenzen)
       Basis+T2   Prior 60–90 min statt 20–60 min
  b) Fühlerstufen: Wie sah der Filter den Raum bei der Entscheidung, und was meldete der
     Fühler danach? Gerechnet mit drei Messwegen: wie der Planer heute rechnet, mit dem
     gehaltenen Fühlerwert in allen Räumen (`Vorgaben.gehalten_immer`) und nur mit den
     Meldungen.
  c) Das Training sah kurze Pulse falsch (Minutenraster): „Basis“ vor und nach der Umstellung
     auf den Öffnungsanteil je Minute.
  d) (Befund aus dem Zustand je Puls) Beim Aufheizen bleibt der Raum hinter der Vorhersage;
     der Filter erklärt das mit einer kälteren Wand und erwartet danach zu viel Verlust.
     Varianten, die dem Filter diesen Ausweg nehmen:
       Basis+Q1   Rauschen der Wand fest auf einem kleinen Wert
       Basis+Q2   Prozessrauschen bleibt, wie die Maximum-Likelihood-Schätzung es findet
                  (das Nachtraining ändert es nicht)

  f) (Befund vom 11.12.) Kleine Öffnungen bringen mehr Wärme als vorhergesagt, große weniger:
     die Ventilkennlinie des Modells ist zu steil.
       Basis+G1   der Exponent γ bleibt im Nachtraining auf dem Wert der
                  Maximum-Likelihood-Schätzung
       Basis+K1   Kennlinie mit Sättigung (aus der Fremdwärme-Prüfung)
       ohne Abweichung des Totbereichs je Kalibrier-Abschnitt: „Basis“, nachträglich mit dem
                  Raumwert des Totbereichs in allen Abschnitten (ohne neues Training)
       Basis+U1   Abweichung des Totbereichs je Abschnitt mit halb so breitem Prior
       Basis+U2   … mit einem Viertel der Breite

Mit `--weitere` kommen Kombinationen der Kandidaten dazu (z. B. „E1+E3+H1“: Heizkörper mit
Wasserspeicher): Ihr Walk-Forward wird um fehlende Testtage ergänzt, ihre Pulse und der
Zustand des Filters stehen neben „Basis“.

Schritte (Ergebnisse unter <daten>/modell/folgepulse/ und <daten>/modell/walkforward/):
  walkforward   „Basis“ auf den aktuellen Stand bringen (die Tabelle des alten Rasters wird
                vorher einmal aufgehoben), dann die Varianten für die gewählten Räume
  werte         jede Variante auf allen Tagen bis heute schätzen (wie das Nachtraining)
  pulse         die eigenen Pulse mit dem Modell des jeweiligen Testtags nachrechnen
                (trainiert nur mit den Tagen davor), getrennt nach Aufheizen, einzelnem
                Haltepuls und Folgepuls
  zustand       je Puls: Zustand des Filters bei der Entscheidung, erwartete und gemessene
                Spitze des Vorpulses, nächste Meldung gegen die Vorhersage
  kalibrierung  Abkühlzeit des Heizkörpers in allen Räumen, geschätzt auf allen Tagen und
                nur auf den Zeiten ab 48 h nach einer Kalibrierung des Ventils (hängt die
                lange Abkühlzeit in SZ und AZ an undichten Ventilen nach dem Kalibrieren?)
  bericht       alles zusammen

Der Bericht enthält echte Verlaufsdaten (Liste der Pulse) und bleibt im Datenordner.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from . import db
from . import fremdwaermepruefung as fw
from . import heizkoerperpruefung as hp
from . import kandidaten as kd
from .aktive_modelle import lade_rezepte_mit_verlauf as lade_rezepte
from .aktive_modelle import trainingsende
from .bewertung import eigene_pulse as ep
from .bewertung import walkforward as wf
from .entitaeten import RAEUME_MIT_VERLAUF as RAEUME
from .konfig import TZ, modell_ordner
from .modell import raummodell as rm
from .modell.parallel import verteile
from .modell.raumdaten import RaumDaten, lade_raumdaten, messungen, minuten
from .modell.rezept import BEGINN, Rezept, trainiere_rezept
from .modell.schaetzung import Modell
from .regler import planer

V_BASIS = hp.V_BASIS
V_ALT = "Basis (altes Raster)"
TEXT = {
    "Basis+T1": "Abkühlzeit des Heizkörpers ohne Prior",
    "Basis+T2": "Abkühlzeit des Heizkörpers mit Prior 60–90 min",
    "Basis+Q1": "Rauschen der Wand fest (0,01 K/√min)",
    "Basis+Q2": "Prozessrauschen wie in der Maximum-Likelihood-Schätzung (ohne Nachtraining)",
    "Basis+G1": "Exponent γ der Ventilkennlinie bleibt im Nachtraining wie geschätzt",
    "Basis+U1": "Totbereich je Kalibrier-Abschnitt: Prior der Abweichung halb so breit",
    "Basis+U2": "Totbereich je Kalibrier-Abschnitt: Prior der Abweichung ein Viertel so breit",
}
VARIANTEN = tuple(TEXT)
ZU_A, ZU_D = ("Basis+T1", "Basis+T2"), ("Basis+Q1", "Basis+Q2")
ZU_F = ("Basis+G1", "Basis+K1", "Basis+U1", "Basis+U2")
# Breite des Priors der Abweichung je Abschnitt in den Varianten U1 und U2
SD_U0_ABSCHNITT = {"Basis+U1": rm.PRIOR_SD_U0 / 2, "Basis+U2": rm.PRIOR_SD_U0 / 4}
V_U = "Basis, Totbereich ohne Abweichung je Abschnitt"
RAUSCHEN = ("q_h", "q_a", "q_w")
T2_BEREICH = (60.0, 90.0)  # min, ±2 Standardabweichungen
RAEUME_T = ("WZ",)  # Räume, in denen die Varianten gerechnet werden
# schon gerechnete Varianten der Fremdwärme-Prüfung: nur ihre Pulse nach Art des Pulses
WEITERE = ("Basis+K1", "Basis+W2")
ARTEN = ("Aufheizen", "einzeln", "Folgepuls")
MESSWEGE = (("heute", "wie heute im Planer", {}),
            ("gehalten", "gehaltener Wert in allen Räumen", {"fest": True}),
            ("meldungen", "nur Meldungen", {"gehalten": False, "fest": True}))
RUECKBLICK_MIN = 36 * 60  # so weit läuft der Filter vor der Entscheidung (wie im Planer)
HORIZONT = fw.HORIZONT
NACH_HEIZEN_MIN = 30
# Kalibrierungen: so lange danach zählt eine Minute nicht (Auftrag des Nutzers: 48 h). Die
# Inbetriebnahme der Thermostate gilt als erste Kalibrierung.
NACH_KALIBRIERUNG = pd.Timedelta(hours=48)
INBETRIEBNAHME = pd.Timestamp("2026-11-26 18:30", tz=TZ)
F_ALLE, F_OHNE = "alle Tage", "ab 48 h nach einer Kalibrierung"
GROESSEN = ("tau_hk", "r_h", "tau_lade", "gamma", "totzeit", "tau_lw", "r_w", *RAUSCHEN)


def ordner() -> Path:
    o = modell_ordner() / "folgepulse"
    o.mkdir(parents=True, exist_ok=True)
    return o


def rezepte(name: str) -> dict[str, Rezept]:
    """Die aktiven Rezepte, ergänzt um den Baustein der Variante."""
    if name == V_BASIS or name in fw.TEXT:
        return fw.rezepte(name)
    basis = lade_rezepte()
    if name == V_ALT:
        return {k: dataclasses.replace(r, name=V_ALT) for k, r in basis.items()}
    if name not in TEXT:
        if hp._lade("map", name) is not None:
            return hp.rezepte(name)  # eine Kombination der Kandidaten
        raise ValueError(f"Unbekannte Variante: {name}")
    if name == "Basis+Q1":
        return {k: dataclasses.replace(r, name=name, start=r.start | {"q_w": fw.Q_W_FEST},
                                       fest=(*r.fest, "q_w")) for k, r in basis.items()}
    if name == "Basis+Q2":
        return {k: dataclasses.replace(
            r, name=name, nachtraining_fest=(*r.nachtraining_fest, *RAUSCHEN))
            for k, r in basis.items()}
    if name == "Basis+G1":
        return {k: dataclasses.replace(r, name=name, nachtraining_fest=tuple(dict.fromkeys(
            (*r.nachtraining_fest, "gamma")))) for k, r in basis.items()}
    if name in SD_U0_ABSCHNITT:
        return {k: dataclasses.replace(r, name=name, start=r.start | {
            "prior_sd_u0_abschnitt": SD_U0_ABSCHNITT[name]}) for k, r in basis.items()}
    zusatz = ({"prior_tau_hk_frei": 1.0} if name == "Basis+T1" else
              {"prior_tau_hk_von": T2_BEREICH[0], "prior_tau_hk_bis": T2_BEREICH[1]})
    return {k: dataclasses.replace(r, name=name, start=r.start | zusatz)
            for k, r in basis.items()}


def art(alle: pd.DataFrame) -> np.ndarray:
    """Art jedes Pulses: Aufheizen (mindestens 0,5 K unter dem Soll), sonst Folgepuls (der
    vorige endete höchstens 30 min vorher) oder einzelner Haltepuls."""
    return np.where(alle["lage"] == ep.LAGEN[2], ARTEN[0],
                    np.where(alle["folge"].astype(bool), ARTEN[2], ARTEN[1]))


# ---------------------------------------------------------------- Walk-Forward und Werte


def sichere_altes_raster() -> bool:
    """Vor dem Neurechnen von „Basis“ auf dem Raster mit Öffnungsanteil die bisherigen
    Tabellen einmal aufheben (für den Vergleich c). True, wenn kopiert wurde."""
    o = wf.ordner()
    kennung = o / "basis_kennung.txt"
    quelle = o / f"{wf._dateiname(V_BASIS)}.parquet"
    ziel = o / f"{wf._dateiname(V_ALT)}.parquet"
    if ziel.exists() or not quelle.exists() or not kennung.exists():
        return False
    if kennung.read_text(encoding="utf-8") == hp._basis_kennung():
        return False  # „Basis“ ist schon auf dem neuen Raster gerechnet
    for endung in (".parquet", "_werte.parquet"):
        q = o / f"{wf._dateiname(V_BASIS)}{endung}"
        if q.exists():
            shutil.copyfile(q, o / f"{wf._dateiname(V_ALT)}{endung}")
    return True


def walkforward(eng, namen: list[str], raeume: list[str], kerne: int = 4,
                ausgabe=print, weitere: tuple[str, ...] = ()) -> None:
    if sichere_altes_raster():
        ausgabe(f"„{V_ALT}“ aufgehoben")
    hp.walkforward(eng, [], kerne, ausgabe)  # „Basis“ (bei neuen Testtagen, Rezepten, Daten)
    for name in namen:
        rz = rezepte(name)
        wf.walkforward(eng, [k for k in RAEUME if k in raeume], rz, kerne=kerne,
                       ausgabe=ausgabe)
    for name in weitere:  # Kandidaten: nur die fehlenden Testtage
        if hp._lade("map", name) is None:
            continue  # keine Kombination der Kandidaten (z. B. Basis+K1: als Variante rechnen)
        n = kd.walkforward_fortschreiben(eng, name, kerne, ausgabe)
        ausgabe(f"„{name}“: {n} Testtage neu gerechnet")


def _w_werte(k: str, name: str) -> dict:
    """Ein Raum, eine Variante: auf allen Tagen bis heute schätzen (wie das Nachtraining)."""
    d = lade_raumdaten(k)
    r = rezepte(name)[k]
    werte_, ml, c = trainiere_rezept(d, r, (BEGINN, trainingsende()))
    return {"k": k, "name": name, "werte": werte_, "werte_ml": ml, "c": c,
            "am_rand": fw.am_rand(r, werte_),
            "protokoll": [f"  {k} {name}: tau_hk {werte_.get('tau_hk', float('nan')):.0f} min"]}


def werte(namen: list[str], raeume: list[str], kerne: int = 4, ausgabe=print) -> Path:
    erg = verteile(_w_werte, [(k, n) for n in (V_BASIS, *namen) for k in raeume], kerne,
                   ausgabe)
    aus: dict[str, dict] = _lade("werte").get("varianten") or {}
    for e in erg:
        aus.setdefault(e["name"], {})[e["k"]] = {x: e[x] for x in e if x not in (
            "k", "name", "protokoll")}
    ziel = ordner() / "werte.json"
    ziel.write_text(json.dumps({"stand": db.stand_zeile(), "varianten": aus}), encoding="utf-8")
    return ziel


# ---------------------------------------------------------------- eigene Pulse nachrechnen


def modell_des_tages(name: str, k: str, tag: str) -> Modell | None:
    """Modell einer Variante für einen Testtag aus dem Walk-Forward (trainiert nur mit den
    Tagen davor) oder None, wenn es dort nicht gerechnet ist."""
    if name == V_U:  # „Basis“ mit dem Raumwert des Totbereichs in allen Kalibrier-Abschnitten
        m = modell_des_tages(V_BASIS, k, tag)
        return None if m is None else Modell(m.struktur, {
            n: (0.0 if n.startswith("u0_d") else v) for n, v in m.werte.items()})
    datei = wf.ordner() / f"{wf._dateiname(name)}_werte.parquet"
    if not datei.exists():
        return None
    t = pd.read_parquet(datei)
    zeile = t[(t["raum"] == k) & (t["testtag"] == tag)]
    if zeile.empty:
        return None
    w = {n: float(v) for n, v in zeile.iloc[0].items()
         if n not in ("raum", "testtag") and pd.notna(v)}
    return Modell(rm.STRUKTUREN[rezepte(name)[k].struktur], w)


def _gerechnet(name: str) -> bool:
    return hp._wf_vorhanden(V_BASIS if name == V_U else name)


def pulse_des_raums(eng, k: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(Pulse des Raums aus dem Protokoll, dieselben bewertet und mit ihrer Art)."""
    pulse = ep.lade_pulse(eng)
    pulse = pulse[pulse["raum"] == k]
    if pulse.empty:
        return pulse, pd.DataFrame()
    alle = ep.werte_alle(pulse, {k: minuten(k)})
    return pulse, alle.assign(art=art(alle))


def _json(t: pd.DataFrame) -> list[dict]:
    if t.empty:
        return []
    t = t.drop(columns=[s for s in ("verlauf",) if s in t])
    return json.loads(t.assign(beginn=t["beginn"].astype(str)).to_json(orient="records"))


def _w_pulse(k: str, name: str) -> dict:
    """Ein Raum, eine Variante: die eigenen Pulse mit dem Modell des jeweiligen Testtags
    nachrechnen. Die Pulse stehen in den Eingängen, wie das Minutenraster sie zeigt (seit
    dem Öffnungsanteil sekundengenau aus den Meldungen)."""
    pulse, alle = pulse_des_raums(db.engine(), k)
    teile = []
    if len(alle):
        d = lade_raumdaten(k)
        for tag, g in alle.groupby(alle["beginn"].dt.strftime("%Y-%m-%d")):
            m = modell_des_tages(name, k, tag)
            v = fw.rechne_nach(d, m, pulse, g, exakt=False) if m is not None else []
            if len(v):
                teile.append(fw.mit_vorhersage(g, v))
    erg = pd.concat(teile, ignore_index=True) if teile else pd.DataFrame()
    return {"k": k, "name": name, "zeilen": _json(erg),
            "protokoll": [f"  {k} {name}: {len(erg)} Pulse"] if len(erg) else []}


def pulse(kerne: int = 4, ausgabe=print, weitere: tuple[str, ...] = ()) -> Path:
    alle = [n for n in dict.fromkeys((V_ALT, V_BASIS, V_U, *VARIANTEN, *WEITERE, *weitere))
            if _gerechnet(n)]
    erg = verteile(_w_pulse, [(k, n) for n in alle for k in RAEUME], kerne, ausgabe)
    aus: dict[str, list] = {}
    for e in erg:
        aus.setdefault(e["name"], []).extend(e["zeilen"])
    ziel = ordner() / "pulse.json"
    ziel.write_text(json.dumps({"stand": db.stand_zeile(), "varianten": aus}), encoding="utf-8")
    return ziel


# ---------------------------------------------------------------- Zustand bei der Entscheidung


def zustand_zeilen(d: RaumDaten, m: Modell, alle: pd.DataFrame,
                   tag: str | None = None) -> list[dict]:
    """Je Puls aus `alle` (Tabelle von `pulse_des_raums`, alle Pulse des Raums; mit `tag` nur
    die Pulse dieses Tages): der Zustand des Filters in der Minute der Entscheidung, die
    Spitze des Vorpulses (erwartet und gemessen) und die nächste Meldung des Fühlers gegen
    die Vorhersage – je Messweg aus `MESSWEGE`. Die Vorhersage kennt den Puls und spätere
    Pulse im Fenster (tatsächliche Eingänge)."""
    alle = alle.sort_values("beginn").reset_index(drop=True)
    anzeige = pd.Series(d.fuehler).ffill().to_numpy()
    _y, _s, steigt = messungen(pd.Series(d.fuehler), pd.Series(np.ones(len(d.u), bool)), True)
    versatz = m.werte.get("fuehler_versatz", 0.0)
    namen = m.struktur.zustaende
    ia = m.struktur.mess
    zeilen = []
    for i, z in alle.iterrows():
        if tag is not None and z["beginn"].strftime("%Y-%m-%d") != tag:
            continue
        s = int(d.index.searchsorted(z["beginn"].floor("min")))
        if s >= len(d.u) or s < 60 or not np.isfinite(anzeige[s]):
            continue
        von, bis = max(s - RUECKBLICK_MIN, 0), min(s + HORIZONT + 2, len(d.u))
        dd = d.ausschnitt(d.index[von], d.index[bis - 1] + pd.Timedelta(minutes=1))
        j, n = s - von, bis - 1 - s
        wechsel = np.flatnonzero(steigt[:s + 1] != 0)
        ende = s + n  # Fenster: bis zum nächsten Puls des Raums, höchstens der Horizont
        if i + 1 < len(alle):
            ende = min(ende, int(d.index.searchsorted(alle["beginn"].iloc[i + 1].floor("min"))))
        danach = np.flatnonzero(steigt[s + 1:ende + 1] != 0)
        zeile = {
            "raum": z["raum"], "beginn": z["beginn"], "art": z["art"],
            "oeffnung": int(z["oeffnung"]), "dauer_s": int(z["dauer_s"]),
            "soll": float(z["soll"]), "anzeige": float(anzeige[s]),
            "anzeige_seit_min": float(s - wechsel[-1]) if len(wechsel) else np.nan,
            "spitze_regler": float(z["spitze"]), "spitze_regler_min": int(z["spitze_min"]),
            "spitze_gem": float(z["spitze_gem"]) if z["gewertet"] else np.nan,
            "spitze_gem_min": float(z["spitze_gem_min"]) if z["gewertet"] else np.nan,
            "gewertet": bool(z["gewertet"]), "variante": V_BASIS,
        }
        if len(danach):  # nächste Meldung: Wert, Richtung, Minuten nach der Entscheidung
            k = s + 1 + int(danach[0])
            zeile |= {"naechste": float(d.fuehler[k]), "naechste_min": float(k - s),
                      # so zählt die Meldung im Modell (steigend: um den Versatz darunter)
                      "naechste_modell": float(d.fuehler[k] - steigt[k] * versatz)}
        if i > 0:
            v = alle.iloc[i - 1]
            sv = int(d.index.searchsorted(v["beginn"].floor("min")))
            ende_v = v["beginn"] + pd.Timedelta(seconds=int(v["dauer_s"]))
            f = anzeige[sv:s + 1]
            gestiegen = bool(np.nanmax(f) > anzeige[sv] + 1e-9) if len(f) else False
            zeile |= {
                "vor_ende_min": float((z["beginn"] - ende_v).total_seconds() / 60.0),
                "vor_spitze_erwartet": float(v["spitze"]),
                "vor_spitze_erwartet_min": int(v["spitze_min"]),
                "vor_spitze_gem": float(np.nanmax(f)) if len(f) else np.nan,
                "vor_spitze_gem_min": (float(np.flatnonzero(f >= np.nanmax(f) - 1e-9)[0])
                                       if gestiegen else np.nan)}
        for kurz, _name, kw in MESSWEGE:
            dr = planer.mit_regel_messungen(dd, jetzt=j, **kw)
            (_ll, _n, xs, ps, _i, _sv), _a = m.lauf(dr, np.zeros(len(dr.u), bool), True)
            x = dict(zip(namen, (float(v) for v in xs[j]), strict=True))
            zeile |= {f"{kurz}_schaetzung": float(xs[j, ia]),
                      f"{kurz}_sd": float(np.sqrt(ps[j][ia, ia]))}
            if kurz == "heute":
                zeile |= {"luft": x.get("a", np.nan), "heizkoerper": x.get("h", np.nan),
                          "wand": x.get("w", np.nan),
                          "restwaerme": m.werte["r_h"] * (x["h"] - x["a"])
                          if "h" in x and "a" in x else np.nan}
            if n < 1:
                continue
            mu, _var = m.vorhersage(dr, np.array([j], dtype=np.int64), False,
                                    np.arange(1, n + 1, dtype=np.int64))
            fenster = int(min(max(ende - s, 1), n))
            zeile[f"{kurz}_spitze"] = float(np.nanmax(mu[0, :fenster]))
            if "naechste_min" in zeile and zeile["naechste_min"] <= n:
                zeile[f"{kurz}_naechste_vorh"] = float(mu[0, int(zeile["naechste_min"]) - 1])
        zeilen.append(zeile)
    return zeilen


def innovationen(d: RaumDaten, m: Modell, ab: pd.Timestamp) -> list[dict]:
    """Abweichung der Fühlermeldungen von der Erwartung des Filters (Meldung − Erwartung) seit
    `ab`, getrennt nach steigenden Meldungen bis `NACH_HEIZEN_MIN` Minuten nach dem Heizen,
    sonstigen steigenden und fallenden Meldungen. Positiv: Der Raum war wärmer als erwartet."""
    von = max(int(d.index.searchsorted(ab)) - RUECKBLICK_MIN, 0)
    dd = d.ausschnitt(d.index[von], d.index[-1] + pd.Timedelta(minutes=1))
    (_ll, _n, _xs, _ps, innov, _sv), _a = m.lauf(dd, np.ones(len(dd.u), bool), True)
    richtung = m._messung(dd)[2]
    richtung = np.zeros(len(dd.u)) if richtung is None else richtung
    heizen = pd.Series((dd.u > 0).astype(float)).rolling(
        NACH_HEIZEN_MIN + 1, min_periods=1).max().to_numpy() > 0
    gilt = np.asarray(dd.index >= ab) & np.isfinite(innov)
    zeilen = []
    for name, sel in ((f"steigend, bis {NACH_HEIZEN_MIN} min nach dem Heizen",
                       (richtung > 0) & heizen),
                      ("steigend, sonst", (richtung > 0) & ~heizen),
                      ("fallend", richtung < 0)):
        v = innov[sel & gilt]
        if len(v):
            zeilen.append({"klasse": name, "n": len(v), "mittel": float(v.mean()),
                           "median": float(np.median(v)), "positiv": float((v > 0).mean())})
    return zeilen


def _w_zustand(k: str, name: str) -> dict:
    """Ein Raum: Zustand je Puls mit dem Modell des jeweiligen Testtags, dazu die
    Innovationen an den Fühlerstufen seit dem ersten Puls."""
    _pulse, alle = pulse_des_raums(db.engine(), k)
    zeilen, innov, m = [], [], None
    if len(alle):
        d = lade_raumdaten(k)
        for tag, g in alle.groupby(alle["beginn"].dt.strftime("%Y-%m-%d")):
            m = modell_des_tages(name, k, tag) or m
            if m is not None:
                zeilen += zustand_zeilen(d, m, alle, tag)
        if m is not None:
            innov = innovationen(d, m, alle["beginn"].min().floor("min"))
    t = pd.DataFrame(zeilen)
    if len(t):
        t["variante"] = name
    return {"k": k, "name": name, "zeilen": _json(t), "innovationen": innov,
            "protokoll": [f"  {k} {name}: {len(t)} Pulse"] if len(t) else []}


def zustand(raeume: list[str], kerne: int = 4, ausgabe=print,
            weitere: tuple[str, ...] = ()) -> Path:
    namen = [n for n in dict.fromkeys((V_BASIS, *VARIANTEN, *weitere)) if hp._wf_vorhanden(n)]
    erg = verteile(_w_zustand, [(k, n) for n in namen for k in raeume], kerne, ausgabe)
    ziel = ordner() / "zustand.json"
    ziel.write_text(json.dumps({
        "stand": db.stand_zeile(), "zeilen": [z for e in erg for z in e["zeilen"]],
        "innovationen": {e["k"]: e["innovationen"] for e in erg if e["name"] == V_BASIS}}),
        encoding="utf-8")
    return ziel


# ---------------------------------------------------------------- Abkühlzeit und Kalibrierung


def nach_kalibrierung(d: RaumDaten, dauer: pd.Timedelta = NACH_KALIBRIERUNG) -> np.ndarray:
    """Minuten bis `dauer` nach einer Kalibrierung des Ventils (auch nach der
    Inbetriebnahme)."""
    m = np.asarray(d.index < INBETRIEBNAHME + dauer)
    for i in d.kalibrier_minuten():
        m |= np.asarray((d.index >= d.index[i]) & (d.index < d.index[i] + dauer))
    return m


def mit_festen_messungen(d: RaumDaten, r: Rezept, ohne: np.ndarray | None = None) -> RaumDaten:
    """Die Messungen so, wie das Modell des Rezepts sie nutzt (mit Lüften-Baustein auch die
    Minuten bei offenem Fenster), als feste Felder. In den Minuten `ohne` zählt keine
    Messung, und sie gelten nicht als Trainingsminuten."""
    namen = (*rm.STRUKTUREN[r.struktur].parameter, *r.zusatz)
    y, sigma, richtung = d.messung("k_fenster" in namen, "kal_dauer" in namen, False)
    y, sigma, ok = y.copy(), sigma.copy(), d.fit_ok.copy()
    richtung = np.zeros(len(y)) if richtung is None else richtung.copy()
    if ohne is not None:
        y[ohne], sigma[ohne], richtung[ohne], ok[ohne] = np.nan, np.nan, 0.0, False
    return dataclasses.replace(d, y=y, sigma=sigma, richtung=richtung, fit_ok=ok,
                               messung_fest=True)


def _w_kalibrierung(k: str, fassung: str) -> dict:
    """Ein Raum, eine Fassung: das aktive Rezept auf allen Tagen bis heute schätzen."""
    d = lade_raumdaten(k)
    r = lade_rezepte()[k]
    train = (BEGINN, trainingsende())
    ohne = nach_kalibrierung(d) if fassung == F_OHNE else None
    dd = mit_festen_messungen(d, r, ohne)
    werte_, ml, _c = trainiere_rezept(dd, r, train)
    im = d.maske(*train)
    zaehlt = im & (~ohne if ohne is not None else True)
    return {"k": k, "fassung": fassung, "werte": werte_, "werte_ml": ml,
            "anteil": float(zaehlt.sum() / max(im.sum(), 1)),
            "heizminuten": int((zaehlt & (d.u > 0)).sum()),
            "messungen": int((im & np.isfinite(dd.y)).sum()),
            "kalibrierungen": [f"{d.index[int(i)]:%d.%m. %H:%M}" for i in d.kalibrier_minuten()],
            "protokoll": [(f"  {k} {fassung}: tau_hk {ml.get('tau_hk', float('nan')):.0f} → "
                           f"{werte_.get('tau_hk', float('nan')):.0f} min")]}


def kalibrierung(kerne: int = 4, ausgabe=print) -> Path:
    erg = verteile(_w_kalibrierung, [(k, f) for k in RAEUME for f in (F_ALLE, F_OHNE)], kerne,
                   ausgabe)
    ziel = ordner() / "kalibrierung.json"
    ziel.write_text(json.dumps({"stand": db.stand_zeile(), "fits": [
        {x: e[x] for x in e if x != "protokoll"} for e in erg]}), encoding="utf-8")
    return ziel


def zeilen_kalibrierung(fits: list[dict]) -> list[list[str]]:
    paar = lambda e, n: (f"{_z(e['werte_ml'].get(n, e['werte'].get(n)), 2)} → "
                         f"{_z(e['werte'].get(n), 2)}")
    return [[e["k"], e["fassung"], _z(100 * e["anteil"], 0, " %"), str(e["heizminuten"]),
             str(e["messungen"]), *(paar(e, n) for n in ("tau_hk", "r_h", "tau_lade", "gamma")),
             ", ".join(e["kalibrierungen"]) or "–"] for e in fits]


def _lade(name: str) -> dict:
    datei = ordner() / f"{name}.json"
    return json.loads(datei.read_text(encoding="utf-8")) if datei.exists() else {}


# ---------------------------------------------------------------- Bericht


_z, _tab = fw._z, fw._tab


def _endlich(v) -> bool:
    return v is not None and isinstance(v, (int, float, np.floating)) and bool(np.isfinite(v))


def _zahlen(t: pd.DataFrame) -> pd.DataFrame:
    """Aus der Ablage gelesene Tabelle: alle Zahlenspalten als Zahlen (fehlend = NaN)."""
    fest = {"raum", "beginn", "art", "gewertet", "variante"}
    return t.assign(**{s: pd.to_numeric(t[s], errors="coerce") for s in t.columns
                       if s not in fest})


def raster_vergleich(h: int = 60) -> pd.DataFrame:
    """Gepaarter Vergleich „Basis“ auf dem Raster mit Öffnungsanteil gegen die aufgehobene
    Tabelle des alten Rasters, nur auf den Testtagen, deren Eingänge sich geändert haben."""
    if not (hp._wf_vorhanden(V_ALT) and hp._wf_vorhanden(V_BASIS)):
        return pd.DataFrame()
    alt, neu = wf.lade(V_ALT), wf.lade(V_BASIS)
    alt = alt[alt["testtag"] >= wf.DATEN_GEAENDERT_AB]
    neu = neu[neu["testtag"] >= wf.DATEN_GEAENDERT_AB]
    return wf.gepaarter_vergleich(alt, neu, h) if len(alt) and len(neu) else pd.DataFrame()


def zeilen_pulse(tabellen: dict[str, pd.DataFrame], raum: str | None) -> list[list[str]]:
    """Fehler der Spitze je Variante und Art des Pulses."""
    zeilen = []
    for name, t in tabellen.items():
        t = t if raum is None else t[t["raum"] == raum]
        for a in ARTEN:
            g = t[t["art"] == a]
            if g.empty:
                continue
            mittel, unten, oben = ep.mittel_mit_intervall(g["fehler"].to_numpy())
            stufen = g["fehler_stufen"].to_numpy(dtype=float)
            # Zeit bis zur Spitze: Vorhersage minus Messung (nur Pulse mit gemessenem Anstieg)
            zeit = (pd.to_numeric(g["spitze_nach_min"], errors="coerce")
                    - pd.to_numeric(g["spitze_gem_min"], errors="coerce")).dropna() if {
                "spitze_nach_min", "spitze_gem_min"} <= set(g.columns) else pd.Series(dtype=float)
            zeilen.append([name, raum or "alle", a, str(len(g)), _z(mittel, 2, " K", True),
                           (f"{_z(unten, 2, '', True)} bis {_z(oben, 2, '', True)}"
                            if np.isfinite(unten) else "–"),
                           _z(float(g["fehler"].abs().mean()), 2, " K"),
                           _z(100 * float((stufen <= -1).mean()), 0, " %"),
                           _z(100 * float((stufen >= 1).mean()), 0, " %"),
                           (f"{_z(float(zeit.mean()), 0, ' min', True)} (n = {len(zeit)})"
                            if len(zeit) else "–")])
    return zeilen


def zusammenfassung_zustand(t: pd.DataFrame) -> list[list[str]]:
    """Je Raum und Art: Schätzung gegen Anzeige, nächste Meldung gegen Vorhersage und Fehler
    der Spitze – je Messweg."""
    zeilen = []
    mittel = lambda g, a, b: (_z(float((g[a] - g[b]).mean()), 2, " K", True)
                              if a in g and b in g and (g[a] - g[b]).notna().any() else "–")
    for (raum, a), g in t.groupby(["raum", "art"], sort=False):
        gew = g[g["gewertet"].astype(bool)]
        zeilen.append([
            raum, a, str(len(g)), _z(float(g["restwaerme"].mean()), 2, " K", True),
            mittel(g, "heute_schaetzung", "anzeige"), _z(float(g["heute_sd"].mean()), 2, " K"),
            mittel(g, "gehalten_schaetzung", "anzeige"),
            _z(float(g["gehalten_sd"].mean()), 2, " K"),
            *(mittel(g, "naechste_modell", f"{kurz}_naechste_vorh") for kurz, _n, _k in MESSWEGE),
            str(len(gew)),
            *(mittel(gew, f"{kurz}_spitze", "spitze_gem") for kurz, _n, _k in MESSWEGE)])
    return zeilen


def _liste_zustand(t: pd.DataFrame) -> list[str]:
    kopf = ["Beginn", "Art", "Öffnung, Dauer", "Soll", "Anzeige (seit min)",
            "Schätzung Fühler ± Streuung", "Luft", "Heizkörper", "Wand", "Restwärme",
            "Vorpuls endete vor", "Spitze des Vorpulses erwartet (nach min)",
            "gemessen (nach min)", "nächste Meldung (nach min)", "dafür vorhergesagt",
            "Spitze: Regler / nachgerechnet / gemessen"]
    zeilen = []
    for z in t.itertuples():
        hat_vor = _endlich(getattr(z, "vor_ende_min", None))
        vor_gem = ("–" if not hat_vor else
                   f"{_z(z.vor_spitze_gem, 1)} ("
                   + (_z(z.vor_spitze_gem_min, 0) if _endlich(z.vor_spitze_gem_min)
                      else "kein Anstieg") + ")")
        hat_n = _endlich(getattr(z, "naechste", None))
        zeilen.append([
            f"{pd.Timestamp(z.beginn):%d.%m. %H:%M}", z.art, f"{z.oeffnung} %, {z.dauer_s} s",
            _z(z.soll, 1), f"{_z(z.anzeige, 1)} ({_z(z.anzeige_seit_min, 0)})",
            f"{_z(z.heute_schaetzung, 2)} ± {_z(z.heute_sd, 2)}", _z(z.luft, 2),
            _z(z.heizkoerper, 1), _z(z.wand, 2), _z(z.restwaerme, 2, " K", True),
            _z(z.vor_ende_min, 0, " min") if hat_vor else "–",
            (f"{_z(z.vor_spitze_erwartet, 2)} ({z.vor_spitze_erwartet_min:.0f})"
             if hat_vor else "–"), vor_gem,
            f"{_z(z.naechste, 1)} ({_z(z.naechste_min, 0)})" if hat_n else "–",
            _z(getattr(z, "heute_naechste_vorh", None), 2),
            " / ".join((_z(z.spitze_regler, 2), _z(getattr(z, "heute_spitze", None), 2),
                        _z(z.spitze_gem, 1)))])
    return _tab(kopf, zeilen)


KOPF_VERGLEICH = ["Variante", "Raum", "Abweichung Basis", "Variante", "Stufe 1 Basis",
                  "Variante", "Starts", "Differenz ruhig (90 %)",
                  "Differenz mit Änderung (90 %)", "Differenz ungestört (90 %)",
                  "nicht schlechter", "besser in"]


def zeilen_vergleich(namen: list[str]) -> list[list[str]]:
    """Walk-Forward je Variante und Raum gegen „Basis“ nach der Aktivierungsregel."""
    zeilen = []
    for name in namen:
        for z in fw.vergleich(name).itertuples():
            if z.raum == "alle":
                continue  # die Varianten gibt es nicht in allen Räumen
            zeilen.append([
                name, z.raum, _z(z.haupt_basis, 3, " K"), _z(z.haupt, 3, " K"),
                _z(100 * z.stufe1_basis, 0, " %"), _z(100 * z.stufe1, 0, " %"), str(z.n),
                *(f"{_z(getattr(z, f'{s}_diff'), 3, vz=True)} "
                  f"({_z(getattr(z, f'{s}_von'), 3, vz=True)} bis "
                  f"{_z(getattr(z, f'{s}_bis'), 3, vz=True)})"
                  for s in ("ruhig", "aenderung", "ungestoert")),
                "ja" if z.erfuellt else "nein", z.besser or "–"])
    return zeilen


def zeilen_oeffnung(tabellen: dict[str, pd.DataFrame], raum: str | None) -> list[list[str]]:
    """Fehler der Spitze je Variante und Öffnungsbereich des Pulses."""
    zeilen = []
    for name, t in tabellen.items():
        t = t if raum is None else t[t["raum"] == raum]
        if "oeffnung_klasse" not in t:
            continue
        for _grenze, klasse in ep.OEFFNUNG_KLASSEN:
            g = t[t["oeffnung_klasse"] == klasse]
            if g.empty:
                continue
            mittel, unten, oben = ep.mittel_mit_intervall(g["fehler"].to_numpy())
            stufen = g["fehler_stufen"].to_numpy(dtype=float)
            zeilen.append([name, raum or "alle", klasse, str(len(g)), _z(mittel, 2, " K", True),
                           (f"{_z(unten, 2, '', True)} bis {_z(oben, 2, '', True)}"
                            if np.isfinite(unten) else "–"),
                           _z(100 * float((stufen <= -1).mean()), 0, " %"),
                           _z(100 * float((stufen >= 1).mean()), 0, " %")])
    return zeilen


def zeilen_wand(zt: pd.DataFrame, raum: str, namen: list[str]) -> list[list[str]]:
    """Je Puls eines Raums: Luft und Wand im Zustand des Filters und die nachgerechnete
    Spitze, je Variante nebeneinander."""
    g = zt[(zt["raum"] == raum) & zt["variante"].isin(namen)]
    if g.empty:
        return []
    je = lambda spalte: g.pivot_table(index="beginn", columns="variante", values=spalte,
                                      aggfunc="first")
    wand, spitze = je("wand"), je("heute_spitze")
    basis = g[g["variante"] == namen[0]].set_index("beginn")
    zeilen = []
    for beginn in sorted(basis.index):
        z = basis.loc[beginn]
        hole = lambda t, n, b=beginn: t.loc[b, n] if n in t.columns and b in t.index else None
        zeilen.append([f"{pd.Timestamp(beginn):%d.%m. %H:%M}", z["art"], _z(z["luft"], 2),
                       *(_z(hole(wand, n), 2) for n in namen),
                       *(_z(hole(spitze, n), 2) for n in namen), _z(z["spitze_gem"], 1)])
    return zeilen


def zeilen_luft_wand(zt: pd.DataFrame, namen: list[str]) -> list[list[str]]:
    """Je Variante, Raum und Art: mittlerer Abstand Luft − Wand im Zustand des Filters."""
    zeilen = []
    for name in namen:
        for (raum, a), g in zt[zt["variante"] == name].groupby(["raum", "art"], sort=False):
            d = (g["luft"] - g["wand"]).dropna()
            if len(d):
                zeilen.append([name, raum, a, str(len(d)), _z(float(d.mean()), 2, " K", True),
                               _z(float(d.max()), 2, " K", True)])
    return zeilen


def bericht() -> Path:
    namen = [n for n in ZU_A if hp._wf_vorhanden(n)]
    namen_d = [n for n in ZU_D if hp._wf_vorhanden(n)]
    tage = sorted(wf.lade(V_BASIS)["testtag"].unique()) if hp._wf_vorhanden(V_BASIS) else []
    t = ["# Folgepulse: warum wird der Raum wärmer als vorhergesagt?", "", db.stand_zeile(), "",
         ("Persönliche Daten: Die Liste der Pulse zeigt echte Verläufe. Dieser Bericht bleibt "
          "im Datenordner."), "",
         ("Fehler = Vorhersage minus Messung; **negativ: Der Raum wurde wärmer als "
          "vorhergesagt**. Der Fühler meldet in 0,2-K-Stufen; ein Fehler bis 0,1 K ist nicht "
          "von 0 zu unterscheiden. Arten: „Aufheizen“ = mindestens 0,5 K unter dem Soll, "
          "„Folgepuls“ = der vorige Puls endete höchstens 30 min vorher, sonst „einzeln“."), ""]
    # ---- a) Abkühlzeit
    t += ["## a) Nachlauf des Heizkörpers (Abkühlzeit)", ""]
    if namen:
        t += [(f"Walk-Forward auf {len(tage)} Testtagen"
               + (f" ({tage[0]} bis {tage[-1]})" if tage else "") + ", je Testtag trainiert "
               "nur mit den Tagen davor. Hauptkennzahl: mittlere Abweichung nach 60 min, Starts "
               "mit Änderung, ohne gestörte Starts. „Nicht schlechter“ nach der "
               "Aktivierungsregel (obere 90-%-Grenze höchstens +0,02 K)."), ""]
        t += _tab(KOPF_VERGLEICH, zeilen_vergleich(namen))
    else:
        t += ["Noch kein Walk-Forward der Varianten gerechnet.", ""]
    alle = _lade("werte").get("varianten") or {}
    if alle:
        t += ["### Größen der Modelle (alle Tage bis heute, wie das Nachtraining)", "",
              ("Wert der Maximum-Likelihood-Schätzung → Wert nach dem Nachtraining. tau_hk: "
               "Abkühlzeit des Heizkörpers; r_h: Heizkörper im Verhältnis zur Luft; tau_lade: "
               "Ladezeit; γ: Exponent der Ventilkennlinie; tau_lw, r_w: Kopplung und Größe der "
               "Wand; q_h, q_a, q_w: Prozessrauschen von Heizkörper, Luft und Wand (Stellgrößen "
               "des Filters)."), ""]
        t += _tab(["Variante", "Raum", *GROESSEN, "am Rand"],
                  [[name, k, *(f"{_z(e['werte_ml'].get(n, e['werte'].get(n)), 2)} → "
                               f"{_z(e['werte'].get(n), 2)}" for n in GROESSEN),
                    ", ".join(e["am_rand"]) or "–"]
                   for name, je in alle.items() for k, e in je.items()])
    roh = _lade("pulse").get("varianten") or {}
    tabellen = {n: pd.DataFrame(z) for n, z in roh.items() if z}
    kopf = ["Variante", "Raum", "Art", "Pulse", "Fehler der Spitze (Mittel)", "90-%-Intervall",
            "mittlerer Betrag", "wärmer (≥ 1 Stufe)", "kälter (≥ 1 Stufe)",
            "Zeit bis zur Spitze: Vorhersage − Messung"]
    if tabellen:
        t += ["### Eigene Pulse nachgerechnet, nach Art des Pulses", "",
              ("Je Puls das Modell seines Tages (trainiert nur mit den Tagen davor), Vorhersage "
               "ab der Minute des Pulsbeginns, Fenster wie bei der Messung; die Nachrechnung "
               "kennt auch spätere Pulse im Fenster. Die Varianten T und Q stehen nur für die "
               f"Räume, in denen sie gerechnet wurden; {', '.join(WEITERE)} stammen aus der "
               "Fremdwärme-Prüfung (gerechnet auf dem alten Raster)."), ""]
        for raum in RAEUME:
            z = zeilen_pulse(tabellen, raum)
            if z:
                t += [f"#### {raum}", "", *_tab(kopf, z)]
    # ---- b) Fühlerstufen
    zu = _lade("zustand")
    alle_zt = pd.DataFrame(zu.get("zeilen") or [])
    if len(alle_zt):
        alle_zt = _zahlen(alle_zt.assign(variante=alle_zt.get("variante", V_BASIS)))
    zt = alle_zt[alle_zt["variante"] == V_BASIS] if len(alle_zt) else alle_zt
    t += ["## b) Fühlerstufen: Zustand des Filters bei der Entscheidung", ""]
    if len(zt):
        t += [("Je Puls läuft der Filter wie im Planer bis zur Minute der Entscheidung (Modell "
               "des Testtags). „Schätzung − Anzeige“: geschätzter Fühlerwert minus der Wert, "
               "den der Fühler gerade zeigt. „Nächste Meldung − Vorhersage“: was der Fühler "
               "als Nächstes meldete (so, wie es im Modell zählt) minus die Vorhersage für "
               "diese Minute – positiv: Der Raum war wärmer als erwartet. Messwege: "
               + "; ".join(f"„{name}“" for _k, name, _kw in MESSWEGE) + ". Modelle mit "
               "Lüften-Baustein (WZ, SZ) bilden ihre Messungen aus dem Minutenraster: Bei "
               "ihnen kommt der gehaltene Wert heute nicht an, „wie heute“ und „nur "
               "Meldungen“ sind dort gleich."), ""]
        t += _tab(["Raum", "Art", "Pulse", "Restwärme im Heizkörper",
                   "Schätzung − Anzeige (heute)", "Streuung (heute)",
                   "Schätzung − Anzeige (gehalten)", "Streuung (gehalten)",
                   *(f"nächste Meldung − Vorhersage ({name})" for _k, name, _kw in MESSWEGE),
                   "gewertet", *(f"Fehler der Spitze ({name})" for _k, name, _kw in MESSWEGE)],
                  zusammenfassung_zustand(zt))
        innov = zu.get("innovationen") or {}
        if any(innov.values()):
            t += ["### Meldungen gegen die Erwartung des Filters (Training-Messweg)", "",
                  ("Meldung minus Erwartung unmittelbar vor der Meldung, seit dem ersten Puls "
                   "des Reglers. Läge der Filter systematisch zu kühl, solange der Fühler die "
                   "untere Stufe zeigt, wären die steigenden Meldungen im Mittel deutlich "
                   "positiv."), ""]
            t += _tab(["Raum", "Meldung", "Anzahl", "Mittel", "Median", "Anteil positiv"],
                      [[k, z["klasse"], str(z["n"]), _z(z["mittel"], 3, " K", True),
                        _z(z["median"], 3, " K", True), _z(100 * z["positiv"], 0, " %")]
                       for k, zeilen in innov.items() for z in zeilen])
    else:
        t += ["Noch nicht gerechnet (Schritt `zustand`).", ""]
    # ---- c) Minutenraster
    t += ["## c) Minutenraster: Training vor und nach dem Öffnungsanteil", ""]
    rv = raster_vergleich()
    if len(rv):
        t += [(f"„Basis“ neu gerechnet gegen die aufgehobene Tabelle des alten Rasters, nur "
               f"Testtage ab {wf.DATEN_GEAENDERT_AB} (davor sind die Eingänge gleich). "
               "Differenz = neu − alt der mittleren Abweichung nach 60 min; negativ: mit "
               "Öffnungsanteil besser. Sekundengenaue Pulse gibt es erst seit dem 09.12. "
               "21:32 – das Training hat davon bisher nur wenige Stunden gesehen; diese "
               "Zahlen zeigen deshalb vor allem die geänderten Eingänge am Testtag."), ""]
        t += _tab(["Raum", "Situation", "Starts", "Differenz", "90 % von", "90 % bis",
                   "nicht schlechter", "besser"],
                  [[z["Raum"], z["Situation"], str(z["n"]), _z(z["Differenz"], 3, " K", True),
                    _z(z["90 % von"], 3, "", True), _z(z["90 % bis"], 3, "", True),
                    "ja" if z["nicht schlechter"] else "nein", "ja" if z["besser"] else "nein"]
                   for z in rv.to_dict("records")])
    else:
        t += ["Kein Vergleich möglich (die Tabelle des alten Rasters fehlt).", ""]
    if V_ALT in tabellen and V_BASIS in tabellen:
        beide = {n: tabellen[n] for n in (V_ALT, V_BASIS)}
        t += [("Eigene Pulse aller Räume, Modell trainiert auf dem alten und dem neuen Raster "
               "(die Eingänge der Nachrechnung sind in beiden Fällen sekundengenau):"), "",
              *_tab(kopf, zeilen_pulse(beide, None))]
    # ---- d) Wand nach dem Aufheizen
    t += ["## d) Wand nach dem Aufheizen: Wohin bucht der Filter den Fehler?", "",
          ("Bleibt der Raum beim Aufheizen hinter der Vorhersage, muss der Filter das erklären. "
           "Senkt er dafür die Wand, erwartet das Modell danach einen großen Verlust an die "
           "Wand: Der Planer hält mit zu großen Pulsen dagegen, und der Raum wird wärmer als "
           "vorhergesagt. „Luft − Wand“: Abstand im Zustand des Filters bei der Entscheidung."),
          ""]
    if len(zt):
        # weitere gerechnete Kombinationen (Kandidaten), in der Reihenfolge der Ablage
        namen_w = [n for n in dict.fromkeys(alle_zt["variante"])
                   if n not in (V_BASIS, *VARIANTEN) and hp._wf_vorhanden(n)]
        namen_d = [*namen_d, *namen_w]
        t += _tab(["Variante", "Raum", "Art", "Pulse", "Luft − Wand (Mittel)", "größter"],
                  zeilen_luft_wand(alle_zt, [V_BASIS, *namen_d]))
    if namen_d:
        t += _tab(KOPF_VERGLEICH, zeilen_vergleich(namen_d))
        reihe = [V_BASIS, *namen_d]
        for raum in RAEUME:
            z = zeilen_wand(alle_zt, raum, reihe) if len(alle_zt) else []
            if z:
                t += [f"### {raum}: Wand und nachgerechnete Spitze je Variante", "",
                      *_tab(["Beginn", "Art", "Luft (Basis)", *(f"Wand {n}" for n in reihe),
                             *(f"Spitze {n}" for n in reihe), "gemessen"], z)]
    else:
        t += ["Die Varianten Q1/Q2 sind noch nicht gerechnet.", ""]
    # ---- f) Ventilkennlinie
    t += ["## f) Ventilkennlinie: kleine Öffnungen bringen mehr als vorhergesagt", "",
          ("Fehler der Spitze nach dem Öffnungsbereich des Pulses. Negativ: wärmer als "
           "vorhergesagt. Ist die Kennlinie des Modells zu steil (Totbereich zu hoch, Exponent "
           "zu groß), kommen kleine Öffnungen zu warm und große zu kalt heraus."), ""]
    namen_f = [n for n in ZU_F if hp._wf_vorhanden(n)]
    if namen_f:
        t += _tab(KOPF_VERGLEICH, zeilen_vergleich(namen_f))
    if tabellen:
        kopf_o = ["Variante", "Raum", "Öffnung", "Pulse", "Fehler der Spitze (Mittel)",
                  "90-%-Intervall", "wärmer (≥ 1 Stufe)", "kälter (≥ 1 Stufe)"]
        for raum in RAEUME:
            z = zeilen_oeffnung(tabellen, raum)
            if z:
                t += [f"### {raum}", "", *_tab(kopf_o, z)]
    # ---- e) Abkühlzeit und Kalibrierungen
    kal = _lade("kalibrierung").get("fits") or []
    if kal:
        t += ["## e) Abkühlzeit des Heizkörpers und Kalibrierungen", "",
              ("Das aktive Rezept je Raum, geschätzt auf allen Tagen und nur auf den Zeiten ab "
               "48 h nach einer Kalibrierung des Ventils (die Inbetriebnahme am 26.11. zählt "
               "als Kalibrierung). Wert der Maximum-Likelihood-Schätzung → Wert nach dem "
               "Nachtraining. Hinge die lange Abkühlzeit an undichten Ventilen nach dem "
               "Kalibrieren, müsste sie ohne diese Zeiten deutlich kürzer werden."), ""]
        t += _tab(["Raum", "Fassung", "Anteil der Trainingsminuten", "Heizminuten",
                   "Messungen", "tau_hk (min)", "r_h", "tau_lade (min)", "γ",
                   "Kalibrierungen im Datenbestand"], zeilen_kalibrierung(kal))
    # ---- Liste
    if len(zt):
        t += ["## Zustand je Puls", "",
              ("Temperaturen in °C. Restwärme = r_h × (Heizkörper − Luft): so viel würde die "
               "Luft noch steigen, wenn die ganze Wärme des Heizkörpers ohne Verlust bei ihr "
               "ankäme. Spitze des Vorpulses: was der Regler beim Vorpuls erwartet hatte und "
               "wann der Fühler bis zu dieser Entscheidung seine höchste Stufe erreichte."), ""]
        for raum in RAEUME:
            g = zt[zt["raum"] == raum]
            if len(g):
                t += [f"### {raum}", "", *_liste_zustand(g)]
    ziel = ordner() / "bericht_folgepulse.md"
    ziel.write_text("\n".join(t), encoding="utf-8")
    return ziel


def lauf(eng, schritte: list[str], namen: list[str] | None = None,
         raeume: list[str] | None = None, kerne: int = 4, ausgabe=print,
         weitere: list[str] | None = None) -> None:
    namen = list(namen or VARIANTEN)
    raeume = list(raeume or RAEUME_T)
    weitere = tuple(weitere or ())
    for s in schritte:
        ausgabe(f"== Schritt {s}")
        if s == "walkforward":
            walkforward(eng, namen, raeume, kerne, ausgabe, weitere)
        elif s == "werte":
            ausgabe(f"Werte: {werte(namen, raeume, kerne, ausgabe)}")
        elif s == "pulse":
            ausgabe(f"Pulse: {pulse(kerne, ausgabe, weitere)}")
        elif s == "zustand":
            ausgabe(f"Zustand: {zustand(list(RAEUME), kerne, ausgabe, weitere)}")
        elif s == "kalibrierung":
            ausgabe(f"Kalibrierung: {kalibrierung(kerne, ausgabe)}")
        elif s == "bericht":
            ausgabe(f"Bericht: {bericht()}")
        else:
            raise ValueError(f"Unbekannter Schritt: {s}")

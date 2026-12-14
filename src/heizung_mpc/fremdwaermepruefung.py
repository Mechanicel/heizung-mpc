"""Ventilkennlinie und Fremdwärme von innen prüfen (nur Labor; Regeln: PLAN.md, „Kennlinie
und Fremdwärme von innen“).

Varianten, jeweils als Zusatz zu den aktiven Rezepten („Basis“):

  Basis+K1    Ventilkennlinie mit Sättigung (1 − e^(−x/u_s)) / (1 − e^(−1/u_s)) statt u^γ
  Basis+K2    Exponent γ mit einem gemeinsamen Prior für alle Räume (gleiche Thermostate)
  Basis+W1    Tagesprofil der Fremdwärme je Raum: vier Fourier-Terme und eine konstante
              Zusatzwärme, geschätzt nur aus den Temperaturen
  Basis+W1e   wie W1, mit eigenem Profil für das Wochenende
  Basis+W2    Störzustand, der zu 0 zurückkehrt (OU-Prozess), dafür das Rauschen der Wand fest
              auf einem plausiblen Wert

Schritte (Ergebnisse unter <daten>/modell/fremdwaerme/ und <daten>/modell/walkforward/):
  walkforward   „Basis“ auf den aktuellen Stand bringen, dann jede Variante über alle Testtage
  werte         jede Variante auf allen Tagen bis heute schätzen (wie das Nachtraining): Größen
                am Rand, Abkühlzeit des Heizkörpers, stationäre Bilanz, Intervall-Faktoren
  pulse         die eigenen Pulse des Reglers mit jeder Variante nachrechnen: Modell des
                jeweiligen Testtags (trainiert nur mit den Tagen davor), Puls sekundengenau
  bericht       Vergleich gegen „Basis“ nach der Aktivierungsregel und die Tabellen dazu

Tagesprofile und der Bericht sind persönliche Daten (sie zeigen, wann regelmäßig Wärme
dazukommt): nur im Datenordner, nie im Repo.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import db
from . import heizkoerperpruefung as hp
from . import kandidaten as kd
from .aktive_modelle import lade_rezepte, trainingsende
from .bewertung import eigene_pulse as ep
from .bewertung import walkforward as wf
from .entitaeten import RAEUME
from .konfig import modell_ordner
from .modell import blueprint as bp
from .modell import raummodell as rm
from .modell.kenngroessen import abkuehlraten, verlust_bilanz
from .modell.parallel import verteile
from .modell.raumdaten import RaumDaten, lade_raumdaten, minuten
from .modell.rezept import BEGINN, GEMEINSAM, Rezept, trainiere_rezept
from .modell.schaetzung import Modell
from .regler.planer import Vorgaben, puls_minuten

V_BASIS = hp.V_BASIS
TEXT = {
    "Basis+K1": "Ventilkennlinie mit Sättigung statt u^γ",
    "Basis+K2": "γ mit gemeinsamem Prior für alle Räume",
    "Basis+K1f": "Arbeitszimmer: Kennlinie mit Sättigung, u_s fest auf dem Wert aus allen Tagen",
    "Basis+K1m": "Arbeitszimmer: Kennlinie mit Sättigung, u_s fest auf dem Median des Walk-Forward",
    "Basis+L1": "Ladezeit des Heizkörpers im Nachtraining festgehalten (Wert der Schätzung davor)",
    "Basis+V1": "Vorlauftemperatur als Zustand je Raum auf dem aktiven Rezept",
    "Basis+W1": "Tagesprofil der Fremdwärme je Raum (Fourier-Terme und konstante Zusatzwärme)",
    "Basis+W1e": "wie W1, eigenes Profil am Wochenende",
    "Basis+W2": "Störzustand mit Rückkehr zu 0 (OU), Rauschen der Wand fest",
}
VARIANTEN = tuple(TEXT)
# W2: Rauschen der Wand fest. ANNAHME: Die Wand ändert ihre Temperatur ohne erklärten Grund
# um höchstens rund 0,1 K je Stunde (0,01 K je √min entspricht 0,08 K in einer Stunde und
# 0,4 K an einem Tag).
Q_W_FEST = 0.01
# K1 mit festem `u_s` (nur die genannten Räume, die anderen wie „Basis“): Werte vom 14.12. –
# „K1f“ aus der Schätzung auf allen Tagen (enthält die Testtage, also kein unabhängiger Test),
# „K1m“ der Median der zehn Testtage des Walk-Forward (dort fast linear).
K1_FEST = {"Basis+K1f": {"AZ": 0.39}, "Basis+K1m": {"AZ": 2.46}}
# V1 auf den aktiven Rezepten: Startwerte des Vorlauf-Zustands wie beim Baustein „V1“ der
# Kandidaten (Rückkehr in 12 h, Rauschen 0,37 K/√min)
Q_VOR_START, TAU_VOR_START = 0.37, 720.0
Q_D_START, TAU_D_START = 3e-4, 240.0
ERWARTUNG_TAU_HK = (20.0, 45.0)  # min, wie in der Modelltabelle
RAUSCHEN = ("q_h", "q_a", "q_w")
HORIZONT = 120  # Minuten: so weit wird ein Puls nachgerechnet


def ordner() -> Path:
    o = modell_ordner() / "fremdwaerme"
    o.mkdir(parents=True, exist_ok=True)
    return o


def gamma_gemeinsam(basis: dict[str, Rezept]) -> float:
    """Mitte des gemeinsamen Priors für γ: geometrisches Mittel der Startwerte der aktiven
    Rezepte (die stammen aus der gemeinsamen Schätzung bis 05.12., also aus der Zeit vor allen
    Testtagen bis auf den 04. und 05.12.)."""
    logs = [math.log(r.start["gamma"]) for r in basis.values() if r.start.get("gamma", 0) > 0]
    return math.exp(sum(logs) / len(logs))


def rezepte(name: str) -> dict[str, Rezept]:
    """Die aktiven Rezepte, ergänzt um den Baustein der Variante."""
    basis = lade_rezepte()
    if name == V_BASIS:
        for r in basis.values():
            r.name = V_BASIS
        return basis
    if name not in TEXT:
        raise ValueError(f"Unbekannte Variante: {name}")
    mitte = gamma_gemeinsam(basis)
    erg = {}
    for k, r in basis.items():
        if name == "Basis+K1":
            neu = dataclasses.replace(r, zusatz=(*r.zusatz, "u_s"),
                                      start=r.start | {"u_s": 0.5, "gamma": 1.0},
                                      fest=(*r.fest, "gamma"))
        elif name in K1_FEST:
            neu = r if k not in K1_FEST[name] else dataclasses.replace(
                r, start=r.start | {"u_s": K1_FEST[name][k], "gamma": 1.0},
                fest=(*r.fest, "gamma", "u_s"))
        elif name == "Basis+L1":
            neu = dataclasses.replace(r, nachtraining_fest=(*r.nachtraining_fest, "tau_lade"))
        elif name == "Basis+V1":
            neu = dataclasses.replace(
                r, struktur=rm.struktur_name(r.struktur, vorlauf=True),
                zusatz=(*r.zusatz, "q_vor", "tau_vor"),
                start=r.start | {"q_vor": Q_VOR_START, "tau_vor": TAU_VOR_START})
        elif name == "Basis+K2":
            neu = dataclasses.replace(r, start=r.start | {"prior_gamma_gem": mitte})
        elif name in ("Basis+W1", "Basis+W1e"):
            namen = (*rm.FREMD, *(rm.FREMD_WE if name.endswith("e") else ()), "k_fest")
            neu = dataclasses.replace(r, zusatz=(*r.zusatz, *namen),
                                      start=r.start | dict.fromkeys(namen, 0.0))
        else:  # Basis+W2
            fest = ("q_d", "tau_d")
            neu = dataclasses.replace(
                r, struktur=rm.struktur_name(r.struktur, stoer="dr"),
                start=r.start | {"q_d": Q_D_START, "tau_d": TAU_D_START, "q_w": Q_W_FEST},
                fest=(*r.fest, "q_w"), nachtraining_fest=(*r.nachtraining_fest, *fest))
        erg[k] = dataclasses.replace(neu, name=name)
    return erg


def walkforward(eng, namen: list[str], kerne: int = 4, ausgabe=print) -> None:
    hp.walkforward(eng, [], kerne, ausgabe)  # „Basis“ (nur bei neuen Testtagen oder Rezepten)
    for name in namen:
        rz = rezepte(name)
        wf.walkforward(eng, list(rz), rz, kerne=kerne, ausgabe=ausgabe)


# ---------------------------------------------------------------- Werte auf allen Tagen


def am_rand(r: Rezept, werte: dict[str, float]) -> list[str]:
    """Geschätzte Größen, die an einer Grenze ihres Bereichs liegen (innerhalb von 1 %). Eine
    Größe, die null sein darf und bei null liegt, zählt nicht: Sie wird nur nicht gebraucht."""
    frei = [n for n in (*rm.STRUKTUREN[r.struktur].parameter, *r.zusatz)
            if n not in (*GEMEINSAM, *r.fest) and n in werte and not n.startswith("u0_d")]
    erg = []
    with rm.weite_grenzen(r.grenzen) if r.prior else _nichts():
        for n in dict.fromkeys(frei):
            lo, hi = rm.grenzen(n)
            log = rm.PARAMETER[rm.NAMEN.index(n)].log
            if not (hi > lo) or (log and werte[n] <= 0):
                continue
            z = rm.z_aus_wert(n, werte[n])
            if z >= 0.99 or (z <= 0.01 and (log or lo != 0.0)):
                erg.append(n)
    return erg


class _nichts:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args) -> None:
        return None


def _w_werte(k: str, name: str) -> dict:
    """Ein Raum, eine Variante: auf allen Tagen bis heute schätzen (wie das Nachtraining)."""
    d = lade_raumdaten(k)
    train = (BEGINN, trainingsende())
    r = rezepte(name)[k]
    werte, werte_ml, c = trainiere_rezept(d, r, train)
    aussen = float(np.nanmean(d.t_aussen[d.maske(*train)]))
    return {"k": k, "name": name, "struktur": r.struktur, "werte": werte, "werte_ml": werte_ml,
            "c": c, "am_rand": am_rand(r, werte), "am_rand_ml": am_rand(r, werte | werte_ml),
            "aussen_mittel": aussen,
            "bilanz": verlust_bilanz(r.struktur, werte, t_aussen=aussen),
            "protokoll": [f"  {k} {name}: am Rand {am_rand(r, werte) or 'nichts'}"]}


def werte(namen: list[str], kerne: int = 4, ausgabe=print) -> Path:
    erg = verteile(_w_werte, [(k, n) for n in (V_BASIS, *namen) for k in RAEUME], kerne, ausgabe)
    alt = lade_werte()
    for e in erg:
        alt.setdefault(e["name"], {})[e["k"]] = {x: e[x] for x in e if x not in (
            "k", "name", "protokoll")}
    ziel = ordner() / "werte.json"
    ziel.write_text(json.dumps({"stand": db.stand_zeile(), "varianten": alt}), encoding="utf-8")
    return ziel


def lade_werte() -> dict[str, dict]:
    datei = ordner() / "werte.json"
    return json.loads(datei.read_text(encoding="utf-8"))["varianten"] if datei.exists() else {}


# ---------------------------------------------------------------- eigene Pulse nachrechnen


def mit_exakten_pulsen(d: RaumDaten, pulse: pd.DataFrame, v: Vorgaben | None = None
                       ) -> RaumDaten:
    """Kopie der Raumdaten, in der die Pulse des Reglers so stehen, wie das Protokoll sie
    nennt (Zeitpunkt, befohlene Öffnung und Dauer), statt wie das Minutenraster sie zeigt –
    zur Gegenprobe. Auf die Minuten gelegt werden sie wie im Planer (`puls_minuten`)."""
    v = v or Vorgaben()
    u = d.u.copy()
    anteil = d.anteil.copy() if d.anteil is not None else (d.u > 0).astype(float)
    for p in pulse.itertuples():
        start = p.beginn.floor("min")
        s = int(d.index.searchsorted(start))
        if s >= len(u):
            continue
        versatz = (p.beginn - start).total_seconds()
        teil = puls_minuten(v, versatz, 0, int(p.dauer_s))
        # was das Raster zu diesem Puls zeigt (bis zwei Minuten nach seinem Ende), entfällt
        frei = min(s + math.ceil((versatz + p.dauer_s) / 60.0) + 2, len(u))
        u[s:frei], anteil[s:frei] = 0.0, 0.0
        ende = min(s + len(teil), len(u))
        offen = teil[:ende - s] > 0
        u[s:ende] = np.where(offen, p.oeffnung / 100.0, 0.0)
        anteil[s:ende] = np.where(offen, teil[:ende - s], 0.0)
    return dataclasses.replace(d, u=u, anteil=anteil)


def rechne_nach(d: RaumDaten, m: Modell, pulse: pd.DataFrame, alle: pd.DataFrame,
                exakt: bool = True) -> pd.DataFrame:
    """Je gewertetem Puls aus `alle` (Tabelle von `eigene_pulse.werte_alle`) die Vorhersage
    des Modells `m` ab der Minute des Pulsbeginns: höchster Wert im selben Fenster wie die
    Messung, mit dem Puls und ohne ihn (derselbe Lauf, nur dieser eine Puls fehlt). `pulse`:
    alle Pulse des Raums (frühere wirken im Zustand nach, spätere im Fenster). Mit `exakt`
    stehen die Pulse nach dem Protokoll des Reglers in den Eingängen, sonst wie im
    Minutenraster."""
    g = alle[alle["gewertet"]]
    if g.empty:
        return pd.DataFrame()
    daten = mit_exakten_pulsen(d, pulse) if exakt else d
    starts = np.array([int(d.index.searchsorted(b.floor("min"))) for b in g["beginn"]],
                      dtype=np.int64)
    hor = np.arange(1, HORIZONT + 1, dtype=np.int64)
    mit, _ = m.vorhersage(daten, starts, False, hor)
    zeilen = []
    for j, z in enumerate(g.itertuples()):
        s = int(starts[j])
        u = daten.u.copy()
        u[s:min(s + math.ceil(z.dauer_s / 60.0) + 3, len(u))] = 0.0  # nur dieser Puls fehlt
        ohne, _ = m.vorhersage(dataclasses.replace(daten, u=u), starts[j:j + 1], False, hor)
        n = int(min(max(z.fenster_min, 1), HORIZONT))
        spitze = float(np.nanmax(mit[j, :n]))
        zeilen.append({"raum": z.raum, "beginn": z.beginn, "spitze": spitze,
                       # Minuten bis zur vorhergesagten Spitze im Fenster
                       "spitze_nach_min": float(np.nanargmax(mit[j, :n]) + 1),
                       "temperatur": float(mit[j, 0]),
                       "wirkung": spitze - float(np.nanmax(ohne[0, :n]))})
    return pd.DataFrame(zeilen)


def mit_vorhersage(alle: pd.DataFrame, vorhersage: pd.DataFrame) -> pd.DataFrame:
    """Tabelle der Pulse, in der die Vorhersage des Reglers durch eine nachgerechnete ersetzt
    ist (Spitze, Fehler, Fehler in Stufen); nur die Pulse aus `vorhersage`."""
    t = alle.merge(vorhersage, on=["raum", "beginn"], suffixes=("_regler", ""))
    t["fehler"] = t["spitze"] - t["spitze_gem"]
    t["fehler_stufen"] = [round((ep.auf_raster(s) - g) / ep.STUFE)
                          for s, g in zip(t["spitze"], t["spitze_gem"], strict=True)]
    t["hub_vorh"] = t["spitze"] - t["t_start"]
    t["ueber_oben"] = False
    t["zeitfehler"] = np.nan
    return t


def _w_pulse(k: str, name: str, exakt: bool) -> dict:
    """Ein Raum, eine Variante: die eigenen Pulse mit dem Modell des jeweiligen Testtags
    nachrechnen (Werte aus dem Walk-Forward: trainiert nur mit den Tagen davor)."""
    eng = db.engine()
    pulse = ep.lade_pulse(eng)
    pulse = pulse[pulse["raum"] == k]
    datei = wf.ordner() / f"{wf._dateiname(name)}_werte.parquet"
    if pulse.empty or not datei.exists():
        return {"k": k, "name": name, "exakt": exakt, "zeilen": [], "protokoll": []}
    d = lade_raumdaten(k)
    alle = ep.werte_alle(pulse, {k: minuten(k)})
    tabelle = pd.read_parquet(datei)
    r = rezepte(name)[k]
    teile = []
    for tag, g in alle.groupby(alle["beginn"].dt.strftime("%Y-%m-%d")):
        zeile = tabelle[(tabelle["raum"] == k) & (tabelle["testtag"] == tag)]
        if zeile.empty:
            continue
        w = {n: float(v) for n, v in zeile.iloc[0].items()
             if n not in ("raum", "testtag") and pd.notna(v)}
        v = rechne_nach(d, Modell(rm.STRUKTUREN[r.struktur], w), pulse, g, exakt)
        if len(v):
            teile.append(mit_vorhersage(g, v))
    erg = pd.concat(teile, ignore_index=True) if teile else pd.DataFrame()
    if len(erg):
        erg["beginn"] = erg["beginn"].astype(str)
        erg = erg.drop(columns=[s for s in ("verlauf",) if s in erg])
    return {"k": k, "name": name, "exakt": exakt,
            "zeilen": json.loads(erg.to_json(orient="records")) if len(erg) else [],
            "protokoll": [f"  {k} {name}{'' if exakt else ' (Raster)'}: {len(erg)} Pulse"]}


V_RASTER = "Basis (Pulse wie im Minutenraster)"  # sonst: Pulse nach dem Protokoll


def pulse(namen: list[str], kerne: int = 4, ausgabe=print) -> Path:
    auftraege = [(k, n, True) for n in (V_BASIS, *namen) for k in RAEUME]
    auftraege += [(k, V_BASIS, False) for k in RAEUME]
    erg = verteile(_w_pulse, auftraege, kerne, ausgabe)
    aus: dict[str, list] = {}
    for e in erg:
        aus.setdefault(e["name"] if e["exakt"] else V_RASTER, []).extend(e["zeilen"])
    ziel = ordner() / "pulse.json"
    ziel.write_text(json.dumps({"stand": db.stand_zeile(), "varianten": aus}), encoding="utf-8")
    return ziel


def lade_pulse() -> dict[str, pd.DataFrame]:
    datei = ordner() / "pulse.json"
    if not datei.exists():
        return {}
    roh = json.loads(datei.read_text(encoding="utf-8"))["varianten"]
    return {n: pd.DataFrame(z) for n, z in roh.items() if z}


# ---------------------------------------------------------------- Bericht


def _z(v, stellen: int = 3, einheit: str = "", vz: bool = False) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    return f"{v:{'+' if vz else ''}.{stellen}f}".replace(".", ",") + einheit


def _tab(kopf: list[str], zeilen: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(kopf) + " |", "|" + "---|" * len(kopf),
            *("| " + " | ".join(z) + " |" for z in zeilen), ""]


def vergleich(name: str) -> pd.DataFrame:
    """Je Raum und gepoolt: Hauptkennzahl und Stufe 1 von „Basis“ und Variante,
    Aktivierungsregel mit den gepaarten Differenzen."""
    basis, neu, regel = kd.kennzahlen(V_BASIS), kd.kennzahlen(name), kd.regel(name)
    zeilen = []
    for k in (*RAEUME, "alle"):
        if k not in neu.index or k not in regel:
            continue
        r = regel[k]
        zeilen.append({
            "raum": k, "haupt_basis": float(basis.loc[k, "haupt"]),
            "haupt": float(neu.loc[k, "haupt"]), "stufe1_basis": float(basis.loc[k, "stufe1"]),
            "stufe1": float(neu.loc[k, "stufe1"]), "n": int(neu.loc[k, "n_ungestoert"]),
            "erfuellt": r["erfuellt"], "besser": ", ".join(r["besser"]),
            **{f: r[f] for f in r if f.endswith(("_diff", "_von", "_bis"))}})
    return pd.DataFrame(zeilen)


def _wert(w: dict, name: str, faktor: float = 1.0) -> float | None:
    return None if name not in w else float(w[name]) * faktor


def _zeilen_werte(alle: dict[str, dict], namen: list[str]) -> list[list[str]]:
    zeilen = []
    for name in namen:
        for k, e in (alle.get(name) or {}).items():
            w, ml, c = e["werte"], e["werte_ml"], e["c"]
            tau = w.get("tau_hk")
            kenn = (f"u_s {_z(w['u_s'], 2)}" if "u_s" in w else f"γ {_z(w.get('gamma'), 2)}")
            zeilen.append([
                name, k, kenn,
                " / ".join(f"{_z(ml.get(n, w.get(n)), 3)} → {_z(w.get(n), 3)}" for n in RAUSCHEN),
                ", ".join(e["am_rand"]) or "–",
                _z(tau, 0, " min") + ("" if tau is None or
                                      ERWARTUNG_TAU_HK[0] <= tau <= ERWARTUNG_TAU_HK[1]
                                      else " (außerhalb 20–45)"),
                _z((c.get("ruhig") or [None, None])[1], 2),
                _z((c.get("Änderung") or [None, None])[1], 2),
                (f"q_d {_z(w['q_d'] * 60, 3)} K/h je √min, τ_d {_z(w['tau_d'], 0)} min"
                 if "q_d" in w else "–")])
    return zeilen


def _zeilen_bilanz(alle: dict[str, dict], namen: list[str]) -> list[list[str]]:
    zeilen = []
    for name in namen:
        for k, e in (alle.get(name) or {}).items():
            b = e["bilanz"]
            v17 = bp.lade_verlust(k)[0]
            gemessen = v17 if v17 > 0 else None
            erste, spaeter = abkuehlraten(e["struktur"], e["werte"],
                                          t_aussen=e["aussen_mittel"])
            zeilen.append([
                name, k, _z(e["aussen_mittel"], 1, " °C"), _z(b["verlust"], 2),
                _z(b["steigleitung"] + b["nachbarn"], 2), _z(b["fremd"], 2), _z(b["netto"], 2),
                _z(erste, 2), _z(spaeter, 2), _z(gemessen, 2),
                _z(None if gemessen is None else erste - gemessen, 2, "", True),
                _z(None if gemessen is None else spaeter - gemessen, 2, "", True)])
    return zeilen


def _zeilen_pulse(tabellen: dict[str, pd.DataFrame], nach: str, raum: str | None) -> list:
    zeilen = []
    for name, t in tabellen.items():
        t = t if raum is None else t[t["raum"] == raum]
        if t.empty:
            continue
        for klasse, g in t.groupby(nach, sort=False):
            mittel, unten, oben = ep.mittel_mit_intervall(g["fehler"].to_numpy())
            stufen = g["fehler_stufen"].to_numpy(dtype=float)
            zeilen.append([name, raum or "alle", str(klasse), str(len(g)),
                           _z(mittel, 2, " K", True),
                           (f"{_z(unten, 2, '', True)} bis {_z(oben, 2, '', True)}"
                            if np.isfinite(unten) else "–"),
                           _z(float(g["fehler"].abs().mean()), 2, " K"),
                           _z(100 * float((stufen <= -1).mean()), 0, " %"),
                           _z(100 * float((stufen >= 1).mean()), 0, " %")])
    return zeilen


def bericht(namen: list[str] | None = None) -> Path:
    namen = [n for n in (namen or VARIANTEN) if hp._wf_vorhanden(n)]
    tage = sorted(wf.lade(V_BASIS)["testtag"].unique()) if hp._wf_vorhanden(V_BASIS) else []
    t = ["# Ventilkennlinie und Fremdwärme von innen", "", db.stand_zeile(), "",
         ("Persönliche Daten: Tagesprofile und Störzustand zeigen, wann regelmäßig Wärme "
          "dazukommt. Dieser Bericht bleibt im Datenordner."), "",
         (f"Verglichen wird gegen die aktiven Rezepte („Basis“) auf {len(tage)} Testtagen"
          + (f" ({tage[0]} bis {tage[-1]})" if tage else "") + ", je Testtag trainiert nur mit "
          "den Tagen davor. Hauptkennzahl: mittlere Abweichung nach 60 min, Starts mit "
          "Änderung, ohne gestörte Starts. „Nicht schlechter“ nach der Aktivierungsregel "
          "(alle Starts, ruhig und mit Änderung; obere 90-%-Grenze höchstens +0,02 K)."), ""]
    for name in namen:
        v = vergleich(name)
        t += [f"## {name}: {TEXT[name]}", ""]
        t += _tab(
            ["Raum", "Abweichung Basis", "Variante", "Stufe 1 Basis", "Variante", "Starts",
             "Differenz ruhig (90 %)", "Differenz mit Änderung (90 %)",
             "Differenz ungestört (90 %)", "nicht schlechter", "besser in"],
            [[z.raum, _z(z.haupt_basis, 3, " K"), _z(z.haupt, 3, " K"),
              _z(100 * z.stufe1_basis, 0, " %"), _z(100 * z.stufe1, 0, " %"), str(z.n),
              *(f"{_z(getattr(z, f'{s}_diff'), 3, vz=True)} "
                f"({_z(getattr(z, f'{s}_von'), 3, vz=True)} bis "
                f"{_z(getattr(z, f'{s}_bis'), 3, vz=True)})"
                for s in ("ruhig", "aenderung", "ungestoert")),
              "ja" if z.erfuellt else "nein", z.besser or "–"] for z in v.itertuples()])
    alle = lade_werte()
    if alle:
        reihe = [V_BASIS, *(n for n in VARIANTEN if n in alle)]
        t += ["## Größen der Modelle (alle Tage bis heute, wie das Nachtraining)", "",
              ("Rauschen: Wert der Maximum-Likelihood-Schätzung → Wert nach dem Nachtraining. "
               "Das Prozessrauschen ist eine Stellgröße des Filters, keine Wärme. Intervall-"
               "Faktoren für 60 min: 1,96 hieße, die Unsicherheit des Modells passt genau."), ""]
        t += _tab(["Variante", "Raum", "Kennlinie", "Rauschen q_h / q_a / q_w (K/√min)",
                   "am Rand", "Abkühlzeit Heizkörper", "Intervall-Faktor ruhig",
                   "mit Änderung", "Störzustand"], _zeilen_werte(alle, reihe))
        t += ["## Stationäre Bilanz bei 17 °C innen", "",
              ("Alle Werte in K/h, bei der mittleren Außentemperatur der Trainingstage und "
               "laufender Hausheizung. „Verlust“ ist, was das Modell nach außen verliert; "
               "„netto“ zieht Steigleitung, Nachbarn und Fremdwärme ab: so viel muss der "
               "Heizkörper im Gleichgewicht nachliefern. Am Fühler sieht man das nicht, weil "
               "die Wände mit abkühlen und bremsen. Vergleichbar mit Messungen ist die "
               "„Abkühlrate am Fühler“: Raum bei 17 °C gehalten, dann kein Heizen – Mittel "
               "der ersten Stunde und der zweiten bis vierten. „Gemessen“ ist die "
               "Verlustkurve des Blueprints bei 17 °C (tagsüber, aus den Abkühlphasen gelernt; "
               "nur wo sie in der privaten Konfiguration steht)."), ""]
        t += _tab(["Variante", "Raum", "außen (Mittel)", "Verlust", "Steigleitung und Nachbarn",
                   "Fremdwärme", "netto", "Abkühlrate am Fühler, 1. Stunde", "2. bis 4. Stunde",
                   "gemessen", "1. Stunde − gemessen", "2. bis 4. Stunde − gemessen"],
                  _zeilen_bilanz(alle, reihe))
        profile = [[n, k, *(_z(60 * e["werte"].get(x, 0.0), 2, "", True)
                            for x in (*rm.FREMD, "k_fest"))]
                   for n in reihe for k, e in (alle.get(n) or {}).items()
                   if rm.FREMD[0] in e["werte"]]
        if profile:
            t += ["## Tagesprofil der Fremdwärme (K/h)", "",
                  "Amplituden der vier Fourier-Terme und die konstante Zusatzwärme.", ""]
            t += _tab(["Variante", "Raum", "cos 24 h", "sin 24 h", "cos 12 h", "sin 12 h",
                       "konstant"], profile)
    tabellen = lade_pulse()
    if tabellen:
        tabellen = {n: tabellen[n] for n in (V_RASTER, V_BASIS, *VARIANTEN) if n in tabellen}
        kopf = ["Variante", "Raum", "Klasse", "Pulse", "Fehler der Spitze (Mittel)",
                "90-%-Intervall", "mittlerer Betrag", "wärmer (≥ 1 Stufe)", "kälter (≥ 1 Stufe)"]
        t += ["## Eigene Pulse nachgerechnet", "",
              ("Je Puls das Modell seines Tages (trainiert nur mit den Tagen davor), Vorhersage "
               "ab der Minute des Pulsbeginns, Fenster wie bei der Messung. Fehler = Vorhersage "
               "minus Messung; negativ: Der Raum wurde wärmer als vorhergesagt. Anders als im "
               "Protokoll des Reglers kennt die Nachrechnung auch spätere Pulse im Fenster. "
               f"„{V_RASTER}“ rechnet mit den Pulsen, wie das Minutenraster sie zeigt (mit "
               "Öffnungsanteil sekundengenau aus den Meldungen, davor auf ganze Minuten "
               "gerundet), alle anderen mit Zeitpunkt, Öffnung und Dauer aus dem Protokoll des "
               "Reglers."), "",
              "### Nach Öffnung, alle Räume", "",
              *_tab(kopf, _zeilen_pulse(tabellen, "oeffnung_klasse", None)),
              "### Nach Lage zum Soll, alle Räume", "",
              *_tab(kopf, _zeilen_pulse(tabellen, "lage", None)),
              "### Wohnzimmer nach Öffnung", "",
              *_tab(kopf, _zeilen_pulse(tabellen, "oeffnung_klasse", "WZ"))]
    ziel = ordner() / "bericht_fremdwaerme.md"
    ziel.write_text("\n".join(t), encoding="utf-8")
    return ziel


def lauf(eng, schritte: list[str], namen: list[str] | None = None, kerne: int = 4,
         ausgabe=print) -> None:
    namen = list(namen or VARIANTEN)
    for s in schritte:
        ausgabe(f"== Schritt {s}")
        if s == "walkforward":
            walkforward(eng, namen, kerne, ausgabe)
        elif s == "werte":
            ausgabe(f"Werte: {werte(namen, kerne, ausgabe)}")
        elif s == "pulse":
            ausgabe(f"Pulse: {pulse([n for n in namen if hp._wf_vorhanden(n)], kerne, ausgabe)}")
        elif s == "bericht":
            ausgabe(f"Bericht: {bericht()}")
        else:
            raise ValueError(f"Unbekannter Schritt: {s}")

"""Probe des Planers auf den bisherigen Tagen, im geschlossenen Kreis und ohne Home Assistant.

Die Strecke ist das aktive Modell selbst (ohne Prozessrauschen), mit den echten Eingängen der
Tage (Außentemperatur, Sonne, Fenster, Soll aus dem Verlauf des Thermostats). Der Fühler
meldet wie der echte (0,2-K-Raster, nur bei Änderung); der Planer sieht nur diese Meldungen.
Ab dem Beginn der Probe stellt allein der Planer das Ventil. Daneben stehen die Zahlen des
heutigen Reglers aus denselben Tagen.

Das ist eine Probe des Planers, kein Vergleich der Regelgüte: Die Strecke stimmt hier
genau mit dem Modell überein, in der Wohnung nicht.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd

from ..bewertung.bewerten import aktives_modell
from ..bewertung.obergrenze import mit_rauschen
from ..entitaeten import RAEUME
from ..konfig import modell_ordner
from ..modell import diagnose as dg
from ..modell.parallel import verteile
from ..modell.raumdaten import RaumDaten, lade_raumdaten
from .planer import Vorgaben, plane, puls_profil, untergrenze

VORLAUF = pd.Timedelta(hours=24)


def soll_verlauf(d: RaumDaten) -> np.ndarray:
    """Soll je Minute aus dem Verlauf des Thermostats (bei „aus“ das Soll davor)."""
    df = d.df
    aus = df["thermostat_aus"].fillna(False).astype(bool)
    return df["soll"].where(~aus).ffill().bfill().to_numpy(dtype=float)


def _strecke(d: RaumDaten, m_ohne, u: np.ndarray) -> RaumDaten:
    """Verlauf, den das Modell mit dieser Ventilstellung erzeugt, als Fühlermeldungen."""
    df = d.df.assign(heizt=pd.array(u > 0, dtype="boolean"), ventil=u * 100.0)
    return dg.simulierte_daten(dataclasses.replace(d, u=u, df=df), m_ohne, 0)


def probe_raum(d: RaumDaten, m, c: dict, von: pd.Timestamp, bis: pd.Timestamp,
               v: Vorgaben | None = None) -> dict:
    """Planer im geschlossenen Kreis für einen Raum zwischen `von` und `bis`."""
    v = v or Vorgaben()
    d = d.ausschnitt(von - VORLAUF, bis)
    soll = soll_verlauf(d)
    i0 = int(d.index.searchsorted(von))
    u = d.u.copy()
    u[i0:] = 0.0
    m_ohne = mit_rauschen(m, 0.0)
    sim = _strecke(d, m_ohne, u)
    pulse, gruende = [], {}
    gesperrt_bis = i0
    a_arr = m.a_verlauf(d)
    for i in range(i0, len(d.u) - 2):
        if i < gesperrt_bis:
            continue
        bisher = sim.ausschnitt(d.index[0], d.index[i] + pd.Timedelta(minutes=1))
        e = plane(bisher, m, c, float(soll[i]), v)
        if e.art != "puls":
            gruende[e.grund] = gruende.get(e.grund, 0) + 1
            continue
        profil = puls_profil(e.oeffnung / 100.0, e.dauer_s, untergrenze(bisher, m, v)[1])
        ende = min(i + 1 + len(profil), len(u))
        u[i + 1:ende] = profil[:ende - i - 1]
        sim = _strecke(d, m_ohne, u)
        gesperrt_bis = i + max(e.spitze_min, 1)
        pulse.append({"zeit": d.index[i], "tag": str(d.index[i].date()),
                      "oeffnung": e.oeffnung, "dauer_s": e.dauer_s, "soll": e.soll,
                      "temperatur": e.temperatur, "spitze": e.spitze,
                      "spitze_min": e.spitze_min, "oben": e.oben, "grund": e.grund,
                      "pause": bool(a_arr[i] < v.pause_a)})
    t = slice(i0, len(d.u))
    offen = d.fenster_offen()[t] | sim.lueften_erkannt()[0][t]
    return {"raum": d.kuerzel, "pulse": pulse, "gruende": gruende,
            "modell": _kennzahlen(sim.fuehler[t], soll[t], u[t], offen, a_arr[t], v),
            "heute": _kennzahlen(d.fuehler[t], soll[t], d.u[t], offen, a_arr[t], v),
            "tage": (len(d.u) - i0) / 1440.0}


def _kennzahlen(fuehler: np.ndarray, soll: np.ndarray, u: np.ndarray, offen: np.ndarray,
                a: np.ndarray, v: Vorgaben) -> dict:
    """Kennzahlen eines Verlaufs: Heizphasen, Motorbewegungen, Lage zum Soll (ohne Lüften
    und Nachtpause)."""
    f = pd.Series(fuehler).ffill().to_numpy()
    gilt = ~offen & (a >= v.pause_a) & np.isfinite(f) & np.isfinite(soll)
    an = u > 0
    beginne = int((an & ~np.r_[False, an[:-1]]).sum())
    bewegungen = int((np.abs(np.diff(u)) > 0.005).sum())
    abw = f - soll
    return {"heizphasen": beginne, "bewegungen": bewegungen,
            "heizminuten": int(an.sum()),
            "groesste_oeffnung": float(u.max() * 100) if len(u) else 0.0,
            "ueber_max": float(np.nanmax(abw[gilt])) if gilt.any() else float("nan"),
            "ueber_02_anteil": float((abw[gilt] > 0.2).mean()) if gilt.any() else float("nan"),
            "unter_04_anteil": float((abw[gilt] < -0.4).mean()) if gilt.any() else float("nan"),
            "abweichung": float(np.abs(abw[gilt]).mean()) if gilt.any() else float("nan")}


def _w_raum(k: str, von_iso: str, bis_iso: str) -> dict:
    from .. import db

    eng = db.engine()
    m, c, modell_id = aktives_modell(eng, k)
    erg = probe_raum(lade_raumdaten(k, eng=eng), m, c, pd.Timestamp(von_iso),
                     pd.Timestamp(bis_iso))
    for p in erg["pulse"]:
        p["zeit"] = str(p["zeit"])
    kurz = erg["modell"]
    return erg | {"k": k, "modell_id": modell_id, "struktur": m.struktur.name, "protokoll": [
        (f"  {k}: {len(erg['pulse'])} Pulse in {erg['tage']:.1f} Tagen, größte Öffnung "
        f"{kurz['groesste_oeffnung']:.0f} %, höchstens {kurz['ueber_max']:+.2f} K zum Soll")]}


def _z(v, stellen: int = 2, einheit: str = "") -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    return f"{v:.{stellen}f}".replace(".", ",") + einheit


def bericht(ergebnisse: list[dict], von: pd.Timestamp, bis: pd.Timestamp) -> Path:
    v = Vorgaben()
    t = ["# Probe des Planers auf den bisherigen Tagen", "",
         (f"Zeitraum {von:%d.%m. %H:%M} bis {bis:%d.%m. %H:%M}. Strecke = aktives Modell ohne "
          "Rauschen, echte Eingänge und echtes Soll; der Planer sieht nur die Fühlermeldungen "
          "(0,2-K-Raster). „heute“: der heutige Regler in denselben Tagen (gemessen). Lage zum "
          "Soll ohne Zeiten mit Lüften und ohne die Nachtpause der Hausheizung. Kein Vergleich "
          "der Regelgüte: Im Modell stimmt die Strecke genau, in der Wohnung nicht."), ""]
    kopf = ["Raum", "Modell", "", "Heizphasen je Tag", "Motorbewegungen je Tag",
            "Heizminuten je Tag", "größte Öffnung", "höchster Wert über Soll",
            "Zeit über Soll + 0,2", "Zeit unter Soll − 0,4", "mittlere Abweichung"]
    zeilen = []
    for e in ergebnisse:
        for name, k in (("Planer (Modellwelt)", e["modell"]), ("heute (gemessen)", e["heute"])):
            zeilen.append([e["k"], e["struktur"], name, _z(k["heizphasen"] / e["tage"], 1),
                           _z(k["bewegungen"] / e["tage"], 1),
                           _z(k["heizminuten"] / e["tage"], 0),
                           _z(k["groesste_oeffnung"], 0, " %"), _z(k["ueber_max"], 2, " K"),
                           _z(100 * k["ueber_02_anteil"], 1, " %"),
                           _z(100 * k["unter_04_anteil"], 1, " %"), _z(k["abweichung"], 2, " K")])
    t += ["| " + " | ".join(kopf) + " |", "|" + "---|" * len(kopf),
          *("| " + " | ".join(z) + " |" for z in zeilen), ""]
    t += ["## Pulse des Planers", ""]
    kopf = ["Raum", "Pulse", "Öffnung (kleinste / Median / größte)",
            "Dauer in s (kürzeste / Median / längste)", "über 50 % Öffnung", "länger als 15 min",
            "in der Nachtpause", "Spitze minus Soll (Median)", "obere Grenze minus Soll (größte)"]
    zeilen = []
    for e in ergebnisse:
        p = pd.DataFrame(e["pulse"])
        if p.empty:
            zeilen.append([e["k"], "0", *["–"] * 7])
            continue
        zeilen.append([e["k"], str(len(p)),
                       (f"{p['oeffnung'].min():.0f} / {p['oeffnung'].median():.0f} / "
                       f"{p['oeffnung'].max():.0f} %"),
                       (f"{p['dauer_s'].min():.0f} / {p['dauer_s'].median():.0f} / "
                       f"{p['dauer_s'].max():.0f}"),
                       str(int((p["oeffnung"] > 50).sum())), str(int((p["dauer_s"] > 900).sum())),
                       str(int(p["pause"].sum())),
                       _z(float((p["spitze"] - p["soll"]).median()), 2, " K"),
                       _z(float((p["oben"] - p["soll"]).max()), 2, " K")])
    t += ["| " + " | ".join(kopf) + " |", "|" + "---|" * len(kopf),
          *("| " + " | ".join(z) + " |" for z in zeilen), ""]
    t += ["## Warum nicht geheizt wurde (Minuten je Grund)", ""]
    for e in ergebnisse:
        t.append(f"- **{e['k']}:** " + ", ".join(
            f"{g} {n}" for g, n in sorted(e["gruende"].items(), key=lambda x: -x[1])))
    t += ["", (f"Vorgaben: Ziel Soll − {_z(v.ziel_unter_soll, 1)} K, obere Grenze Soll + "
               f"{_z(v.grenze_ueber_soll, 1)} K, Öffnung ab {v.oeffnung_min:.0%} und Totbereich + "
               f"{v.abstand:.0%} (nach Kalibrierung + {v.abstand_frisch:.0%}), Dauer "
               f"{v.dauer_min_s} bis {v.dauer_max_s} s in {v.dauer_schritt_s}-s-Schritten."), ""]
    ziel = modell_ordner() / "regler"
    ziel.mkdir(parents=True, exist_ok=True)
    (ziel / "probe.md").write_text("\n".join(t) + "\n", encoding="utf-8")
    pd.DataFrame([{"raum": e["k"], **p} for e in ergebnisse for p in e["pulse"]]).to_parquet(
        ziel / "probe_pulse.parquet")
    return ziel / "probe.md"


def rechne(eng, tage: int = 3, kerne: int = 4, ausgabe=print) -> Path:
    ende = lade_raumdaten("WZ", eng=eng).index[-1].floor("min")
    von = (ende - pd.Timedelta(days=tage)).floor("D")
    ausgabe(f"Probe des Planers: {von:%d.%m.} bis {ende:%d.%m. %H:%M}, {len(RAEUME)} Räume")
    erg = verteile(_w_raum, [(k, von.isoformat(), ende.isoformat()) for k in RAEUME], kerne,
                   ausgabe)
    return bericht(erg, von, ende)

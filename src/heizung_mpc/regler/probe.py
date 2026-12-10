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
from .planer import Vorgaben, plane, puls_minuten

VORLAUF = pd.Timedelta(hours=24)
AUFHEIZEN_UNTER = 0.5  # K unter Soll beim Planen: Der Puls zählt als Aufheizen, sonst Halten
SPRUNG_MIN = 90  # so lange nach einem Soll-Sprung nach oben zählt ein Puls als Aufheizen


def soll_verlauf(d: RaumDaten) -> np.ndarray:
    """Soll je Minute aus dem Verlauf des Thermostats (bei „aus“ das Soll davor)."""
    df = d.df
    aus = df["thermostat_aus"].fillna(False).astype(bool)
    return df["soll"].where(~aus).ffill().bfill().to_numpy(dtype=float)


def _strecke(d: RaumDaten, m_ohne, u: np.ndarray, anteil: np.ndarray) -> RaumDaten:
    """Verlauf, den das Modell mit dieser Ventilstellung (Öffnung und Öffnungsanteil je
    Minute) erzeugt, als Fühlermeldungen."""
    # in der Modellwelt gibt es keine Lecks, Ausfälle oder Kochzeiten: alle Meldungen zählen
    df = d.df.assign(heizt=pd.array(u > 0, dtype="boolean"), ventil=u * 100.0,
                     ausschluss=False, lueften_vermutet=False, kochen=False)
    return dg.simulierte_daten(
        dataclasses.replace(d, u=u, anteil=anteil, df=df, fit_ok=np.ones(len(u), dtype=bool)),
        m_ohne, 0)


def probe_raum(d: RaumDaten, m, c: dict, von: pd.Timestamp, bis: pd.Timestamp,
               v: Vorgaben | None = None) -> dict:
    """Planer im geschlossenen Kreis für einen Raum zwischen `von` und `bis`."""
    v = v or Vorgaben()
    d = d.ausschnitt(von - VORLAUF, bis)
    soll = soll_verlauf(d)
    sprung = np.zeros(len(soll), dtype=bool)
    for i in np.flatnonzero(np.diff(soll) > 0.05) + 1:
        sprung[i:i + SPRUNG_MIN] = True
    i0 = int(d.index.searchsorted(von))
    u = d.u.copy()
    anteil = d.anteil.copy() if d.anteil is not None else (d.u > 0).astype(float)
    u[i0:], anteil[i0:] = 0.0, 0.0
    m_ohne = mit_rauschen(m, 0.0)
    sim = _strecke(d, m_ohne, u, anteil)
    pulse, gruende, zeiten, ram = [], {}, [], []
    gesperrt_bis = i0
    a_arr = m.a_verlauf(d)
    for i in range(i0, len(d.u) - 2):
        if i < gesperrt_bis:
            continue
        bisher = sim.ausschnitt(d.index[0], d.index[i] + pd.Timedelta(minutes=1))
        e = plane(bisher, m, c, float(soll[i]), v)
        zeiten.append(e.rechenzeit_ms)
        ram.append(e.ram_mb)
        if e.art != "puls":
            grund = "Puls später geplant" if e.grund.startswith("Puls in") else e.grund
            gruende[grund] = gruende.get(grund, 0) + 1
            continue
        # der Puls steht in der Strecke genau so, wie der Planer ihn gerechnet hat: ausgelöst
        # mit der nächsten vollen Minute, angebrochene Minuten mit ihrem Anteil
        teil = puls_minuten(v, 60.0, 0, e.dauer_s)
        ende = min(i + len(teil), len(u))
        offen = teil[:ende - i] > 0
        u[i:ende] = np.where(offen, e.oeffnung / 100.0, u[i:ende])
        anteil[i:ende] = np.where(offen, teil[:ende - i], anteil[i:ende])
        sim = _strecke(d, m_ohne, u, anteil)
        gesperrt_bis = i + max(e.spitze_min, 1)
        aufheizen = bool(sprung[i] or e.temperatur <= e.soll - AUFHEIZEN_UNTER)
        pulse.append({"zeit": d.index[i], "tag": str(d.index[i].date()),
                      "oeffnung": e.oeffnung, "dauer_s": e.dauer_s, "soll": e.soll,
                      "temperatur": e.temperatur, "spitze": e.spitze,
                      "spitze_min": e.spitze_min, "oben": e.oben, "grund": e.grund,
                      "art": "Aufheizen" if aufheizen else "Halten",
                      "pause": bool(a_arr[i] < v.pause_a)})
    t = slice(i0, len(d.u))
    offen = d.fenster_offen()[t] | sim.lueften_erkannt()[0][t]
    zeiten_a = np.array(zeiten, dtype=float)
    return {"raum": d.kuerzel, "pulse": pulse, "gruende": gruende,
            "modell": _kennzahlen(sim.fuehler[t], soll[t], u[t], offen, a_arr[t], v),
            "heute": _kennzahlen(d.fuehler[t], soll[t], d.u[t], offen, a_arr[t], v),
            "tage": (len(d.u) - i0) / 1440.0,
            "rechnen": {"entscheidungen": len(zeiten),
                        "median_ms": float(np.median(zeiten_a)) if len(zeiten_a) else None,
                        "p95_ms": float(np.quantile(zeiten_a, 0.95)) if len(zeiten_a) else None,
                        "max_ms": float(zeiten_a.max()) if len(zeiten_a) else None,
                        "ram_mb": float(np.nanmax(ram)) if np.isfinite(ram).any() else None}}


def _kennzahlen(fuehler: np.ndarray, soll: np.ndarray, u: np.ndarray, offen: np.ndarray,
                a: np.ndarray, v: Vorgaben) -> dict:
    """Kennzahlen eines Verlaufs: Heizphasen, Motorbewegungen, Stufenwechsel des Fühlers,
    Lage zum Soll (ohne Lüften und Nachtpause)."""
    f = pd.Series(fuehler).ffill().to_numpy()
    gilt = ~offen & (a >= v.pause_a) & np.isfinite(f) & np.isfinite(soll)
    an = u > 0
    beginne = int((an & ~np.r_[False, an[:-1]]).sum())
    bewegungen = int((np.abs(np.diff(u)) > 0.005).sum())
    abw = f - soll
    # Lage zum Soll nur, wo das Soll seit 3 h unverändert ist (nach einer Absenkung liegt der
    # Raum ohne Zutun darüber, nach einer Anhebung darunter); Überschwingen nur nach Heizen
    stabil = gilt & (pd.Series(soll).rolling(180, min_periods=1).std().fillna(0.0)
                     .to_numpy() < 1e-6)
    geheizt = pd.Series(an.astype(float)).rolling(90, min_periods=1).max().to_numpy() > 0
    wechsel = np.r_[False, np.abs(np.diff(f)) > 0.05] & gilt
    # „Halten“: Soll seit 90 min unverändert und der Fühler höchstens 0,4 K daneben
    ruhig = gilt & (np.abs(abw) <= 0.4 + 1e-9) & (pd.Series(soll).rolling(
        90, min_periods=1).std().fillna(0.0).to_numpy() < 1e-6)
    return {"heizphasen": beginne, "bewegungen": bewegungen,
            "heizminuten": int(an.sum()),
            "groesste_oeffnung": float(u.max() * 100) if len(u) else 0.0,
            "stufenwechsel": int(wechsel.sum()),
            "stufenwechsel_halten_je_h": (float((wechsel & ruhig).sum() / ruhig.sum() * 60)
                                          if ruhig.any() else float("nan")),
            "auf_soll_anteil": float((np.abs(abw[ruhig]) < 0.05).mean()) if ruhig.any()
            else float("nan"),
            "ueber_max": (float(np.nanmax(abw[stabil & geheizt]))
                          if (stabil & geheizt).any() else float("nan")),
            "ueber_02_anteil": (float((abw[stabil] > 0.2).mean()) if stabil.any()
                                else float("nan")),
            "unter_04_anteil": (float((abw[stabil] < -0.4).mean()) if stabil.any()
                                else float("nan")),
            "abweichung": float(np.abs(abw[stabil]).mean()) if stabil.any() else float("nan")}


def _vorgaben(ziel_unter_soll: float | None, gewicht_oeffnung: float | None,
              eigene: dict | None = None) -> Vorgaben:
    """Vorgaben einer Vergleichsprobe: nur die genannten Werte weichen vom Standard ab
    (`eigene`: weitere Felder von `Vorgaben`, z. B. folge_sperre_min oder abstand)."""
    werte = {n: w for n, w in (("ziel_unter_soll", ziel_unter_soll),
                               ("gewicht_oeffnung", gewicht_oeffnung)) if w is not None}
    return Vorgaben(**werte, **(eigene or {}))


def _w_raum(k: str, von_iso: str, bis_iso: str, ziel_unter_soll: float | None = None,
            gewicht_oeffnung: float | None = None, eigene: dict | None = None) -> dict:
    from .. import db

    eng = db.engine()
    m, c, modell_id = aktives_modell(eng, k)
    v = _vorgaben(ziel_unter_soll, gewicht_oeffnung, eigene)
    erg = probe_raum(lade_raumdaten(k, eng=eng), m, c, pd.Timestamp(von_iso),
                     pd.Timestamp(bis_iso), v)
    for p in erg["pulse"]:
        p["zeit"] = str(p["zeit"])
    kurz, r = erg["modell"], erg["rechnen"]
    return erg | {"k": k, "modell_id": modell_id, "struktur": m.struktur.name, "protokoll": [
        (f"  {k}: {len(erg['pulse'])} Pulse in {erg['tage']:.1f} Tagen, größte Öffnung "
        f"{kurz['groesste_oeffnung']:.0f} %, höchstens {kurz['ueber_max']:+.2f} K zum Soll; "
        f"Rechenzeit je Entscheidung Median {r['median_ms']:.0f} ms, größte {r['max_ms']:.0f} ms")]}


def _z(v, stellen: int = 2, einheit: str = "") -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    return f"{v:.{stellen}f}".replace(".", ",") + einheit


def _tab(kopf: list[str], zeilen: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(kopf) + " |", "|" + "---|" * len(kopf),
            *("| " + " | ".join(z) + " |" for z in zeilen), ""]


def bericht(ergebnisse: list[dict], von: pd.Timestamp, bis: pd.Timestamp,
            ziel_unter_soll: float | None = None, gewicht_oeffnung: float | None = None,
            eigene: dict | None = None) -> Path:
    v = _vorgaben(ziel_unter_soll, gewicht_oeffnung, eigene)
    datei = "probe" + ("" if ziel_unter_soll is None else f"_ziel_{ziel_unter_soll:.1f}") + (
        "" if gewicht_oeffnung is None else f"_oeffnung_{gewicht_oeffnung:g}") + "".join(
        f"_{n}_{w:g}" for n, w in sorted((eigene or {}).items()))
    t = ["# Probe des Planers auf den bisherigen Tagen", "",
         (f"Zeitraum {von:%d.%m. %H:%M} bis {bis:%d.%m. %H:%M}. Strecke = aktives Modell ohne "
          "Rauschen, echte Eingänge und echtes Soll; der Planer sieht nur die Fühlermeldungen "
          "(0,2-K-Raster). „heute“: der heutige Regler in denselben Tagen (gemessen). Lage zum "
          "Soll und Stufenwechsel ohne Zeiten mit Lüften und ohne die Nachtpause der "
          "Hausheizung; die Lage zum Soll (letzte vier Spalten) nur, wo das Soll seit 3 h "
          "unverändert ist. „Halten“: Soll seit 90 min unverändert und Fühler höchstens 0,4 K "
          "daneben. Kein Vergleich der Regelgüte: Im Modell stimmt die Strecke genau, in der "
          "Wohnung nicht."), "",
         (f"**Vorgaben und Gewichte:** Ziel Soll − {_z(v.ziel_unter_soll, 1)} K; harte obere "
          f"Grenze Soll + {_z(v.grenze_ueber_soll, 1)} K (oberes Ende des mittleren "
          "80-%-Bereichs). Kosten je Minute: quadrierte Abweichung vom Ziel, über dem Ziel "
          f"× {_z(v.gewicht_ueber, 0)} („lieber etwas drunter“). Strafe je Puls (zwei "
          f"Ventilbewegungen): {_z(v.strafe_puls, 2)} K²·min – so viel wie 0,05 K Abweichung "
          "über 8 min; klein genug, dass der ruhige Raum Vorrang hat, groß genug, dass sich "
          "Kleinstpulse nicht lohnen. Verglichen werden die mittleren Kosten je Minute über "
          "den Zyklus eines Pulses (bis die Vorhersage wieder am Ziel ist). Öffnung ab "
          f"{v.oeffnung_min:.0%} und Totbereich + {v.abstand:.0%} (nach einer Kalibrierung + "
          f"{v.abstand_frisch:.0%}), Dauer {v.dauer_min_s} bis {v.dauer_max_s} s in "
          f"{v.dauer_schritt_s}-s-Schritten, Beginn jetzt oder bis {v.start_max_min} min "
          f"später. Öffnungskosten: bis {v.oeffnung_frei:.0%} keine, darüber quadratisch bis "
          f"100 %, dort {_z(v.gewicht_oeffnung, 2)} K²·min je Minute offen. Folgepuls-Sperre: "
          + (f"{_z(v.folge_sperre_min, 0)} min nach einem Puls kein neuer, solange der Fühler "
             "mindestens das Soll meldet" if v.folge_sperre_min > 0 else "aus")
          + ". Angebrochene Minuten zählen mit ihrem Anteil am Durchfluss."), ""]
    kopf = ["Raum", "Modell", "", "Heizphasen je Tag", "Ventilbewegungen je Tag",
            "Heizminuten je Tag", "größte Öffnung", "Stufenwechsel des Fühlers je Tag",
            "Stufenwechsel je Stunde beim Halten", "Zeit genau auf Soll beim Halten",
            "höchster Wert über Soll nach Heizen", "Zeit über Soll + 0,2",
            "Zeit unter Soll − 0,4", "mittlere Abweichung vom Soll"]
    zeilen = []
    for e in ergebnisse:
        for name, k in (("Planer (Modellwelt)", e["modell"]), ("heute (gemessen)", e["heute"])):
            zeilen.append([e["k"], e["struktur"], name, _z(k["heizphasen"] / e["tage"], 1),
                           _z(k["bewegungen"] / e["tage"], 1),
                           _z(k["heizminuten"] / e["tage"], 0),
                           _z(k["groesste_oeffnung"], 0, " %"),
                           _z(k["stufenwechsel"] / e["tage"], 1),
                           _z(k["stufenwechsel_halten_je_h"], 2),
                           _z(100 * k["auf_soll_anteil"], 0, " %"), _z(k["ueber_max"], 2, " K"),
                           _z(100 * k["ueber_02_anteil"], 1, " %"),
                           _z(100 * k["unter_04_anteil"], 1, " %"), _z(k["abweichung"], 2, " K")])
    t += _tab(kopf, zeilen)
    t += ["## Pulse des Planers: Halten und Aufheizen", "",
          (f"Aufheizen: Der Raum lag beim Planen mindestens {_z(AUFHEIZEN_UNTER, 1)} K unter "
           f"Soll oder das Soll war in den {SPRUNG_MIN} min davor gestiegen; sonst Halten. "
           "Abstand: Zeit zwischen zwei Haltepulsen (bis 3 h)."), ""]
    kopf = ["Raum", "Art", "Pulse je Tag", "Abstand (Median, min)",
            "Öffnung (kleinste / Median / größte)", "Pulse über 50 %",
            "Dauer in s (kürzeste / Median / längste)",
            "in der Nachtpause", "Spitze minus Soll (Median)", "obere Grenze minus Soll (größte)"]
    zeilen = []
    for e in ergebnisse:
        alle = pd.DataFrame(e["pulse"])
        for art in ("Halten", "Aufheizen"):
            p = alle[alle["art"] == art] if len(alle) else alle
            if p.empty:
                zeilen.append([e["k"], art, "0", *["–"] * 7])
                continue
            abstand = pd.to_datetime(p["zeit"]).diff().dt.total_seconds() / 60
            abstand = abstand[(abstand > 0) & (abstand <= 180)]
            zeilen.append([e["k"], art, _z(len(p) / e["tage"], 1),
                           _z(float(abstand.median()), 0) if len(abstand) else "–",
                           (f"{p['oeffnung'].min():.0f} / {p['oeffnung'].median():.0f} / "
                            f"{p['oeffnung'].max():.0f} %"),
                           _z(100 * float((p["oeffnung"] > 50).mean()), 0, " %"),
                           (f"{p['dauer_s'].min():.0f} / {p['dauer_s'].median():.0f} / "
                            f"{p['dauer_s'].max():.0f}"),
                           str(int(p["pause"].sum())),
                           _z(float((p["spitze"] - p["soll"]).median()), 2, " K"),
                           _z(float((p["oben"] - p["soll"]).max()), 2, " K")])
    t += _tab(kopf, zeilen)
    t += ["## Rechenzeit des Planers", "",
          ("Je Entscheidung eines Raums (Filter über 36 h und alle Pläne im übersetzten Kern), "
           "gemessen in dieser Probe bei niedriger Priorität und vier Räumen gleichzeitig."), ""]
    t += _tab(["Raum", "Entscheidungen", "Median", "95 %", "größte", "Arbeitsspeicher"],
              [[e["k"], str(e["rechnen"]["entscheidungen"]), _z(e["rechnen"]["median_ms"], 0, " ms"),
                _z(e["rechnen"]["p95_ms"], 0, " ms"), _z(e["rechnen"]["max_ms"], 0, " ms"),
                _z(e["rechnen"]["ram_mb"], 0, " MB")] for e in ergebnisse])
    t += ["## Warum nicht geheizt wurde (Minuten je Grund)", ""]
    for e in ergebnisse:
        t.append(f"- **{e['k']}:** " + ", ".join(
            f"{g} {n}" for g, n in sorted(e["gruende"].items(), key=lambda x: -x[1])))
    t.append("")
    ziel = modell_ordner() / "regler"
    ziel.mkdir(parents=True, exist_ok=True)
    (ziel / f"{datei}.md").write_text("\n".join(t) + "\n", encoding="utf-8")
    pd.DataFrame([{"raum": e["k"], **p} for e in ergebnisse for p in e["pulse"]]).to_parquet(
        ziel / f"{datei}_pulse.parquet")
    return ziel / f"{datei}.md"


def rechne(eng, tage: int = 3, kerne: int = 4, ausgabe=print,
           ziel_unter_soll: float | None = None, gewicht_oeffnung: float | None = None,
           eigene: dict | None = None) -> Path:
    ende = lade_raumdaten("WZ", eng=eng).index[-1].floor("min")
    von = (ende - pd.Timedelta(days=tage)).floor("D")
    ausgabe(f"Probe des Planers: {von:%d.%m.} bis {ende:%d.%m. %H:%M}, {len(RAEUME)} Räume")
    erg = verteile(_w_raum, [(k, von.isoformat(), ende.isoformat(), ziel_unter_soll,
                              gewicht_oeffnung, eigene) for k in RAEUME], kerne, ausgabe)
    return bericht(erg, von, ende, ziel_unter_soll, gewicht_oeffnung, eigene)

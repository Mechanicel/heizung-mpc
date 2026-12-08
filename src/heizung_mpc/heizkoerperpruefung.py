"""Heizkörper-Priors nach Größe und ihre Bewertung (nur Labor; Regeln: PLAN.md,
„Heizkörper-Priors und Störgrößen-Zustand“).

Varianten:
  Basis 2   Strukturen der aktiven Rezepte, neues Hausheizprofil, MAP mit den Gebäude-Priors,
            Nachtraining auf 30/60 min (Referenz)
  B1        Basis 2 + Heizkörper-Prior nach Größe, gemeinsame Abkühlzeit mit schmaler
            Abweichung je Raum, Totbereich in WZ und AZ
  B2        wie B1, Abkühlzeit je Raum mit dem Prior 20–60 min
  … ohne Totbereich   die bessere der beiden ohne Totbereich (nur zum Zuordnen)

Schritte je Variante (Ergebnisse unter <daten>/modell/heizkoerper/):
  map          MAP aller Räume auf dem festen Trainingszeitraum (Unsicherheiten, Maßstäbe)
  walkforward  rollierendes Testen; „Basis“ wird als Vergleich mitgerechnet, falls nötig
  pulsantwort  Spitze nach jeder Heizphase (Training je Tag ohne den Tag)
  profil       Profil von log L + log Prior für tau_hk, r_h, k_steig, Totzeit, q_a
  residuen     Residuen je Phase gegen die Referenz aus Simulationen des Modells
  bericht      Bericht neu schreiben

Es wird nichts aktiviert.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import db
from .aktive_modelle import lade_rezepte
from .bewertung import pulsantwort as pa
from .bewertung import walkforward as wf
from .entitaeten import OHNE_STEIGLEITUNG, RAEUME
from .konfig import modell_ordner
from .modell import diagnose as dg
from .modell import map_schaetzung as ms
from .modell import prior, profil
from .modell import raummodell as rm
from .modell.parallel import verteile
from .modell.raumdaten import TRAIN, lade_raumdaten
from .modell.rezept import Rezept
from .modell.schaetzung import Modell, schaetze

V_BASIS, V_BASIS2, V_B1, V_B2 = "Basis", "Basis 2", "B1", "B2"
OHNE = " ohne Totbereich"
# Variante → (Heizkörper-Priors, Räume mit Totbereich, Startwerte aus)
VARIANTEN: dict[str, tuple[tuple[str, ...], tuple[str, ...], str | None]] = {
    V_BASIS2: ((), (), None),
    V_B1: (("groesse", "tau_gemeinsam"), ("WZ", "AZ"), V_BASIS2),
    V_B2: (("groesse",), ("WZ", "AZ"), V_BASIS2),
    V_B1 + OHNE: (("groesse", "tau_gemeinsam"), (), V_BASIS2),
    V_B2 + OHNE: (("groesse",), (), V_BASIS2),
}
PROFIL_GROESSEN = ("tau_hk", "r_h", "k_steig", "totzeit", "q_a")
PHASEN = ("Ventil offen", "Nachwärme", "Ventil zu")


def ordner() -> Path:
    o = modell_ordner() / "heizkoerper"
    o.mkdir(parents=True, exist_ok=True)
    return o


def _datei(art: str, name: str) -> Path:
    return ordner() / f"{art}_{wf._dateiname(name)}.json"


def _lade(art: str, name: str) -> dict | None:
    d = _datei(art, name)
    return json.loads(d.read_text(encoding="utf-8")) if d.exists() else None


def _zahlen(werte: dict) -> dict[str, float]:
    return {n: float(v) for n, v in werte.items() if isinstance(v, (int, float))}


# ---------------------------------------------------------------- MAP je Variante


def schaetze_variante(eng, name: str, kerne: int = 4, ausgabe=print) -> dict:
    """MAP aller Räume für eine Variante auf dem festen Trainingszeitraum."""
    from .mappruefung import profil_werte

    hk, tot, start_aus = VARIANTEN[name]
    rezepte = lade_rezepte()
    raeume = [k for k in RAEUME if k in rezepte]
    gem_profil = profil_werte(eng, "neu")
    strukturen = {k: rezepte[k].struktur for k in raeume}
    zusatz = {k: tuple(dict.fromkeys((*rezepte[k].zusatz, *(("u0",) if k in tot else ()))))
              for k in raeume}
    if start_aus is None:
        start = {k: dict(rezepte[k].start) | gem_profil for k in raeume}
    else:
        vor = _lade("map", start_aus)
        if vor is None:
            raise RuntimeError(f"Erst „{start_aus}“ schätzen (Schritt map).")
        start = {k: _zahlen(vor["fits"][k]["werte"]) | ({"u0": 0.1} if k in tot else {"u0": 0.0})
                 for k in raeume}
    ausgabe(f"MAP „{name}“ (Heizkörper-Priors: {', '.join(hk) or 'keine'}; Totbereich: "
            f"{', '.join(tot) or 'keiner'}) …")
    erg = ms.map_alle(raeume, strukturen, start, zusatz, dict.fromkeys(raeume, gem_profil),
                      TRAIN, kerne, ausgabe, runden=8, hk=hk)
    erg |= {"name": name, "hk": list(hk), "totbereich": list(tot), "gem_profil": gem_profil,
            "strukturen": strukturen, "zusatz": {k: list(v) for k, v in zusatz.items()},
            "train": [str(t) for t in TRAIN], "stand": db.stand_zeile()}
    _datei("map", name).write_text(json.dumps(erg), encoding="utf-8")
    ausgabe(f"  Σ log L = {sum(f['ll'] for f in erg['fits'].values()):.1f}, Ziel "
            f"{erg['ziel']:.1f}; tau_hk " + ", ".join(
                f"{k} {f['werte']['tau_hk']:.0f}" for k, f in erg["fits"].items())
            + "; r_h " + ", ".join(f"{k} {f['werte']['r_h']:.3g}"
                                   for k, f in erg["fits"].items()))
    return erg


def rezepte(name: str) -> dict[str, Rezept]:
    """Rezepte einer Variante für Walk-Forward und Pulsantwort: gemeinsame Werte (Sonne,
    Steigleitung) und die Maßstäbe der Priors fest aus der MAP-Schätzung aller Räume."""
    if name == V_BASIS:
        basis = lade_rezepte()
        for r in basis.values():
            r.name = V_BASIS
        return basis
    m = _lade("map", name)
    if m is None:
        raise RuntimeError(f"Erst „{name}“ schätzen (Schritt map).")
    massstab = {"prior_skala_verlust": float(m["skala"] or 0.0)}
    if m.get("skala_hk"):
        massstab["prior_skala_hk"] = float(m["skala_hk"])
    if m.get("tau_hk_gem"):
        massstab["prior_tau_hk_gem"] = float(m["tau_hk_gem"])
    return {k: Rezept(name, m["strukturen"][k], tuple(m["zusatz"][k]),
                      _zahlen(f["werte"]) | massstab, ("fuehler_versatz", "k_nw"), 0,
                      prior=True, fest=("g_sonne", "k_steig"), nachtraining=(30, 60))
            for k, f in m["fits"].items()}


# ---------------------------------------------------------------- Walk-Forward, Pulsantwort


def walkforward(eng, namen: list[str], kerne: int = 4, ausgabe=print) -> None:
    for name in dict.fromkeys((V_BASIS, *namen)):
        if name == V_BASIS and (wf.ordner() / f"{wf._dateiname(V_BASIS)}.parquet").exists() \
                and "lueften60" in wf.lade(V_BASIS).columns:
            continue
        rz = rezepte(name)
        wf.walkforward(eng, list(rz), rz, kerne=kerne, ausgabe=ausgabe)


def pulsantwort(eng, namen: list[str], kerne: int = 4, ausgabe=print) -> None:
    for name in dict.fromkeys((V_BASIS, *namen)):
        if name == V_BASIS and pa.datei(V_BASIS).exists():
            continue
        ausgabe(f"Pulsantwort „{name}“ …")
        pa.rechne(eng, rezepte(name), kerne=kerne, ausgabe=lambda s: None, name=name)


def stufe1(alle: pd.DataFrame, h: int = 60) -> pd.DataFrame:
    """Stufe-1-Kennzahl (PLAN.md „Zielkennzahl“): Quote ±1 Stufe nach h min, „mit Änderung“,
    ohne Starts, bei denen bis zum Ziel gekocht, das Fenster geöffnet oder Lüften vermutet
    wird. Dazu der Anteil dieser gestörten Starts und die Quote über alle."""
    t = alle[alle[f"y{h}"].notna() & alle[f"m{h}"].notna() & alle["Änderung"]]
    gestoert = np.zeros(len(t), dtype=bool)
    for s in (f"kochen{h}", f"fenster{h}", f"lueften{h}"):
        if s in t.columns:
            gestoert |= t[s].fillna(False).to_numpy(dtype=bool)
    treffer = ((t[f"m{h}"] - t[f"y{h}"]).abs() < 0.3).to_numpy()
    zeilen = []
    for raum in [*sorted(t["raum"].unique(), key=list(RAEUME).index), "alle"]:
        m = np.ones(len(t), dtype=bool) if raum == "alle" else (t["raum"] == raum).to_numpy()
        sauber = m & ~gestoert
        zeilen.append({"Raum": raum, "n": int(m.sum()), "gestört": float(gestoert[m].mean())
                       if m.any() else np.nan, "n ungestört": int(sauber.sum()),
                       "Quote": float(treffer[sauber].mean()) if sauber.any() else np.nan,
                       "Quote alle": float(treffer[m].mean()) if m.any() else np.nan})
    return pd.DataFrame(zeilen)


def urteil(alt: str, neu: str, h: int = 60) -> pd.DataFrame:
    return wf.gepaarter_vergleich(wf.lade(alt), wf.lade(neu), h)


def nicht_schlechter(alt: str, neu: str) -> dict[str, bool]:
    """Je Raum (und „alle“): Aktivierungsregel bei 60 min in beiden Situationen erfüllt?"""
    g = urteil(alt, neu)
    return {raum: bool(t["nicht schlechter"].all()) for raum, t in g.groupby("Raum", sort=False)}


def abweichung_aenderung(name: str, h: int = 60) -> float:
    a = wf.lade(name)
    t = a[a["Änderung"] & a[f"y{h}"].notna() & a[f"m{h}"].notna()]
    return float((t[f"m{h}"] - t[f"y{h}"]).abs().mean())


def bessere_b() -> str:
    """Die bessere von B1 und B2 nach PLAN.md: die die Regel gegen „Basis 2“ (gepoolt)
    erfüllt; erfüllen beide oder keine, die mit der kleineren Abweichung „mit Änderung“."""
    ok = {n: nicht_schlechter(V_BASIS2, n).get("alle", False) for n in (V_B1, V_B2)}
    if ok[V_B1] != ok[V_B2]:
        return V_B1 if ok[V_B1] else V_B2
    return min((V_B1, V_B2), key=abweichung_aenderung)


def beste_fuer_c() -> tuple[str, bool]:
    """Auf welcher Variante der Störgrößen-Zustand aufbaut: die B-Variante, die gegen
    „Basis 2“ „nicht schlechter“ ist (bei mehreren die mit der kleineren Abweichung), sonst
    „Basis 2“. Zweiter Wert: Hat eine B-Variante die Regel erfüllt?"""
    ok = [n for n in (V_B1, V_B2) if nicht_schlechter(V_BASIS2, n).get("alle", False)]
    if not ok:
        return V_BASIS2, False
    return min(ok, key=abweichung_aenderung), True


# ---------------------------------------------------------------- Profil und Residuen


def _gitter(name: str, wert: float) -> list[float]:
    lo, hi = rm.GRENZEN_WEIT[name]
    if name == "k_steig":
        pts = np.linspace(0.0, max(3.0 * wert, 2.0 / 60), 7)
    elif name == "totzeit":
        pts = np.linspace(0.0, 12.0, 7)
    else:
        pts = np.clip(wert * 4.0 ** np.linspace(-1, 1, 7), lo, hi)
    return sorted({float(x) for x in pts} | {float(wert)})


def _w_profil(k: str, name: str) -> dict:
    """Ein Raum: Profil von log L + log Prior. Die Größe wird festgehalten, alles andere neu
    geschätzt; ihr eigener Prior zählt mit. Δ = 2·(Ziel_max − Ziel)."""
    rm.setze_weite_grenzen(True)
    m = _lade("map", name)
    geb = prior.gebaeude().get(k)
    struktur, zusatz = m["strukturen"][k], tuple(m["zusatz"][k])
    werte = _zahlen(m["fits"][k]["werte"])
    fest = m["gem_profil"] | ms.gem_fuer(k, m["gemeinsam"]) | prior.raum_fest_aus_gebaeude(geb)
    pr = [p for p in prior.priors_raum(struktur, geb, m["skala"], zusatz,
                                       skala_hk=m.get("skala_hk"),
                                       tau_hk_gem=m.get("tau_hk_gem")) if p.groesse not in fest]
    st = prior.strafe(struktur, pr)
    d = lade_raumdaten(k)

    def ziel(fest_zusatz: dict) -> tuple[float, float]:
        e = schaetze(d, struktur, start=werte | fest | fest_zusatz, fest=fest | fest_zusatz,
                     hesse=False, powell=False, train=TRAIN, zusatz=zusatz,
                     ausgabe=lambda s: None, strafe=st, polieren=False)
        gemeinsam = prior.strafe_gemeinsam(
            {n: e.werte[n] for n in ("k_steig",) if k not in OHNE_STEIGLEITUNG})
        return e.ll - st(e.werte) - gemeinsam, e.ll

    ref, ll_ref = ziel({})
    erg = {}
    frei = [n for n in (*rm.STRUKTUREN[struktur].parameter, *zusatz)]
    for groesse in PROFIL_GROESSEN:
        if groesse not in frei or (groesse == "k_steig" and k in OHNE_STEIGLEITUNG):
            continue
        pts = _gitter(groesse, werte[groesse])
        delta, delta_ll = [], []
        for v in pts:
            z, ll = ziel({groesse: v})
            delta.append(max(0.0, 2 * (ref - z)))
            delta_ll.append(2 * (ll_ref - ll))
        erg[groesse] = {"gitter": pts, "delta": delta, "delta_ll": delta_ll,
                        "wert": werte[groesse],
                        **profil.klassifiziere(pts, delta, werte[groesse])}
    return {"k": k, "profile": erg, "protokoll": [
        f"  {k}: " + "; ".join(f"{g} {p['klasse']}" for g, p in erg.items())]}


def _w_residuen(k: str, name: str) -> dict:
    m = _lade("map", name)
    modell = Modell(rm.STRUKTUREN[m["strukturen"][k]], _zahlen(m["fits"][k]["werte"]))
    d = lade_raumdaten(k)
    befunde = {b.phase: vars(b) for b in dg.phasenbefunde(
        dg.standardisierte_residuen(d, modell, TRAIN))}
    return {"k": k, "befunde": befunde, "referenz": dg.referenz_simulation(d, modell, TRAIN)}


def profile(namen: list[str], kerne: int = 4, ausgabe=print) -> None:
    for name in namen:
        ausgabe(f"Profil „{name}“ …")
        raeume = list(_lade("map", name)["fits"])
        res = verteile(_w_profil, [(k, name) for k in raeume], kerne, ausgabe)
        _datei("profil", name).write_text(
            json.dumps({r["k"]: r["profile"] for r in res}), encoding="utf-8")


def residuen(namen: list[str], kerne: int = 4, ausgabe=print) -> None:
    for name in namen:
        ausgabe(f"Residuen „{name}“ …")
        raeume = list(_lade("map", name)["fits"])
        res = verteile(_w_residuen, [(k, name) for k in raeume], kerne, lambda s: None)
        _datei("residuen", name).write_text(
            json.dumps({r["k"]: {"befunde": r["befunde"], "referenz": r["referenz"]}
                        for r in res}), encoding="utf-8")


# ---------------------------------------------------------------- Bericht


def groessen(werte: dict[str, dict], geb: dict[str, dict]) -> dict[str, dict]:
    """Je Raum: tau_hk, r_h und die wirksame Heizkörpergröße (r_h × Volumen) im Verhältnis zur
    Angabe; normiert so, dass das geometrische Mittel der Verhältnisse 1 ist (nur die
    Verhältnisse der Räume untereinander sind bestimmt)."""
    roh = {k: w["r_h"] / g for k, w in werte.items() if (g := prior.hk_gewicht(geb.get(k)))}
    mitte = math.exp(sum(math.log(v) for v in roh.values()) / len(roh)) if roh else float("nan")
    return {k: {"tau_hk": w["tau_hk"], "r_h": w["r_h"],
                "verhaeltnis": roh[k] / mitte if k in roh else float("nan")}
            for k, w in werte.items()}


def _z(v, stellen: int = 2, einheit: str = "", vz: bool = False) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    return f"{v:{'+' if vz else ''}.{stellen}f}".replace(".", ",") + einheit


def _tab(kopf: list[str], zeilen: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(kopf) + " |", "|" + "---|" * len(kopf),
            *("| " + " | ".join(z) + " |" for z in zeilen), ""]


def _intervall(t: pd.DataFrame, raum: str, sit: str) -> str:
    s = t[(t["Raum"] == raum) & (t["Situation"] == sit)]
    if s.empty:
        return "–"
    s = s.iloc[0]
    return f"{s['Differenz']:+.3f} [{s['90 % von']:+.3f}; {s['90 % bis']:+.3f}]".replace(".", ",")


def _wf_vorhanden(name: str) -> bool:
    return (wf.ordner() / f"{wf._dateiname(name)}.parquet").exists()


def bericht(namen: list[str] | None = None) -> Path:
    """Gesamttabellen je Variante und Raum, soweit gerechnet."""
    namen = namen or [n for n in VARIANTEN if _lade("map", n) is not None]
    geb = prior.gebaeude()
    alle = [V_BASIS, *namen]
    werte = {V_BASIS: {k: _zahlen(r.start) for k, r in lade_rezepte().items()}}
    werte |= {n: {k: _zahlen(f["werte"]) for k, f in _lade("map", n)["fits"].items()}
              for n in namen}
    raeume = list(werte[V_BASIS])
    t = ["# Heizkörper-Priors nach Größe", "", db.stand_zeile(), "",
         __doc__.split("\n\n")[1], "",
         ("Regeln und Bewertung: PLAN.md („Heizkörper-Priors und Störgrößen-Zustand“). Alle "
          "Urteile sind bei der kleinen Zahl von Testtagen Anhaltswerte."), ""]
    mit_wf = [n for n in alle if _wf_vorhanden(n)]
    if mit_wf:
        a0 = wf.lade(mit_wf[0])
        tage = sorted(a0["testtag"].unique())
        t += [(f"**Testtage:** {len(tage)} ({', '.join(x[8:] + '.' + x[5:7] + '.' for x in tage)})"
              f"; Trainingstage je Testtag: {int(a0['trainingstage'].min())} bis "
              f"{int(a0['trainingstage'].max())}. MAP und Profile: Training "
              f"{TRAIN[0]:%d.%m.} bis {TRAIN[1]:%d.%m.} (Ende ausschließlich)."), ""]

    t += ["## Physik: Heizkörper im Modell", "",
          ("„Größe im Modell / Angabe“: wirksame Heizkörpergröße (`r_h` × Raumvolumen) geteilt "
           "durch die angegebene relative Größe, normiert auf das Mittel der Räume. 1,0 heißt: "
           "Die Räume stehen im Modell im selben Verhältnis wie nach den Angaben."), ""]
    zeilen = []
    for n in alle:
        g = groessen(werte[n], geb)
        m = _lade("map", n) if n != V_BASIS else None
        for k in raeume:
            zeilen.append([n, k, _z(g[k]["tau_hk"], 0, " min"), _z(g[k]["r_h"], 3),
                           _z(g[k]["verhaeltnis"], 2), _z(werte[n][k].get("tau_lade"), 1, " min"),
                           _z(100 * werte[n][k].get("u0", 0.0), 0, " %"),
                           _z(60 * werte[n][k].get("k_steig", 0.0), 2, " K/h"),
                           _z(werte[n][k].get("totzeit"), 1, " min"),
                           _z(werte[n][k].get("q_a"), 4)])
        if m and (m.get("skala_hk") or m.get("tau_hk_gem")):
            zeilen.append([n, "gemeinsam", _z(m.get("tau_hk_gem"), 0, " min"),
                           f"Maßstab {_z(m.get('skala_hk'), 2)}", "", "", "", "", "", ""])
    t += _tab(["Variante", "Raum", "tau_hk", "r_h", "Größe im Modell / Angabe", "tau_lade",
               "Totbereich", "Steigleitung", "Totzeit", "q_a"], zeilen)

    if len(mit_wf) > 1:
        t += ["## Walk-Forward nach der Aktivierungsregel", "",
              ("Differenz der mittleren Abweichung in K (neu − alt, negativ = besser) mit "
               "90-%-Intervall, je Raum; „erfüllt“: in beiden Situationen „nicht schlechter“."),
              ""]
        zeilen = []
        for n in mit_wf[1:]:
            for alt in (V_BASIS, V_BASIS2):
                if alt == n or not _wf_vorhanden(alt):
                    continue
                for h in (60, 120):
                    g = urteil(alt, n, h)
                    for raum in [*raeume, "alle"]:
                        s = g[g["Raum"] == raum]
                        zeilen.append([n, f"gegen {alt}", str(h), raum,
                                       _intervall(g, raum, "ruhig"),
                                       _intervall(g, raum, "Änderung"),
                                       "ja" if len(s) and s["nicht schlechter"].all() else "nein",
                                       ", ".join(s.loc[s["besser"], "Situation"]) or "–"])
        t += _tab(["Variante", "Vergleich", "Horizont", "Raum", "ruhig", "mit Änderung",
                   "erfüllt", "besser in"], zeilen)
        t += ["## Mittlere Abweichung und Stufe-1-Kennzahl", "",
              ("Mittlere Abweichung nach 60 und 120 min (K). Stufe 1: Quote ±1 Stufe nach "
               "60 min, „mit Änderung“, ohne Starts mit Lüften oder Kochen bis zum Ziel "
               "(Schwelle 97 %); daneben der Anteil dieser gestörten Starts."), ""]
        zeilen = []
        for n in mit_wf:
            a = wf.lade(n)
            s1 = stufe1(a).set_index("Raum")
            for raum in [*raeume, "alle"]:
                g = a if raum == "alle" else a[a["raum"] == raum]

                def mae(sit: str, h: int, g=g) -> float:
                    x = g[g[sit] & g[f"y{h}"].notna() & g[f"m{h}"].notna()]
                    return float((x[f"m{h}"] - x[f"y{h}"]).abs().mean()) if len(x) else np.nan

                zeilen.append([n, raum, _z(mae("ruhig", 60), 3), _z(mae("Änderung", 60), 3),
                               _z(mae("ruhig", 120), 3), _z(mae("Änderung", 120), 3),
                               _z(100 * s1.loc[raum, "Quote"], 0, " %"),
                               str(int(s1.loc[raum, "n ungestört"])),
                               _z(100 * s1.loc[raum, "gestört"], 0, " %")])
        t += _tab(["Variante", "Raum", "ruhig 60", "mit Änderung 60", "ruhig 120",
                   "mit Änderung 120", "Stufe 1", "Starts", "gestört"], zeilen)

    mit_pa = [n for n in alle if pa.datei(n).exists()]
    if mit_pa:
        t += ["## Pulsantwort (lange Pulse, ab Pulsbeginn)", "",
              ("Fehler der Spitze = Vorhersage minus Messung. „später“: um so viele Minuten "
               "kommt die Spitze im Modell später als gemessen (Median)."), ""]
        zeilen = []
        for n in mit_pa:
            kz = pa.kennzahlen(pd.read_parquet(pa.datei(n)))
            for z in kz[kz["klasse"] == "lang"].itertuples():
                if not z.ungestoert:
                    continue
                zeilen.append([n, z.raum, str(z.ungestoert), _z(z.fehler_mittel, 2, " K", True),
                               _z(z.fehler_betrag, 2, " K"), _z(100 * z.eine_stufe, 0, " %"),
                               _z(100 * z.gleiche_stufe, 0, " %"),
                               _z(z.spitze_spaeter_min, 0, " min", True),
                               _z(z.betrag_ende, 2, " K")])
        t += _tab(["Variante", "Raum", "Ereignisse", "Fehler (Mittel)", "mittlerer Betrag",
                   "≤ 1 Stufe", "dieselbe Stufe", "später", "ab Pulsende (Betrag)"], zeilen)

    mit_profil = [n for n in namen if _lade("profil", n) is not None]
    if mit_profil:
        t += ["## Bestimmbarkeit (Profil von log L + log Prior)", "",
              ("Je Größe: Einteilung nach dem Profil; in Klammern, ob die Daten allein (ohne "
               "Prior) die Größe nach beiden Seiten begrenzen."), ""]
        zeilen = []
        for n in mit_profil:
            pr = _lade("profil", n)
            for k in raeume:
                zelle = []
                for g in PROFIL_GROESSEN:
                    p = pr.get(k, {}).get(g)
                    if p is None:
                        zelle.append("–")
                        continue
                    w = p["wert"]
                    li = any(d > profil.SCHWELLE for x, d in zip(p["gitter"], p["delta_ll"],
                                                                strict=True) if x < w)
                    re = any(d > profil.SCHWELLE for x, d in zip(p["gitter"], p["delta_ll"],
                                                                strict=True) if x > w)
                    daten = ("Daten: beide Seiten" if li and re else "Daten: nur unten" if li
                             else "Daten: nur oben" if re else "Daten: flach")
                    kurz = p["klasse"].split(" (")[0]
                    zelle.append(f"{kurz} ({daten})")
                zeilen.append([n, k, *zelle])
        t += _tab(["Variante", "Raum", *PROFIL_GROESSEN], zeilen)

    mit_res = [n for n in namen if _lade("residuen", n) is not None]
    if mit_res:
        t += ["## Residuen nach dem Heizen (Training)", "",
              ("Mittel und Streuung der standardisierten Residuen je Phase; in eckigen Klammern "
               "die Spanne aus Simulationen des Modells selbst. Mittel über 0: Der Raum ist "
               "wärmer als vorhergesagt."), ""]
        zeilen = []
        for n in mit_res:
            rs = _lade("residuen", n)
            for k in raeume:
                for ph in PHASEN:
                    b = rs[k]["befunde"].get(ph)
                    if not b or b["n"] < 30:
                        continue
                    ref = rs[k]["referenz"].get(ph, {})

                    def spanne(s: str, ref=ref) -> str:
                        return (f" [{_z(ref[s][0], 2, '', True)}; {_z(ref[s][1], 2, '', True)}]"
                                if s in ref else "")

                    zeilen.append([n, k, ph, str(b["n"]),
                                   _z(b["mittel"], 2, "", True) + spanne("mittel"),
                                   _z(b["streuung"], 2) + spanne("streuung"),
                                   ", ".join(dg.auffaellig(b, ref or None)) or "–"])
        t += _tab(["Variante", "Raum", "Phase", "n", "Mittel", "Streuung", "auffällig"], zeilen)
    datei = ordner() / "bericht_heizkoerper.md"
    datei.write_text("\n".join(t) + "\n", encoding="utf-8")
    return datei


def lauf(eng, schritte: list[str], namen: list[str], kerne: int = 4, ausgabe=print) -> None:
    # Namen ohne Leerzeichen erlauben („Basis2“): Lab-Läufe werden ohne Anführungszeichen
    # gestartet
    kurz = {n.replace(" ", "").lower(): n for n in VARIANTEN}
    namen = [bessere_b() + OHNE if n == "ohne" else kurz.get(n.replace(" ", "").lower(), n)
             for n in namen]
    for s in schritte:
        ausgabe(f"== Schritt {s}: {', '.join(namen)}")
        if s == "map":
            for n in namen:
                schaetze_variante(eng, n, kerne, ausgabe)
        elif s == "walkforward":
            walkforward(eng, namen, kerne, ausgabe)
        elif s == "pulsantwort":
            pulsantwort(eng, namen, kerne, ausgabe)
        elif s == "profil":
            profile(namen, kerne, ausgabe)
        elif s == "residuen":
            residuen(namen, kerne, ausgabe)
        elif s == "bericht":
            ausgabe(f"Bericht: {bericht()}")
        else:
            raise ValueError(f"Unbekannter Schritt: {s}")


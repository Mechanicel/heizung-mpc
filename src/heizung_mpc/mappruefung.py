"""Schritt 1 des Literatur-Plans: MAP mit Gebäude-Priors statt harter Grenzen (nur Labor).

Schritte (Ergebnisse unter <daten>/modell/map/):
  map          Struktur des Rezepts „Basis“ dreimal schätzen: Maximum-Likelihood mit den
               bisherigen engen Grenzen (Vergleich), MAP mit linearem Heizkörper, MAP mit
               Heizkörperexponent 1,3
  lhs          20 Latin-Hypercube-Starts je Raum für das lineare MAP-Modell
  walkforward  „MAP“ und „MAP n=1,3“ rollierend gegen „Basis“
  bericht      Bericht neu schreiben

Es wird nichts aktiviert.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import db
from .aktive_modelle import lade_rezepte
from .bewertung import walkforward as wf
from .bewertung.walkforward import GEMEINSAM, Rezept
from .entitaeten import RAEUME, RAUMNAMEN
from .modell import map_schaetzung as ms
from .modell import prior
from .modell import raummodell as rm
from .modell.modellbau import _parallel, _w_schaetze
from .modell.raumdaten import SIGMA_MELDUNG, SIGMA_STUFE, TRAIN, lade_raumdaten
from .modell.schaetzung import FitErgebnis

V_MAP, V_MAP13 = "MAP", "MAP n=1,3"
HK_EXP = 1.3
INFO = {p.name: p for p in rm.PARAMETER}


def ordner() -> Path:
    from .bewertung.bewerten import modell_ordner

    o = modell_ordner() / "map"
    o.mkdir(parents=True, exist_ok=True)
    return o


def _lade(name: str) -> dict | None:
    datei = ordner() / name
    return json.loads(datei.read_text(encoding="utf-8")) if datei.exists() else None


def profil_werte(eng, profil: str) -> dict[str, float]:
    """Hausheizprofil: „basis“ = aus dem Rezept im Repo, „neu“ = aus dem letzten Modellbau."""
    alt = {n: v for n, v in lade_rezepte()["WZ"].start.items() if n in GEMEINSAM}
    if profil == "basis":
        return alt
    from .rezeptpruefung import modellbau_ergebnis

    _prot, gem, _fits = modellbau_ergebnis(eng)
    return {n: 0.0 for n in rm.TAGESGANG} | gem


def _messungen(k: str, verluste: dict | None = None) -> dict:
    """Wie viele Messungen sind Meldungen, wie viele „noch in der Stufe“ (Shi et al. 2015)?"""
    d = lade_raumdaten(k)
    m = d.maske(*TRAIN) & np.isfinite(d.y)
    meld = m & (np.abs(d.sigma - SIGMA_MELDUNG) < 1e-9)
    stufe = m & (np.abs(d.sigma - SIGMA_STUFE) < 1e-9)
    abstand = np.diff(np.flatnonzero(meld))
    return {"k": k, "meldungen": int(meld.sum()), "stufe": int(stufe.sum()),
            "minuten": int(d.maske(*TRAIN).sum()),
            "abstand_median": float(np.median(abstand)) if len(abstand) else float("nan"),
            "abstand_p90": float(np.percentile(abstand, 90)) if len(abstand) else float("nan")}


def schaetze_alles(eng, profil: str = "neu", kerne: int = 4, ausgabe=print) -> dict:
    rezepte = lade_rezepte()
    raeume = [k for k in RAEUME if k in rezepte]
    gem_profil = profil_werte(eng, profil)
    strukturen = {k: rezepte[k].struktur for k in raeume}
    zusatz = {k: tuple(rezepte[k].zusatz) for k in raeume}
    start = {k: dict(rezepte[k].start) | gem_profil for k in raeume}
    ausgabe("Maximum-Likelihood mit den bisherigen Grenzen (Vergleich) …")
    res = _parallel(_w_schaetze, [(k, strukturen[k], start[k], gem_profil, None, True, zusatz[k])
                                  for k in raeume], kerne, lambda s: None)
    ml = {r["k"]: r["fit"] for r in res}
    ausgabe("  Σ log L = " + f"{sum(f['ll'] for f in ml.values()):.1f}; am Rand: "
            + "; ".join(f"{k}: {', '.join(f['am_rand']) or '–'}" for k, f in ml.items()))
    erg = {"profil": profil, "gem_profil": gem_profil, "strukturen": strukturen,
           "zusatz": {k: list(v) for k, v in zusatz.items()}, "ml": ml,
           "train": [str(t) for t in TRAIN]}
    start_map = {k: ml[k]["werte"] for k in raeume}
    for name, fest in ((V_MAP, gem_profil), (V_MAP13, gem_profil | {"hk_exp": HK_EXP})):
        ausgabe(f"{name} …")
        erg[name] = ms.map_alle(raeume, strukturen, start_map, zusatz,
                                dict.fromkeys(raeume, fest), TRAIN, kerne, ausgabe)
        ausgabe(f"  Σ log L = {sum(f['ll'] for f in erg[name]['fits'].values()):.1f}, "
                f"Σ log Prior = {sum(erg[name]['log_prior'].values()):.1f}")
    erg["messungen"] = {r["k"]: r for r in _parallel(_messungen, [(k,) for k in raeume], kerne,
                                                     lambda s: None)}
    (ordner() / "map.json").write_text(json.dumps(erg), encoding="utf-8")
    return erg


def lhs(kerne: int = 4, ausgabe=print, n: int = 20) -> dict:
    erg = _lade("map.json")
    if erg is None:
        raise RuntimeError("Erst den Schritt „map“ rechnen.")
    m = erg[V_MAP]
    raeume = list(m["fits"])
    fest = {k: erg["gem_profil"] | ms.gem_fuer(k, m["gemeinsam"]) for k in raeume}
    vorher = rm.setze_weite_grenzen(True)
    try:
        starts = ms.lhs_starts(raeume, erg["strukturen"], {k: m["fits"][k]["werte"] for k in raeume},
                               {k: tuple(v) for k, v in erg["zusatz"].items()}, fest, TRAIN,
                               m["skala"], n=n, kerne=kerne, ausgabe=ausgabe)
    finally:
        rm.setze_weite_grenzen(vorher)
    aus = {k: ms.lhs_streuung(starts[k]) | {
        "ziel_map": m["fits"][k]["ll"] + m["log_prior"][k]} for k in raeume}
    (ordner() / "lhs.json").write_text(json.dumps(aus), encoding="utf-8")
    return aus


def rezepte(nachtraining: tuple[int, ...] = (30, 60)) -> dict[str, dict[str, Rezept]]:
    """Rezepte der MAP-Varianten für den Walk-Forward (gemeinsame Werte fest wie das Profil)."""
    erg = _lade("map.json")
    if erg is None:
        raise RuntimeError("Erst den Schritt „map“ rechnen.")
    aus: dict[str, dict[str, Rezept]] = {}
    for name in (V_MAP, V_MAP13):
        m = erg[name]
        aus[name] = {
            k: Rezept(name, erg["strukturen"][k], tuple(erg["zusatz"][k]),
                      {n: float(v) for n, v in f["werte"].items() if isinstance(v, (int, float))}
                      | {"prior_skala_verlust": float(m["skala"] or 0.0)},
                      ("fuehler_versatz", "k_nw"), 0, prior=True, fest=("g_sonne", "k_steig"),
                      nachtraining=nachtraining)
            for k, f in m["fits"].items()}
    return aus


def walkforward(eng, kerne: int = 4, ausgabe=print) -> Path:
    from .rezeptpruefung import urteil_tabelle

    if not (wf.ordner() / f"{wf._dateiname('Basis')}.parquet").exists():
        basis = lade_rezepte()
        for r in basis.values():
            r.name = "Basis"
        wf.walkforward(eng, list(basis), basis, kerne=kerne, ausgabe=ausgabe)
    namen = []
    for name, rz in rezepte().items():
        wf.walkforward(eng, list(rz), rz, kerne=kerne, ausgabe=ausgabe)
        namen.append(name)
    vor = ["## Urteil nach der Regel aus PLAN.md", "",
           ("Differenz der mittleren Abweichung in K (neu − alt, negativ = besser) mit "
           "90-%-Intervall. Beide MAP-Varianten haben die Struktur von „Basis“; sie "
           "unterscheiden sich durch Priors statt enger Grenzen, den gemeinsamen Sonnenfaktor, "
           "die gemeinsame Steigleitung (WZ = AZ) und das geprüfte Hausheizprofil."), "",
           wf._tab(urteil_tabelle("Basis", namen)), ""]
    return wf.bericht("Basis", namen, datei=ordner() / "bericht_map_walkforward.md", vorspann=vor)


# ---------------------------------------------------------------- Bericht


def _f(v: float | None, stellen: int = 3) -> str:
    if v is None or not isinstance(v, (int, float)) or not math.isfinite(v):
        return "–"
    return f"{v:.{stellen}g}".replace(".", ",")


def _hinweis(name: str, fit: dict, priors: list[dict]) -> str:
    h = []
    if name in fit["am_rand"]:
        h.append("**an der Grenze (Warnung)**")
    p = next((p for p in priors if p["groesse"] == name), None)
    s, w = fit["sigma"].get(name), fit["werte"][name]
    if p is not None and s is not None and isinstance(s, (int, float)) and math.isfinite(s) \
            and (w > 0 or p.get("um_null")):
        anteil = s / p["sd"] if p.get("um_null") else (s / w) / p["sd"]
        if anteil > 0.8:
            h.append("vom Prior bestimmt, nicht deuten")
        elif anteil > 0.5:
            h.append("Prior wirkt mit")
    elif p is not None and (s is None or not math.isfinite(float(s))):
        h.append("vom Prior bestimmt, nicht deuten")
    return "; ".join(h)


def bericht() -> Path:
    erg = _lade("map.json")
    if erg is None:
        raise RuntimeError("Erst den Schritt „map“ rechnen.")
    l_ = _lade("lhs.json")
    raeume = list(erg["ml"])
    m1, m13 = erg[V_MAP], erg[V_MAP13]
    geb = prior.gebaeude()
    z = ["# Schritt 1: MAP mit Gebäude-Priors", "", db.stand_zeile(), "",
         (f"Struktur wie im Rezept „Basis“, Training {erg['train'][0][:10]} bis "
          f"{erg['train'][1][:10]} (Ende ausschließlich), Hausheizprofil „{erg['profil']}“ "
          "(fest). Verglichen werden: Maximum-Likelihood mit den bisherigen engen Grenzen "
          "(Sonne und Steigleitung je Raum), MAP mit linearem Heizkörper und MAP mit "
          f"Heizkörperexponent n = {HK_EXP:g} (fest, Knudsen et al. 2024)."), "",
         "## Was sich gegenüber bisher ändert", "",
         ("- **Zielfunktion:** log L + log Prior statt log L mit engen Grenzen. Grenzen gibt es "
         "nur noch für physikalisch Unmögliches; was dort anstößt, ist als Warnung markiert."),
         ("- **Sonne:** ein gemeinsamer Faktor × relative Fensterfläche (KU 1, SZ 1, AZ 0,8, "
         "WZ 2,5)."), "- **Steigleitung:** ein Wert für WZ und AZ, in SZ und KU 0.",
         ("- **Verlust:** Prior = gemeinsamer Maßstab × Außenwände (KU ohne Innenverschalung "
         f"mit Zuschlag ×{prior.ZUSCHLAG_OHNE_VERSCHALUNG:g}), breit (Faktor 2 = eine "
         "Standardabweichung). Der Maßstab wird aus allen Räumen bestimmt."),
         "- **Abkühlzeit Heizkörper:** Prior 20–60 min (±2 Standardabweichungen).",
         ("- **Sonne und Steigleitung:** schwacher Prior um null (Sonne σ 0,5 K/h je "
         "Fenstereinheit, Steigleitung σ 1 K/h). Liefern die Daten keine Information, bleibt "
         "die Größe bei null statt an eine Grenze zu laufen."),
         ("- **Übrige Zeitkonstanten, Kapazitätsverhältnisse, Rauschgrößen:** schwacher Prior "
         "(eine Größenordnung um den Startwert), damit sie ohne enge Grenzen nicht "
         "davonlaufen."), "",
         ("**Annahmen, nicht aus Daten:** der Zuschlag der Küche, die Breite der Priors und "
          "gleiche Raumvolumina. Die Raumvolumina fehlen noch; damit entfällt der Prior auf "
          "die Luftkapazität. Im Modell ist die Luft ohnehin die Bezugsgröße (alle Größen sind "
          "Verhältnisse und Zeitkonstanten). Das Volumen würde den Verlust-Prior zwischen den "
          "Räumen genauer skalieren (Verlust je Kelvin ∝ Außenwandfläche / Volumen)."), ""]
    # Gesamtbild
    z += ["## Gesamtbild", "", "| | Σ log L | Σ log Prior | Parameter an einer Grenze |",
          "|---|---|---|---|",
          (f"| Maximum-Likelihood, enge Grenzen | {sum(f['ll'] for f in erg['ml'].values()):.1f} "
          f"| – | {sum(len(f['am_rand']) for f in erg['ml'].values())} |")]
    for name, m in ((V_MAP, m1), (V_MAP13, m13)):
        z.append(f"| {name} | {sum(f['ll'] for f in m['fits'].values()):.1f} | "
                 f"{sum(m['log_prior'].values()):.1f} | "
                 f"{sum(len(f['am_rand']) for f in m['fits'].values())} |")
    z += ["", ("Die Maximum-Likelihood-Zeile hat mehr freie Größen (Sonne und Steigleitung je "
              "Raum); ihr log L ist deshalb nicht direkt mit MAP vergleichbar. Die beiden "
              "MAP-Zeilen haben gleich viele Größen und sind direkt vergleichbar: Der höhere "
              "Wert von log L + log Prior beschreibt die Daten besser."), "",
          ("| Raum | log L ML | log L MAP | log L MAP n=1,3 | Differenz n=1,3 − n=1 "
          "(log L + log Prior) |"), "|---|---|---|---|---|"]
    for k in raeume:
        d13 = (m13["fits"][k]["ll"] + m13["log_prior"][k]
               - m1["fits"][k]["ll"] - m1["log_prior"][k])
        z.append(f"| {k} | {erg['ml'][k]['ll']:.1f} | {m1['fits'][k]['ll']:.1f} | "
                 f"{m13['fits'][k]['ll']:.1f} | {d13:+.1f} |")
    z += ["", "## Gemeinsame Größen", "", "| | MAP | MAP n=1,3 |", "|---|---|---|",
          (f"| Sonne je Fenstereinheit (K/h bei voller Sonne) | "
          f"{_f(m1['gemeinsam']['g_sonne'] * 60)} | {_f(m13['gemeinsam']['g_sonne'] * 60)} |"),
          (f"| Steigleitung WZ = AZ (K/h bei laufender Hausheizung) | "
          f"{_f(m1['gemeinsam']['k_steig'] * 60)} | {_f(m13['gemeinsam']['k_steig'] * 60)} |"),
          (f"| Verlust-Maßstab (1/h je Außenwand) | {_f((m1['skala'] or 0) * 60)} | "
          f"{_f((m13['skala'] or 0) * 60)} |"), ""]
    z += ["Verlust je Raum (Abkühlung in K/h je Kelvin Unterschied zu außen, Gleichgewicht):", "",
          "| Raum | Außenwände (gewichtet) | Prior-Mitte | MAP | MAP / Prior |", "|---|---|---|---|---|"]
    for k in raeume:
        kv = prior.k_verlust(erg["strukturen"][k], m1["fits"][k]["werte"]) * 60
        mitte = (m1["skala"] or 0) * prior.wandgewicht(geb.get(k, {})) * 60
        z.append(f"| {k} | {prior.wandgewicht(geb.get(k, {})):g} | {_f(mitte)} | {_f(kv)} | "
                 f"{_f(kv / mitte) if mitte else '–'} |")
    z.append("")
    # Parameter je Raum
    z += ["## Parameter je Raum", "",
          ("σ = Unsicherheit aus der Krümmung von log L + log Prior. „vom Prior bestimmt“: Die "
          "Daten verengen die Größe kaum (σ über 80 % der Prior-Breite); solche Werte sind "
          "das Vorwissen, kein Messergebnis."), ""]
    for k in raeume:
        f_ml, f1, f13 = erg["ml"][k], m1["fits"][k], m13["fits"][k]
        z += [f"### {RAUMNAMEN[k]} ({erg['strukturen'][k]})", "",
              ("| Größe | Einheit | ML (enge Grenzen) | MAP | σ | MAP n=1,3 | Prior (Mitte, "
              "Faktor je σ) | Hinweis |"), "|---|---|---|---|---|---|---|---|"]
        for name in f1["frei"]:
            p = next((p for p in m1["priors"][k] if p["groesse"] == name), None)
            pt = "–" if not p else (f"um 0, σ {_f(p['sd'])}" if p.get("um_null") else
                                    f"{_f(p['mitte'])}, ×{_f(math.exp(p['sd']), 2)}")
            ml_rand = " (Rand)" if name in f_ml["am_rand"] else ""
            z.append(f"| {INFO[name].text} (`{name}`) | {INFO[name].einheit} | "
                     f"{_f(f_ml['werte'].get(name))}{ml_rand} | {_f(f1['werte'][name])} | "
                     f"{_f(f1['sigma'].get(name), 2)} | {_f(f13['werte'][name])} | {pt} | "
                     f"{_hinweis(name, f1, m1['priors'][k])} |")
        z.append("")
    # Startpunkte
    z += ["## Mehrere Startpunkte (Latin Hypercube, Arroyo et al. 2020)", ""]
    if l_ is None:
        z += ["Noch nicht gerechnet.", ""]
    else:
        z += [("Je Raum 20 Schätzungen von zufällig verteilten Startwerten aus (über den "
              "plausiblen Bereich, gemeinsame Größen fest). „gleich gut“ = Ziel höchstens 1,0 "
              "unter dem besten."), "",
              ("| Raum | gleich gut | bestes Ziel aus den Starts | Ziel der MAP-Schätzung | "
              "Abstände der Starts zum besten |"), "|---|---|---|---|---|"]
        for k, a in l_.items():
            z.append(f"| {k} | {a['n_gut']} von {a['n']} | {a['bestes']:.1f} | "
                     f"{a['ziel_map']:.1f} | "
                     + ", ".join(f"{x:.1f}" for x in a["abstand"]) + " |")
        z += ["", ("Streuung der Parameter unter den gleich guten Lösungen (nur wo sie über "
                  "10 % hinausgeht):"), ""]
        for k, a in l_.items():
            teile = []
            for name, s in a["streuung"].items():
                if "faktor" in s and s["faktor"] > 1.1:
                    teile.append(f"{name} {_f(s['min'])}–{_f(s['max'])} (×{s['faktor']:.2f})")
                elif "anteil" in s and s["anteil"] > 0.05:
                    teile.append(f"{name} {_f(s['min'])}–{_f(s['max'])}")
            z.append(f"- **{k}:** " + ("; ".join(teile) if teile else "keine"))
        z += ["", ("Liegt das beste Ziel der Starts über dem der MAP-Schätzung, hatte diese nur "
                  "ein Nebenmaximum gefunden."), ""]
    # Messmodell
    z += ["## Messrauschen und „keine neue Meldung“ (Shi et al. 2015)", "",
          (f"- **Untergrenze des Messrauschens:** Ein gehaltener Wert auf dem 0,2-K-Raster hat "
           f"die Varianz Δ²/12 = {0.2 ** 2 / 12:.4f} K² (σ = {0.2 / math.sqrt(12):.3f} K). Eine "
           f"Meldung zählt mit σ = {SIGMA_MELDUNG:g} K (Varianz {SIGMA_MELDUNG ** 2:.4f} K²), "
           "liegt also darüber. Dazu kommt der geschätzte Versatz der Meldung zur "
           "Stufengrenze (Größe `fuehler_versatz`)."),
          (f"- **Keine neue Meldung:** Wird als Information genutzt, aber vereinfacht: Solange "
           f"der Fühler schweigt, geht alle 30 min der gehaltene Wert mit σ = {SIGMA_STUFE:g} K "
           "als schwache Messung ein („noch in der Stufe“). Die strengere Form nach Shi et al. "
           "(jede Minute ohne Meldung begrenzt die Temperatur auf das Band um den letzten "
           "Wert) ist nicht umgesetzt."), "",
          ("| Raum | Meldungen | „noch in der Stufe“ | Abstand zwischen Meldungen: Median | "
          "90 % unter |"), "|---|---|---|---|---|"]
    for k, m in erg["messungen"].items():
        z.append(f"| {k} | {m['meldungen']} | {m['stufe']} | {m['abstand_median']:.0f} min | "
                 f"{m['abstand_p90']:.0f} min |")
    z.append("")
    datei = ordner() / "bericht_map.md"
    datei.write_text("\n".join(z), encoding="utf-8")
    return datei


def lauf(eng, schritte: list[str], profil: str = "neu", kerne: int = 4, ausgabe=print) -> None:
    for s in schritte:
        ausgabe(f"== Schritt {s}")
        if s == "map":
            schaetze_alles(eng, profil, kerne, ausgabe)
        elif s == "lhs":
            lhs(kerne, ausgabe)
        elif s == "walkforward":
            ausgabe(f"Bericht: {walkforward(eng, kerne, ausgabe)}")
        elif s != "bericht":
            raise ValueError(f"Unbekannter Schritt: {s}")
        ausgabe(f"Bericht: {bericht()}")


def fits_als_ergebnis(name: str) -> dict[str, FitErgebnis]:
    erg = _lade("map.json")
    return {k: FitErgebnis.aus_dict(f) for k, f in erg[name]["fits"].items()}


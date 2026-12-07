"""Markdown-Bericht zum Modellbau und Vorhersagetest (<daten_ordner>/modell/bericht_vorhersage.md)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import db
from . import vorhersagetest as vt


def _ja(v: dict) -> str:
    return "ja" if v["angenommen"] else "nein"


def _rand_und_verschiebung(prot: dict) -> list[str]:
    """Parameter an der Grenze ihres Bereichs und solche, die das Nachtraining auf die
    30/60-min-Vorhersage stark gegenüber der Maximum-Likelihood-Schätzung verschoben hat
    (≥ 15 % des Bereichs, bei logarithmischen Parametern auf der Log-Skala)."""
    from ..modell.raummodell import PARAMETER, STRUKTUREN

    grenzen = {p.name: (p.lo, p.hi, p.log) for p in PARAMETER}
    z = ["Parameter am Rand und starke Verschiebung (Maximum-Likelihood → Nachtraining):", "",
         "| Raum | Anzahl am Rand | am Rand (Endmodell) | stark verschoben |",
         "|---|---|---|---|"]
    for k, v in prot["final"].items():
        w, ml = v["werte"], v.get("werte_ml") or {}
        benutzt = set(STRUKTUREN[v["struktur"]].parameter) | set(v.get("zusatz", []))
        rand, verschoben = [], []
        for n, (lo, hi, log) in grenzen.items():
            if n not in w or n not in benutzt:
                continue
            f = (lambda x: np.log(max(x, 1e-300))) if log else (lambda x: x)
            spanne = f(hi) - f(lo)
            pos = (f(w[n]) - f(lo)) / spanne
            if pos <= 0.01 or pos >= 0.99:
                rand.append(f"{n} ({'unten' if pos <= 0.01 else 'oben'})")
            if n in ml and abs(f(w[n]) - f(ml[n])) / spanne >= 0.15:
                verschoben.append(f"{n} {ml[n]:.3g} → {w[n]:.3g}")
        z.append(f"| {k} | {len(rand)} | {', '.join(rand) or '–'} | "
                 f"{', '.join(verschoben) or '–'} |")
    return z


def modellbau_abschnitt(prot: dict, alle: pd.DataFrame) -> list[str]:
    """Ergebnis je Stufe, gemeinsame Hausheizung, Endmodelle, systematische Fehler nach Pulsen."""
    z = ["## Modellbau (Training {} – {})".format(*[t[:10] for t in prot["train"]]), "",
         "| Stufe | Ergebnis |", "|---|---|"]
    for k, v in prot["A"].items():
        z.append(f"| A {k} | gewählt {v['gewaehlt']} |")
    for k, v in prot["B"].items():
        z.append(f"| B Totzeit {k} | " + (v.get("grund", "") if not v.get("geprueft", True)
                 else f"{v['wert']:.1f} min, p = {v['p']:.2g} → {_ja(v)}") + " |")
    for k, v in prot["B2"].items():
        z.append(f"| B2 Fühler-Versatz {k} | {v['wert']:.3f} K, p = {v['p']:.2g} → {_ja(v)} |")
    for k, v in prot.get("V", {}).items():
        if v.get("geprueft", True):
            z.append(f"| V Ventil-Totbereich {k} | {v['wert'] * 100:.0f} %, "
                     f"p = {v['p']:.2g} → {_ja(v)} |")
    for k, v in prot.get("B3", {}).items():
        z.append(f"| B3 Nachbarräume {k} | k_nb = {v['wert']:.4f}/min, p = {v['p']:.2g} → "
                 + ("übernommen" if v["angenommen"] else
                    "signifikant, aber nicht übernommen (am Testtag schlechter)"
                    if v.get("signifikant") else "nein") + " |")
    c = prot["C"]
    z.append(f"| C Hausheizung gemeinsam | p = {c['p']:.2g} gegen je Raum → "
             f"{'gemeinsam reicht' if c['gemeinsam_reicht'] else 'Räume unterscheiden sich'} |")
    c2 = prot["C2"]
    z.append(f"| C2 Steigleitung je Raum | 2ΔlogL = {c2['lr']:.1f}, p = {c2['p']:.2g} → "
             f"{_ja(c2)}; AIC {c2['aic_c2']:.0f} gegen {c2['aic_einzeln']:.0f} "
             f"(Hausheizung je Raum) |")
    dd = prot["D"]
    z.append(f"| D Tagesgang | 2ΔlogL = {dd['lr']:.1f}, p = {dd['p']:.2g} → {_ja(dd)} |")
    if "C3" in prot:
        c3 = prot["C3"]
        z.append(f"| C3 Nachbarwohnungen (gemeinsam, ∝ a(t)) | k_nw = {c3['wert'] * 60:.2f} K/h, "
                 f"2ΔlogL = {c3['lr']:.1f}, p = {c3['p']:.2g} → {_ja(c3)} |")
    if "C4" in prot:
        c4 = prot["C4"]
        z.append("| C4 Nachbarwohnungen je Raum | "
                 + ", ".join(f"{k} {v * 60:.2f}" for k, v in c4["werte"].items())
                 + f" K/h, 2ΔlogL = {c4['lr']:.1f}, p = {c4['p']:.2g} → "
                 + ("je Raum nötig" if c4["angenommen"] else "ein gemeinsamer Wert reicht")
                 + " |")
    g = prot["gemeinsam"]
    z += ["", "Gemeinsame Hausheizung: " + ", ".join(f"{n} = {v:.3g}" for n, v in g.items()), ""]
    if "a_c1" in g:
        om = 2 * np.pi * np.arange(0, 24, 2) / 24
        f = (1 + g["a_c1"] * np.cos(om) + g["a_s1"] * np.sin(om) + g["a_c2"] * np.cos(2 * om)
             + g["a_s2"] * np.sin(2 * om))
        z += ["Tagesgang (Faktor): " + " · ".join(
            f"{h:02d} h {v:.2f}" for h, v in zip(range(0, 24, 2), f, strict=True)), ""]
    z += [("| Raum | Struktur | Zusatz | Steigleitung (k, Verz., τ) | Sonne g (Grenze 0,05) | "
          "RMS 30/60 Training vorher → nachher | c ruhig / Änderung (60) | Rand |"),
          "|---|---|---|---|---|---|---|---|"]
    for k, v in prot["final"].items():
        w = v["werte"]
        st = (f"{w['k_steig']:.4f}, {w.get('steig_verz', 0):.0f} min, "
              f"{w.get('tau_steig', float('nan')):.0f} min")
        e = prot["E"][k]
        z.append(f"| {k} | {v['struktur']} | {', '.join(v['zusatz']) or '–'} | {st} | "
                 f"{w['g_sonne']:.4f} | {e.get('rms_vorher', float('nan')):.3f} → "
                 f"{e.get('rms_nachher', float('nan')):.3f} | {e['c']['ruhig'][1]:.2f} / "
                 f"{e['c']['Änderung'][1]:.2f} | {', '.join(v['am_rand']) or '–'} |")
    ks = {k: v["werte"].get("k_steig", 0.0) * 60 for k, v in prot["final"].items()}
    if "WZ" in ks and "AZ" in ks:
        z += ["", (f"Plausibilität Steigleitung (je zwei Rohre in WZ und AZ, SZ und KU keine): "
              f"k_steig WZ {ks['WZ']:.2f} K/h, AZ {ks['AZ']:.2f} K/h – erwartet ähnlich "
              f"(Unterschied nur durch die Raumgröße); SZ und KU fest 0.")]
    z += ["", *_rand_und_verschiebung(prot), ""]
    # Prüfpunkt: systematische Fehler nach Pulsen
    t = alle.copy()
    t["fehler"] = t["y60"] - t["m60"]
    t["teil"] = np.where(t["satz"] == "Training", "Training", "Test")
    tab = (t.groupby(["raum", "teil", "Puls"])["fehler"].mean().round(2)
           .unstack(["teil", "Puls"]))
    z += ["", "Fühler − Modell nach 60 min (Mittel; positiv = Raum wärmer als vorhergesagt):", "",
          tab.to_markdown(), ""]
    return z


def bericht_vorhersage(gesamt: pd.DataFrame, raeume: list[str], prot: dict | None) -> str:
    """Gesamtbericht aus allen Vorhersagen (je Start eine Zeile, alle Räume)."""
    alle = gesamt[gesamt["auswahl"] == "bekannte Eingänge"]
    real = gesamt[gesamt["auswahl"] == "realistisch"]
    saetze = ["Training", *sorted(s for s in alle["satz"].unique() if s.startswith("Test")),
              "alle Testtage"]
    teile = ["# Vorhersagetest 60 min", "", db.stand_zeile(), "", vt.__doc__.split("\n\n", 1)[1].strip(), "",
             ("Kriterien-Spalte: ±0,2 ≥ 80 % · Intervall trifft 90–97 % · Intervall ≤ ±0,4 K · "
              "klar besser als beide Vergleiche."), ""]
    if prot:
        teile += modellbau_abschnitt(prot, alle)
    teile += ["## Alle Räume zusammen – realistisch (Maßstab für den Betrieb)", "",
              vt.tabelle(real, saetze), "",
              "## Alle Räume zusammen – bekannte Eingänge (Modellvergleich)", "",
              vt.tabelle(alle, saetze), ""]
    for k in raeume:
        teile += [f"## {k} – realistisch", "",
                  vt.tabelle(real[real["raum"] == k], ["Training", "alle Testtage"]), ""]
    teile += ["## Fehlerbild (realistisch, 60 min)", "",
              "Abweichung = Fühler − Modell; positiv = Raum wärmer als vorhergesagt.", "",
              vt.fehlerbild(real), ""]
    teile += ["## 30 min (alle Räume)", "", vt.tabelle(alle, ["Training", "alle Testtage"], 30)]
    return "\n".join(teile)

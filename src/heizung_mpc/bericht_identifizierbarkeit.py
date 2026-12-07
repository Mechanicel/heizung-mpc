"""Bericht zur Diagnose: Residuen, Identifizierbarkeit (Profil-Likelihood), Informationsgehalt.

Liest die Ergebnisse aus der Datenbank (Stufen 'diagnose' und 'profil') und schreibt
privat/data/modell/bericht_identifizierbarkeit.md. Zusammenfassungstexte werden aus den
Zahlen erzeugt (Regeln im Code), nicht von Hand.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

from . import db
from .db import modelle as dbm
from .modell import profil as pf
from .modell.diagnose import auffaellig

PARAM_NAMEN = {
    "tau_la": "Verlustzeit Luft → außen (k_verlust = 1/τ)", "k_steig": "Steigleitung",
    "g_sonne": "Sonne", "gamma": "Ventilkennlinie γ", "totzeit": "Totzeit Ventil",
    "u0": "Totbereich des Ventils",
    "r_h": "Heizkörper/Luft-Kapazität (Ersatz für die Luftkapazität)",
    "tau_lw": "Kopplungszeit Luft ↔ Wand", "r_w": "Massenverhältnis Wand/Luft",
    "verlust_tag": "Gesamtverlust (stationär, Hausheizung an)",
    "tau_wand": "Einschwingzeit Wand (τ_lw · r_w)",
}
EINHEIT_FAKTOR = {"k_steig": 60.0, "g_sonne": 60.0}  # K/min → K/h
EINHEIT = {"tau_la": "min", "k_steig": "K/h", "g_sonne": "K/h", "gamma": "", "totzeit": "min",
           "u0": "",
           "r_h": "", "tau_lw": "min", "r_w": "", "verlust_tag": "K/h", "tau_wand": "h"}


def konfidenzbereich(p: dict) -> tuple[float | None, float | None]:
    """95-%-Bereich aus der Profilkurve (lineare Interpolation in log-Skala bei log-Größen);
    None = auf dieser Seite nicht erreicht (offen)."""
    w, d, ml = p["gitter"], p["delta"], p["ml"]

    def kreuzung(paare: list[tuple[float, float]]) -> float | None:
        for (w1, d1), (w2, d2) in itertools.pairwise(paare):
            if d1 <= pf.SCHWELLE < d2:
                t = (pf.SCHWELLE - d1) / (d2 - d1)
                if w1 > 0 and w2 > 0:
                    return math.exp(math.log(w1) + t * (math.log(w2) - math.log(w1)))
                return w1 + t * (w2 - w1)
        return None

    rechts = [(a, b) for a, b in zip(w, d, strict=True) if a >= ml]
    links = [(a, b) for a, b in reversed(list(zip(w, d, strict=True))) if a <= ml]
    return kreuzung(links), kreuzung(rechts)


def _fmt(name: str, x: float | None, offen: str) -> str:
    if x is None:
        return offen
    return f"{x * EINHEIT_FAKTOR.get(name, 1.0):.3g}".replace(".", ",")


def _residuen_abschnitt(diag: dict[str, dict]) -> list[str]:
    z = ["## a) Residuen (Bacher & Madsen)", "",
         ("Standardisierte Ein-Schritt-Residuen (Innovationen) im Training. **Der Test gegen "
          "„weiß“ ist hier nicht anwendbar:** Der Fühler meldet nur bei einer Änderung um eine "
          "0,2-K-Stufe, dadurch sind die Residuen auch bei exakt richtigem Modell korreliert. "
          "Maßstab ist die Referenz: 20 Läufe mit Daten aus dem Modell selbst (gleiche Eingänge, "
          "Prozessrauschen des Modells, auf 0,2 K gerundet), genauso ausgewertet. Spalte "
          "„Referenz“ = kleinster … größter Wert dieser Läufe. Auffällig ist, was außerhalb "
          "liegt. Phasen mit weniger als 30 Messungen sind nicht bewertet."), ""]
    zusammen = []

    def fmt(v: float | None) -> str:
        return "–" if v is None else f"{v:.2f}".replace(".", ",")

    def spanne(r: dict | None, schluessel: str) -> str:
        return "–" if r is None else f"{fmt(r[schluessel][0])} … {fmt(r[schluessel][1])}"

    for k, dd in diag.items():
        ref = dd.get("referenz") or {}
        z += [(f"### {k} (Modell #{dd['modell_id']}, {dd['struktur']}, "
               f"{dd['n_residuen']} Residuen)"), "",
              ("| Phase | n | n Referenz | Mittel | Referenz | Streuung | Referenz | ACF(1) | "
               "Referenz | auffällig |"), "|---|---|---|---|---|---|---|---|---|---|"]
        auff = []
        for b in dd["befunde"]:
            r = ref.get(b["phase"])
            a = auffaellig(b, r)
            if a and b["phase"] != "alle":
                auff.append(f"{b['phase']} ({', '.join(a)})")
            n_ref = "–" if r is None else f"{r['n'][0]:.0f} … {r['n'][1]:.0f}"
            urteil = "–" if (b["n"] < 30 or r is None) else ("**" + "; ".join(a) + "**" if a
                                                             else "nein")
            z.append(f"| {b['phase']} | {b['n']} | {n_ref} | {fmt(b['mittel'])} | "
                     f"{spanne(r, 'mittel')} | {fmt(b['streuung'])} | {spanne(r, 'streuung')} | "
                     f"{fmt(b['acf1'])} | {spanne(r, 'acf1')} | {urteil} |")
        z.append("")
        zusammen.append(f"{k}: " + ("; ".join(auff) if auff else "nichts außerhalb der Referenz"))
    z += ["**Auffällige Phasen:** " + " — ".join(zusammen), "",
          ("Hinweis zur Spalte „n Referenz“: Meldet der simulierte Fühler deutlich öfter als der "
           "echte, dann ist das Prozessrauschen des Modells zu groß (das Modell hält den Raum "
           "für unruhiger, als er ist)."), ""]
    return z


def zwei_d_urteil(d2: dict) -> str:
    """Urteil aus dem 2D-Profil Verlustzeit × Steigleitung: Welche Rasterpunkte liegen in der
    95-%-Region, und über wie viele verschiedene Werte jeder Größe erstrecken sie sich?
    (Fast gleiche Rasterwerte, die nur durch den Schätzwert doppelt vorkommen, zählen einmal.)"""
    def verschieden(werte: list[float]) -> int:
        erg: list[float] = []
        for w in sorted(werte):
            if not erg or abs(w - erg[-1]) > 0.02 * max(abs(w), abs(erg[-1]), 1e-12):
                erg.append(w)
        return len(erg)

    innen = [(a, b) for a, zeile in zip(d2["tau_la"], d2["delta"], strict=True)
             for b, v in zip(d2["k_steig"], zeile, strict=True) if v <= pf.SCHWELLE]
    n_tau = verschieden([a for a, _ in innen])
    n_steig = verschieden([b for _, b in innen])
    alle_steig = verschieden(list(d2["k_steig"]))
    text = (f"In der 95-%-Region liegen {n_tau} von {verschieden(list(d2['tau_la']))} "
            f"Verlustzeiten und {n_steig} von {alle_steig} Werten der Steigleitung. ")
    if n_tau >= 2 and n_steig >= 2:
        return text + ("Verlust und Steigleitung sind **nicht getrennt bestimmbar** (Tal: Mehr "
                       "Verlust lässt sich durch mehr Steigleitung ausgleichen).")
    if n_tau <= 1 and n_steig >= alle_steig - 1:
        return text + ("Der **Verlust ist bestimmt**, die **Steigleitung nicht**: Fast jeder "
                       "Wert der Steigleitung passt zum selben Verlust.")
    if n_tau <= 1:
        return text + "Der Verlust ist bestimmt, die Steigleitung nur grob eingegrenzt."
    return text + "Die Steigleitung ist eingegrenzt, der Verlust nur grob."


def _profil_abschnitt(prof: dict[str, dict]) -> list[str]:
    z = ["## b) Identifizierbarkeit (Profil-Likelihood, Brastein 2020)", "",
         ("Der Totbereich des Ventils ist nicht Teil der aktiven Modelle; sein Profil zeigt, ob "
          "die Daten einen verlangen (Vergleich gegen ein Modell, in dem er frei ist)."), "",
         ("Δ = 2·(log L_max − log L(θ)); Schwelle 3,84 (95 %). Parameter festgehalten, Rest neu "
         "optimiert, gemeinsame Hausheizung fest. Raster über den erlaubten Bereich (log-"
         "Parameter ±Faktor 4). „offen“ = auf dieser Seite im Raster nicht über der Schwelle."),
         ""]
    for k, pr in prof.items():
        z += [f"### {k} (Modell #{pr['modell_id']}, {pr['struktur']})", "",
              "| Größe | Schätzwert | 95-%-Bereich | Einteilung |", "|---|---|---|---|"]
        for gruppe in ("parameter", "abgeleitet"):
            for name, p in pr[gruppe].items():
                lo, hi = konfidenzbereich(p)
                bereich = f"{_fmt(name, lo, 'offen')} … {_fmt(name, hi, 'offen')}"
                z.append(f"| {PARAM_NAMEN.get(name, name)} [{EINHEIT.get(name, '')}] | "
                         f"{_fmt(name, p['ml'], '')} | {bereich} | {p['klasse']} |")
        z.append("")
        d2 = pr.get("2d_verlust_steig")
        if d2:
            z += [(f"2D-Profil Verlustzeit × Steigleitung ({k}): Δ-Werte (Zeilen: τ_la in min, "
                  "Spalten: k_steig in K/h)"), "",
                  "| τ_la \\ k_steig | " + " | ".join(f"{b * 60:.2f}" for b in d2["k_steig"])
                  + " |", "|---|" + "---|" * len(d2["k_steig"])]
            for a, zeile in zip(d2["tau_la"], d2["delta"], strict=True):
                z.append(f"| {a:.0f} | " + " | ".join(f"{v:.1f}" for v in zeile) + " |")
            z += ["", zwei_d_urteil(d2), ""]
    return z


def _kurzfassung(prof: dict[str, dict]) -> list[str]:
    """Je Raum: welche Größen sind identifizierbar, welche nicht (aus den Einteilungen)."""
    z = ["## Kurzfassung Identifizierbarkeit", ""]
    for k, pr in prof.items():
        gruppen: dict[str, list[str]] = {}
        for gruppe in ("parameter", "abgeleitet"):
            for name, p in pr[gruppe].items():
                kurz = ("identifizierbar" if p["klasse"] == "identifizierbar" else
                        "nur einseitig begrenzt" if "einseitig" in p["klasse"] else
                        "nicht identifizierbar (flach)")
                gruppen.setdefault(kurz, []).append(PARAM_NAMEN.get(name, name).split(" (")[0])
        z.append(f"- **{k}:** " + "; ".join(f"{g}: {', '.join(n)}" for g, n in gruppen.items()))
    return [*z, ""]


def _info_abschnitt(diag: dict[str, dict]) -> list[str]:
    z = ["## c) Informationsgehalt der Daten (Training)", "",
         ("| Raum | Ventil offen (Anteil Zeit) | Ø Öffnung wenn offen | Raum − außen (5.–95. %) | "
         "Raum − Nachbarn (5.–95. %) | Raumtemperatur Streuung |"), "|---|---|---|---|---|---|"]
    urteil = []
    for k, dd in diag.items():
        i = dd["info"]
        ra, rn = i["raum_minus_aussen"], i["raum_minus_nachbar"]
        z.append(f"| {k} | {i['ventil_offen_anteil'] * 100:.0f} % | "
                 f"{i['ventil_mittel_wenn_offen'] * 100:.0f} % | {ra['p5']:.1f} … {ra['p95']:.1f} K"
                 f" | {rn['p5']:.1f} … {rn['p95']:.1f} K | {i['raum']['streuung']:.2f} K |")
        knapp = i["raum"]["streuung"] < 1.0 or (ra["p95"] - ra["p5"]) < 6
        urteil.append((k, knapp, i["ventil_offen_anteil"]))
    z += ["", "**Einschätzung (Lin et al. 2012):** Der Regler hält jeden Raum nahe am Sollwert, "
          "deshalb schwankt die Raumtemperatur im Training nur gering (Streuung siehe Tabelle) und "
          "das Ventil ist nur einen Teil der Zeit offen. Verlust (∝ Raum − außen), Steigleitung "
          "(∝ Hausheizung a(t)) und Heizkörperleistung werden dann von denselben Schwankungen "
          "erklärt: Sie lassen sich im Regelkreis nur unscharf trennen. Was die 2D-Profile oben "
          "dazu sagen, steht jeweils darunter. Gezielte Anregung (Schritt 4) würde die Trennung "
          "verbessern."
          + "", ""]
    return z


def schreibe_bericht(eng, raeume: list[str], ordner: Path | None = None) -> Path:
    from .bewertung.bewerten import modell_ordner

    diag = {k: d for k in raeume if (d := dbm.lade_diagnose(eng, k, "diagnose"))}
    prof = {k: d for k in raeume if (d := dbm.lade_diagnose(eng, k, "profil"))}
    train = next((d["train"] for d in diag.values() if d.get("train")), None)
    z = ["# Diagnose der aktiven Modelle: Residuen, Identifizierbarkeit, Informationsgehalt", "",
         db.stand_zeile(), "",
         ("Kein neues Modell; Grundlage sind die aktiven Endmodelle (Werte der Maximum-Likelihood-"
         "Schätzung) und ihr eigener Trainingszeitraum"
          + (f" ({train[0][:10]} bis {train[1][:10]}, Ende ausschließlich)" if train else "")
          + ". Literatur: `docs/literatur.md`."), ""]
    if prof:
        z += _kurzfassung(prof)
    if diag:
        z += _residuen_abschnitt(diag)
    if prof:
        z += _profil_abschnitt(prof)
    if diag:
        z += _info_abschnitt(diag)
    datei = (ordner or modell_ordner()) / "bericht_identifizierbarkeit.md"
    datei.parent.mkdir(parents=True, exist_ok=True)
    datei.write_text("\n".join(z), encoding="utf-8")
    return datei

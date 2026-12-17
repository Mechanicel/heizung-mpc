"""Prüfung eines neuen Rezepts aus dem Modellbau gegen das Rezept im Repo (nur Labor).

Schritte (einzeln aufrufbar, Ergebnisse unter <daten>/modell/rezept/):
  gegenprobe   Hausheizprofil direkt aus den Fühlermeldungen (ohne Modell) und im Vergleich
               mit dem freien Lauf beider Profile am Morgen
  walkforward  Varianten rollierend rechnen: „Basis“ (Rezept im Repo), „Profil neu“ (nur das
               Hausheizprofil getauscht), „WZ Wandverlust“ (dazu WZ mit Wandverlust),
               „Lab-Rezept“ (Strukturen und Profil des Modellbaus)
  profil       Profil-Likelihood der vier Zeiten des Hausheizprofils
  nachwaerme   Nachwärme-Prüffälle aus der privaten Konfiguration (Training ohne den Falltag)
  bericht      Berichte neu schreiben

Es wird nichts aktiviert und `config/aktive_modelle.toml` nicht verändert.
"""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import db
from .aktive_modelle import lade_rezepte_mit_verlauf as lade_rezepte
from .bewertung import walkforward as wf
from .db import modelle as dbm
from .entitaeten import RAEUME_MIT_VERLAUF as RAEUME
from .entitaeten import RAUMNAMEN
from .konfig import modell_ordner
from .modell import hausprofil as hp
from .modell import raummodell as rm
from .modell.parallel import verteile
from .modell.raumdaten import TRAIN, lade_raumdaten
from .modell.rezept import BEGINN, GEMEINSAM, Rezept, trainiere_rezept
from .modell.schaetzung import FitErgebnis, Modell

V_BASIS, V_PROFIL, V_WAND, V_LAB = "Basis", "Profil neu", "WZ Wandverlust", "Lab-Rezept"
NACH_FEST = ("fuehler_versatz", "k_nw")
ZEITEN = {"p_start": "Pausenbeginn", "p_ende": "Pausenende (Anlauf beginnt)",
          "tau_ab": "Abklingzeit nach Pausenbeginn", "tau_an": "Rampe nach Pausenende"}


def ordner() -> Path:
    o = modell_ordner() / "rezept"
    o.mkdir(parents=True, exist_ok=True)
    return o


def uhr(h: float | None) -> str:
    if h is None or not np.isfinite(h):
        return "–"
    m = round((h % 24) * 60)
    return f"{m // 60 % 24:02d}:{m % 60:02d}"


def _wert(name: str, v: float | None) -> str:
    if v is None or not np.isfinite(v):
        return "offen"
    return uhr(v) if name in ("p_start", "p_ende") else f"{v:.0f} min"


# ---------------------------------------------------------------- Rezepte


def modellbau_ergebnis(eng) -> tuple[dict, dict[str, float], dict[str, FitErgebnis]]:
    """Protokoll des letzten Modellbaus, seine gemeinsamen Parameter und die Raum-Fits der
    Stufe, aus der sie stammen."""
    prot = dbm.lade_protokoll(eng)
    if prot is None:
        raise RuntimeError("Kein Modellbau in dieser Datenbank (erst `fit --neu`).")
    if prot["C2"]["angenommen"] or prot["C3"]["angenommen"]:
        raise NotImplementedError("Steigleitung je Raum bzw. k_nw gemeinsam ist hier nicht "
                                  "vorgesehen.")
    gem = {n: float(v) for n, v in prot["gemeinsam"].items()}
    stufe = "D" if prot["D"]["angenommen"] else "C"
    raeume = list(prot["raeume"])
    st = dbm.lade_stufen(eng, stufe, raeume, TRAIN)
    if st is None:
        raise RuntimeError(f"Zwischenstand der Stufe {stufe} fehlt.")
    return prot, gem, {k: FitErgebnis.aus_dict(v["fit"]) for k, v in st.items()}


def varianten(eng) -> dict[str, dict[str, Rezept]]:
    prot, gem, _ = modellbau_ergebnis(eng)
    basis = lade_rezepte()
    for r in basis.values():
        r.name = V_BASIS
    ohne_tagesgang = {n: 0.0 for n in rm.TAGESGANG if n not in gem}
    profil = {k: replace(r, name=V_PROFIL, start=r.start | ohne_tagesgang | gem)
              for k, r in basis.items()}
    wand = {"WZ": replace(profil["WZ"], name=V_WAND, struktur="LHWT+")}
    lab = {k: Rezept(V_LAB, f["struktur"], tuple(f["zusatz"]),
                     {n: float(v) for n, v in (f["werte"] | f["werte_ml"]).items()
                      if isinstance(v, (int, float))}, NACH_FEST, 0)
           for k, f in prot["final"].items()}
    return {V_BASIS: basis, V_PROFIL: profil, V_WAND: wand, V_LAB: lab}


# ---------------------------------------------------------------- Gegenprobe


FENSTER = {"morgen": (1.0, 5.0), "abend": (21.5, 4.5)}  # Beginn (h), Dauer (h)


def _w_gegenprobe(k: str, rezepte: dict[str, dict]) -> dict:
    d = lade_raumdaten(k)
    mo, ab, rate = hp.morgen_ereignisse(d), hp.abend_ereignisse(d), hp.stufenrate(d)
    erg = {"k": k, "morgen": mo.to_dict("records"), "abend": ab.to_dict("records"),
           "rate": rate.to_dict("list"), "a": {}}
    modelle = {}
    for name, rz in rezepte.items():
        r = Rezept(**rz)
        werte, _ml, _c = trainiere_rezept(d, r, (BEGINN, TRAIN[1]))
        modelle[name] = Modell(rm.STRUKTUREN[r.struktur], werte)
        erg.setdefault("modell_rate", {})[name] = hp.modell_rate(d, modelle[name]).to_dict("list")
        # a(t) wird minutenweise fortgeschrieben: zwei Tage am Stück rechnen (der erste zum
        # Einschwingen), vom zweiten jede fünfte Minute zeigen
        a_t = rm.hausheizung(np.tile(np.arange(1440.0), 2), werte)
        erg["a"][name] = [float(x) for x in a_t[1440::5]]
    erg["kurven"] = {f: hp.mittlere_kurven(d, modelle, *FENSTER[f]) for f in FENSTER}
    return erg


def gegenprobe(eng, kerne: int = 4, ausgabe=print) -> dict:
    v = varianten(eng)
    auftraege = [(k, {n: asdict(v[n][k]) for n in (V_BASIS, V_PROFIL)}) for k in RAEUME]
    erg = {r["k"]: r for r in verteile(_w_gegenprobe, auftraege, kerne, ausgabe)}
    (ordner() / "gegenprobe.json").write_text(json.dumps(erg), encoding="utf-8")
    ausgabe("Gegenprobe gerechnet: " + ", ".join(f"{k} {len(e['morgen'])} Morgen"
                                                 for k, e in erg.items()))
    return erg


# ---------------------------------------------------------------- Profil-Likelihood


def profil(eng, kerne: int = 4, ausgabe=print) -> dict:
    prot, gem, fits = modellbau_ergebnis(eng)
    alt = {n: v for n, v in lade_rezepte()["WZ"].start.items() if n in GEMEINSAM}
    punkte = {
        "bisheriges Profil komplett (Rezept „Basis“, alle gemeinsamen Werte fest)":
            {n: alt[n] for n in gem if n in alt},
        "bisheriger Anlauf (Pausenende und Rampe wie „Basis“, Rest frei)":
            {"p_ende": alt["p_ende"], "tau_an": alt["tau_an"]},
    }
    erg = hp.profil_gemeinsam(list(prot["raeume"]), fits, gem, rm.HAUSHEIZUNG, punkte,
                              kerne=kerne, ausgabe=ausgabe)
    erg["alt"] = alt
    (ordner() / "profil.json").write_text(json.dumps(erg), encoding="utf-8")
    return erg


# ---------------------------------------------------------------- Walk-Forward


def walkforward(eng, kerne: int = 4, ausgabe=print, nur: list[str] | None = None) -> None:
    for name, rezepte in varianten(eng).items():
        if nur and name not in nur:
            continue
        wf.walkforward(eng, list(rezepte), rezepte, kerne=kerne, ausgabe=ausgabe)


def urteil_tabelle(basis: str, namen: list[str], horizonte: tuple[int, ...] = (60, 120)
                   ) -> pd.DataFrame:
    """Je Variante und Raum: Differenz der mittleren Abweichung (neu − alt) mit 90-%-Intervall
    für „ruhig“ und „mit Änderung“; Regel aus PLAN.md erfüllt, wenn beide „nicht schlechter“."""
    b = wf.lade(basis)
    zeilen = []
    for name in namen:
        n = wf.lade(name)
        for h in horizonte:
            g = wf.gepaarter_vergleich(b, n, h)
            for raum, t in g.groupby("Raum", sort=False):
                z = {"Variante": name, "Horizont": h, "Raum": raum}
                for _, s in t.iterrows():
                    z[s["Situation"]] = (f"{s['Differenz']:+.3f} "
                                         f"[{s['90 % von']:+.3f}; {s['90 % bis']:+.3f}]")
                z["nicht schlechter"] = "ja" if t["nicht schlechter"].all() else "nein"
                z["besser"] = ", ".join(t.loc[t["besser"], "Situation"]) or "–"
                zeilen.append(z)
    return pd.DataFrame(zeilen)


def bericht_walkforward() -> Path:
    vorhanden = [n for n in (V_PROFIL, V_WAND, V_LAB)
                 if (wf.ordner() / f"{wf._dateiname(n)}.parquet").exists()]
    u = urteil_tabelle(V_BASIS, vorhanden)
    vor = ["## Urteil nach der Regel aus PLAN.md", "",
           ("Differenz der mittleren Abweichung in K (neu − alt, negativ = besser) mit "
           "90-%-Intervall aus dem Block-Bootstrap über Halbtage. „nicht schlechter“ gilt, wenn "
           "in beiden Situationen (Mittel ≤ 0 oder Intervall enthält 0) und obere Grenze "
           "≤ +0,02 K. Die Regel ist für 60 min festgelegt; 120 min steht zur Einordnung "
           "daneben."), "",
           "- **Profil neu:** Rezept „Basis“, nur das Hausheizprofil aus dem Lab-Modellbau.",
           ("- **WZ Wandverlust:** wie „Profil neu“, im Wohnzimmer zusätzlich Wandverlust "
           "(Struktur LHWT+); nur das Wohnzimmer gerechnet."),
           ("- **Lab-Rezept:** Strukturen, Zusätze und Profil so, wie sie der Modellbau im "
           "Labor gewählt hat."), "", wf._tab(u), ""]
    if V_WAND in vorhanden and V_PROFIL in vorhanden:
        p, w = wf.lade(V_PROFIL), wf.lade(V_WAND)
        for h in (60, 120):
            vor += [(f"### Wohnzimmer: Wandverlust allein („WZ Wandverlust“ gegen „Profil neu“), "
                    f"{h} min"), "", wf._tab(wf.gepaarter_vergleich(p[p["raum"] == "WZ"], w, h), 4),
                    ""]
    vor += [("Einschränkung: Das Hausheizprofil beider Rezepte wurde mit Daten bis 05.12. "
            "geschätzt, die Testtage 04. und 05.12. liegen also in seinem Trainingszeitraum "
            "(betrifft alle Varianten gleich). Drei Testtage sind wenig."), ""]
    return wf.bericht(V_BASIS, vorhanden, datei=ordner() / "bericht_rezept_walkforward.md",
                      vorspann=vor)


# ---------------------------------------------------------------- Bericht Hausheizprofil


def _median_uhr(werte) -> str:
    x = np.asarray([v for v in werte if v is not None and np.isfinite(v)], dtype=float)
    return uhr(float(np.median(x))) if len(x) else "–"


def _spanne(werte) -> str:
    x = np.asarray([v for v in werte if v is not None and np.isfinite(v)], dtype=float)
    if len(x) == 0:
        return "–"
    return f"{uhr(float(np.median(x)))} ({uhr(float(x.min()))}–{uhr(float(x.max()))}, n = {len(x)})"


def _dauer(werte) -> str:
    x = np.asarray([v for v in werte if v is not None and np.isfinite(v)], dtype=float) * 60
    if len(x) == 0:
        return "–"
    return f"{np.median(x):.0f} min ({x.min():.0f}–{x.max():.0f}, n = {len(x)})"


def _profil_abschnitt(pr: dict) -> list[str]:
    alt = pr["alt"]
    z = ["## a) Profil-Likelihood der vier Zeiten", "",
         ("Ein Wert wird festgehalten, alle anderen gemeinsamen Parameter (auch der Tagesgang) "
          "und alle Raumparameter werden neu geschätzt. Δ = 2·(Σ log L_max − Σ log L) über "
          "alle vier Räume; über 3,84 liegt ein Wert außerhalb des 95-%-Bereichs."), "",
         "![Profil-Likelihood](profil.png)", "",
         "| Größe | Bestwert | 95-%-Bereich | Einteilung | „Basis“ | Δ bei „Basis“ |",
         "|---|---|---|---|---|---|"]
    for name, p in pr["parameter"].items():
        b = p["bereich"]
        d_alt = float(np.interp(alt[name], p["gitter"], p["delta"]))
        rand = alt[name] < p["gitter"][0] or alt[name] > p["gitter"][-1]
        z.append(f"| {ZEITEN[name]} | {_wert(name, b['bestwert'])} | "
                 f"{_wert(name, b['von'])} bis {_wert(name, b['bis'])} | {b['klasse']} | "
                 f"{_wert(name, alt[name])} | {'>' if rand else ''}{d_alt:.1f} |")
    z += ["", "Rasterpunkte (Δ je festgehaltenem Wert):", ""]
    for name, p in pr["parameter"].items():
        z.append(f"- {ZEITEN[name]}: " + ", ".join(
            f"{_wert(name, w)} → {d:.1f}" for w, d in zip(p["gitter"], p["delta"], strict=True)))
    z += ["", "Mehrere Werte zugleich festgehalten:", ""]
    for titel, p in pr["punkte"].items():
        df = len(p["fest"])
        from scipy.stats import chi2

        z.append(f"- {titel}: Δ = {p['delta']:.1f} bei {df} festen Werten "
                 f"(p = {chi2.sf(p['delta'], df):.2g})")
    if pr["ll_best"] > pr["ll_ref"] + 0.05:
        z += ["", (f"Hinweis: Ein Rasterpunkt lag um {pr['ll_best'] - pr['ll_ref']:.2f} über der "
                  "Referenz (die Schätzung im Modellbau war dort noch nicht ganz am Optimum); "
                  "Bezug für Δ ist der beste gefundene Wert.")]
    return [*z, ""]


def _kurven_tabelle(ku: dict) -> tuple[list[str], dict[str, float]]:
    """Steigung je halbe Stunde (Daten und Modelle) und die mittlere Abweichung der
    Modellkurve von der Datenkurve (RMS in K, Niveau am Fensteranfang abgeglichen)."""
    if ku["n"] == 0:
        return ["Kein Fenster mit durchgehender Ruhe.", ""], {}
    daten = hp.steigungen(ku["uhr"], ku["daten"], ku["start"])
    namen = list(ku["modell"])
    z = ["| ab Uhrzeit | Fühler (K/h) | " + " | ".join(f"{n} (K/h)" for n in namen) + " |",
         "|---|---|" + "---|" * len(namen)]
    st = {n: hp.steigungen(ku["uhr"], ku["modell"][n]) for n in namen}
    for i, r in daten.iterrows():
        z.append(f"| {uhr(r['uhr'])} | {r['steigung']:+.2f} | "
                 + " | ".join(f"{st[n]['steigung'].iloc[i]:+.2f}" for n in namen) + " |")
    y = np.asarray(ku["daten"]) - ku["daten"][0]
    rms = {n: float(np.sqrt(np.mean((np.asarray(ku["modell"][n]) - ku["modell"][n][0] - y) ** 2)))
           for n in namen}
    rms_st = {n: float(np.sqrt(np.mean((st[n]["steigung"] - daten["steigung"]) ** 2)))
              for n in namen}
    z += ["", "Abweichung der Modellkurve vom Fühler über das ganze Fenster (RMS, Niveau am "
              "Anfang abgeglichen): " + ", ".join(f"{n} {rms[n]:.3f} K" for n in namen)
          + "; der Steigungen: " + ", ".join(f"{n} {rms_st[n]:.2f} K/h" for n in namen) + ".", ""]
    return z, rms


def _morgen_abschnitt(gp: dict, alt: dict, neu: dict) -> list[str]:
    z = ["## b) Gegenprobe aus den Fühlermeldungen: Anlauf am Morgen", "",
         ("Bedingung: Ventil seit mindestens 60 min zu, kein Fenster offen (auch nicht "
          "vermutet), kein Kochen, Daten in Ordnung („Ruhe“). Geschätztes Pausenende: „Basis“ "
          f"{uhr(alt['p_ende'])} mit Rampe {alt['tau_an']:.0f} min, neu {uhr(neu['p_ende'])} "
          f"mit Rampe {neu['tau_an']:.0f} min."), "",
         ("**Wichtig:** Bei geschlossenem Ventil *steigt* die Temperatur morgens meist gar "
          "nicht; der Raum kühlt nur langsamer ab, sobald die Steigleitung wieder warm wird. "
          "Einen „Beginn des Anstiegs“ je Tag gibt es deshalb nur an einzelnen Morgen. "
          "Aussagekräftiger ist die mittlere Kurve über alle ruhigen Nächte: Der Knick zeigt, "
          "wann die Hausheizung wieder Wärme liefert, und daneben steht, was die beiden "
          "Profile für dieselben Nächte vorhersagen (freier Lauf ab 01:00, trainiert bis "
          "05.12.)."), "", "![Morgen](morgen.png)", ""]
    for k in ("WZ", "AZ"):
        ku = gp[k]["kurven"]["morgen"]
        z += [f"### {RAUMNAMEN[k]}: mittlere Kurve 01:00–06:00 über {ku['n']} Nächte", ""]
        z += _kurven_tabelle(ku)[0]
        mo = pd.DataFrame(gp[k]["morgen"])
        if len(mo) == 0:
            continue
        z += [f"Je Morgen (Ruhe von 01:30 bis mindestens 05:00, {len(mo)} Morgen):", "",
              ("| Tag | fallende Meldungen 01:30–03:30 | 03:30–05:30 | letzte fallende | "
              "1. steigende | 2. steigende | Ruhe bis |"), "|---|---|---|---|---|---|---|"]
        for _, r in mo.iterrows():
            z.append(f"| {r['tag']} | {r['ab_frueh']:.0f} | {r['ab_spaet']:.0f} | "
                     f"{uhr(r['ab_letzte'])} | {uhr(r['auf1'])} | {uhr(r['auf2'])} | "
                     f"{uhr(r['ruhe_bis'])} |")
        z += ["", (f"- Fallende Meldungen je Morgen: {mo['ab_frueh'].mean():.1f} in 01:30–03:30, "
                  f"{mo['ab_spaet'].mean():.1f} in 03:30–05:30."),
              f"- Letzte fallende Meldung: {_spanne(mo['ab_letzte'])}",
              f"- Erste steigende Meldung bei geschlossenem Ventil: {_spanne(mo['auf1'])}", ""]
    return z


def _abend_abschnitt(gp: dict, alt: dict, neu: dict) -> list[str]:
    z = ["## b) Gegenprobe: Pausenbeginn am Abend", "",
         (f"Geschätzter Pausenbeginn: „Basis“ {uhr(alt['p_start'])} (Abklingen "
          f"{alt['tau_ab']:.0f} min), neu {uhr(neu['p_start'])} ({neu['tau_ab']:.0f} min). "
          "Abends ist die Gegenprobe nur im Arbeitszimmer möglich: Dort wird abends kaum "
          "geheizt, die Ruhe beginnt früh. Im Wohnzimmer schließt das Ventil erst mit dem "
          "Nacht-Soll um 23:00, also etwa gleichzeitig mit dem Pausenbeginn; die Abkühlung "
          "des Heizkörpers und der Pausenbeginn lassen sich dort nicht trennen."), "",
         "![Abend](abend.png)", ""]
    for k in ("WZ", "AZ"):
        ku = gp[k]["kurven"]["abend"]
        z += [f"### {RAUMNAMEN[k]}: mittlere Kurve 21:30–02:00 über {ku['n']} Abende", ""]
        z += _kurven_tabelle(ku)[0]
        ab = pd.DataFrame(gp[k]["abend"])
        if len(ab) == 0:
            continue
        z += ["Je Abend (fallende Meldungen in Ruhe, 21:00–02:30):", "",
              "| Abend | Ruhe ab | 1. fallende Meldung | 2. | 3. |", "|---|---|---|---|---|"]
        for _, r in ab.iterrows():
            z.append(f"| {r['tag']} | {uhr(r['ruhe_ab'])} | {uhr(r['ab1'])} | {uhr(r['ab2'])} | "
                     f"{uhr(r['ab3'])} |")
        z.append("")
    return z


def _zahl(x) -> float:
    return float("nan") if x is None else float(x)


def _raten_vergleich(gp_raum: dict, von: float, bis: float) -> tuple[pd.DataFrame, dict]:
    """Gemessene Änderung (Fühlerstufen) und vom Modell erwartete Änderung je 30-min-Fenster
    in denselben Ruhe-Minuten; dazu die mit der Beobachtungszeit gewichtete RMS-Abweichung."""
    r = gp_raum["rate"]
    zeilen = []
    for h in np.arange(von, bis, 0.5):
        i = round((h % 24) * 2)
        z = {"uhr": float(h), "stunden": r["minuten"][i] / 60.0, "fuehler": _zahl(r["rate"][i])}
        for name, mr in gp_raum.get("modell_rate", {}).items():
            z[name] = _zahl(mr["rate"][i])
        zeilen.append(z)
    t = pd.DataFrame(zeilen)
    ok = t["fuehler"].notna()
    rms = {}
    for name in gp_raum.get("modell_rate", {}):
        sel = ok & t[name].notna()
        if sel.any():
            rms[name] = float(np.sqrt(np.average((t.loc[sel, name] - t.loc[sel, "fuehler"]) ** 2,
                                                 weights=t.loc[sel, "stunden"])))
    return t, rms


def _raten_abschnitt(gp: dict) -> list[str]:
    z = ["## Änderung des Fühlers nach Uhrzeit: gemessen gegen beide Profile", "",
         ("Gemessen: (steigende − fallende Meldungen) · 0,2 K je Stunde Beobachtungszeit, in "
          "30-min-Fenstern, über alle Tage, nur Ruhe-Minuten. Modell: was es in genau diesen "
          "Minuten als Änderung erwartet (Ableitung am gefilterten Zustand). Diese Auswertung "
          "nutzt alle Nächte, auch solche, in denen die Ruhe unterbrochen war. Bei wenigen "
          "Stunden Beobachtungszeit ist die gemessene Rate grob: Eine einzelne Meldung in "
          "4 Stunden sind 0,05 K/h."), ""]
    for titel, von, bis in (("Morgen", 1.0, 7.0), ("Abend und Nacht", 20.0, 26.0)):
        for k in ("WZ", "AZ"):
            t, rms = _raten_vergleich(gp[k], von, bis)
            namen = list(rms)
            z += [f"### {titel}, {RAUMNAMEN[k]}", "",
                  "| ab Uhrzeit | Beobachtung (h) | Fühler (K/h) | "
                  + " | ".join(f"{n} (K/h)" for n in namen) + " |",
                  "|---|---|---|" + "---|" * len(namen)]
            for _, r in t.iterrows():
                if not np.isfinite(r["fuehler"]):
                    continue
                z.append(f"| {uhr(r['uhr'])} | {r['stunden']:.1f} | {r['fuehler']:+.2f} | "
                         + " | ".join(f"{r[n]:+.2f}" for n in namen) + " |")
            z += ["", "Abweichung Modell − Fühler über diese Fenster (RMS, gewichtet mit der "
                      "Beobachtungszeit): " + ", ".join(f"{n} {v:.2f} K/h" for n, v in rms.items())
                  + ".", ""]
    z += ["### Vergleich: Räume ohne Steigleitung (nur gemessen, K/h)", "",
          "| ab Uhrzeit | " + " | ".join(RAEUME) + " |", "|---|" + "---|" * len(RAEUME)]
    for h in [*np.arange(1.0, 7.0, 0.5), *np.arange(20.0, 26.0, 0.5)]:
        i = round((h % 24) * 2)
        zellen = []
        for k in RAEUME:
            rate, minuten = _zahl(gp[k]["rate"]["rate"][i]), gp[k]["rate"]["minuten"][i]
            zellen.append("–" if not np.isfinite(rate) else f"{rate:+.2f} ({minuten / 60:.0f} h)")
        z.append(f"| {uhr(h)} | " + " | ".join(zellen) + " |")
    return [*z, ""]


def _kurzfassung(pr: dict | None, gp: dict | None, neu: dict, alt: dict) -> list[str]:
    z = ["## Kurzfassung", ""]
    if pr is not None:
        for name, p in pr["parameter"].items():
            b = p["bereich"]
            d_alt = float(np.interp(alt[name], p["gitter"], p["delta"]))
            z.append(f"- **{ZEITEN[name]}:** {_wert(name, b['bestwert'])}, 95-%-Bereich "
                     f"{_wert(name, b['von'])} bis {_wert(name, b['bis'])} → {b['klasse']}. "
                     f"Der Wert aus „Basis“ ({_wert(name, alt[name])}) liegt "
                     f"{'außerhalb' if d_alt > hp.SCHWELLE else 'innerhalb'} (Δ = {d_alt:.1f}).")
    if gp is not None:
        for fenster, titel in (("morgen", "Morgen 01:00–06:00"), ("abend", "Abend 21:30–02:00")):
            for k in ("WZ", "AZ"):
                ku = gp[k]["kurven"][fenster]
                rms = _kurven_tabelle(ku)[1]
                if rms:
                    z.append(f"- **Gegenprobe {RAUMNAMEN[k]}, {titel}** (mittlere Kurve über "
                             f"{ku['n']} durchgehend ruhige Nächte): Abweichung "
                             + ", ".join(f"{n} {v:.3f} K" for n, v in rms.items()) + ".")
        for titel, von, bis in (("Morgen 01:00–07:00", 1.0, 7.0), ("Abend 20:00–02:00", 20.0, 26.0)):
            for k in ("WZ", "AZ"):
                rms = _raten_vergleich(gp[k], von, bis)[1]
                if rms:
                    z.append(f"- **Gegenprobe {RAUMNAMEN[k]}, {titel}** (Änderung je Uhrzeit, "
                             "alle Ruhe-Minuten): Abweichung "
                             + ", ".join(f"{n} {v:.2f} K/h" for n, v in rms.items()) + ".")
    return [*z, ""]


def _plots(pr: dict | None, gp: dict | None, alt: dict, neu: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    o = ordner()
    if pr is not None:
        fig, achsen = plt.subplots(1, 4, figsize=(15, 3.6))
        for ax, (name, p) in zip(achsen, pr["parameter"].items(), strict=True):
            ax.plot(p["gitter"], p["delta"], "o-", color="#1f6f8b")
            ax.axhline(hp.SCHWELLE, color="#c0392b", ls="--", lw=1)
            ax.axvline(alt[name], color="#7f8c8d", ls=":", lw=1.5)
            ax.set_ylim(0, min(max(max(p["delta"]) * 1.05, 6.0), 40.0))
            ax.set_title(ZEITEN[name], fontsize=10)
            ax.set_xlabel("Uhrzeit (h)" if name.startswith("p_") else "min")
            if not name.startswith("p_"):
                ax.set_xscale("log")
        achsen[0].set_ylabel("Δ = 2·(log L_max − log L)")
        fig.suptitle("Profil-Likelihood Hausheizung (rot: 95-%-Schwelle, grau gepunktet: "
                     "Wert aus „Basis“)", fontsize=10)
        fig.tight_layout()
        fig.savefig(o / "profil.png", dpi=110)
        plt.close(fig)
    if gp is None:
        return
    farben = {V_BASIS: "#7f8c8d", V_PROFIL: "#c0392b"}
    for fenster, datei in (("morgen", "morgen.png"), ("abend", "abend.png")):
        fig, achsen = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
        for zeile, k in enumerate(("WZ", "AZ")):
            ku = gp[k]["kurven"][fenster]
            ax, ax_a = achsen[zeile]
            von, dauer = FENSTER[fenster]
            t = np.arange(0.0, 24.0, 5 / 60)
            tt = np.where((von >= 12) & (t < 12), t + 24, t)
            reihenfolge = np.argsort(tt)
            sel = (tt[reihenfolge] >= von) & (tt[reihenfolge] <= von + dauer)
            for name, farbe in farben.items():
                a_t = np.asarray(gp[k]["a"][name])[reihenfolge][sel]
                ax_a.plot(tt[reihenfolge][sel], a_t, color=farbe, lw=1.8, label=f"a(t) {name}")
            ax_a.set_ylim(0, 1.3)
            ax_a.set_title(f"{k}: Hausheizung a(t) der beiden Profile", fontsize=10)
            ax_a.legend(fontsize=8)
            if ku["n"] == 0:
                ax.set_title(f"{k}: kein Fenster mit durchgehender Ruhe", fontsize=10)
                continue
            x = np.asarray(ku["uhr"])
            ax.plot(np.r_[von, x], np.r_[0.0, np.asarray(ku["daten"]) - ku["start"]], "k-",
                    lw=2.2, label=f"Fühler, Mittel über {ku['n']} Nächte")
            for name, farbe in farben.items():
                y = np.asarray(ku["modell"][name])
                # Niveau am Fensteranfang abgleichen (erster Punkt wie die Daten)
                ax.plot(x, y - y[0] + (ku["daten"][0] - ku["start"]), color=farbe, lw=1.8,
                        label=f"freier Lauf {name}")
            ax.set_ylabel("K relativ zum Fensteranfang")
            ax.set_title(f"{k}: mittlere Temperatur bei geschlossenem Ventil", fontsize=10)
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
        for ax in achsen[-1]:
            ax.set_xlabel("Uhrzeit (h; über 24 = nach Mitternacht)")
        fig.tight_layout()
        fig.savefig(o / datei, dpi=100)
        plt.close(fig)


def bericht_hausprofil(eng) -> Path:
    o = ordner()
    pr = json.loads((o / "profil.json").read_text(encoding="utf-8")) \
        if (o / "profil.json").exists() else None
    gp = json.loads((o / "gegenprobe.json").read_text(encoding="utf-8")) \
        if (o / "gegenprobe.json").exists() else None
    _prot, neu, _fits = modellbau_ergebnis(eng)
    alt = {n: v for n, v in lade_rezepte()["WZ"].start.items() if n in GEMEINSAM}
    if pr is not None:
        neu = {**neu, **pr["gem_ref"]}
        for p in pr["parameter"].values():  # Einteilung aus den gespeicherten Kurven neu bilden
            p["bereich"] = hp.bereich_95(p["gitter"], p["delta"])
    _plots(pr, gp, alt, neu)
    z = ["# Prüfung des Hausheizprofils", "", db.stand_zeile(), "",
         ("Das Hausheizprofil a(t) gilt für alle Räume gemeinsam: Pausenbeginn, Pausenende, "
          "Abklingzeit, Rampe und ein Tagesgang. Der Modellbau im Labor (bereinigte Daten, "
          f"Training 28.11.–05.12.) schätzt das Pausenende auf {uhr(neu['p_ende'])} mit Rampe "
          f"{neu['tau_an']:.0f} min; im Rezept „Basis“ stehen {uhr(alt['p_ende'])} und "
          f"{alt['tau_an']:.0f} min."), "",
         *_kurzfassung(pr, gp, neu, alt)]
    if pr is not None:
        z += _profil_abschnitt(pr)
    else:
        z += ["## a) Profil-Likelihood", "", "Noch nicht gerechnet.", ""]
    if gp is not None:
        z += _morgen_abschnitt(gp, alt, neu) + _abend_abschnitt(gp, alt, neu) \
            + _raten_abschnitt(gp)
    datei = o / "bericht_hausprofil.md"
    datei.write_text("\n".join(z), encoding="utf-8")
    return datei


def lauf(eng, schritte: list[str], kerne: int = 4, ausgabe=print,
         nur: list[str] | None = None) -> None:
    for s in schritte:
        ausgabe(f"== Schritt {s}")
        if s == "gegenprobe":
            gegenprobe(eng, kerne, ausgabe)
            ausgabe(f"Bericht: {bericht_hausprofil(eng)}")
        elif s == "walkforward":
            walkforward(eng, kerne, ausgabe, nur)
            ausgabe(f"Bericht: {bericht_walkforward()}")
        elif s == "profil":
            profil(eng, kerne, ausgabe)
            ausgabe(f"Bericht: {bericht_hausprofil(eng)}")
        elif s == "nachwaerme":
            from .bewertung import nachwaerme as nw

            v = varianten(eng)
            erg = nw.rechne({n: v[n] for n in (nur or [V_BASIS, V_PROFIL, V_LAB])}, kerne,
                            ausgabe)
            if erg:
                (ordner() / "nachwaerme.json").write_text(json.dumps(erg), encoding="utf-8")
                ausgabe(f"Bericht: {nw.bericht(erg, ordner(), db.stand_zeile())}")
        elif s == "bericht":
            ausgabe(f"Bericht: {bericht_hausprofil(eng)}")
            ausgabe(f"Bericht: {bericht_walkforward()}")
        else:
            raise ValueError(f"Unbekannter Schritt: {s}")

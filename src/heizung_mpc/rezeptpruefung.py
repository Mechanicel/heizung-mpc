"""Prüfung eines neuen Rezepts aus dem Modellbau gegen das Rezept im Repo (nur Labor).

Schritte (einzeln aufrufbar, Ergebnisse unter <daten>/modell/rezept/):
  gegenprobe   Hausheizprofil direkt aus den Fühlermeldungen (ohne Modell) und im Vergleich
               mit dem freien Lauf beider Profile am Morgen
  walkforward  Varianten rollierend rechnen: „Basis“ (Rezept im Repo), „Profil neu“ (nur das
               Hausheizprofil getauscht), „WZ Wandverlust“ (dazu WZ mit Wandverlust),
               „Lab-Rezept“ (Strukturen und Profil des Modellbaus)
  profil       Profil-Likelihood der vier Zeiten des Hausheizprofils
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
from .aktive_modelle import lade_rezepte
from .bewertung import walkforward as wf
from .bewertung.walkforward import BEGINN, GEMEINSAM, Rezept, trainiere_rezept
from .db import modelle as dbm
from .entitaeten import RAEUME, RAUMNAMEN
from .modell import hausprofil as hp
from .modell import raummodell as rm
from .modell.modellbau import _parallel
from .modell.raumdaten import TRAIN, lade_raumdaten
from .modell.schaetzung import FitErgebnis, Modell

V_BASIS, V_PROFIL, V_WAND, V_LAB = "Basis", "Profil neu", "WZ Wandverlust", "Lab-Rezept"
NACH_FEST = ("fuehler_versatz", "k_nw")
ZEITEN = {"p_start": "Pausenbeginn", "p_ende": "Pausenende (Anlauf beginnt)",
          "tau_ab": "Abklingzeit nach Pausenbeginn", "tau_an": "Rampe nach Pausenende"}


def ordner() -> Path:
    from .bewertung.bewerten import modell_ordner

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


def _w_gegenprobe(k: str, rezepte: dict[str, dict], verluste: dict | None = None) -> dict:
    d = lade_raumdaten(k)
    mo, ab, rate = hp.morgen_ereignisse(d), hp.abend_ereignisse(d), hp.stufenrate(d)
    erg = {"k": k, "morgen": mo.to_dict("records"), "abend": ab.to_dict("records"),
           "rate": rate.to_dict("list"), "modell": {}, "a": {}}
    for name, rz in rezepte.items():
        r = Rezept(**rz)
        werte, _ml, _c = trainiere_rezept(d, r, (BEGINN, TRAIN[1]))
        m = Modell(rm.STRUKTUREN[r.struktur], werte)
        tage = list(mo["tag"]) if len(mo) else []
        erg["modell"][name] = hp.modell_morgen(d, m, tage).to_dict("records")
        erg["a"][name] = [float(x) for x in rm.hausheizung(np.arange(0.0, 1440.0, 5.0), werte)]
    return erg


def gegenprobe(eng, kerne: int = 4, ausgabe=print) -> dict:
    v = varianten(eng)
    auftraege = [(k, {n: asdict(v[n][k]) for n in (V_BASIS, V_PROFIL)}) for k in RAEUME]
    erg = {r["k"]: r for r in _parallel(_w_gegenprobe, auftraege, kerne, ausgabe)}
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


def _morgen_abschnitt(gp: dict, alt: dict, neu: dict) -> list[str]:
    z = ["## b) Gegenprobe aus den Fühlermeldungen: Anlauf am Morgen", "",
         ("Ohne Modell. Je Tag und Raum: Ventil seit mindestens 60 min zu, kein Fenster offen, "
          "von 01:30 bis zur ersten steigenden Meldung. Der Fühler meldet nur 0,2-K-Stufen: "
          "Der Anstieg beginnt irgendwann zwischen der letzten Meldung davor und der ersten "
          "steigenden Meldung; die erste steigende Meldung ist also eine obere Grenze für den "
          "Beginn. Die Abstände der folgenden Meldungen zeigen, wie schnell die Heizung "
          f"anläuft. Geschätztes Pausenende: „Basis“ {uhr(alt['p_ende'])} mit Rampe "
          f"{alt['tau_an']:.0f} min, neu {uhr(neu['p_ende'])} mit Rampe {neu['tau_an']:.0f} min."),
         "", "![Morgen](morgen.png)", ""]
    for k in ("WZ", "AZ"):
        mo = pd.DataFrame(gp[k]["morgen"])
        z += [f"### {RAUMNAMEN[k]}", ""]
        if len(mo) == 0:
            z += ["Kein gültiger Morgen.", ""]
            continue
        z += ["| Tag | letzte Meldung davor | 1. steigende | 2. | 3. | Ruhe bis |",
              "|---|---|---|---|---|---|"]
        for _, r in mo.iterrows():
            z.append(f"| {r['tag']} | {uhr(r['vor'])} | {uhr(r['auf1'])} | {uhr(r['auf2'])} | "
                     f"{uhr(r['auf3'])} | {uhr(r['ruhe_bis'])} |")
        z += ["", f"- Erste steigende Meldung: {_spanne(mo['auf1'])}",
              f"- Abstand 1. → 2. steigende Meldung (0,2 K): {_dauer(mo['auf2'] - mo['auf1'])}",
              f"- Abstand 2. → 3. steigende Meldung (0,2 K): {_dauer(mo['auf3'] - mo['auf2'])}",
              "", ("Freier Lauf des Modells ab 01:00 an denselben Morgen (trainiert bis 05.12., "
              "tatsächliche Eingänge). 0,1 K über dem Tiefpunkt entspricht im Mittel der ersten "
              "steigenden Meldung:"), "",
              "| | Tiefpunkt | +0,1 K (≈ 1. Meldung) | +0,1 → +0,3 K | +0,3 → +0,5 K |",
              "|---|---|---|---|---|",
              (f"| Daten | zwischen {_median_uhr(mo['vor'])} und {_median_uhr(mo['auf1'])} | "
              f"{_median_uhr(mo['auf1'])} | {_dauer(mo['auf2'] - mo['auf1'])} | "
              f"{_dauer(mo['auf3'] - mo['auf2'])} |")]
        for name in (V_BASIS, V_PROFIL):
            mm = pd.DataFrame(gp[k]["modell"][name])
            if len(mm) == 0:
                continue
            mm = mm.merge(mo[["tag", "auf1", "auf2", "auf3"]], on="tag")
            # nur Morgen vergleichen, an denen es die jeweilige Meldung gab
            z.append(f"| {name} | {_median_uhr(mm['wende'])} | "
                     f"{_median_uhr(mm.loc[mm['auf1'].notna(), 'plus01'])} | "
                     f"{_dauer((mm['plus03'] - mm['plus01'])[mm['auf2'].notna()])} | "
                     f"{_dauer((mm['plus05'] - mm['plus03'])[mm['auf3'].notna()])} |")
            ab = (mm["plus01"] - mm["auf1"]).dropna() * 60
            if len(ab):
                z.append(f"| {name}: +0,1 K minus 1. Meldung | | Median {np.median(ab):+.0f} min, "
                         f"mittlerer Betrag {np.abs(ab).mean():.0f} min | | |")
        z.append("")
    return z


def _abend_abschnitt(gp: dict, alt: dict, neu: dict) -> list[str]:
    z = ["## b) Gegenprobe: Pausenbeginn am Abend", "",
         (f"Geschätzter Pausenbeginn: „Basis“ {uhr(alt['p_start'])} (Abklingen "
          f"{alt['tau_ab']:.0f} min), neu {uhr(neu['p_start'])} ({neu['tau_ab']:.0f} min). "
          "Abends ist die Gegenprobe schwächer als morgens: Um 23:00 sinkt auch das Soll, das "
          "Ventil schließt also etwa zur selben Zeit, und die Bedingung „Ventil seit 60 min "
          "zu“ ist oft erst nach dem Pausenbeginn erfüllt. Aussagekräftig sind nur Abende, an "
          "denen die Ruhe deutlich vor 23:00 beginnt."), "", "![Abend](abend.png)", ""]
    for k in ("WZ", "AZ"):
        ab = pd.DataFrame(gp[k]["abend"])
        z += [f"### {RAUMNAMEN[k]}", ""]
        if len(ab) == 0:
            z += ["Kein Abend mit Ruhe.", ""]
            continue
        z += ["| Abend | Ruhe ab | 1. fallende Meldung | 2. | 3. |", "|---|---|---|---|---|"]
        for _, r in ab.iterrows():
            z.append(f"| {r['tag']} | {uhr(r['ruhe_ab'])} | {uhr(r['ab1'])} | {uhr(r['ab2'])} | "
                     f"{uhr(r['ab3'])} |")
        frueh = ab[ab["ruhe_ab"] <= 22.5]
        z += ["", (f"- Abende mit Ruhe ab spätestens 22:30: {len(frueh)}; erste fallende Meldung "
                  f"dort: {_spanne(frueh['ab1'])}"), ""]
    return z


def _raten_abschnitt(gp: dict) -> list[str]:
    z = ["## Mittlere Änderung des Fühlers nach Uhrzeit (alle Räume, nur Ruhe-Minuten)", "",
         ("(steigende − fallende Meldungen) · 0,2 K je Stunde Beobachtungszeit, in "
          "30-min-Fenstern, über alle Tage. Schlafzimmer und Küche haben keine Steigleitung "
          "und dienen als Vergleich. In Klammern die Beobachtungszeit in Stunden; „–“ = unter "
          "einer Stunde."), ""]
    for titel, von, bis in (("Morgen", 1.0, 8.0), ("Abend und Nacht", 20.0, 26.0)):
        uhrzeiten = np.arange(von, bis, 0.5)
        z += [f"**{titel}** (K/h)", "", "| Uhrzeit | " + " | ".join(RAEUME) + " |",
              "|---|" + "---|" * len(RAEUME)]
        for h in uhrzeiten:
            i = round((h % 24) * 2)
            zellen = []
            for k in RAEUME:
                r = gp[k]["rate"]
                rate, minuten = r["rate"][i], r["minuten"][i]
                zellen.append("–" if rate is None or not np.isfinite(rate)
                              else f"{rate:+.2f} ({minuten / 60:.0f} h)")
            z.append(f"| {uhr(h)} | " + " | ".join(zellen) + " |")
        z.append("")
    return z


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
        for k in ("WZ", "AZ"):
            mo = pd.DataFrame(gp[k]["morgen"])
            if len(mo):
                z.append(f"- **Gegenprobe {RAUMNAMEN[k]}:** erste steigende Meldung im Median um "
                         f"{_median_uhr(mo['auf1'])} (früheste {uhr(float(mo['auf1'].min()))}), "
                         f"an {len(mo)} Morgen.")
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
    for datei, von, bis in (("morgen.png", 1.0, 8.0), ("abend.png", 20.0, 26.5)):
        fig, achsen = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
        for ax, k in zip(achsen, ("WZ", "AZ"), strict=True):
            r = gp[k]["rate"]
            x = np.asarray(r["uhr"], dtype=float) + 0.25
            y = np.asarray([np.nan if v is None else v for v in r["rate"]], dtype=float)
            if von >= 12:  # Abend: Stunden nach Mitternacht hinten anhängen
                x = np.where(x < 12, x + 24, x)
            sel = (x >= von) & (x <= bis)
            ax.bar(x[sel], y[sel], width=0.45, color="#95a5a6", label="Fühler: K/h in Ruhe")
            ax.axhline(0, color="k", lw=0.6)
            ax2 = ax.twinx()
            t = np.arange(0.0, 24.0, 5 / 60)
            for name, farbe in ((V_BASIS, "#7f8c8d"), (V_PROFIL, "#c0392b")):
                a = np.asarray(gp[k]["a"][name])
                tt = np.where((von >= 12) & (t < 12), t + 24, t)
                o_ = np.argsort(tt)
                s2 = (tt[o_] >= von) & (tt[o_] <= bis)
                ax2.plot(tt[o_][s2], a[o_][s2], color=farbe, lw=1.8, label=f"a(t) {name}")
            ax2.set_ylim(0, 1.3)
            ax2.set_ylabel("Hausheizung a(t)")
            if datei == "morgen.png":
                mo = pd.DataFrame(gp[k]["morgen"])
                if len(mo):
                    ax.plot(mo["auf1"], np.full(len(mo), 0.0), "^", color="#1f6f8b", ms=8,
                            label="1. steigende Meldung je Tag")
            ax.set_ylabel(f"{k}: K/h")
            ax.legend(loc="upper left", fontsize=8)
            ax2.legend(loc="lower right", fontsize=8)
        achsen[-1].set_xlabel("Uhrzeit (h; über 24 = nach Mitternacht)")
        fig.tight_layout()
        fig.savefig(o / datei, dpi=110)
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
        elif s == "bericht":
            ausgabe(f"Bericht: {bericht_hausprofil(eng)}")
            ausgabe(f"Bericht: {bericht_walkforward()}")
        else:
            raise ValueError(f"Unbekannter Schritt: {s}")

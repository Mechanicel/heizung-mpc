"""Schritt 2 des Literatur-Plans: Strukturauswahl nach Regel (Bacher & Madsen 2011), nur Labor.

Je Raum, beginnend beim kleinsten Modell (nur Luft, lineares Ventil, keine Fremdwärme):
Jede Runde werden alle Erweiterungen um genau einen Baustein geschätzt (MAP wie in Schritt 1)
und mit dem Likelihood-Quotienten-Test gegen das aktuelle Modell geprüft. Übernommen wird der
Baustein mit dem kleinsten p-Wert, der alle drei Bedingungen erfüllt:
  1. p < 0,05 (Teststatistik 2·Δ(log L + log Prior); mit Priors eine Näherung),
  2. bessere Residuen: Weil der Fühler nur bei Änderung in 0,2-K-Stufen meldet, sind die
     Residuen auch beim richtigen Modell nicht weiß. Maßstab ist deshalb die Referenz aus
     Simulationen des Modells selbst (wie in Schritt 0). Kennzahl = Abstand von
     Autokorrelation(1) und Streuung der Residuen zur Referenzspanne, je Phase, summiert
     (0 = alles innerhalb der Referenz). „Besser“ = die Kennzahl sinkt oder ist 0,
  3. Walk-Forward nicht schlechter als das aktuelle Modell (Regel aus PLAN.md, 60 min).
Erfüllt ihn der beste nicht, kommt der nächste an die Reihe. Schluss ist, wenn kein Baustein
mehr p < 0,05 erreicht oder keiner alle Bedingungen erfüllt.

Danach für alle Räume gemeinsam: ein Wert der Steigleitung für die Räume, die sie gewählt
haben; der gemeinsame Sonnenfaktor (× relative Fensterfläche) als eigener Baustein; zuletzt
die Rauschgrenzen als Einschränkung (übernommen, wenn log L nicht signifikant sinkt und der
Walk-Forward nicht schlechter wird).

Das Hausheizprofil und der Maßstab des Verlust-Priors bleiben fest (aus Schritt 1).
Es wird nichts aktiviert.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

from . import db
from .bewertung import vorhersagetest as vt
from .bewertung import walkforward as wf
from .bewertung.walkforward import BEGINN, Rezept, trainiere_rezept
from .entitaeten import OHNE_STEIGLEITUNG, RAEUME, RAUMNAMEN
from .modell import diagnose as dg
from .modell import map_schaetzung as ms
from .modell import prior
from .modell import raummodell as rm
from .modell.modellbau import _parallel
from .modell.raumdaten import TRAIN, lade_raumdaten
from .modell.schaetzung import SIGNIFIKANZ, Modell, schaetze

V_WAHL = "Strukturwahl"
OPTIONAL = ("gamma", "u0", "k_steig", "k_nb", "k_fest", "fuehler_versatz")
BAUSTEINE = ("Heizkörper", "Wand", "Wandverlust", "Totzeit", "Ventilkennlinie γ",
             "Totbereich", "Steigleitung", "Nachbarkopplung", "konstante Zusatzwärme",
             "Fühlerversatz")
_FREI = {"Ventilkennlinie γ": "gamma", "Totbereich": "u0", "Steigleitung": "k_steig",
         "Nachbarkopplung": "k_nb", "konstante Zusatzwärme": "k_fest",
         "Fühlerversatz": "fuehler_versatz"}
START_NEU = {"u0": 0.08, "k_steig": 0.002, "k_nb": 0.002, "k_fest": 0.001,
             "fuehler_versatz": 0.05, "gamma": 0.8}
RAUSCHGRENZEN = {"q_w": (1e-6, 0.005), "q_h": (1e-4, 0.3), "q_a": (0.005, 1.0)}


def ordner() -> Path:
    from .bewertung.bewerten import modell_ordner

    o = modell_ordner() / "struktur"
    o.mkdir(parents=True, exist_ok=True)
    return o


# ---------------------------------------------------------------- Modellbeschreibung


def kleinstes() -> dict:
    return {"basis": "L", "totzeit": False, "wandverlust": False, "frei": []}


def struktur_name(m: dict) -> str:
    return m["basis"] + ("T" if m["totzeit"] else "") + ("+" if m["wandverlust"] else "")


def zusatz_von(m: dict) -> tuple[str, ...]:
    s = rm.STRUKTUREN[struktur_name(m)]
    return tuple(n for n in m["frei"] if n not in s.parameter)


def fest_von(m: dict, profil: dict[str, float]) -> dict[str, float]:
    """Feste Werte: Hausheizprofil, keine Sonne (kommt als gemeinsamer Baustein), und alle
    nicht gewählten Bausteine in ihrer neutralen Stellung."""
    fest = dict(profil) | {"g_sonne": 0.0}
    if "gamma" not in m["frei"]:
        fest["gamma"] = 1.0
    if "k_steig" not in m["frei"]:
        fest["k_steig"] = 0.0
    return fest


def kandidaten(m: dict, k: str) -> list[tuple[str, dict]]:
    """Alle Erweiterungen um genau einen Baustein, die für dieses Modell möglich sind."""
    erg = []
    if m["basis"] == "L":
        erg.append(("Heizkörper", m | {"basis": "LH"}))
    if m["basis"] == "LH":
        erg.append(("Wand", m | {"basis": "LHW"}))
    if m["basis"] == "LHW" and not m["wandverlust"]:
        erg.append(("Wandverlust", m | {"wandverlust": True}))
    if m["basis"] != "L" and not m["totzeit"]:
        erg.append(("Totzeit", m | {"totzeit": True}))
    for name, par in _FREI.items():
        if par in m["frei"] or (par == "k_steig" and k in OHNE_STEIGLEITUNG):
            continue
        erg.append((name, m | {"frei": [*m["frei"], par]}))
    return erg


def rezept_von(m: dict, werte: dict, profil: dict, skala: float | None, name: str,
               zusatz_fest: dict[str, float] | None = None,
               grenzen: dict | None = None) -> Rezept:
    fest = fest_von(m, profil) | (zusatz_fest or {})
    start = {n: float(v) for n, v in (werte | fest).items() if isinstance(v, (int, float))}
    start["prior_skala_verlust"] = float(skala or 0.0)
    return Rezept(name, struktur_name(m), zusatz_von(m), start, ("fuehler_versatz", "k_nw"), 0,
                  prior=True, fest=tuple(n for n in fest if n not in wf.GEMEINSAM),
                  grenzen=grenzen)


# ---------------------------------------------------------------- Bausteine eines Raums


def _fit(d, k: str, m: dict, start: dict, profil: dict, skala: float | None, train,
         powell: bool) -> dict:
    """MAP-Fit eines Modells (weite Grenzen sind gesetzt). Rückgabe mit Ziel J = log L +
    log Prior und der Residuen-Kennzahl."""
    s_name = struktur_name(m)
    geb = prior.gebaeude().get(k)
    fest = fest_von(m, profil) | prior.raum_fest_aus_gebaeude(geb)
    zus = zusatz_von(m)
    pr = [p for p in prior.priors_raum(s_name, geb, skala, zus) if p.groesse not in fest]
    st = prior.strafe(s_name, pr)
    e = schaetze(d, s_name, start=start | fest, fest=fest, hesse=False,
                 powell=powell, train=train, zusatz=zus, ausgabe=lambda s: None, strafe=st)
    mod = Modell(rm.STRUKTUREN[s_name], e.werte)
    return {"modell": m, "struktur": s_name, "werte": e.werte, "ll": e.ll,
            "log_prior": -st(e.werte), "ziel": e.ll - st(e.werte), "n_frei": len(e.frei),
            "frei": list(e.frei), "am_rand": e.am_rand,
            "acf2": residuen_abstand(d, mod, train)}


def residuen_abstand(d, m: Modell, train, n: int = 12) -> float:
    """Wie weit liegen Autokorrelation(1) und Streuung der Residuen außerhalb dessen, was
    das Modell selbst erzeugen würde? Je Phase mit mindestens 30 Messungen: Abstand zur
    Spanne aus `n` simulierten Läufen, geteilt durch die Breite der Spanne; summiert."""
    res = dg.standardisierte_residuen(d, m, train)
    ref = dg.referenz_simulation(d, m, train, n=n)
    abstand = 0.0
    for b in dg.phasenbefunde(res):
        r = ref.get(b.phase)
        if b.n < 30 or r is None:
            continue
        for schluessel, v in (("acf1", b.acf1), ("streuung", b.streuung)):
            lo, hi = r[schluessel]
            abstand += max(0.0, lo - v, v - hi) / max(hi - lo, 0.05)
    return float(abstand)


def besser(neu: float, alt: float) -> bool:
    return neu < alt - 1e-9 or neu <= 1e-9


def _walk(d, r: Rezept, tage: list[str]) -> pd.DataFrame:
    teile = []
    for t in tage:
        tag = pd.Timestamp(t)
        werte, _ml, c = trainiere_rezept(d, r, (BEGINN, tag))
        v = vt.vergleich(d, Modell(rm.STRUKTUREN[r.struktur], werte), c, tag,
                         tag + pd.Timedelta(days=1), f"Test {tag:%d.%m.}", realistisch=True)
        v["testtag"] = t[:10]
        teile.append(v)
    return pd.concat(teile, ignore_index=True)


def _urteil(alt: pd.DataFrame, neu: pd.DataFrame) -> dict:
    g = wf.gepaarter_vergleich(alt, neu, 60)
    g = g[g["Raum"] != "alle"]
    return {"nicht_schlechter": bool(g["nicht schlechter"].all()),
            "text": "; ".join(f"{r['Situation']} {r['Differenz']:+.3f} "
                              f"[{r['90 % von']:+.3f}; {r['90 % bis']:+.3f}]"
                              for _, r in g.iterrows())}


def _w_wahl(k: str, profil: dict, skala: float | None, tage: list[str], mit_wf: bool = True,
            mit_residuen: bool = True, verluste: dict | None = None) -> dict:
    """Strukturauswahl eines Raums (ein Prozess je Raum). Ohne `mit_wf` entfällt die
    Walk-Forward-Bedingung, ohne `mit_residuen` auch die Residuen-Bedingung (beides nur
    zum Vergleich; dann entscheidet allein der Test, wie bei Bacher & Madsen)."""
    rm.setze_weite_grenzen(True)
    d = lade_raumdaten(k)
    prot: list[str] = []
    m = kleinstes()
    akt = _fit(d, k, m, {}, profil, skala, TRAIN, powell=True)
    akt_wf = (_walk(d, rezept_von(m, akt["werte"], profil, skala, "aktuell"), tage)
              if mit_wf else None)
    runden = []
    for runde in range(1, 15):
        zeilen = []
        for name, mk in kandidaten(m, k):
            neu = {n: START_NEU[n] for n in mk["frei"] if n not in m["frei"]}
            f = _fit(d, k, mk, akt["werte"] | neu, profil, skala, TRAIN,
                     powell=name in ("Heizkörper", "Wand"))
            df = max(f["n_frei"] - akt["n_frei"], 1)
            stat = 2 * (f["ziel"] - akt["ziel"])
            zeilen.append({"baustein": name, "ll": f["ll"], "ziel": f["ziel"], "stat": stat,
                           "df": df, "p": float(chi2.sf(max(stat, 0.0), df)),
                           "acf2": f["acf2"], "fit": f, "residuen_besser": None,
                           "walkforward": None, "gewaehlt": False})
        gewaehlt = None
        for z in sorted((z for z in zeilen if z["p"] < SIGNIFIKANZ), key=lambda z: z["p"]):
            if mit_residuen:
                z["residuen_besser"] = besser(z["acf2"], akt["acf2"])
                if not z["residuen_besser"]:
                    continue
            if not mit_wf:
                z["gewaehlt"] = True
                gewaehlt = (z, None)
                break
            neu_wf = _walk(d, rezept_von(z["fit"]["modell"], z["fit"]["werte"], profil, skala,
                                         "kandidat"), tage)
            z["walkforward"] = _urteil(akt_wf, neu_wf)
            if z["walkforward"]["nicht_schlechter"]:
                z["gewaehlt"] = True
                gewaehlt = (z, neu_wf)
                break
        runden.append({"runde": runde, "aktuell": struktur_name(m) + " + " + ", ".join(m["frei"]),
                       "ll": akt["ll"], "ziel": akt["ziel"], "acf2": akt["acf2"],
                       "kandidaten": [{n: v for n, v in z.items() if n != "fit"}
                                      for z in zeilen]})
        prot.append(f"  {k} Runde {runde}: " + (f"+ {gewaehlt[0]['baustein']}" if gewaehlt
                                                else "kein Baustein erfüllt die Regel"))
        if gewaehlt is None:
            break
        m, akt, akt_wf = gewaehlt[0]["fit"]["modell"], gewaehlt[0]["fit"], gewaehlt[1]
    return {"k": k, "modell": m, "fit": akt, "runden": runden, "protokoll": prot}


# ---------------------------------------------------------------- gemeinsame Stufen


def _w_gemeinsam_wf(k: str, rezepte: dict[str, dict], tage: list[str],
                    verluste: dict | None = None) -> dict:
    """Walk-Forward eines Raums für mehrere Rezepte (für die gemeinsamen Bausteine)."""
    d = lade_raumdaten(k)
    return {"k": k, "wide": {n: _walk(d, Rezept(**r), tage) for n, r in rezepte.items()}}


def _acf2(k: str, struktur: str, werte: dict, verluste: dict | None = None) -> dict:
    d = lade_raumdaten(k)
    return {"k": k, "acf2": residuen_abstand(d, Modell(rm.STRUKTUREN[struktur], werte), TRAIN)}


def _map(raeume, wahl, start, profil, skala, kerne, gemeinsam, zusatz_fest=None,
         grenzen=None) -> dict:
    """Gemeinsame MAP-Schätzung der gewählten Strukturen; `gemeinsam` = Größe → Räume."""
    fest = {}
    for k in raeume:
        f = fest_von(wahl[k], profil) | (zusatz_fest or {})
        for n, rr in gemeinsam.items():
            if k in rr:
                f.pop(n, None)  # wird gemeinsam geschätzt
        fest[k] = f
    return ms.map_alle(raeume, {k: struktur_name(wahl[k]) for k in raeume}, start,
                       {k: zusatz_von(wahl[k]) for k in raeume}, fest, TRAIN, kerne,
                       lambda s: None, gemeinsam=gemeinsam, skala=skala, grenzen=grenzen)


def _alle_nicht_schlechter(alt: dict[str, pd.DataFrame], neu: dict[str, pd.DataFrame]) -> dict:
    je = {k: _urteil(alt[k], neu[k]) for k in alt}
    return {"nicht_schlechter": all(u["nicht_schlechter"] for u in je.values()),
            "text": " | ".join(f"{k}: {u['text']}" for k, u in je.items())}


def gemeinsame_stufen(raeume: list[str], wahl: dict[str, dict], fits: dict[str, dict],
                      profil: dict, skala: float | None, tage: list[str], kerne: int,
                      ausgabe=print) -> dict:
    """Nach der Auswahl je Raum: gemeinsame Steigleitung, gemeinsamer Sonnenfaktor,
    Rauschgrenzen. Liefert die Tabellen und die Endschätzung."""
    start = {k: fits[k]["werte"] for k in raeume}
    steig = [k for k in raeume if "k_steig" in wahl[k]["frei"]]
    erg: dict = {"steig_raeume": steig}

    def walk(rezepte: dict[str, dict[str, Rezept]]) -> dict[str, dict[str, pd.DataFrame]]:
        res = _parallel(_w_gemeinsam_wf,
                        [(k, {n: asdict(r[k]) for n, r in rezepte.items()}, tage)
                         for k in raeume], kerne, lambda s: None)
        return {n: {r["k"]: r["wide"][n] for r in res} for n in rezepte}

    def rezepte_von(m: dict, zusatz_fest=None, grenzen=None) -> dict[str, Rezept]:
        aus = {}
        for k in raeume:
            gem_k = ms.gem_fuer(k, m["gemeinsam"], m["gemeinsam_raeume"])
            aus[k] = rezept_von(wahl[k], m["fits"][k]["werte"], profil, skala, V_WAHL,
                                zusatz_fest=(zusatz_fest or {}) | gem_k, grenzen=grenzen)
        return aus

    def acf2(m: dict) -> float:
        res = _parallel(_acf2, [(k, struktur_name(wahl[k]), m["fits"][k]["werte"])
                                for k in raeume], kerne, lambda s: None)
        return float(sum(r["acf2"] for r in res))

    # 1) Steigleitung: je Raum (Ausgang) gegen einen gemeinsamen Wert
    einzeln = _map(raeume, wahl, start, profil, skala, kerne, {})
    akt = einzeln
    if len(steig) >= 2:
        gem = _map(raeume, wahl, start, profil, skala, kerne, {"k_steig": steig})
        stat = 2 * (einzeln["ziel"] - gem["ziel"])
        p = float(chi2.sf(max(stat, 0.0), len(steig) - 1))
        erg["steigleitung"] = {
            "je_raum": {k: einzeln["fits"][k]["werte"]["k_steig"] for k in steig},
            "gemeinsam": gem["gemeinsam"]["k_steig"], "stat": stat, "df": len(steig) - 1,
            "p": p, "gemeinsam_reicht": p >= SIGNIFIKANZ}
        if p >= SIGNIFIKANZ:
            akt = gem
        ausgabe(f"  Steigleitung gemeinsam: 2Δ = {stat:.1f}, p = {p:.2g}")
    gem_akt = dict(akt["gemeinsam_raeume"])
    wf_akt = walk({"a": rezepte_von(akt)})["a"]
    acf_akt = acf2(akt)
    # 2) gemeinsamer Sonnenfaktor
    start2 = {k: akt["fits"][k]["werte"] | {"g_sonne": 0.002} for k in raeume}
    sonne = _map(raeume, wahl, start2, profil, skala, kerne, gem_akt | {"g_sonne": raeume})
    stat = 2 * (sonne["ziel"] - akt["ziel"])
    p = float(chi2.sf(max(stat, 0.0), 1))
    z = {"wert": sonne["gemeinsam"]["g_sonne"], "ll": sum(f["ll"] for f in sonne["fits"].values()),
         "ll_ohne": sum(f["ll"] for f in akt["fits"].values()), "stat": stat, "df": 1, "p": p,
         "residuen_besser": None, "walkforward": None, "gewaehlt": False}
    if p < SIGNIFIKANZ:
        z["residuen_besser"] = besser(acf2(sonne), acf_akt)
        if z["residuen_besser"]:
            wf_neu = walk({"a": rezepte_von(sonne)})["a"]
            z["walkforward"] = _alle_nicht_schlechter(wf_akt, wf_neu)
            if z["walkforward"]["nicht_schlechter"]:
                z["gewaehlt"] = True
                akt, wf_akt = sonne, wf_neu
    erg["sonne"] = z
    ausgabe(f"  Sonne gemeinsam: 2Δ = {stat:.1f}, p = {p:.2g} → "
            + ("übernommen" if z["gewaehlt"] else "nicht übernommen"))
    # 3) Rauschgrenzen (Einschränkung): übernommen, wenn log L nicht signifikant sinkt und der
    # Walk-Forward nicht schlechter wird
    grenzen = {n: list(v) for n, v in RAUSCHGRENZEN.items()}
    start3 = {}
    for k in raeume:
        w = dict(akt["fits"][k]["werte"])
        for n, (lo, hi) in RAUSCHGRENZEN.items():
            if n in w:
                w[n] = float(np.clip(w[n], lo * 1.05, hi * 0.95))
        start3[k] = w
    eng_ = _map(raeume, wahl, start3, profil, skala, kerne, dict(akt["gemeinsam_raeume"]),
                grenzen=grenzen)
    n_grenze = sum(1 for k in raeume for n, (lo, hi) in RAUSCHGRENZEN.items()
                   if n in akt["fits"][k]["frei"]
                   and not (lo <= akt["fits"][k]["werte"][n] <= hi))
    stat = 2 * (akt["ziel"] - eng_["ziel"])
    p = float(chi2.sf(max(stat, 0.0), max(n_grenze, 1)))
    wf_eng = walk({"a": rezepte_von(eng_, grenzen=grenzen)})["a"]
    urteil = _alle_nicht_schlechter(wf_akt, wf_eng)
    rausch = {"stat": stat, "df": max(n_grenze, 1), "p": p, "betroffen": n_grenze,
              "walkforward": urteil,
              "gewaehlt": bool(n_grenze > 0 and p >= SIGNIFIKANZ and urteil["nicht_schlechter"])}
    erg["rauschgrenzen"] = rausch
    ausgabe(f"  Rauschgrenzen: {n_grenze} Größen betroffen, 2Δ = {stat:.1f}, p = {p:.2g} → "
            + ("übernommen" if rausch["gewaehlt"] else "nicht übernommen"))
    grenzen_end = grenzen if rausch["gewaehlt"] else None
    if rausch["gewaehlt"]:
        akt = eng_
    erg["end"] = {"fits": akt["fits"], "gemeinsam": akt["gemeinsam"],
                  "gemeinsam_raeume": akt["gemeinsam_raeume"], "ziel": akt["ziel"],
                  "log_prior": akt["log_prior"], "grenzen": grenzen_end}
    erg["rezepte"] = {k: asdict(r) for k, r in rezepte_von(akt, grenzen=grenzen_end).items()}
    return erg


# ---------------------------------------------------------------- Ablauf und Bericht


VERGLEICHE = {"ohne-wf": ("wahl_ohne_wf.json", True, "Strukturwahl ohne WF"),
              "nur-lr": ("wahl_nur_lr.json", False, "Strukturwahl nur LR")}


def waehle_vergleich(eng, art: str, kerne: int = 4, ausgabe=print,
                     raeume: list[str] | None = None) -> dict:
    """Zum Vergleich, nicht die Regel: dieselbe Auswahl ohne die Walk-Forward-Bedingung
    („ohne-wf“: p < 0,05 und bessere Residuen) bzw. allein mit dem Test („nur-lr“, wie bei
    Bacher & Madsen). Zeigt, welche Bausteine an welcher Bedingung scheitern."""
    from .mappruefung import V_MAP, _lade

    karte = _lade("map.json")
    if karte is None:
        raise RuntimeError("Erst Schritt 1 rechnen (`map-pruefung --schritte map`).")
    datei, mit_residuen, _name = VERGLEICHE[art]
    profil, skala = karte["gem_profil"], karte[V_MAP]["skala"]
    raeume = raeume or list(RAEUME)
    res = {r["k"]: r for r in _parallel(_w_wahl, [(k, profil, skala, [], False, mit_residuen)
                                                  for k in raeume], kerne, ausgabe)}
    erg = {"tage": [], "profil": profil, "skala": skala,
           "raeume": {k: {"modell": res[k]["modell"], "fit": res[k]["fit"],
                          "runden": res[k]["runden"]} for k in raeume}}
    (ordner() / datei).write_text(json.dumps(erg), encoding="utf-8")
    return erg


def walkforward_vergleich(eng, kerne: int = 4, ausgabe=print) -> Path:
    """Die Vergleichs-Auswahlen im Walk-Forward gegen „Basis“ (je Raum eigene Werte, ohne die
    gemeinsamen Stufen)."""
    from .mappruefung import V_MAP, _lade
    from .rezeptpruefung import urteil_tabelle

    karte = _lade("map.json")
    namen = []
    for datei, _res, name in VERGLEICHE.values():
        if not (ordner() / datei).exists():
            continue
        o = json.loads((ordner() / datei).read_text(encoding="utf-8"))
        profil = o.get("profil") or karte["gem_profil"]
        skala = o.get("skala") or karte[V_MAP]["skala"]
        rz = {k: rezept_von(r["modell"], r["fit"]["werte"], profil, skala, name)
              for k, r in o["raeume"].items()}
        wf.walkforward(eng, list(rz), rz, kerne=kerne, ausgabe=ausgabe)
        namen.append(name)
    vor = ["## Vergleichs-Auswahlen gegen „Basis“", "",
           ("„Strukturwahl ohne WF“: Auswahl mit p < 0,05 und besseren Residuen. „Strukturwahl "
           "nur LR“: Auswahl allein mit dem Test. Beide sind nicht die vereinbarte Regel; sie "
           "zeigen, was die einzelnen Bedingungen bewirken. Differenz der mittleren Abweichung "
           "in K (negativ = besser als „Basis“) mit 90-%-Intervall."), "",
           wf._tab(urteil_tabelle("Basis", namen)), ""]
    return wf.bericht("Basis", namen, datei=ordner() / "bericht_struktur_vergleich_wf.md",
                      vorspann=vor)


def waehle(eng, kerne: int = 4, ausgabe=print, raeume: list[str] | None = None) -> dict:
    from .mappruefung import V_MAP, _lade

    karte = _lade("map.json")
    if karte is None:
        raise RuntimeError("Erst Schritt 1 rechnen (`map-pruefung --schritte map`).")
    profil, skala = karte["gem_profil"], karte[V_MAP]["skala"]
    raeume = raeume or list(RAEUME)
    tage = [t.isoformat() for t in wf.testtage(eng)]
    ausgabe(f"Strukturauswahl je Raum ({', '.join(raeume)}), Testtage: "
            + ", ".join(t[:10] for t in tage))
    res = {r["k"]: r for r in _parallel(_w_wahl, [(k, profil, skala, tage) for k in raeume],
                                        kerne, ausgabe)}
    erg = {"profil": profil, "skala": skala, "tage": tage,
           "raeume": {k: {"modell": res[k]["modell"], "fit": res[k]["fit"],
                          "runden": res[k]["runden"]} for k in raeume}}
    (ordner() / "wahl.json").write_text(json.dumps(erg), encoding="utf-8")
    ausgabe("Gemeinsame Stufen …")
    vorher = rm.setze_weite_grenzen(True)
    try:
        erg["gemeinsam"] = gemeinsame_stufen(
            raeume, {k: res[k]["modell"] for k in raeume}, {k: res[k]["fit"] for k in raeume},
            profil, skala, tage, kerne, ausgabe)
    finally:
        rm.setze_weite_grenzen(vorher)
    (ordner() / "wahl.json").write_text(json.dumps(erg), encoding="utf-8")
    return erg


def rezepte() -> dict[str, Rezept]:
    erg = json.loads((ordner() / "wahl.json").read_text(encoding="utf-8"))
    aus = {}
    for k, r in erg["gemeinsam"]["rezepte"].items():
        r = dict(r)
        for feld in ("zusatz", "nachtraining_fest", "fest", "nachtraining"):
            r[feld] = tuple(r[feld])
        aus[k] = Rezept(**r)
    return aus


def walkforward(eng, kerne: int = 4, ausgabe=print) -> Path:
    from .aktive_modelle import lade_rezepte
    from .rezeptpruefung import urteil_tabelle

    if not (wf.ordner() / f"{wf._dateiname('Basis')}.parquet").exists():
        basis = lade_rezepte()
        for r in basis.values():
            r.name = "Basis"
        wf.walkforward(eng, list(basis), basis, kerne=kerne, ausgabe=ausgabe)
    rz = rezepte()
    wf.walkforward(eng, list(rz), rz, kerne=kerne, ausgabe=ausgabe)
    vor = ["## Urteil nach der Regel aus PLAN.md", "",
           ("Differenz der mittleren Abweichung in K (neu − alt, negativ = besser) mit "
           "90-%-Intervall."), "", wf._tab(urteil_tabelle("Basis", [V_WAHL])), ""]
    return wf.bericht("Basis", [V_WAHL], datei=ordner() / "bericht_struktur_walkforward.md",
                      vorspann=vor)


KRITERIEN = {"Kriterium Ein-Schritt": (), "Kriterium 30/60": (30, 60),
             "Kriterium 60/120": (60, 120)}


def kriterium(eng, kerne: int = 4, ausgabe=print, quelle: str = "wahl") -> Path:
    """Schritt 3: das Schätzkriterium vergleichen – nur Ein-Schritt (MAP auf den
    Ein-Schritt-Fehlern des Filters) gegen Nachtraining auf die 30/60-min- bzw.
    60/120-min-Vorhersage (jeweils mit denselben Priors). `quelle`: „wahl“ = Struktur aus
    Schritt 2, „map“ = Struktur des Rezepts „Basis“ mit MAP (Schritt 1)."""
    from dataclasses import replace

    from .rezeptpruefung import urteil_tabelle

    if quelle == "map":
        from . import mappruefung

        rz = mappruefung.rezepte()[mappruefung.V_MAP]
        zusatz, text, datei = (" (Basis-Struktur)", "Struktur des Rezepts „Basis“, MAP",
                               "bericht_kriterium_basisstruktur.md")
    else:
        rz, zusatz, text, datei = rezepte(), "", "Ergebnis von Schritt 2", "bericht_kriterium.md"
    namen = [n + zusatz for n in KRITERIEN]
    for name, horizonte in zip(namen, KRITERIEN.values(), strict=True):
        var = {k: replace(r, name=name, nachtraining=tuple(horizonte)) for k, r in rz.items()}
        wf.walkforward(eng, list(var), var, kerne=kerne, ausgabe=ausgabe)
    vor = ["## Schritt 3: Schätzkriterium", "",
           (f"Gleiche Struktur ({text}), gleiche Priors; verschieden ist nur, "
           "worauf die Parameter zuletzt abgestimmt werden. Bezug ist die reine "
           "Ein-Schritt-Schätzung. Differenz der mittleren Abweichung in K (negativ = besser "
           "als Ein-Schritt) mit 90-%-Intervall, je Raum und Horizont."), "",
           wf._tab(urteil_tabelle(namen[0], namen[1:])), "",
           "### 60/120 gegen 30/60", "",
           wf._tab(urteil_tabelle(namen[1], namen[2:])), ""]
    return wf.bericht(namen[0], namen[1:], datei=ordner() / datei, vorspann=vor)


def _p(p: float) -> str:
    return "< 0,0001" if p < 1e-4 else f"{p:.2g}".replace(".", ",")


def _ergebnis_tabelle(erg: dict) -> list[str]:
    z = ["| Raum | gewählte Struktur | Bausteine | log L | Größen an einer Grenze |",
         "|---|---|---|---|---|"]
    for k, r in erg["raeume"].items():
        m = r["modell"]
        teile = [n for n in ("Heizkörper", "Wand") if
                 (n == "Heizkörper" and m["basis"] != "L") or (n == "Wand" and m["basis"] == "LHW")]
        teile += ["Wandverlust"] * m["wandverlust"] + ["Totzeit"] * m["totzeit"]
        teile += [n for n, par in _FREI.items() if par in m["frei"]]
        z.append(f"| {RAUMNAMEN[k]} | {struktur_name(m)} | {', '.join(teile) or '–'} | "
                 f"{r['fit']['ll']:.1f} | {', '.join(r['fit']['am_rand']) or '–'} |")
    return [*z, ""]


def _runden_tabellen(erg: dict, titel: str = "Runden") -> list[str]:
    z: list[str] = []
    for k, r in erg["raeume"].items():
        z += [f"## {RAUMNAMEN[k]}: {titel}", "",
              ("| Runde | aktuelles Modell | Kandidat | log L | −2·log λ | df | p | Residuen "
              "(aktuell → Kandidat) | Walk-Forward gegen aktuell | gewählt |"),
              "|---|---|---|---|---|---|---|---|---|---|"]
        for ru in r["runden"]:
            for i, c in enumerate(sorted(ru["kandidaten"], key=lambda c: c["p"])):
                kopf = (f"{ru['runde']} | {ru['aktuell'].rstrip(' +')} (log L {ru['ll']:.1f})"
                        if i == 0 else " | ")
                resid = f"{ru['acf2']:.2f} → {c['acf2']:.2f}" + (
                    "" if c["residuen_besser"] is None else
                    (" besser" if c["residuen_besser"] else " **nicht besser**"))
                wft = "–" if c["walkforward"] is None else (
                    ("nicht schlechter: " if c["walkforward"]["nicht_schlechter"]
                     else "**schlechter**: ") + c["walkforward"]["text"])
                z.append(f"| {kopf} | {c['baustein']} | {c['ll']:.1f} | {c['stat']:.1f} | "
                         f"{c['df']} | {_p(c['p'])} | {resid} | {wft} | "
                         f"{'**ja**' if c['gewaehlt'] else ''} |")
        z.append("")
    return z


def bericht() -> Path:
    erg = json.loads((ordner() / "wahl.json").read_text(encoding="utf-8"))
    z = ["# Schritt 2: Strukturauswahl nach Regel (Bacher & Madsen)", "", db.stand_zeile(), "",
         ("Start je Raum: nur Luft, lineares Ventil, keine Fremdwärme. Jede Runde alle "
          "Erweiterungen um einen Baustein; Test auf 2·Δ(log L + log Prior) (mit Priors eine "
          "Näherung des Likelihood-Quotienten-Tests). Übernommen wird der Baustein mit dem "
          "kleinsten p, der p < 0,05 UND bessere Residuen UND Walk-Forward nicht schlechter "
          "erfüllt. „Residuen“: Weil der Fühler nur bei Änderung in 0,2-K-Stufen meldet, "
          "sind die Residuen auch beim richtigen Modell nicht weiß. Kennzahl ist deshalb der "
          "Abstand von Autokorrelation(1) und Streuung der Residuen zur Spanne aus "
          "Simulationen des Modells selbst, je Phase summiert (0 = alles innerhalb der "
          "Referenz); „besser“ = die Kennzahl sinkt oder ist 0. Walk-Forward: Regel "
          "aus PLAN.md, 60 min, Differenz der mittleren Abweichung in K mit 90-%-Intervall "
          "(Testtage " + ", ".join(t[:10] for t in erg["tage"]) + "). Residuen und "
          "Walk-Forward werden nur für Bausteine mit p < 0,05 geprüft, in der Reihenfolge "
          "ihres p-Werts, bis einer alles erfüllt."), ""]
    z += ["## Ergebnis", "", *_ergebnis_tabelle(erg)]
    g = erg.get("gemeinsam")
    if g:
        z += ["## Gemeinsame Bausteine (alle Räume zusammen)", ""]
        s = g.get("steigleitung")
        if s:
            z.append(f"- **Steigleitung, ein Wert für {', '.join(g['steig_raeume'])}:** je Raum "
                     + ", ".join(f"{k} {v * 60:.2f} K/h" for k, v in s["je_raum"].items())
                     + f"; gemeinsam {s['gemeinsam'] * 60:.2f} K/h. Verlust durch die "
                     f"Gleichsetzung: 2Δ = {s['stat']:.1f}, df = {s['df']}, p = {_p(s['p'])} → "
                     + ("ein gemeinsamer Wert reicht." if s["gemeinsam_reicht"]
                        else "die Räume brauchen eigene Werte."))
        else:
            z.append("- **Steigleitung gemeinsam:** nicht geprüft (höchstens ein Raum hat den "
                     f"Baustein gewählt: {', '.join(g['steig_raeume']) or 'keiner'}).")
        so = g["sonne"]
        z.append(f"- **Gemeinsamer Sonnenfaktor × Fensterfläche:** {so['wert'] * 60:.3f} K/h je "
                 f"Fenstereinheit, Σ log L {so['ll_ohne']:.1f} → {so['ll']:.1f}, 2Δ = "
                 f"{so['stat']:.1f}, df = 1, p = {_p(so['p'])}"
                 + ("" if so["residuen_besser"] is None else
                    f"; Residuen {'besser' if so['residuen_besser'] else 'nicht besser'}")
                 + ("" if so["walkforward"] is None else
                    f"; Walk-Forward {'nicht schlechter' if so['walkforward']['nicht_schlechter'] else 'schlechter'}"
                    f" ({so['walkforward']['text']})")
                 + (" → **übernommen**." if so["gewaehlt"] else " → nicht übernommen."))
        ra = g["rauschgrenzen"]
        z.append(f"- **Rauschgrenzen** (q_w ≤ 0,005, q_h ≤ 0,3, q_a ≥ 0,005): {ra['betroffen']} "
                 f"Größen wären betroffen; Verlust 2Δ = {ra['stat']:.1f}, df = {ra['df']}, p = "
                 f"{_p(ra['p'])}; Walk-Forward "
                 f"{'nicht schlechter' if ra['walkforward']['nicht_schlechter'] else 'schlechter'}"
                 f" ({ra['walkforward']['text']})"
                 + (" → **übernommen**." if ra["gewaehlt"] else " → nicht übernommen."))
        z.append("")
    z += _runden_tabellen(erg)
    for art, (datei_v, mit_res, _name) in VERGLEICHE.items():
        pfad = ordner() / datei_v
        if not pfad.exists():
            continue
        o = json.loads(pfad.read_text(encoding="utf-8"))
        was = ("p < 0,05 und bessere Residuen (ohne die Walk-Forward-Bedingung)" if mit_res
               else "allein p < 0,05 (ohne Residuen- und Walk-Forward-Bedingung)")
        z += [f"## Zum Vergleich: Auswahl mit {was}", "",
              ("Nicht die vereinbarte Regel. Der Unterschied zum Ergebnis oben zeigt, welche "
              "Bausteine an welcher Bedingung scheitern."), "",
              *_ergebnis_tabelle(o), *_runden_tabellen(o, f"Runden ({art})")]
    datei = ordner() / "bericht_struktur.md"
    datei.write_text("\n".join(z), encoding="utf-8")
    return datei


def lauf(eng, schritte: list[str], kerne: int = 4, ausgabe=print,
         raeume: list[str] | None = None) -> None:
    for s in schritte:
        ausgabe(f"== Schritt {s}")
        if s == "wahl":
            waehle(eng, kerne, ausgabe, raeume)
        elif s in ("wahl-ohne-wf", "wahl-nur-lr"):
            waehle_vergleich(eng, s[5:], kerne, ausgabe, raeume)
        elif s == "walkforward-vergleich":
            ausgabe(f"Bericht: {walkforward_vergleich(eng, kerne, ausgabe)}")
        elif s == "kriterium":
            ausgabe(f"Bericht: {kriterium(eng, kerne, ausgabe)}")
        elif s == "kriterium-basis":
            ausgabe(f"Bericht: {kriterium(eng, kerne, ausgabe, quelle='map')}")
        elif s == "walkforward":
            ausgabe(f"Bericht: {walkforward(eng, kerne, ausgabe)}")
        elif s != "bericht":
            raise ValueError(f"Unbekannter Schritt: {s}")
        ausgabe(f"Bericht: {bericht()}")

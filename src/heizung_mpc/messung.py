"""Referenzläufe für Laufzeit und Regressionstest (nur Labor).

Jeder Lauf rechnet auf einem eingefrorenen Datenstand (`db.datenstand`) und schreibt ein
JSON mit Wanduhr, CPU-Zeit, RAM-Spitze und den Ergebnissen nach <daten>/messung/. `vergleich`
stellt zwei solche Dateien gegenüber (Parameter, log L, Walk-Forward-Kennzahlen).

Läufe:
  nachtraining  Nachtraining aller Räume mit dem Rezept aus config/aktive_modelle.toml,
                Training bis 07.12. 00:00 (fest)
  walkforward   Walk-Forward des Rezepts „Basis“, Testtage 04.–06.12., Horizonte 60/120 min
  modellbau     voller Modellbau (Stufen A bis E, ohne anschließende Bewertung)
  profil        Profil-Likelihood des Pausenendes (gemeinsam für alle Räume), Startpunkt aus
                dem beim Einfrieren gesicherten Modellbau

Achtung: `nachtraining` setzt im Labor die aktiven Modelle (wie der Befehl `nachtraining`),
`modellbau` speichert einen Versuch „Messung“. Prod wird nicht berührt.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import db
from .db import datenstand
from .entitaeten import RAEUME
from .jsonwerte import json_sicher
from .konfig import TZ, daten_ordner

TRAIN_ENDE = pd.Timestamp("2026-12-07", tz=TZ)
TESTTAGE = [pd.Timestamp(f"2026-12-0{t}", tz=TZ) for t in (4, 5, 6)]
LAEUFE = ("nachtraining", "walkforward", "modellbau", "profil")
_T_PROZESS = time.perf_counter()


def ordner() -> Path:
    o = daten_ordner() / "messung"
    o.mkdir(parents=True, exist_ok=True)
    return o


def datenstand_ordner(name: str) -> Path:
    return ordner() / "datenstand" / name


# ---------------------------------------------------------------- Einfrieren


def einfrieren(eng, name: str, ausgabe=print) -> dict:
    """Datenstand und Startpunkt der Profil-Likelihood (letzter Modellbau) sichern."""
    from .rezeptpruefung import modellbau_ergebnis

    ziel = datenstand_ordner(name)
    info = datenstand.einfrieren(eng, ziel, list(RAEUME))
    prot, gem, fits = modellbau_ergebnis(eng)
    start = {"raeume": list(prot["raeume"]), "gem": gem,
             "fits": {k: f.als_dict() for k, f in fits.items()}}
    (ziel / "profil_start.json").write_text(json.dumps(json_sicher(start)), encoding="utf-8")
    ausgabe(f"Datenstand „{name}“ eingefroren: " + ", ".join(
        f"{k} {v['minuten']} Minuten bis {v['bis'][:16]}" for k, v in info["raeume"].items())
        + f"; Prüfsumme {info['pruefsumme'][:12]}")
    return info


# ---------------------------------------------------------------- Ressourcen


def _rusage() -> dict:
    try:
        import resource
    except ImportError:  # Windows: nur Wanduhr und eigene CPU-Zeit
        return {"cpu_self": time.process_time(), "cpu_kinder": float("nan"),
                "rss_self_mb": float("nan"), "rss_kinder_mb": float("nan")}
    s = resource.getrusage(resource.RUSAGE_SELF)
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {"cpu_self": s.ru_utime + s.ru_stime, "cpu_kinder": c.ru_utime + c.ru_stime,
            "rss_self_mb": s.ru_maxrss / 1024, "rss_kinder_mb": c.ru_maxrss / 1024}


def _cgroup_spitze_mb() -> float | None:
    """RAM-Spitze der ganzen systemd-Unit (alle Prozesse zusammen), falls lesbar."""
    try:
        rel = Path("/proc/self/cgroup").read_text().strip().split("::", 1)[1]
        return int((Path("/sys/fs/cgroup") / rel.lstrip("/") / "memory.peak").read_text()) / 2**20
    except (OSError, IndexError, ValueError):
        return None


# ---------------------------------------------------------------- Läufe


def _nachtraining(eng, kerne: int | None, ausgabe) -> dict:
    from .aktive_modelle import nachtrainieren
    from .db import modelle as dbm

    ids = nachtrainieren(eng, list(RAEUME), ausgabe=ausgabe, ende=TRAIN_ENDE)
    return {"ids": ids, "modelle": {k: dbm.lade_modell(eng, i) for k, i in ids.items()}}


def _nachtraining_auswerten(roh: dict) -> dict:
    """Parameter, Kalibrierung und log L der ML-Werte je Raum (nach der Zeitmessung)."""
    from .bewertung.walkforward import BEGINN
    from .modell import raummodell as rm
    from .modell.raumdaten import VORLAUF, lade_raumdaten
    from .modell.schaetzung import Modell

    erg = {}
    for k, m in roh["modelle"].items():
        ml = m["zusatz"]["werte_ml"]
        d = lade_raumdaten(k).ausschnitt(BEGINN - VORLAUF, TRAIN_ENDE)
        ll = Modell(rm.STRUKTUREN[m["struktur"]], ml).log_likelihood(d, d.maske(BEGINN,
                                                                                 TRAIN_ENDE))
        erg[k] = {"struktur": m["struktur"], "werte": m["werte"], "werte_ml": ml, "c": m["c"],
                  "ll_ml": ll}
    return erg


def _walkforward(eng, kerne: int | None, ausgabe) -> dict:
    from .aktive_modelle import lade_rezepte
    from .bewertung import walkforward as wf

    rezepte = lade_rezepte()
    for r in rezepte.values():
        r.name = "Messung Basis"
    alle = wf.walkforward(eng, list(rezepte), rezepte, kerne=kerne, ausgabe=ausgabe,
                          tage=TESTTAGE)
    return {"alle": alle}


def _walkforward_auswerten(roh: dict, ziel: Path) -> dict:
    from .bewertung import walkforward as wf

    alle = roh["alle"]
    quelle = wf.ordner() / f"{wf._dateiname('Messung Basis')}"
    shutil.copy(f"{quelle}.parquet", ziel.with_suffix(".parquet"))
    werte = pd.read_parquet(f"{quelle}_werte.parquet")
    spalten = [c for c in alle.columns if c[:1] in "my" and c[1:].isdigit()]
    return {"kennzahlen": {h: wf.kennzahlen_tabelle(alle, h).to_dict("records")
                           for h in (60, 120)},
            "werte": werte.to_dict("records"),
            "starts": len(alle), "spalten": spalten}


def _modellbau(eng, kerne: int | None, ausgabe) -> dict:
    from .modell.modellbau import modellbau

    return {"prot": modellbau(eng, list(RAEUME), kerne=kerne, neu=True, ausgabe=ausgabe,
                              versuch="Messung")}


def _profil(eng, kerne: int | None, ausgabe, punkte: int, name: str) -> dict:
    from .modell import hausprofil as hp
    from .modell.schaetzung import FitErgebnis

    start = json.loads((datenstand_ordner(name) / "profil_start.json").read_text(
        encoding="utf-8"))
    fits = {k: FitErgebnis.aus_dict(v) for k, v in start["fits"].items()}
    erg = hp.profil_gemeinsam(start["raeume"], fits, start["gem"], ("p_ende",), {},
                              kerne=kerne or 4, ausgabe=ausgabe, punkte=punkte)
    return {"profil": erg}


def lauf(eng, was: str, name: str, kerne: int | None = None, punkte: int = 20,
         ausgabe=print) -> Path:
    """Einen Referenzlauf auf dem Datenstand `name` rechnen und das Ergebnis speichern."""
    o = datenstand_ordner(name)
    if not (o / "datenstand.json").exists():
        raise FileNotFoundError(f"Datenstand „{name}“ fehlt (erst `messen einfrieren`).")
    os.environ[datenstand.UMGEBUNG] = str(o)  # gilt auch für die Rechenprozesse
    pruef = datenstand.pruefsumme(o)
    r0, t0 = _rusage(), time.perf_counter()
    if was == "nachtraining":
        roh = _nachtraining(eng, kerne, ausgabe)
    elif was == "walkforward":
        roh = _walkforward(eng, kerne, ausgabe)
    elif was == "modellbau":
        roh = _modellbau(eng, kerne, ausgabe)
    elif was == "profil":
        roh = _profil(eng, kerne, ausgabe, punkte, name)
    else:
        raise ValueError(f"Unbekannter Lauf {was!r}; erlaubt: {', '.join(LAEUFE)}")
    wand = time.perf_counter() - t0
    r1 = _rusage()
    cpu = {"eigen_s": r1["cpu_self"] - r0["cpu_self"],
           "kinder_s": r1["cpu_kinder"] - r0["cpu_kinder"]}
    cpu["summe_s"] = cpu["eigen_s"] + (0.0 if np.isnan(cpu["kinder_s"]) else cpu["kinder_s"])
    stempel = pd.Timestamp.now(tz=TZ)
    ziel = ordner() / f"{was}_{stempel:%m%d-%H%M%S}_{db.code_version() or 'ohne-git'}.json"
    if was == "nachtraining":
        ergebnis = _nachtraining_auswerten(roh)
    elif was == "walkforward":
        ergebnis = _walkforward_auswerten(roh, ziel)
    elif was == "modellbau":
        ergebnis = roh["prot"]
    else:
        ergebnis = roh["profil"]
    kopf = {"lauf": was, "commit": db.code_version(), "zeit": stempel.isoformat(),
            "datenstand": name, "pruefsumme": pruef, "wand_s": wand,
            "prozess_s": time.perf_counter() - _T_PROZESS, "cpu": cpu,
            "ram_mb": {"eigen": r1["rss_self_mb"], "kind_max": r1["rss_kinder_mb"],
                       "unit_spitze": _cgroup_spitze_mb()},
            "kerne": os.cpu_count(), "kerne_arg": kerne,
            "max_prozesse": os.environ.get("HEIZUNG_MAX_PROZESSE"),
            "threads": os.environ.get("HEIZUNG_THREADS")}
    ziel.write_text(json.dumps(json_sicher({**kopf, "ergebnis": ergebnis}), indent=1),
                    encoding="utf-8")
    ausgabe(f"Messung {was}: Wanduhr {wand:.1f} s, CPU {cpu['summe_s']:.1f} s "
            f"(eigen {cpu['eigen_s']:.1f}, Kinder {cpu['kinder_s']:.1f}), RAM-Spitze Unit "
            f"{kopf['ram_mb']['unit_spitze'] or float('nan'):.0f} MB → {ziel}")
    return ziel


# ---------------------------------------------------------------- Vergleich


def _rel(a: float, b: float) -> float:
    """Relative Abweichung; bei Werten nahe null absolut (Bezug 1e-9)."""
    if a is None or b is None:
        return 0.0 if a == b else float("inf")
    a, b = float(a), float(b)
    if a == b:
        return 0.0
    return abs(a - b) / max(abs(a), abs(b), 1e-9)


def _param_vergleich(paare: dict[str, tuple[dict, dict]]) -> list[dict]:
    """Je Schlüssel (z. B. Raum) und Parameter: Werte und relative Abweichung."""
    zeilen = []
    for schluessel, (a, b) in paare.items():
        for n in sorted(set(a) | set(b)):
            va, vb = a.get(n), b.get(n)
            if not isinstance(va, (int, float)) or not isinstance(vb, (int, float)):
                if va != vb:
                    zeilen.append({"wo": schluessel, "parameter": n, "a": va, "b": vb,
                                   "rel": float("inf")})
                continue
            zeilen.append({"wo": schluessel, "parameter": n, "a": va, "b": vb,
                           "rel": _rel(va, vb)})
    return zeilen


def vergleich(datei_a: Path, datei_b: Path) -> str:
    """Bericht (Markdown): Laufzeiten und Ergebnisse zweier Messungen desselben Laufs."""
    a = json.loads(Path(datei_a).read_text(encoding="utf-8"))
    b = json.loads(Path(datei_b).read_text(encoding="utf-8"))
    if a["lauf"] != b["lauf"]:
        raise ValueError("Verschiedene Läufe")
    was = a["lauf"]
    z = [f"# Vergleich {was}: {a['commit']} gegen {b['commit']}", "",
         f"Datenstand: {a['datenstand']} ({a['pruefsumme'][:12]}) gegen {b['datenstand']} "
         f"({b['pruefsumme'][:12]})" + ("" if a["pruefsumme"] == b["pruefsumme"]
                                         else " – **verschieden!**"), "",
         "| | A | B | B/A |", "|---|---|---|---|"]
    for titel, wa, wb in (("Wanduhr (s)", a["wand_s"], b["wand_s"]),
                          ("CPU (s)", a["cpu"]["summe_s"], b["cpu"]["summe_s"]),
                          ("RAM-Spitze Unit (MB)", a["ram_mb"]["unit_spitze"],
                           b["ram_mb"]["unit_spitze"])):
        q = f"{wb / wa:.2f}" if wa and wb else "–"
        z.append(f"| {titel} | {wa if wa is None else round(wa, 1)} | "
                 f"{wb if wb is None else round(wb, 1)} | {q} |")
    ea, eb = a["ergebnis"], b["ergebnis"]
    paare: dict[str, tuple[dict, dict]] = {}
    ll: list[tuple[str, float, float]] = []
    kenn: list[dict] = []
    if was == "nachtraining":
        for k in ea:
            paare[f"{k} Endwerte"] = (ea[k]["werte"], eb[k]["werte"])
            paare[f"{k} ML-Werte"] = (ea[k]["werte_ml"], eb[k]["werte_ml"])
            ll.append((k, ea[k]["ll_ml"], eb[k]["ll_ml"]))
            for kl in ea[k]["c"]:
                paare[f"{k} Kalibrierung {kl}"] = (dict(enumerate(ea[k]["c"][kl])),
                                                   dict(enumerate(eb[k]["c"][kl])))
    elif was == "walkforward":
        wb_ = {(w["raum"], w["testtag"]): w for w in eb["werte"]}
        for w in ea["werte"]:
            schl = (w["raum"], w["testtag"])
            paare[f"{schl[0]} {schl[1]}"] = (
                {n: v for n, v in w.items() if n not in ("raum", "testtag")},
                {n: v for n, v in wb_[schl].items() if n not in ("raum", "testtag")})
        for h in ("60", "120"):
            for za, zb in zip(ea["kennzahlen"][h], eb["kennzahlen"][h], strict=True):
                for n, va in za.items():
                    vb = zb[n]
                    if isinstance(va, float) and isinstance(vb, float):
                        if round(va, 3) != round(vb, 3):
                            kenn.append({"h": h, "raum": za["Raum"], "situation": za["Situation"],
                                         "testtag": za["Testtag"], "kennzahl": n, "a": va,
                                         "b": vb})
                    elif va != vb:
                        kenn.append({"h": h, "raum": za["Raum"], "situation": za["Situation"],
                                     "testtag": za["Testtag"], "kennzahl": n, "a": va, "b": vb})
    elif was == "modellbau":
        for k in ea["final"]:
            paare[f"{k} Endwerte"] = (ea["final"][k]["werte"], eb["final"][k]["werte"])
            paare[f"{k} ML-Werte"] = (ea["final"][k]["werte_ml"], eb["final"][k]["werte_ml"])
        paare["gemeinsam"] = (ea["gemeinsam"], eb["gemeinsam"])
        for st in ("C", "C2", "D", "C3"):
            if st in ea and "ll" in ea[st]:
                ll.append((f"Stufe {st}", ea[st]["ll"], eb[st]["ll"]))
        for k in ea["A"]:
            for ta, tb in zip(ea["A"][k]["tests"], eb["A"][k]["tests"], strict=True):
                ll.append((f"{k} A {ta['klein']}→{ta['gross']} (2ΔlogL)", ta["lr"], tb["lr"]))
    elif was == "profil":
        pa, pb = ea["parameter"]["p_ende"], eb["parameter"]["p_ende"]
        for g, la, lb in zip(pa["gitter"], pa["ll"], pb["ll"], strict=True):
            ll.append((f"p_ende = {g:.4f}", la, lb))
        for i, (ga, gb) in enumerate(zip(pa["gem"], pb["gem"], strict=True)):
            paare[f"Punkt {i} ({pa['gitter'][i]:.3f})"] = (ga, gb)
        ll.append(("Referenz", ea["ll_ref"], eb["ll_ref"]))
    pv = _param_vergleich(paare)
    grob = [p for p in pv if p["rel"] > 1e-3]
    z += ["", f"## Parameter ({len(pv)} Werte)", "",
          (f"Größte relative Abweichung: {max((p['rel'] for p in pv), default=0.0):.2e}; "
           f"über 0,1 %: {len(grob)}"), ""]
    if grob:
        z += ["| wo | Parameter | A | B | relativ |", "|---|---|---|---|---|"]
        z += [f"| {p['wo']} | {p['parameter']} | {p['a']} | {p['b']} | {p['rel']:.2e} |"
              for p in sorted(grob, key=lambda p: -p["rel"])[:40]]
    if ll:
        d = [abs(x - y) for _, x, y in ll if x is not None and y is not None]
        z += ["", "## log L", "", f"Größte Differenz: {max(d, default=0.0):.4f}", "",
              "| wo | A | B | B − A |", "|---|---|---|---|"]
        z += [f"| {w} | {x:.3f} | {y:.3f} | {y - x:+.4f} |" for w, x, y in ll]
    if was == "walkforward":
        z += ["", "## Walk-Forward-Kennzahlen (auf 3 Nachkommastellen)", "",
              f"Abweichende Werte: {len(kenn)}", ""]
        if kenn:
            z += ["| h | Raum | Situation | Testtag | Kennzahl | A | B |",
                  "|---|---|---|---|---|---|---|"]
            z += [f"| {k['h']} | {k['raum']} | {k['situation']} | {k['testtag']} | "
                  f"{k['kennzahl']} | {k['a']} | {k['b']} |" for k in kenn[:60]]
    return "\n".join(z) + "\n"

"""Referenzläufe für Laufzeit und Regressionstest (nur Labor).

Jeder Lauf rechnet auf einem eingefrorenen Datenstand (`db.datenstand`) und schreibt ein
JSON mit Wanduhr, CPU-Zeit, RAM-Spitze und den Ergebnissen nach <daten>/messung/. `vergleich`
stellt zwei solche Dateien gegenüber (Parameter, log L, Walk-Forward-Kennzahlen).

Läufe:
  training      Training aller Räume mit dem Rezept aus config/aktive_modelle.toml bis
                07.12. 00:00 (fest), in einem Prozess mit einem Rechenfaden wie der nächtliche
                Lauf in Prod – aber ohne Datenbank: Es wird nichts gespeichert oder aktiv
                gesetzt. Misst zusätzlich die Zeit in den übersetzten Kernen (`modell.kern`).
  nachtraining  dasselbe über `nachtrainieren` (mit Sicherung und Speichern, siehe unten)
  walkforward   Walk-Forward des Rezepts „Basis“, Testtage 04.–06.12., Horizonte 60/120 min
  modellbau     voller Modellbau (Stufen A bis E, ohne anschließende Bewertung)
  profil        Profil-Likelihood des Pausenendes (gemeinsam für alle Räume), Startpunkt aus
                dem beim Einfrieren gesicherten Modellbau
  bewerten      `bewerten` mit den aktiven Modellen der Datenbank; gesichert werden die Zeilen
                der Tabellen `vorhersagen` und `bewertungen` (Vergleichsbasis bei Umbauten)

Achtung: `nachtraining` setzt im Labor die aktiven Modelle (wie der Befehl `nachtraining`),
`modellbau` speichert einen Versuch „Messung“, `bewerten` schreibt Vorhersagen, Bewertungen,
Bericht und Plots der aktiven Modelle neu. Prod wird nicht berührt. `training`, `walkforward`
und `profil` brauchen keine Datenbank und ändern dort nichts.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd

from . import db
from .db import datenstand
from .entitaeten import RAEUME_MIT_VERLAUF as RAEUME
from .jsonwerte import json_sicher
from .konfig import TZ, daten_ordner

TRAIN_ENDE = pd.Timestamp("2026-12-07", tz=TZ)
TESTTAGE = [pd.Timestamp(f"2026-12-0{t}", tz=TZ) for t in (4, 5, 6)]
LAEUFE = ("training", "nachtraining", "walkforward", "modellbau", "profil", "bewerten")
OHNE_DATENBANK = ("training", "walkforward", "profil")  # rechnen nur auf dem Datenstand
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


class Kernzeit:
    """Zählt Aufrufe und Zeit der übersetzten Kerne (`modell.kern.kerne`), solange der Block
    läuft – nur im eigenen Prozess und nur richtig mit einem Rechenfaden. Die Uhr kostet je
    Aufruf weit unter einer Mikrosekunde; ein Kern-Aufruf dauert einige hundert."""

    def __init__(self) -> None:
        self.sekunden, self.aufrufe = 0.0, 0

    def _mit_uhr(self, f):
        def gemessen(*a):
            t0 = time.perf_counter()
            try:
                return f(*a)
            finally:
                self.sekunden += time.perf_counter() - t0
                self.aufrufe += 1

        return gemessen

    def __enter__(self) -> Self:
        from .modell import kern

        self._kern, self._original = kern, kern.kerne
        verpackt: dict[int, tuple] = {}

        def kerne(nz: int) -> tuple:
            if nz not in verpackt:
                verpackt[nz] = tuple(self._mit_uhr(f) for f in self._original(nz))
            return verpackt[nz]

        kern.kerne = kerne
        return self

    def __exit__(self, *args) -> None:
        self._kern.kerne = self._original


# ---------------------------------------------------------------- Läufe


def _training(ausgabe) -> dict:
    """Alle Räume mit ihrem aktiven Rezept trainieren (ein Prozess, ein Rechenfaden, keine
    Datenbank). Vorab wird jeder Kern einmal aufgerufen, damit seine Übersetzung nicht in die
    Zeit fällt."""
    from .aktive_modelle import lade_rezepte_mit_verlauf as lade_rezepte
    from .modell import raummodell as rm
    from .modell.raumdaten import lade_raumdaten, zwischenspeicher
    from .modell.rezept import BEGINN, trainiere_rezept
    from .modell.schaetzung import HORIZONTE, HORIZONTE_TEST, Modell

    rezepte = lade_rezepte()
    modelle, je_raum = {}, {}
    with zwischenspeicher():
        daten = {k: lade_raumdaten(k) for k in rezepte}
        for k, r in rezepte.items():  # Aufwärmen: Filter, Vorhersage ohne und mit Varianz
            d = daten[k].ausschnitt(BEGINN, BEGINN + pd.Timedelta(days=1))
            m = Modell(rm.STRUKTUREN[r.struktur], rm.startwerte() | r.start)
            starts = np.arange(60, 600, 15, dtype=np.int64)
            m.log_likelihood(d, np.ones(len(d.u), bool))
            m.vorhersage(d, starts, False, HORIZONTE)
            m.vorhersage(d, starts, True, HORIZONTE_TEST)
        t_start = time.perf_counter()
        with Kernzeit() as uhr:
            for k, r in rezepte.items():
                t0, s0, a0 = time.perf_counter(), uhr.sekunden, uhr.aufrufe
                werte, werte_ml, c = trainiere_rezept(daten[k], r, (BEGINN, TRAIN_ENDE))
                modelle[k] = {"struktur": r.struktur, "werte": werte, "c": c,
                              "zusatz": {"werte_ml": werte_ml}}
                je_raum[k] = {"wand_s": time.perf_counter() - t0, "kern_s": uhr.sekunden - s0,
                              "kern_aufrufe": uhr.aufrufe - a0}
                ausgabe(f"  {k} {r.struktur} ({r.name}): {je_raum[k]['wand_s']:.1f} s, davon im "
                        f"Kern {je_raum[k]['kern_s']:.1f} s in {je_raum[k]['kern_aufrufe']} "
                        "Aufrufen")
        wand = time.perf_counter() - t_start
    return {"modelle": modelle,
            "kern": {"sekunden": uhr.sekunden, "aufrufe": uhr.aufrufe, "training_s": wand,
                     "je_raum": je_raum}}


def _nachtraining(eng, kerne: int | None, ausgabe) -> dict:
    from .aktive_modelle import nachtrainieren
    from .db import modelle as dbm

    ids = nachtrainieren(eng, list(RAEUME), ausgabe=ausgabe, ende=TRAIN_ENDE)
    return {"ids": ids, "modelle": {k: dbm.lade_modell(eng, i) for k, i in ids.items()}}


def _nachtraining_auswerten(roh: dict) -> dict:
    """Parameter, Kalibrierung und log L der ML-Werte je Raum (nach der Zeitmessung)."""
    from .modell import raummodell as rm
    from .modell.raumdaten import VORLAUF, lade_raumdaten
    from .modell.rezept import BEGINN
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
    from .aktive_modelle import lade_rezepte_mit_verlauf as lade_rezepte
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


TABELLEN = {  # Sortierschlüssel je Tabelle (ohne Modell- und Lauf-Nummern)
    "vorhersagen": ["raum", "start", "horizont", "auswahl"],
    "bewertungen": ["raum", "zeitraum", "situation", "auswahl", "horizont"],
}
OHNE_SPALTEN = ("modell_id", "lauf_id", "erstellt")


def _bewerten(eng, kerne: int | None, ausgabe) -> dict:
    from .bewertung.bewerten import bewerten

    bewerten(eng, list(RAEUME), ausgabe=ausgabe)
    return {}


def _tabelle_pruefsumme(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes()
                          ).hexdigest()


def _bewerten_auswerten(eng, ziel: Path) -> dict:
    """Zeilen von `vorhersagen` und `bewertungen` der aktiven Modelle (sortiert, ohne
    Modell- und Lauf-Nummern) als Parquet neben die Messung legen; dazu die Modelle selbst."""
    from sqlalchemy import text

    from .db import modelle as dbm

    modelle = {k: dbm.lade_final(eng, k) for k in RAEUME}
    ids = [m["id"] for m in modelle.values() if m is not None]
    erg: dict = {"modelle": {k: {"struktur": m["struktur"], "werte": m["werte"], "c": m["c"]}
                             for k, m in modelle.items() if m is not None}}
    for tabelle, schluessel in TABELLEN.items():
        df = pd.read_sql(text(f"SELECT * FROM {tabelle} WHERE modell_id = ANY(:i)"), eng,
                         params={"i": ids})
        df = (df.drop(columns=[c for c in OHNE_SPALTEN if c in df.columns])
              .sort_values(schluessel).reset_index(drop=True))
        df.to_parquet(ziel.with_name(f"{ziel.stem}_{tabelle}.parquet"))
        erg[tabelle] = {"zeilen": len(df), "pruefsumme": _tabelle_pruefsumme(df)}
    return erg


def lauf(eng, was: str, name: str, kerne: int | None = None, punkte: int = 20,
         ausgabe=print) -> Path:
    """Einen Referenzlauf auf dem Datenstand `name` rechnen und das Ergebnis speichern."""
    o = datenstand_ordner(name)
    if not (o / "datenstand.json").exists():
        raise FileNotFoundError(f"Datenstand „{name}“ fehlt (erst `messen einfrieren`).")
    os.environ[datenstand.UMGEBUNG] = str(o)  # gilt auch für die Rechenprozesse
    pruef = datenstand.pruefsumme(o)
    r0, t0 = _rusage(), time.perf_counter()
    if was == "training":
        roh = _training(ausgabe)
    elif was == "nachtraining":
        roh = _nachtraining(eng, kerne, ausgabe)
    elif was == "walkforward":
        roh = _walkforward(eng, kerne, ausgabe)
    elif was == "modellbau":
        roh = _modellbau(eng, kerne, ausgabe)
    elif was == "profil":
        roh = _profil(eng, kerne, ausgabe, punkte, name)
    elif was == "bewerten":
        roh = _bewerten(eng, kerne, ausgabe)
    else:
        raise ValueError(f"Unbekannter Lauf {was!r}; erlaubt: {', '.join(LAEUFE)}")
    wand = time.perf_counter() - t0
    r1 = _rusage()
    cpu = {"eigen_s": r1["cpu_self"] - r0["cpu_self"],
           "kinder_s": r1["cpu_kinder"] - r0["cpu_kinder"]}
    cpu["summe_s"] = cpu["eigen_s"] + (0.0 if np.isnan(cpu["kinder_s"]) else cpu["kinder_s"])
    stempel = pd.Timestamp.now(tz=TZ)
    ziel = ordner() / f"{was}_{stempel:%m%d-%H%M%S}_{db.code_version() or 'ohne-git'}.json"
    if was in ("training", "nachtraining"):
        ergebnis = _nachtraining_auswerten(roh)
    elif was == "walkforward":
        ergebnis = _walkforward_auswerten(roh, ziel)
    elif was == "modellbau":
        ergebnis = roh["prot"]
    elif was == "bewerten":
        ergebnis = _bewerten_auswerten(eng, ziel)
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
    if "kern" in roh:  # Zeit in den übersetzten Kernen (nur `training`)
        kopf["kern"] = roh["kern"]
    ziel.write_text(json.dumps(json_sicher({**kopf, "ergebnis": ergebnis}), indent=1),
                    encoding="utf-8")
    ausgabe(f"Messung {was}: Wanduhr {wand:.1f} s, CPU {cpu['summe_s']:.1f} s "
            f"(eigen {cpu['eigen_s']:.1f}, Kinder {cpu['kinder_s']:.1f}), RAM-Spitze Unit "
            f"{kopf['ram_mb']['unit_spitze'] or float('nan'):.0f} MB → {ziel}")
    if "kern" in roh:
        k = roh["kern"]
        ausgabe(f"  Training {k['training_s']:.1f} s, davon im Kern {k['sekunden']:.1f} s "
                f"({100 * k['sekunden'] / k['training_s']:.0f} %) in {k['aufrufe']} Aufrufen")
    return ziel


# ---------------------------------------------------------------- Vergleich

GRENZE_PARAMETER = 1e-3  # 0,1 % relativ
GRENZE_LL = 1e-3  # log L „praktisch gleich“: höchstens 0,001


def _zahl(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _rel(a: float, b: float) -> float:
    """Relative Abweichung, bezogen auf den größeren Betrag (bei Werten nahe null: 1e-9)."""
    if a == b:
        return 0.0
    return abs(a - b) / max(abs(a), abs(b), 1e-9)


def _param_vergleich(paare: dict[str, tuple[dict, dict]]) -> list[dict]:
    """Je Schlüssel (z. B. Raum) und Parameter: Werte und relative Abweichung. Fehlt ein Wert
    auf einer Seite (auch NaN, in JSON `null`) oder ist er keine Zahl und verschieden, gilt
    die Abweichung als unendlich; fehlt er auf beiden Seiten, als null."""
    zeilen = []
    for schluessel, (a, b) in paare.items():
        for n in sorted(set(a) | set(b)):
            va, vb = a.get(n), b.get(n)
            if _zahl(va) and _zahl(vb):
                rel = _rel(float(va), float(vb))
            else:
                rel = 0.0 if va == vb else float("inf")
            zeilen.append({"wo": schluessel, "parameter": n, "a": va, "b": vb, "rel": rel})
    return zeilen


def _paare(was: str, ea: dict, eb: dict) -> tuple[dict, list, list]:
    """Aus zwei Ergebnissen desselben Laufs: Parameter-Paare, log-L-Paare und abweichende
    Walk-Forward-Kennzahlen (auf 3 Nachkommastellen gerundet verschieden oder nur auf einer
    Seite vorhanden)."""
    paare: dict[str, tuple[dict, dict]] = {}
    ll: list[tuple[str, float | None, float | None]] = []
    kenn: list[dict] = []
    if was in ("training", "nachtraining"):
        for k in sorted(set(ea) | set(eb)):
            xa, xb = ea.get(k, {}), eb.get(k, {})
            paare[f"{k} Endwerte"] = (xa.get("werte", {}), xb.get("werte", {}))
            paare[f"{k} ML-Werte"] = (xa.get("werte_ml", {}), xb.get("werte_ml", {}))
            ll.append((k, xa.get("ll_ml"), xb.get("ll_ml")))
            for kl in sorted(set(xa.get("c", {})) | set(xb.get("c", {}))):
                paare[f"{k} Kalibrierung {kl}"] = (
                    dict(enumerate(xa.get("c", {}).get(kl, []))),
                    dict(enumerate(xb.get("c", {}).get(kl, []))))
    elif was == "walkforward":
        ohne = ("raum", "testtag")
        wa = {f"{w['raum']} {w['testtag']}": w for w in ea["werte"]}
        wb = {f"{w['raum']} {w['testtag']}": w for w in eb["werte"]}
        for schl in sorted(set(wa) | set(wb)):
            paare[schl] = ({n: v for n, v in wa.get(schl, {}).items() if n not in ohne},
                           {n: v for n, v in wb.get(schl, {}).items() if n not in ohne})
        paare["Zahl der Starts"] = ({"starts": ea["starts"]}, {"starts": eb["starts"]})
        for h in sorted(set(ea["kennzahlen"]) | set(eb["kennzahlen"])):
            schl = lambda z: (z["Raum"], z["Situation"], z["Testtag"], z["Trainingstage"])
            za = {schl(z): z for z in ea["kennzahlen"].get(h, [])}
            zb = {schl(z): z for z in eb["kennzahlen"].get(h, [])}
            for s in sorted(set(za) | set(zb)):
                xa, xb = za.get(s, {}), zb.get(s, {})
                for n in sorted(set(xa) | set(xb)):
                    va, vb = xa.get(n), xb.get(n)
                    if _zahl(va) and _zahl(vb):
                        gleich = round(float(va), 3) == round(float(vb), 3)
                        diff = abs(float(va) - float(vb))
                    else:
                        gleich, diff = va == vb, float("inf")
                    if not gleich:
                        kenn.append({"h": h, "raum": s[0], "situation": s[1], "testtag": s[2],
                                     "kennzahl": n, "a": va, "b": vb, "diff": diff})
    elif was == "modellbau":
        for k in sorted(set(ea["final"]) | set(eb["final"])):
            xa, xb = ea["final"].get(k, {}), eb["final"].get(k, {})
            paare[f"{k} Endwerte"] = (xa.get("werte", {}), xb.get("werte", {}))
            paare[f"{k} ML-Werte"] = (xa.get("werte_ml", {}), xb.get("werte_ml", {}))
            paare[f"{k} Struktur"] = ({"struktur": xa.get("struktur"),
                                       "zusatz": ",".join(xa.get("zusatz", []))},
                                      {"struktur": xb.get("struktur"),
                                       "zusatz": ",".join(xb.get("zusatz", []))})
        paare["gemeinsam"] = (ea["gemeinsam"], eb["gemeinsam"])
        for st in ("C", "C2", "D", "C3", "C4"):
            if st in ea or st in eb:
                ll.append((f"Stufe {st}", ea.get(st, {}).get("ll"), eb.get(st, {}).get("ll")))
        for k in sorted(set(ea["A"]) | set(eb["A"])):
            ta_, tb_ = ea["A"].get(k, {}).get("tests", []), eb["A"].get(k, {}).get("tests", [])
            for j in range(max(len(ta_), len(tb_))):
                ta, tb = (ta_[j] if j < len(ta_) else {}), (tb_[j] if j < len(tb_) else {})
                ll.append((f"{k} A {ta.get('klein')}→{ta.get('gross')} (2ΔlogL)", ta.get("lr"),
                           tb.get("lr")))
    elif was == "bewerten":
        for k in sorted(set(ea["modelle"]) | set(eb["modelle"])):
            xa, xb = ea["modelle"].get(k, {}), eb["modelle"].get(k, {})
            paare[f"{k} Modell"] = (xa.get("werte", {}), xb.get("werte", {}))
        for tabelle in TABELLEN:  # Zeilenzahl und Prüfsumme: gleich oder gemeldet
            paare[f"Tabelle {tabelle}"] = (ea[tabelle], eb[tabelle])
    elif was == "profil":
        pa, pb = ea["parameter"]["p_ende"], eb["parameter"]["p_ende"]
        paare["Raster"] = (dict(enumerate(pa["gitter"])), dict(enumerate(pb["gitter"])))
        for i in range(max(len(pa["ll"]), len(pb["ll"]))):
            g = pa["gitter"][i] if i < len(pa["gitter"]) else float("nan")
            ll.append((f"p_ende = {g:.4f}", pa["ll"][i] if i < len(pa["ll"]) else None,
                       pb["ll"][i] if i < len(pb["ll"]) else None))
            paare[f"Punkt {i} ({g:.3f})"] = (pa["gem"][i] if i < len(pa["gem"]) else {},
                                             pb["gem"][i] if i < len(pb["gem"]) else {})
        ll.append(("Referenz", ea["ll_ref"], eb["ll_ref"]))
    return paare, ll, kenn


def vergleich_daten(a: dict, b: dict) -> dict:
    """Zwei Messungen desselben Laufs gegenüberstellen. `befund` ist leer, wenn alle Grenzen
    eingehalten sind (Parameter ≤ 0,1 % relativ, log L ≤ 0,001, Walk-Forward-Kennzahlen auf
    3 Nachkommastellen gleich, gleicher Datenstand)."""
    if a["lauf"] != b["lauf"]:
        raise ValueError("Verschiedene Läufe")
    paare, ll, kenn = _paare(a["lauf"], a["ergebnis"], b["ergebnis"])
    pv = _param_vergleich(paare)
    grob = sorted((p for p in pv if p["rel"] > GRENZE_PARAMETER), key=lambda p: -p["rel"])
    ll_z = [{"wo": w, "a": x, "b": y,
             "diff": abs(x - y) if _zahl(x) and _zahl(y) else (0.0 if x == y else float("inf"))}
            for w, x, y in ll]
    ll_grob = [z for z in ll_z if z["diff"] > GRENZE_LL]
    befund = []
    if a["pruefsumme"] != b["pruefsumme"]:
        befund.append("verschiedener Datenstand")
    if grob:
        befund.append(f"{len(grob)} Parameter über 0,1 %")
    if ll_grob:
        befund.append(f"{len(ll_grob)} log-L-Werte über {GRENZE_LL:g}")
    if kenn:
        befund.append(f"{len(kenn)} Walk-Forward-Kennzahlen in der 3. Nachkommastelle")
    return {"lauf": a["lauf"], "parameter": pv, "grob": grob, "ll": ll_z, "ll_grob": ll_grob,
            "kennzahlen": kenn, "befund": befund,
            "bitgleich": sum(p["rel"] == 0.0 for p in pv), "max_rel": max(
                (p["rel"] for p in pv), default=0.0),
            "max_ll": max((z["diff"] for z in ll_z), default=0.0)}


def vergleich(datei_a: Path, datei_b: Path) -> str:
    """Bericht (Markdown): Laufzeiten und Ergebnisse zweier Messungen desselben Laufs."""
    a = json.loads(Path(datei_a).read_text(encoding="utf-8"))
    b = json.loads(Path(datei_b).read_text(encoding="utf-8"))
    v = vergleich_daten(a, b)
    was = v["lauf"]
    z = [f"# Vergleich {was}: {a['commit']} gegen {b['commit']}", "",
         f"**Befund: {'; '.join(v['befund']) if v['befund'] else 'keine Abweichung'}**", "",
         (f"Datenstand: {a['datenstand']} ({a['pruefsumme'][:12]}) gegen {b['datenstand']} "
          f"({b['pruefsumme'][:12]})"), "",
         "| | A | B | B/A |", "|---|---|---|---|"]
    zeiten = [("Wanduhr (s)", a["wand_s"], b["wand_s"]),
              ("CPU (s)", a["cpu"]["summe_s"], b["cpu"]["summe_s"]),
              ("RAM-Spitze Unit (MB)", a["ram_mb"]["unit_spitze"], b["ram_mb"]["unit_spitze"])]
    if "kern" in a and "kern" in b:  # Lauf `training`: Zeit in den übersetzten Kernen
        ka, kb = a["kern"], b["kern"]
        zeiten += [("Training (s)", ka["training_s"], kb["training_s"]),
                   ("davon im Kern (s)", ka["sekunden"], kb["sekunden"]),
                   ("außerhalb des Kerns (s)", ka["training_s"] - ka["sekunden"],
                    kb["training_s"] - kb["sekunden"]),
                   ("Aufrufe des Kerns", ka["aufrufe"], kb["aufrufe"])]
        for raum in sorted(set(ka["je_raum"]) & set(kb["je_raum"])):
            zeiten += [(f"{raum}: Training (s)", ka["je_raum"][raum]["wand_s"],
                        kb["je_raum"][raum]["wand_s"]),
                       (f"{raum}: im Kern (s)", ka["je_raum"][raum]["kern_s"],
                        kb["je_raum"][raum]["kern_s"])]
    for titel, wa, wb in zeiten:
        q = f"{wb / wa:.2f}" if wa and wb else "–"
        z.append(f"| {titel} | {wa if wa is None else round(wa, 1)} | "
                 f"{wb if wb is None else round(wb, 1)} | {q} |")
    pv, grob = v["parameter"], v["grob"]
    z += ["", f"## Parameter ({len(pv)} Werte)", "",
          (f"Größte relative Abweichung: {v['max_rel']:.2e}; über 0,1 %: {len(grob)}; "
           f"bitgleich: {v['bitgleich']} von {len(pv)}"), ""]
    if grob:
        z += ["| wo | Parameter | A | B | relativ |", "|---|---|---|---|---|"]
        z += [f"| {p['wo']} | {p['parameter']} | {p['a']} | {p['b']} | {p['rel']:.2e} |"
              for p in grob[:40]]
    if v["ll"]:
        fmt = lambda x: f"{x:.3f}" if _zahl(x) else "fehlt"
        z += ["", "## log L", "", f"Größte Differenz: {v['max_ll']:.4g}", "",
              "| wo | A | B | Betrag der Differenz |", "|---|---|---|---|"]
        z += [f"| {e['wo']} | {fmt(e['a'])} | {fmt(e['b'])} | {e['diff']:.4g} |" for e in v["ll"]]
    if was == "walkforward":
        kenn = v["kennzahlen"]
        z += ["", "## Walk-Forward-Kennzahlen (auf 3 Nachkommastellen)", "",
              f"Abweichende Werte: {len(kenn)}", ""]
        if kenn:
            z += ["| h | Raum | Situation | Testtag | Kennzahl | A | B | Betrag der Differenz |",
                  "|---|---|---|---|---|---|---|---|"]
            z += [f"| {k['h']} | {k['raum']} | {k['situation']} | {k['testtag']} | "
                  f"{k['kennzahl']} | {k['a']} | {k['b']} | {k['diff']:.2e} |" for k in kenn[:60]]
    if was == "bewerten":
        z += ["", "## Tabellen `vorhersagen` und `bewertungen`", ""]
        for tabelle in TABELLEN:
            z.append(_tabellen_vergleich(Path(datei_a), Path(datei_b), tabelle))
    return "\n".join(z) + "\n"


def _tabellen_vergleich(datei_a: Path, datei_b: Path, tabelle: str) -> str:
    """Eine Zeile zum Vergleich der gesicherten Tabellenzeilen zweier `bewerten`-Messungen."""
    pa, pb = (d.with_name(f"{d.stem}_{tabelle}.parquet") for d in (datei_a, datei_b))
    if not (pa.exists() and pb.exists()):
        return f"- {tabelle}: gesicherte Zeilen fehlen (nur Zeilenzahl und Prüfsumme verglichen)"
    a, b = pd.read_parquet(pa), pd.read_parquet(pb)
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return f"- {tabelle}: **verschiedene Form** {a.shape} gegen {b.shape}"
    if a.equals(b):
        return f"- {tabelle}: {len(a)} Zeilen, alle Werte gleich"
    zahlen = [c for c in a.columns if pd.api.types.is_float_dtype(a[c])]
    diff = (a[zahlen] - b[zahlen]).abs().max()
    andere = [c for c in a.columns if c not in zahlen and not a[c].equals(b[c])]
    return (f"- {tabelle}: {len(a)} Zeilen, **Abweichungen**: größter Betrag je Spalte "
            + ", ".join(f"{c} {v:.3g}" for c, v in diff.items() if v > 0)
            + (f"; verschieden auch: {', '.join(andere)}" if andere else ""))

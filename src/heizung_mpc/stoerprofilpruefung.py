"""Baustein „Störprofil“ prüfen (nur Labor; Regeln: PLAN.md, „Störprofil“).

Das Störprofil ist die erwartete Zusatzwärme auf die Raumluft je Uhrzeit, gelernt aus der
Detektor-Reihe der Trainingstage (`modell/stoergroesse.lerne_profil`). Geprüft wird es als
Zusatz zu den aktiven Rezepten in den Räumen mit Steigleitung (WZ, AZ):

  Basis+S1     eine Kurve für alle Tage (Mittel über die Tage)
  Basis+S2     getrennte Kurven für Werktage und Wochenende (Mittel)
  Basis+S3     „Haus“: eine Kurve aus dem Median der Tage – nur was jeden Tag kommt
  Basis+M      „Mensch“: Zusatzwärme, die nur manchmal kommt, als laufend geschätzter Zustand,
               der in der Vorhersage mit `TAU_MENSCH` abklingt (kein Profil)
  Basis+S3+M   „Haus“ und „Mensch“ zusammen
  Basis+S2+M   Tagesmuster (Werktag/Wochenende) und „Mensch“ zusammen

Schritte (Ergebnisse unter <daten>/modell/stoerprofil/ und <daten>/modell/walkforward/):
  walkforward   „Basis“ auf den aktuellen Stand bringen, dann beide Varianten über alle
                Testtage rechnen (je Testtag gelernt nur aus den Tagen davor)
  profil        die Profile aus allen Trainingstagen (für den Bericht)
  bericht       Vergleich gegen „Basis“ nach der Aktivierungsregel, dazu die Profile und ihre
                Zerlegung (alle Tage gleich, Unterschied Werktag/Wochenende, gemeinsam in
                beiden Räumen)

Profile und Bericht sind persönliche Daten (sie zeigen, wann jemand zuhause ist): nur im
Datenordner, nie im Repo.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import db
from . import heizkoerperpruefung as hp
from . import kandidaten as kd
from .aktive_modelle import lade_rezepte_mit_verlauf as lade_rezepte
from .aktive_modelle import trainingsende
from .bewertung import walkforward as wf
from .konfig import modell_ordner
from .modell import raummodell as rm
from .modell import stoergroesse as sg
from .modell.parallel import verteile
from .modell.raumdaten import lade_raumdaten
from .modell.rezept import BEGINN, Rezept, trainiere_rezept
from .modell.schaetzung import Modell

V_BASIS = hp.V_BASIS
# Variante → (Art des Profils, Zustand „Mensch“)
VARIANTEN = {"Basis+S1": ("alle", False), "Basis+S2": ("getrennt", False),
             "Basis+S3": ("haus", False), "Basis+M": ("", True), "Basis+S3+M": ("haus", True),
             "Basis+S2+M": ("getrennt", True)}
TEXT = {"Basis+S1": "eine Kurve für alle Tage (Mittel)",
        "Basis+S2": "Werktag und Wochenende getrennt (Mittel)",
        "Basis+S3": "„Haus“: eine Kurve aus dem Median der Tage",
        "Basis+M": "„Mensch“: laufend geschätzte Zusatzwärme, die abklingt",
        "Basis+S3+M": "„Haus“ und „Mensch“ zusammen",
        "Basis+S2+M": "Tagesmuster (Werktag/Wochenende) und „Mensch“ zusammen"}
V_MUSTER = "Basis+S3"  # auf diesem Modell wird das Muster der Zusatzwärme ausgewertet
MIT_PROFIL = tuple(n for n, (art, _mensch) in VARIANTEN.items() if art)
# „Mensch“: Störgröße mit Rückkehr zu 0. Ihr Rauschen ist das des Detektors (ein Sprung von
# 1 K/h wird in 30 bis 60 min sichtbar); in der Vorhersage klingt sie mit dieser Zeit ab –
# nach einer Stunde zählt noch gut die Hälfte, nach zwei Stunden ein Drittel.
TAU_MENSCH = 120.0
RAEUME_PROFIL = ("WZ", "AZ")  # Räume mit Steigleitung; in SZ und KU bleibt die Störgröße bei 0
GRUPPEN = {"a": "alle Tage", "w": "Werktag", "e": "Wochenende"}


def ordner() -> Path:
    o = modell_ordner() / "stoerprofil"
    o.mkdir(parents=True, exist_ok=True)
    return o


def rezepte(name: str) -> dict[str, Rezept]:
    """Die aktiven Rezepte der Räume mit Steigleitung, ergänzt um das Störprofil und/oder
    den Zustand „Mensch“ (dann werden die Größen des Modells mit diesem Zustand geschätzt;
    sein Rauschen und seine Abklingzeit bleiben fest)."""
    art, mensch = VARIANTEN[name]
    erg = {}
    for k, r in lade_rezepte().items():
        if k not in RAEUME_PROFIL:
            continue
        neu = dataclasses.replace(r, name=name, stoerprofil=art)
        if mensch:
            fest = ("q_d", "tau_d")
            neu = dataclasses.replace(
                neu, struktur=rm.struktur_name(r.struktur, stoer="dr"),
                start=r.start | {"q_d": sg.Q_DETEKTOR, "tau_d": TAU_MENSCH},
                fest=(*r.fest, *fest), nachtraining_fest=(*r.nachtraining_fest, *fest))
        erg[k] = neu
    return erg


def walkforward(eng, kerne: int = 4, ausgabe=print) -> None:
    hp.walkforward(eng, [], kerne, ausgabe)  # „Basis“ (nur bei neuen Testtagen oder Rezepten)
    for name in VARIANTEN:
        rz = rezepte(name)
        wf.walkforward(eng, list(rz), rz, kerne=kerne, ausgabe=ausgabe)


def _w_profil(k: str, name: str) -> dict:
    """Ein Raum, eine Variante: Profil aus allen Trainingstagen (wie das Nachtraining)."""
    d = lade_raumdaten(k)
    train = (BEGINN, trainingsende())
    r = rezepte(name)[k]
    werte, _ml, _c = trainiere_rezept(d, r, train)
    erg = {"k": k, "name": name, "tage": (train[1] - train[0]).days,
           "profil": {n: float(v) for n, v in werte.items() if n.startswith("sp_")}}
    if name == V_MUSTER:
        mu = sg.muster(d, Modell(rm.STRUKTUREN[r.struktur], werte), train)
        erg["muster"] = json.loads(mu.to_json(orient="records"))
    return erg


def profile(kerne: int = 4, ausgabe=print) -> Path:
    erg = verteile(_w_profil, [(k, n) for n in MIT_PROFIL for k in RAEUME_PROFIL], kerne,
                   lambda s: None)
    aus = {"stand": db.stand_zeile(), "profile": {
        n: {e["k"]: {"tage": e["tage"], "profil": e["profil"]} for e in erg if e["name"] == n}
        for n in MIT_PROFIL},
        "muster": {e["k"]: e["muster"] for e in erg if "muster" in e}}
    ziel = ordner() / "profile.json"
    ziel.write_text(json.dumps(aus), encoding="utf-8")
    ausgabe(f"Profile: {ziel}")
    return ziel


# ---------------------------------------------------------------- Auswertung


def kurve(profil: dict[str, float], gruppe: str) -> np.ndarray:
    """Profil einer Gruppe in K/h je Abschnitt (leer, wenn es die Gruppe nicht gibt)."""
    namen = rm.stoerprofil_schluessel(gruppe)
    return np.array([profil[n] for n in namen]) if namen[0] in profil else np.array([])


def _uhr(abschnitt: int) -> str:
    m = abschnitt * rm.STOERPROFIL_MIN
    return f"{m // 60:02d}:{m % 60:02d}"


def beschreibe(profil: dict[str, float]) -> list[dict]:
    """Je Gruppe: größter und kleinster Wert mit Uhrzeit, Mittel über den Tag."""
    zeilen = []
    for gruppe, text in GRUPPEN.items():
        k = kurve(profil, gruppe)
        if len(k):
            zeilen.append({"gruppe": text, "max": float(k.max()), "max_um": _uhr(int(k.argmax())),
                           "min": float(k.min()), "min_um": _uhr(int(k.argmin())),
                           "mittel": float(k.mean())})
    return zeilen


def zerlegung(profile_s1: dict[str, dict], profile_s2: dict[str, dict],
              profile_s3: dict[str, dict] | None = None) -> dict:
    """Was die Profile über die Quellen sagen:
    - `manchmal`: je Raum Mittel minus Median der Tage (größter Wert mit Uhrzeit) – Wärme,
      die nur an manchen Tagen kommt und das Mittel hebt, den Median aber nicht: passt zu
      Menschen und Geräten.
    - `gemeinsam`: Zusammenhang der Kurven „alle Tage“ von WZ und AZ (Korrelation) und der
      gemeinsame Anteil (Mittel beider Kurven) – was beide Räume jeden Tag gleich bekommen,
      passt zu Steigleitung und Hausheizung.
    - `werktag_mehr`: je Raum die Kurve Werktag − Wochenende (größter Wert mit Uhrzeit) –
      was nur an Werktagen dazukommt, passt zu Anwesenheit und Arbeit."""
    erg: dict = {"gemeinsam": None, "werktag_mehr": {}, "manchmal": {}}
    for k, p in (profile_s3 or {}).items():
        haus, mittel = kurve(p["profil"], "a"), kurve((profile_s1.get(k) or {}).get(
            "profil", {}), "a")
        if len(haus) and len(mittel):
            diff = mittel - haus
            erg["manchmal"][k] = {"max": float(diff.max()), "max_um": _uhr(int(diff.argmax())),
                                  "min": float(diff.min()), "min_um": _uhr(int(diff.argmin()))}
    kurven = {k: kurve(p["profil"], "a") for k, p in profile_s1.items()}
    if all(len(kurven.get(k, [])) for k in RAEUME_PROFIL):
        a, b = (kurven[k] for k in RAEUME_PROFIL)
        gem = (a + b) / 2.0
        erg["gemeinsam"] = {
            "korrelation": (float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0
                            else float("nan")),
            "max": float(gem.max()), "max_um": _uhr(int(gem.argmax())),
            "min": float(gem.min()), "min_um": _uhr(int(gem.argmin()))}
    for k, p in profile_s2.items():
        w, e = kurve(p["profil"], "w"), kurve(p["profil"], "e")
        if len(w) and len(e):
            diff = w - e
            erg["werktag_mehr"][k] = {"max": float(diff.max()), "max_um": _uhr(int(diff.argmax())),
                                      "min": float(diff.min()), "min_um": _uhr(int(diff.argmin()))}
    return erg


def muster_tabelle(muster: list[dict], stunden: int = 2) -> list[list[str]]:
    """Muster der Zusatzwärme je Tagesart in Blöcken von `stunden`: „Anteil der Tage
    (Stärke an diesen Tagen)“; erste Spalten: Tagesart und größte Zahl der Tage."""
    t = pd.DataFrame(muster)
    if t.empty:
        return []
    je_block = stunden * 60 // rm.STOERPROFIL_MIN
    t["block"] = t["abschnitt"] // je_block
    zeilen = []
    for wochenende, text in ((False, "Werktag"), (True, "Wochenende")):
        g = t[t["wochenende"] == wochenende]
        if g.empty:
            continue
        zeile = [text, str(int(g["tage"].max()))]
        for block in range(24 // stunden):
            b = g[g["block"] == block]
            if b.empty:
                zeile.append("–")
                continue
            staerke = b["staerke"].dropna()
            zeile.append(_z(100 * float(b["anteil"].mean()), 0, " %")
                         + (f" ({_z(float(staerke.mean()), 1, vz=True)})" if len(staerke) else ""))
        zeilen.append(zeile)
    return zeilen


def _z(v, stellen: int = 3, einheit: str = "", vz: bool = False) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    return f"{v:{'+' if vz else ''}.{stellen}f}".replace(".", ",") + einheit


def _tab(kopf: list[str], zeilen: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(kopf) + " |", "|" + "---|" * len(kopf),
            *("| " + " | ".join(z) + " |" for z in zeilen), ""]


def vergleich(name: str) -> pd.DataFrame:
    """Je Raum: Hauptkennzahl und Stufe-1-Quote von „Basis“ und Variante, Aktivierungsregel."""
    basis, neu, regel = kd.kennzahlen(V_BASIS), kd.kennzahlen(name), kd.regel(name)
    zeilen = []
    for k in RAEUME_PROFIL:
        if k not in neu.index or k not in regel:
            continue
        r = regel[k]
        zeilen.append({
            "raum": k, "haupt_basis": float(basis.loc[k, "haupt"]),
            "haupt": float(neu.loc[k, "haupt"]), "stufe1_basis": float(basis.loc[k, "stufe1"]),
            "stufe1": float(neu.loc[k, "stufe1"]), "n": int(neu.loc[k, "n_ungestoert"]),
            "erfuellt": r["erfuellt"], "besser": ", ".join(r["besser"]),
            **{f: r[f] for f in r if f.endswith(("_diff", "_von", "_bis"))}})
    return pd.DataFrame(zeilen)


def bericht() -> Path:
    da = [n for n in VARIANTEN if hp._wf_vorhanden(n)]
    tage = sorted(wf.lade(V_BASIS)["testtag"].unique()) if hp._wf_vorhanden(V_BASIS) else []
    t = ["# Störprofil als Baustein", "", db.stand_zeile(), "",
         ("Persönliche Daten: Die Profile zeigen, wann regelmäßig Wärme dazukommt. Dieser "
          "Bericht bleibt im Datenordner."), "",
         (f"Verglichen wird gegen die aktiven Rezepte („Basis“) auf {len(tage)} Testtagen"
          + (f" ({tage[0]} bis {tage[-1]})" if tage else "") + ", je Testtag gelernt nur aus "
          "den Tagen davor. Hauptkennzahl: mittlere Abweichung nach 60 min, Starts mit "
          "Änderung, ohne gestörte Starts. „Nicht schlechter“ nach der Aktivierungsregel "
          "(alle Starts, ruhig und mit Änderung; obere 90-%-Grenze höchstens +0,02 K)."), ""]
    for name in da:
        v = vergleich(name)
        t += [f"## {name}: {TEXT[name]}", ""]
        t += _tab(
            ["Raum", "Abweichung Basis", "mit Profil", "Stufe 1 Basis", "mit Profil", "Starts",
             "Differenz ruhig (90 %)", "Differenz mit Änderung (90 %)",
             "Differenz ungestört (90 %)", "nicht schlechter", "besser in"],
            [[z.raum, _z(z.haupt_basis, 3, " K"), _z(z.haupt, 3, " K"),
              _z(100 * z.stufe1_basis, 0, " %"), _z(100 * z.stufe1, 0, " %"), str(z.n),
              *(f"{_z(getattr(z, f'{s}_diff'), 3, vz=True)} ({_z(getattr(z, f'{s}_von'), 3, vz=True)}"
                f" bis {_z(getattr(z, f'{s}_bis'), 3, vz=True)})"
                for s in ("ruhig", "aenderung", "ungestoert")),
              "ja" if z.erfuellt else "nein", z.besser or "–"] for z in v.itertuples()])
    datei = ordner() / "profile.json"
    if datei.exists():
        inhalt = json.loads(datei.read_text(encoding="utf-8"))
        p = inhalt["profile"]
        t += ["## Die gelernten Profile (alle Trainingstage)", "",
              ("Zusatzwärme auf die Raumluft in K/h je Uhrzeit, schon zu 0 geschrumpft. "
               "„Abgezogen“ ist der Anteil, der mit dem Verlauf der Hausheizung a(t) läuft "
               "(K/h je Einheit a): Er gehört ins Modell und steckt nicht im Profil. Ein Wert "
               "über 0 heißt: Bei laufender Hausheizung kommt mehr Wärme an, als das Modell "
               "über Steigleitung und Nachbarn ansetzt."), ""]
        zeilen = []
        for name in MIT_PROFIL:
            for k, e in (p.get(name) or {}).items():
                for b in beschreibe(e["profil"]):
                    zeilen.append([name, k, b["gruppe"], f"{_z(b['max'], 2, vz=True)} um {b['max_um']}",
                                   f"{_z(b['min'], 2, vz=True)} um {b['min_um']}",
                                   _z(b["mittel"], 2, vz=True),
                                   _z(e["profil"].get("sp_steigung"), 2, vz=True),
                                   str(e["tage"])])
        t += _tab(["Variante", "Raum", "Tage", "größter Wert", "kleinster Wert",
                   "Mittel über den Tag", "abgezogen (∝ a)", "Trainingstage"], zeilen)
        z = zerlegung(p.get("Basis+S1") or {}, p.get("Basis+S2") or {},
                      p.get("Basis+S3") or {})
        t += ["## Was die Profile über die Quellen sagen", ""]
        if z["gemeinsam"]:
            g = z["gemeinsam"]
            t += [(f"- **In beiden Räumen jeden Tag gleich** (passt zu Steigleitung und "
                   f"Hausheizung): Die Kurven von WZ und AZ hängen mit {_z(g['korrelation'], 2)} "
                   f"zusammen (1 = gleicher Verlauf). Gemeinsamer Anteil: höchstens "
                   f"{_z(g['max'], 2, vz=True)} K/h um {g['max_um']}, mindestens "
                   f"{_z(g['min'], 2, vz=True)} K/h um {g['min_um']}.")]
        for k, w in z["werktag_mehr"].items():
            t += [(f"- **{k}, nur an Werktagen** (passt zu Anwesenheit und Arbeit): Werktag "
                   f"minus Wochenende höchstens {_z(w['max'], 2, vz=True)} K/h um {w['max_um']}, "
                   f"mindestens {_z(w['min'], 2, vz=True)} K/h um {w['min_um']}.")]
        for k, w in z["manchmal"].items():
            t += [(f"- **{k}, nur an manchen Tagen** (passt zu Menschen und Geräten): Mittel "
                   f"minus Median der Tage höchstens {_z(w['max'], 2, vz=True)} K/h um "
                   f"{w['max_um']}, mindestens {_z(w['min'], 2, vz=True)} K/h um {w['min_um']}.")]
        t += ["", ("Einschränkung: Die Störgröße ist die Summe aller unerklärten Wärme samt der "
                   "Fehler des Modells. Zur Zeit der Soll-Wechsel heizt der Heizkörper; ein "
                   "Fehler seines Modells landet im selben Profil. Bei wenigen Wochenendtagen "
                   "ist „Werktag minus Wochenende“ noch stark vom Zufall bestimmt."), ""]
        if inhalt.get("muster"):
            t += ["## Wann die Zusatzwärme kommt (Muster)", "",
                  ("Je Raum und Tagesart: Anteil der Tage, an denen in diesem Zeitraum mehr "
                   f"als {_z(sg.ERHOEHT, 1)} K/h über dem „Haus“-Wert (Median aller Tage) "
                   "unerklärte Wärme ankam, in Klammern die mittlere Stärke an diesen Tagen in "
                   "K/h. Ein hoher Anteil zur immer gleichen Zeit ist ein Muster, mit dem das "
                   "Modell rechnen kann; ein mittlerer Anteil heißt „kommt manchmal“ – dafür "
                   "ist die laufende Erkennung („Mensch“) da. Zeiten mit Lüften, Kochen und "
                   "anderen bekannten Ereignissen zählen nicht mit."), ""]
            for k, mu in inhalt["muster"].items():
                t += [f"### {k}", ""]
                t += _tab(["Tagesart", "Tage", *(f"{h:02d}–{h + 2:02d}" for h in range(0, 24, 2))],
                          muster_tabelle(mu))
        t += ["## Die Kurven", ""]
        kopf = ["Variante", "Raum", "Tage", *(f"{h:02d}–{h + 2:02d}" for h in range(0, 24, 2))]
        zeilen = []
        je_block = 120 // rm.STOERPROFIL_MIN
        for name in MIT_PROFIL:
            for k, e in (p.get(name) or {}).items():
                for gruppe, text in GRUPPEN.items():
                    kv = kurve(e["profil"], gruppe)
                    if len(kv):
                        zeilen.append([name, k, text, *(_z(float(b.mean()), 2, vz=True)
                                                        for b in kv.reshape(-1, je_block))])
        t += _tab(kopf, zeilen)
    ziel = ordner() / "bericht_stoerprofil.md"
    ziel.write_text("\n".join(t), encoding="utf-8")
    return ziel


def lauf(eng, schritte: list[str], kerne: int = 4, ausgabe=print) -> None:
    for s in schritte:
        ausgabe(f"== Schritt {s}")
        if s == "walkforward":
            walkforward(eng, kerne, ausgabe)
        elif s == "profil":
            profile(kerne, ausgabe)
        elif s == "bericht":
            ausgabe(f"Bericht: {bericht()}")
        else:
            raise ValueError(f"Unbekannter Schritt: {s}")

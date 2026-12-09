"""Bausteine je Raum kombinieren, je Raum auswählen und laufend bewerten (nur Labor; Regeln:
PLAN.md, „Bausteine je Raum“).

Kombinationen (alle auf B2):
  E1                      Totbereich je Kalibrier-Abschnitt
  E1+E3                   dazu Lüften als zusätzlicher Verlust (Fensterkontakt; WZ und AZ mit
                          dem gemeinsamen Eingang „alle Fenster offen“)
  …+H1, …+H0b, …+H1+H0b   dazu Wasserspeicher des Heizkörpers, Trägheit des Fühlers, beides
  …H0bg                   Trägheit des Fühlers mit einer Zeitkonstante für alle vier Räume
  E1+E3r…                 Lüften in WZ und AZ nur aus dem eigenen Fühler erkannt („Lüften
                          erkannt“, `RaumDaten.lueften_erkannt`); SZ und KU wie E1+E3
  E1+E3b…, E1+E3c…        Lüften in SZ und KU (eigener Fensterkontakt) mit einem Verlust, der
                          der aktuellen Lufttemperatur des Modells folgt (E3b); dazu ein
                          geschätzter Anteil direkt auf die Wand (E3c); WZ und AZ wie E1+E3

Geschätzt wird jede Kombination für alle Räume gemeinsam, ausgewählt wird je Raum:
`auswahl()` nach Regel (1) – gegen „Basis“ im Raum „nicht schlechter“, darunter die kleinste
Abweichung „mit Änderung, ohne gestörte Starts“ nach 60 min.

Schritte (Ergebnisse unter <daten>/modell/heizkoerper/ und <daten>/modell/kandidaten/):
  map, walkforward, pulsantwort   wie in `heizkoerperpruefung`, für die genannten Kombinationen
  profil       Profile und Residuen der je Raum gewählten Kombination; dazu die Größen von H1
               und H0b in der Kombination mit beiden
  totbereich   Totbereich nach einer Kalibrierung: Vorhersage aus den Kalibrierwerten,
               Einschwingen, Vorhersagegüte in dieser Zeit (`totbereichnachlauf`)
  obergrenze   Obergrenze der Stufe-1-Quote: ein exakt stimmendes Modell mit dem echten
               Meldeverhalten des Fühlers (`bewertung/obergrenze`)
  nacht        laufende Bewertung: Walk-Forward der Kandidaten auf allen Testtagen, Stand je
               Raum als JSON (Seite „Kandidaten“ der Labor-Oberfläche)
  aktivieren   die gewählte Kombination je Raum im Labor aktiv schalten (eigene Rezeptdatei
               im Datenordner; `config/aktive_modelle.toml` bleibt unberührt)
  bericht      Bericht neu schreiben

In der Prod-Instanz ist alles hier gesperrt; dort wird nichts aktiviert.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import db
from . import heizkoerperpruefung as hp
from .bewertung import walkforward as wf
from .entitaeten import RAEUME
from .konfig import modell_ordner
from .modell.parallel import verteile

V_BASIS, V_B2 = hp.V_BASIS, hp.V_B2
OHNE_KONTAKT = ("WZ", "AZ")  # kein eigener Fensterkontakt
MIT_KONTAKT = ("SZ", "KU")
H = 60  # Horizont der Hauptkennzahl in Minuten

_E3 = {"zusatz": ("k_fenster",), "start": {"k_fenster": 0.005}, "neue": ("k_fenster",)}
_TEILE: dict[str, dict] = {
    "E3": _E3,
    "E3r": _E3 | {"fest_raum": {k: {"lueften_erkannt": 1.0} for k in OHNE_KONTAKT}},
    "E3b": _E3 | {"fest_raum": {k: {"lueften_zustand": 1.0} for k in MIT_KONTAKT}},
    "E3c": {"zusatz": ("k_fenster",), "start": {"k_fenster": 0.005, "f_lw": 0.3},
            "neue": ("k_fenster", "f_lw"),
            "fest_raum": {k: {"lueften_zustand": 1.0} for k in MIT_KONTAKT},
            "zusatz_raum": {k: ("f_lw",) for k in MIT_KONTAKT}},
    "H1": {"wasser": True, "start": {"tau_wk": 5.0, "r_x": 0.5}, "neue": ("tau_wk", "r_x")},
    "H0b": {"fuehler": True, "start": {"tau_s": 2.0}, "neue": ("tau_s",)},
    "H0bg": {"fuehler": True, "start": {"tau_s": 2.0}, "neue": ("tau_s",),
             "gemeinsam": ("tau_s",)},
}
_TEXT = {"E3": "Lüften (Fensterkontakt)", "E3r": "Lüften (WZ und AZ nur aus dem Fühler erkannt)",
         "E3b": "Lüften (SZ und KU: Verlust folgt der Lufttemperatur des Modells)",
         "E3c": "Lüften (SZ und KU: wie E3b, ein Anteil direkt auf die Wand)",
         "H1": "Wasserspeicher", "H0b": "Trägheit des Fühlers",
         "H0bg": "Trägheit des Fühlers (eine Zeitkonstante für alle Räume)"}


def _baustein(teile: tuple[str, ...]) -> hp.Baustein:
    """Kombination auf „E1“: alle genannten Teile zusammen. Mit der gemeinsamen
    Zeitkonstante der Fühler („H0bg“) baut sie auf derselben Kombination mit einer
    Zeitkonstante je Raum auf: Die Schätzung wechselt zwischen gemeinsamen Werten und Räumen
    ab und bliebe sonst bei „kein träger Fühler“ hängen."""
    t = [_TEILE[n] for n in teile]
    basis = ("+".join(("E1", *("H0b" if n == "H0bg" else n for n in teile)))
             if "H0bg" in teile else "E1")
    return hp.Baustein(
        basis, "E1 + " + ", ".join(_TEXT[n] for n in teile),
        zusatz=tuple(dict.fromkeys(z for x in t for z in x.get("zusatz", ()))),
        start={k: v for x in t for k, v in x.get("start", {}).items()},
        wasser=any(x.get("wasser", False) for x in t),
        fuehler=any(x.get("fuehler", False) for x in t),
        neue=tuple(dict.fromkeys(z for x in t for z in x.get("neue", ()))),
        gemeinsam=tuple(dict.fromkeys(z for x in t for z in x.get("gemeinsam", ()))),
        fest_raum={k: v for x in t for k, v in x.get("fest_raum", {}).items()},
        zusatz_raum={k: v for x in t for k, v in x.get("zusatz_raum", {}).items()})


def _kombinationen() -> dict[str, tuple[str, ...]]:
    erg: dict[str, tuple[str, ...]] = {}
    for lueften in ((), ("E3",), ("E3r",), ("E3b",), ("E3c",)):
        for dyn in ((), ("H1",), ("H0b",), ("H1", "H0b"), ("H0bg",), ("H1", "H0bg")):
            teile = (*lueften, *dyn)
            # die gemeinsame Zeitkonstante nur ohne Lüften und mit dem Fensterkontakt (E3)
            if teile and not ("H0bg" in teile and lueften not in ((), ("E3",))):
                erg["+".join(("E1", *teile))] = teile
    return erg


KOMBINATIONEN = _kombinationen()
hp.BAUSTEINE |= {name: _baustein(teile) for name, teile in KOMBINATIONEN.items()}
# Reihenfolge der Tabellen; „E1“ gibt es schon (heizkoerperpruefung)
ALLE = (V_B2, "E1", *KOMBINATIONEN)
# Varianten aus dem Auftrag davor (mit Kalibrier-Stoß): nur noch auf Wunsch zum Vergleich
FRUEHER = ("E123", "H1", "H0b")


def raumeigen(name: str) -> bool:
    """Kombination mit „Lüften erkannt“ in WZ und AZ (für SZ und KU dasselbe wie mit E3)."""
    return "E3r" in name.split("+")


def zaehlt(name: str, raum: str) -> bool:
    """Zählt die Kombination in diesem Raum? „Lüften erkannt“ (E3r) nur in den Räumen ohne
    eigenen Fensterkontakt, E3b/E3c nur in denen mit – in den anderen Räumen sind diese
    Kombinationen dasselbe wie mit E3."""
    teile = name.split("+")
    if "E3r" in teile:
        return raum in OHNE_KONTAKT or raum == "alle"
    if "E3b" in teile or "E3c" in teile:
        return raum in MIT_KONTAKT or raum == "alle"
    return True


def ordner() -> Path:
    o = modell_ordner() / "kandidaten"
    o.mkdir(parents=True, exist_ok=True)
    return o


def gerechnet(namen: tuple[str, ...] | list[str] | None = None) -> list[str]:
    """Kombinationen mit MAP-Schätzung und einem Walk-Forward über dieselben Testtage wie
    „Basis“ (die laufende Bewertung rechnet nur die Kandidaten neu; ältere Ergebnisse mit
    weniger Testtagen zählen dann nicht mehr mit)."""
    da = [n for n in (namen or ALLE) if hp._lade("map", n) is not None and hp._wf_vorhanden(n)]
    if not da or not hp._wf_vorhanden(V_BASIS):
        return da
    tage = set(wf.lade(V_BASIS)["testtag"].unique())
    return [n for n in da if set(wf.lade(n)["testtag"].unique()) == tage]


# ---------------------------------------------------------------- Kennzahlen und Auswahl


MARKEN = ("kochen", "fenster", "lueften", "erkannt")  # was einen Start „gestört“ macht


def tabelle(name: str, h: int = H) -> pd.DataFrame:
    """Walk-Forward-Tabelle einer Kombination; die Markierungen der gestörten Starts kommen
    für alle aus der Tabelle von „Basis“ (gleiche Startpunkte, gleiche Menge für alle – auch
    für Ergebnisse, die vor „Lüften erkannt“ gerechnet wurden)."""
    a = wf.lade(name)
    if name == V_BASIS:
        return a
    spalten = [f"{m}{h}" for m in MARKEN]
    b = wf.lade(V_BASIS)
    b = b[["raum", "start", *(s for s in spalten if s in b.columns)]]
    return a.drop(columns=[s for s in spalten if s in a.columns]).merge(
        b, on=["raum", "start"], how="left")


def urteil(alt: str, neu: str, h: int = H, ungestoert: bool = False) -> pd.DataFrame:
    """Gepaarter Vergleich nach der Aktivierungsregel; mit `ungestoert` nur auf den Starts
    ohne Störung bis zum Ziel."""
    a = tabelle(alt, h)
    if ungestoert:
        a = a[~hp.gestoert_maske(a, h)]
    return wf.gepaarter_vergleich(a, wf.lade(neu), h)


def kennzahlen(name: str, h: int = H) -> pd.DataFrame:
    """Je Raum (und „alle“): Hauptkennzahl („mit Änderung, ohne gestörte Starts“), Stufe 1,
    Abweichung über alle Starts mit Änderung, Zahl der Starts und Anteil der gestörten."""
    a = tabelle(name, h)
    s1 = hp.stufe1(a, h).set_index("Raum")
    t = a[a["Änderung"] & a[f"y{h}"].notna() & a[f"m{h}"].notna()]
    fehler = (t[f"m{h}"] - t[f"y{h}"]).abs()
    alle = {**fehler.groupby(t["raum"]).mean().to_dict(), "alle": float(fehler.mean())}
    return pd.DataFrame({
        "haupt": s1["Abweichung ungestört"], "stufe1": s1["Quote"],
        "n_ungestoert": s1["n ungestört"], "gestoert": s1["gestört"],
        "abweichung": pd.Series(alle)}).reindex(s1.index)


def regel(name: str, gegen: str = V_BASIS) -> dict[str, dict]:
    """Aktivierungsregel je Raum gegen `gegen` (alle Starts, ruhig und mit Änderung, 60 min)
    und der gepaarte Vergleich auf den ungestörten Starts mit Änderung."""
    g = urteil(gegen, name)
    u = urteil(gegen, name, ungestoert=True)
    erg = {}
    for raum, t in g.groupby("Raum", sort=False):
        zeile = lambda tab, sit, raum=raum: tab[(tab["Raum"] == raum) & (tab["Situation"] == sit)]
        erg[raum] = {
            "erfuellt": bool(t["nicht schlechter"].all()),
            "besser": [s for s in ("ruhig", "Änderung")
                       if len(zeile(g, s)) and bool(zeile(g, s)["besser"].iloc[0])],
            **{f"{kurz}_{feld}": (float(zeile(tab, sit)[spalte].iloc[0])
                                  if len(zeile(tab, sit)) else float("nan"))
               for kurz, tab, sit in (("ruhig", g, "ruhig"), ("aenderung", g, "Änderung"),
                                      ("ungestoert", u, "Änderung"))
               for feld, spalte in (("diff", "Differenz"), ("von", "90 % von"),
                                    ("bis", "90 % bis"))}}
    return erg


def auswahl(namen: list[str] | None = None) -> dict[str, dict]:
    """Regel (1): je Raum die Kombination, die gegen „Basis“ im Raum „nicht schlechter“ ist
    und die kleinste Hauptkennzahl hat; sonst „Basis“. Dazu die Rangfolge aller, die die
    Regel erfüllen. Kombinationen mit „Lüften erkannt“ zählen nur in WZ und AZ."""
    namen = gerechnet(namen)
    basis = kennzahlen(V_BASIS)
    kz = {n: kennzahlen(n) for n in namen}
    rg = {n: regel(n) for n in namen}
    erg = {}
    for raum in RAEUME:
        if raum not in basis.index:
            continue
        zeilen = []
        for n in namen:
            if not zaehlt(n, raum):
                continue
            if raum not in kz[n].index or raum not in rg[n]:
                continue
            zeilen.append({"name": n, "haupt": float(kz[n].loc[raum, "haupt"]),
                           "erfuellt": rg[n][raum]["erfuellt"]})
        ok = sorted((z for z in zeilen if z["erfuellt"] and np.isfinite(z["haupt"])),
                    key=lambda z: z["haupt"])
        beste = ok[0]["name"] if ok and ok[0]["haupt"] < float(basis.loc[raum, "haupt"]) \
            else V_BASIS
        erg[raum] = {"gewaehlt": beste, "rang": [z["name"] for z in ok],
                     "haupt_basis": float(basis.loc[raum, "haupt"]),
                     "haupt": float(kz[beste].loc[raum, "haupt"]) if beste != V_BASIS
                     else float(basis.loc[raum, "haupt"]),
                     "testtage": int(wf.lade(V_BASIS)["testtag"].nunique())}
    return erg


def kandidaten_liste(wahl: dict[str, dict] | None = None, je_raum: int = 3) -> list[str]:
    """Kandidaten der laufenden Bewertung: je Raum die besten `je_raum` Kombinationen nach
    der Hauptkennzahl (unter denen, die die Regel erfüllen), dazu B2."""
    wahl = wahl or auswahl()
    namen = [V_B2]
    for w in wahl.values():
        namen += w["rang"][:je_raum]
    return list(dict.fromkeys(namen))


# ---------------------------------------------------------------- Profile (Regel 4)


def profile(eng, kerne: int = 4, ausgabe=print) -> None:
    """Profil-Likelihood und Residuen nur für die je Raum gewählte Kombination; dazu die
    Größen von H1 und H0b in der Kombination mit beiden (je Raum die mit der kleineren
    Hauptkennzahl), um zu sehen, ob beide zusammen bestimmbar sind."""
    wahl = auswahl()
    auftraege = {(w["gewaehlt"], k): None for k, w in wahl.items() if w["gewaehlt"] != V_BASIS}
    beide = [n for n in gerechnet() if {"H1", "H0b"} <= set(n.split("+"))]
    for k in wahl:
        da = [n for n in beide if zaehlt(n, k)]
        if da:
            kz = {n: float(kennzahlen(n).loc[k, "haupt"]) for n in da}
            auftraege.setdefault((min(kz, key=kz.get), k), ("tau_wk", "r_x", "tau_s"))
    liste = [(k, name, nur) for (name, k), nur in auftraege.items()]
    ausgabe("Profile: " + ", ".join(f"{k} „{n}“" + (" (nur H1/H0b)" if nur else "")
                                    for k, n, nur in liste))
    res = verteile(_w_profil, liste, kerne, ausgabe)
    erg: dict[str, dict] = {}
    for r in res:
        erg.setdefault(r["name"], {})[r["k"]] = r["profile"]
    (ordner() / "profile.json").write_text(json.dumps(erg), encoding="utf-8")
    gewaehlt = [(k, w["gewaehlt"]) for k, w in wahl.items() if w["gewaehlt"] != V_BASIS]
    res = verteile(hp._w_residuen, gewaehlt, kerne, lambda s: None)
    (ordner() / "residuen.json").write_text(json.dumps(
        {r["k"]: {"name": n, "befunde": r["befunde"], "referenz": r["referenz"]}
         for r, (_k, n) in zip(res, gewaehlt, strict=True)}), encoding="utf-8")


def _w_profil(k: str, name: str, nur: tuple[str, ...] | None) -> dict:
    return hp._w_profil(k, name, nur) | {"name": name}


# ---------------------------------------------------------------- Obergrenze der Stufe-1-Quote

# geschätztes Prozessrauschen und halbe Standardabweichung (PLAN.md); dazu als Einordnung ein
# Viertel
RAUSCH_FAKTOREN = (1.0, 0.5, 0.25)


def _w_obergrenze(k: str, name: str, start_iso: list[str], wiederholungen: int) -> dict:
    """Ein Raum: Quote eines exakt stimmenden Modells (Werte der gemeinsamen Schätzung) auf
    den Startpunkten der Stufe-1-Kennzahl, je Rauschstärke."""
    from .bewertung import obergrenze as og
    from .modell import raummodell as rm
    from .modell.raumdaten import lade_raumdaten
    from .modell.schaetzung import Modell

    m = hp._lade("map", name)
    modell = Modell(rm.STRUKTUREN[m["strukturen"][k]], hp._zahlen(m["fits"][k]["werte"]))
    d = lade_raumdaten(k)
    st = d.index.get_indexer(pd.DatetimeIndex(pd.to_datetime(start_iso, utc=True))
                             .tz_convert(d.index.tz))
    st = st[st >= 0]
    erg = {str(f): og.zusammenfassung(og.quoten(d, og.mit_rauschen(modell, f), st,
                                                wiederholungen, H))
           for f in RAUSCH_FAKTOREN}
    return {"k": k, "name": name, "ergebnis": erg, "protokoll": [
        f"  {k} „{name}“: " + "; ".join(
            f"Rauschen × {f}: {e['quote']:.0%} [{e['quote_von']:.0%}; {e['quote_bis']:.0%}]"
            for f, e in erg.items()) + f" ({erg['1.0']['n']} Starts)"]}


def obergrenze(kerne: int = 4, ausgabe=print, wiederholungen: int = 30) -> Path:
    """Schritt 3: Obergrenze der Stufe-1-Quote je Raum mit der gewählten Kombination (bleibt
    ein Raum bei „Basis“: mit der besten Kombination nach der Hauptkennzahl)."""
    wahl = auswahl()
    basis = tabelle(V_BASIS)
    t = basis[basis["Änderung"] & basis[f"y{H}"].notna() & basis[f"m{H}"].notna()]
    t = t[~hp.gestoert_maske(t, H)]
    auftraege = []
    for k, w in wahl.items():
        name = w["gewaehlt"]
        if name == V_BASIS:
            da = [n for n in gerechnet() if zaehlt(n, k)]
            name = min(da, key=lambda n, k=k: float(kennzahlen(n).loc[k, "haupt"]))
        starts = [pd.Timestamp(x).isoformat() for x in t.loc[t["raum"] == k, "start"]]
        auftraege.append((k, name, starts, wiederholungen))
    res = verteile(_w_obergrenze, auftraege, kerne, ausgabe)
    ist = {r["k"]: {"stufe1": float(kennzahlen(r["name"]).loc[r["k"], "stufe1"]),
                    "haupt": float(kennzahlen(r["name"]).loc[r["k"], "haupt"])} for r in res}
    ziel = ordner() / "obergrenze.json"
    ziel.write_text(json.dumps({r["k"]: {"name": r["name"], **r["ergebnis"], "ist": ist[r["k"]]}
                                for r in res}), encoding="utf-8")
    return ziel


# ---------------------------------------------------------------- laufende Bewertung


def stand(namen: list[str] | None = None) -> dict:
    """Stand der Kandidaten je Raum (für die Seite „Kandidaten“ und den Bericht): Regel gegen
    „Basis“, Hauptkennzahl, Stufe 1, Zahl der Testtage. Enthält nur Kennzahlen der Modelle."""
    namen = gerechnet(namen)
    wahl = auswahl(namen)
    basis = wf.lade(V_BASIS)
    kz_basis = kennzahlen(V_BASIS)
    zeilen = []
    for n in namen:
        kz, rg, rb = kennzahlen(n), regel(n), (regel(n, V_B2) if n != V_B2 else {})
        for raum in (*RAEUME, "alle"):
            if raum not in kz.index or not zaehlt(n, raum) or (
                    raum == "alle" and len(n.split("+")) > 1
                    and {"E3r", "E3b", "E3c"} & set(n.split("+"))):
                continue
            zeilen.append({"name": n, "raum": raum, **{s: float(kz.loc[raum, s]) for s in kz},
                           **rg.get(raum, {}),
                           **{f"b2_{s}": v for s, v in rb.get(raum, {}).items()}})
    return {"stand": db.stand_zeile(), "erzeugt": str(pd.Timestamp.now(tz="Europe/Berlin"))[:16],
            "testtage": sorted(basis["testtag"].unique()),
            "basis": {raum: {s: float(kz_basis.loc[raum, s]) for s in kz_basis}
                      for raum in kz_basis.index},
            "auswahl": wahl, "zeilen": zeilen}


def nacht(eng, kerne: int = 4, ausgabe=print) -> Path:
    """Laufende Bewertung: Walk-Forward der Kandidaten und von „Basis“ auf allen Testtagen,
    Stand je Raum ablegen. Die Kandidatenliste steht in `kandidaten.json` (aus Schritt 1)."""
    datei = ordner() / "kandidaten.json"
    namen = (json.loads(datei.read_text(encoding="utf-8")) if datei.exists()
             else kandidaten_liste())
    namen = [n for n in namen if hp._lade("map", n) is not None]
    ausgabe(f"Kandidaten: {', '.join(namen)}")
    hp.walkforward(eng, namen, kerne, ausgabe)
    st = stand(namen)
    ziel = ordner() / "stand.json"
    ziel.write_text(json.dumps(st), encoding="utf-8")
    for raum, w in st["auswahl"].items():
        ausgabe(f"  {raum}: {w['gewaehlt']} ({w['haupt']:.3f} K gegen Basis "
                f"{w['haupt_basis']:.3f} K), {w['testtage']} Testtage")
    return ziel


def lade_stand() -> dict | None:
    datei = ordner() / "stand.json"
    return json.loads(datei.read_text(encoding="utf-8")) if datei.exists() else None


# ---------------------------------------------------------------- aktiv im Labor


def rezeptdatei_labor() -> Path:
    return ordner() / "aktive_modelle_labor.toml"


def aktiviere_labor(eng, wahl: dict[str, str] | None = None, ausgabe=print) -> dict[str, str]:
    """Je Raum die gewählte Kombination im Labor aktiv schalten: Rezepte in eine eigene Datei
    im Datenordner schreiben, darauf nachtrainieren und bewerten. `wahl`: Raum → Kombination
    (Standard: die Auswahl nach Regel 1). `config/aktive_modelle.toml` und damit die
    Vergleichsbasis „Basis“ bleiben unverändert; in Prod gesperrt."""
    from .aktive_modelle import lade_rezepte, nachtrainieren, schreibe_rezepte
    from .bewertung.bewerten import bewerten
    from .konfig import nur_dev

    nur_dev("Das Aktivschalten im Labor")
    wahl = wahl or {k: w["gewaehlt"] for k, w in auswahl().items()}
    basis = lade_rezepte()
    rezepte = {}
    for k in RAEUME:
        name = wahl.get(k, V_BASIS)
        rezepte[k] = basis[k] if name == V_BASIS else hp.rezepte(name)[k]
    datei = schreibe_rezepte(rezepte, rezeptdatei_labor())
    ausgabe("Aktiv im Labor: " + ", ".join(f"{k} {r.name}" for k, r in rezepte.items())
            + f" (Rezepte: {datei})")
    nachtrainieren(eng, list(rezepte), ausgabe=ausgabe, rezepte=lade_rezepte(datei))
    bewerten(eng, list(rezepte), ausgabe=ausgabe)
    (ordner() / "aktiv_labor.json").write_text(json.dumps(
        {"stand": db.stand_zeile(), "aktiv": {k: r.name for k, r in rezepte.items()}}),
        encoding="utf-8")
    return {k: r.name for k, r in rezepte.items()}


# ---------------------------------------------------------------- Ablauf


def lauf(eng, schritte: list[str], namen: list[str], kerne: int = 4, ausgabe=print,
         wahl: dict[str, str] | None = None) -> None:
    kurz = {n.lower(): n for n in (*ALLE, *FRUEHER)}
    namen = [kurz.get(n.lower(), n) for n in namen] or list(ALLE)
    for s in schritte:
        ausgabe(f"== Schritt {s}")
        if s == "map":
            for n in namen:
                hp.schaetze_variante(eng, n, kerne, ausgabe)
        elif s == "walkforward":
            hp.walkforward(eng, namen, kerne, ausgabe)
        elif s == "pulsantwort":
            hp.pulsantwort(eng, namen, kerne, ausgabe)
        elif s == "auswahl":
            w = auswahl()
            for raum, z in w.items():
                ausgabe(f"  {raum}: {z['gewaehlt']} ({z['haupt']:.3f} K gegen Basis "
                        f"{z['haupt_basis']:.3f} K); erfüllen die Regel: "
                        f"{', '.join(z['rang']) or 'keine'}")
            (ordner() / "kandidaten.json").write_text(json.dumps(kandidaten_liste(w)),
                                                      encoding="utf-8")
            (ordner() / "stand.json").write_text(json.dumps(stand()), encoding="utf-8")
        elif s == "profil":
            profile(eng, kerne, ausgabe)
        elif s == "totbereich":
            from . import totbereichnachlauf

            ausgabe(f"Totbereich: {totbereichnachlauf.rechne(kerne, ausgabe)}")
        elif s == "obergrenze":
            ausgabe(f"Obergrenze: {obergrenze(kerne, ausgabe)}")
        elif s == "nacht":
            ausgabe(f"Stand: {nacht(eng, kerne, ausgabe)}")
        elif s == "aktivieren":
            aktiviere_labor(eng, wahl, ausgabe)
        elif s == "bericht":
            from . import kandidatenbericht

            ausgabe(f"Bericht: {kandidatenbericht.schreibe()}")
        else:
            raise ValueError(f"Unbekannter Schritt: {s}")


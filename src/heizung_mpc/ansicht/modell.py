"""Bereich „Modell“: was sich nachts geändert hat, was auffällt, alle Parameter, Bewertung."""

from __future__ import annotations

import math

import pandas as pd
from sqlalchemy import Engine

from .. import abfragen
from ..entitaeten import RAEUME
from ..modelltabelle import PARAM_INFO, Zeile, Zelle, modelltabelle
from .worte import NBSP, prozent, raumname, zahl

AENDERUNG_AB = 0.02  # relativ: kleinere Änderungen zählen nicht als „geändert“
WENIG = 0.15  # relativ: Bleibt jede Größe darunter, hat sich „wenig geändert“
NICHT_VERGLEICHEN = ("sonnenstunden", "p_start", "p_ende")
KRITERIEN = (
    ("1. Trefferquote", f"mindestens 80{NBSP}% auf ±0,2{NBSP}K"),
    (f"2. Intervall (95{NBSP}%) trifft", f"in 90 bis 97{NBSP}% der Fälle"),
    (f"3. Intervall (95{NBSP}%) schmal", f"höchstens ±0,4{NBSP}K"),
    ("4. Besser als „bleibt wie jetzt“ und als der Blueprint",
     (f"Abweichung höchstens 80{NBSP}% des besseren der beiden und Quote mindestens 10 Punkte "
     "höher")),
)


def wert_text(z: Zeile, wert: float | None) -> str:
    if wert is None:
        return "–"
    if z.name in ("p_start", "p_ende"):
        return f"{int(wert) % 24}:{round((wert % 1) * 60) % 60:02d}"
    return f"{wert:,.0f}".replace(",", ".") if abs(wert) >= 1000 else zahl(wert, z.stellen)


def mit_einheit(z: Zeile, wert: float | None) -> str:
    return wert_text(z, wert) + (f"{NBSP}{z.einheit}" if z.einheit and wert is not None else "")


def balken(z: Zeile, wert: float | None) -> dict | None:
    """Lage des Werts im erlaubten Bereich und der erwartete Ausschnitt, je 0 … 1."""
    p = PARAM_INFO.get(z.name)
    if p is None or wert is None or z.stellgroesse or z.name in NICHT_VERGLEICHEN:
        return None
    f = (lambda x: math.log(max(x, 1e-12))) if p.log else (lambda x: x)
    lo, hi = f(p.lo * z.faktor), f(p.hi * z.faktor)
    if not hi > lo:
        return None
    ort = lambda x: min(max((f(x) - lo) / (hi - lo), 0.0), 1.0)
    erg = {"wert": ort(wert), "von": None, "bis": None}
    if z.erwartung is not None:
        a, b = z.erwartung
        erg |= {"von": 0.0 if a is None else ort(a), "bis": 1.0 if b is None else ort(b)}
    return erg


def kurz(z: Zeile) -> str:
    return z.label.removeprefix("Filter-Stellgröße: ")


def _hinweis(c: Zelle) -> str:
    rand = {"unten": "am unteren Rand", "oben": "am oberen Rand"}.get(c.rand or "", "")
    return ", ".join(t for t in (rand, "außerhalb der Erwartung" if c.ausserhalb else "") if t)


def parameter(eng: Engine, quelle: str = "endmodell") -> dict | None:
    """Parameter aller Räume mit Änderung zum vorherigen Modell; `quelle`: „endmodell“ oder
    „ml“ (Schätzung vor dem Nachtraining)."""
    t = modelltabelle(eng, quelle, vergleich=True)
    return parameter_aus(t) if t["raeume"] else None


def parameter_aus(t: dict) -> dict:
    """Aus der Vergleichstabelle (`modelltabelle.modelltabelle`): gruppen, geaendert (größte
    relative Änderung zuerst), auffaellig, modelle."""
    gruppen, geaendert, auffaellig = [], [], []
    for g in t["gruppen"]:
        if g["gruppe"] == "Gesamtbild":  # nur die Zahl der Randwerte: steht unter „Auffällig“
            continue
        zeilen = []
        for e in g["zeilen"]:
            z, werte = e["zeile"], {}
            for k in t["raeume"]:
                c = e["zellen"][k]
                alt = None if c.wert is None or c.aenderung is None else c.wert - c.aenderung
                anders = alt is not None and wert_text(z, alt) != wert_text(z, c.wert)
                hinweis = _hinweis(c)
                werte[k] = {
                    "wert": wert_text(z, c.wert), "hinweis": hinweis, "balken": balken(z, c.wert),
                    "sigma": "" if c.sigma is None else "±?" if math.isinf(c.sigma)
                    else f"± {wert_text(z, c.sigma)}",
                    "vorher": f"vorher {wert_text(z, alt)}" if anders else ""}
                if anders and z.name not in NICHT_VERGLEICHEN:
                    anteil = abs(c.aenderung) / max(abs(alt), abs(c.wert), 1e-12)
                    if anteil >= AENDERUNG_AB:
                        geaendert.append((anteil, {
                            "name": kurz(z), "raum": raumname(k), "neu": mit_einheit(z, c.wert),
                            "alt": f"vorher {wert_text(z, alt)}"}))
                if hinweis:
                    auffaellig.append({
                        "name": z.label, "raum": raumname(k), "neu": mit_einheit(z, c.wert),
                        "alt": hinweis + (f": {z.erwartung_text.split(' (')[0]}"
                                          if c.ausserhalb and z.erwartung_text else "")})
            if any(w["wert"] != "–" for w in werte.values()):
                zeilen.append({"name": z.label, "einheit": z.einheit, "text": z.definition,
                               "code": z.name, "erwartung": z.erwartung_text,
                               "bereich": e["bereich"], "werte": werte})
        if zeilen:
            gruppen.append({"name": g["gruppe"], "zeilen": zeilen})
    geaendert.sort(key=lambda x: -x[0])
    groesste = geaendert[0] if geaendert else None
    return {
        "raeume": t["raeume"], "gruppen": gruppen, "auffaellig": auffaellig,
        "geaendert": [x for _, x in geaendert],
        "satz": ("Das Modell ist wie zuvor." if groesste is None else
                 "Es hat sich wenig geändert." if groesste[0] < WENIG else
                 f"Am stärksten geändert: {groesste[1]['name']} ({groesste[1]['raum']})."),
        "modelle": [{"raum": raumname(k), "id": t["modell_ids"][k], "struktur":
                     t["strukturen"][k], "erstellt": pd.Timestamp(t["erstellt"][k])}
                    for k in t["raeume"]]}


# ---------------------------------------------------------------- Bewertung


def aufzaehlung(namen: list[str]) -> str:
    return namen[0] if len(namen) == 1 else ", ".join(namen[:-1]) + " und " + namen[-1]


def bewertung(eng: Engine, auswahl: str = "realistisch", horizont: int = 60,
              situation: str = "Änderung", zeitraum: str = "alle Testtage") -> dict | None:
    """Kennzahlen je Raum mit den vier Kriterien; gerechnet in `vorhersagetest.kennzahlen`."""
    b = abfragen.bewertung(eng, auswahl, horizont)
    return None if b.empty else bewertung_aus(b, situation, zeitraum)


def bewertung_aus(b: pd.DataFrame, situation: str, zeitraum: str) -> dict:
    """Gibt es erst einen Testtag, steht er für „alle Testtage“."""
    testtage = sorted(z for z in b["zeitraum"].unique() if z not in ("Training", "alle Testtage"))
    if zeitraum == "alle Testtage" and zeitraum not in set(b["zeitraum"]) and testtage:
        zeitraum = testtage[-1]
    passend = b[b["situation"] == situation]
    g = passend[passend["zeitraum"] == zeitraum].set_index("raum")
    raeume = []
    for k in (k for k in (*RAEUME, "alle") if k in g.index):
        z = g.loc[k]
        bester = min(z["bleibt MAE"], z["Blueprint MAE"])
        punkte = 100 * (z["Modell ±0,2"] - max(z["bleibt ±0,2"], z["Blueprint ±0,2"]))
        raeume.append({
            "raum": k, "name": "Alle Räume" if k == "alle" else raumname(k), "n": int(z["n"]),
            "quote": float(z["Modell ±0,2"]), "blueprint": float(z["Blueprint ±0,2"]),
            "bleibt": float(z["bleibt ±0,2"]), "ok": [x == "✔" for x in z["Kriterien"].split()],
            "werte": [prozent(z["Modell ±0,2"]), prozent(z["Intervall trifft"]),
                      "±" + zahl(z["Intervall ±"], 2),
                      (f"{prozent(z['Modell MAE'] / bester) if bester else '–'}\n"
                      f"{zahl(punkte, 0, vorzeichen=True)}")],
            "mae": [zahl(z[f"{n} MAE"], 2) for n in ("Modell", "Blueprint", "bleibt")]})
    einzeln = [r for r in raeume if r["raum"] != "alle"]
    gut = [r["name"] for r in einzeln if all(r["ok"])]
    if not einzeln:
        satz = "Für diese Auswahl gibt es keine Startpunkte."
    elif len(gut) == len(einzeln):
        satz = "Alle Räume erfüllen alle vier Kriterien."
    elif not gut:
        satz = "Noch kein Raum erfüllt alle vier Kriterien."
    else:
        satz = (f"{aufzaehlung(gut)} {'erfüllt' if len(gut) == 1 else 'erfüllen'} alle vier "
                "Kriterien.")
    tage = passend[passend["zeitraum"].isin(testtage)].sort_values("zeitraum")
    return {"raeume": raeume, "satz": satz, "zeitraum": zeitraum, "testtage": testtage,
            "verlauf": {r["raum"]: [
                {"tag": z["zeitraum"], "n": int(z["n"]), "quote": float(z["Modell ±0,2"]),
                 "blueprint": float(z["Blueprint ±0,2"]), "bleibt": float(z["bleibt ±0,2"])}
                for _, z in tage[tage["raum"] == r["raum"]].iterrows()] for r in einzeln}}

"""Seite „Modell“: links die Parameter (Änderungen und Auffälliges zuerst), rechts die
Bewertung mit den vier Kriterien. Am Handy zwei Reiter."""

from __future__ import annotations

import pandas as pd
from nicegui import run, ui
from sqlalchemy import Engine

from ... import abfragen
from ...ansicht import modell as daten
from ...ansicht.diagramm import RAUMFARBE
from ...ansicht.worte import KURZNAMEN, prozent, raumname
from ...db import modelle as dbm
from ...entitaeten import RAEUME
from ...konfig import TZ
from .rahmen import (
    Diagramm,
    aufklappen,
    aufklapper,
    auswahlfeld,
    e,
    pfad,
    roh,
    seite,
    tabelle,
    wahl,
)

VORNE = 4  # so viele Änderungen stehen ohne Aufklappen da


def paare_html(liste: list[dict], rot: bool = False) -> str:
    return "".join(
        f'<div class="hz-paar"><span><b>{e(x["name"])}</b><small>{e(x["raum"])}</small></span>'
        f'<span><b>{e(x["neu"])}</b><small{" class=hz-rot" if rot else ""}>{e(x["alt"])}</small>'
        "</span></div>" for x in liste)


def balken_svg(b: dict | None, hinweis: str) -> str:
    """Erlaubter Bereich als Strich, der erwartete dunkler, der Wert als Punkt."""
    if b is None:
        return ""
    x = lambda v: 5 + 54 * v
    erwartet = "" if b["von"] is None else (
        f'<rect x="{x(b["von"]):.1f}" y="4" width="{max(54 * (b["bis"] - b["von"]), 2):.1f}" '
        'height="4" fill="var(--tinte2)"></rect>')
    return ('<svg class="hz-balken" width="64" height="12" viewBox="0 0 64 12" aria-hidden="true">'
            f'<rect x="5" y="4" width="54" height="4" fill="var(--linie)"></rect>{erwartet}'
            f'<circle cx="{x(b["wert"]):.1f}" cy="6" r="5" fill="var(--{"rot" if hinweis else "petrol"})"'
            ' stroke="var(--grund)" stroke-width="1.500"></circle></svg>')


def tabelle_html(p: dict) -> str:
    """Alle Parameter; Namen klappen Definition, Bereich und Erwartung auf."""
    t = ""
    for g in p["gruppen"]:
        reihen = []
        for z in g["zeilen"]:
            mehr = "".join(f"<p>{e(x)}</p>" for x in (
                z["text"], f"Erlaubt: {z['bereich']}" if z["bereich"] else "",
                f"Erwartet: {z['erwartung']}" if z["erwartung"] else "", f"Im Code: {z['code']}")
                if x)
            name = z["name"].removeprefix("Filter-Stellgröße: ")
            einheit = f", {z['einheit']}" if z["einheit"] else ""
            zellen = [f"<details><summary>{e(name)}{e(einheit)}</summary>{mehr}</details>"]
            for k in p["raeume"]:
                w = z["werte"][k]
                zellen.append(
                    f'<b>{e(w["wert"])}</b><small>{e(w["sigma"])}</small>'
                    f'<small>{e(w["vorher"])}</small>'
                    + (f'<small class="hz-rot">{e(w["hinweis"])}</small>' if w["hinweis"] else "")
                    + balken_svg(w["balken"], w["hinweis"]))
            reihen.append(zellen)
        t += tabelle([f"<b>{e(g['name'])}</b>", *(e(KURZNAMEN[k]) for k in p["raeume"])], reihen,
                     "hz-par")
    return t


def kopf_html(p: dict, jetzt: pd.Timestamp) -> str:
    juengstes = max(m["erstellt"] for m in p["modelle"]).tz_convert(TZ)
    wann = "heute" if juengstes.date() == jetzt.date() else f"am {juengstes:%d.%m.}"
    g = p["geaendert"]
    t = (f'<h1 class="hz-titel" style="font-size:30px;line-height:34px">{e(p["satz"])}</h1>'
         f'<p class="hz-klein" style="margin:4px 0 14px">Letztes neues Modell {wann} um '
         f'{juengstes:%H:%M}, verglichen mit dem davor aktiven.</p>'
         '<h2 class="hz-zwischen">Größte Änderungen</h2>')
    t += paare_html(g[:VORNE]) if g else '<p class="hz-klein">Keine.</p>'
    if len(g) > VORNE:
        t += aufklappen(f"{len(g) - VORNE} weitere Änderungen ab 2 %", paare_html(g[VORNE:]))
    t += '<h2 class="hz-zwischen" style="margin-top:20px">Auffällig</h2>'
    t += paare_html(p["auffaellig"], True) if p["auffaellig"] else (
        '<p class="hz-klein">Kein Wert liegt am Rand oder außerhalb der Erwartung.</p>')
    return t + aufklappen("Aktive Modelle", "".join(
        f'<div class="hz-zeile hz-leicht"><span>{e(m["raum"])}</span><span>#{m["id"]}, '
        f'{m["erstellt"].tz_convert(TZ):%d.%m. %H:%M}, Struktur {e(m["struktur"])}</span></div>'
        for m in p["modelle"]))


def quoten_html(b: dict) -> str:
    """Trefferquote je Raum auf einer gemeinsamen Achse von 40 bis 100 %."""
    x = lambda q: f"{min(max((q - 0.4) / 0.6, 0.0), 1.0) * 100:.2f}%"
    raeume = ""
    for r in b["raeume"]:
        if r["raum"] == "alle":
            continue
        farbe = RAUMFARBE[r["raum"]]
        bester = max(r["blueprint"], r["bleibt"])
        raeume += (
            f'<div class="hz-raum"><div><span>{e(r["name"])} <em>n = {r["n"]}</em></span>'
            f'<span style="padding:0 0 0 8px">{prozent(r["quote"])}</span></div>'
            f'<svg width="100%" height="24" role="img" aria-label="{e(r["name"])}: Modell '
            f'{prozent(r["quote"])}, Blueprint {prozent(r["blueprint"])}, bleibt wie jetzt '
            f'{prozent(r["bleibt"])}" style="display:block;overflow:visible">'
            f'<line x1="0" x2="100%" y1="12" y2="12" stroke="var(--linie)"></line>'
            f'<line x1="{x(bester)}" x2="{x(r["quote"])}" y1="12" y2="12" stroke="{farbe}" '
            'stroke-width="3"></line>'
            f'<svg x="{x(r["bleibt"])}" overflow="visible"><rect x="-5" y="7" width="10" height="10" '
            'fill="var(--grund)" stroke="var(--tinte2)" stroke-width="2"></rect></svg>'
            f'<circle cx="{x(r["blueprint"])}" cy="12" r="5.500" fill="var(--grund)" '
            'stroke="var(--tinte2)" stroke-width="2"></circle>'
            f'<circle cx="{x(r["quote"])}" cy="12" r="8" fill="{farbe}" stroke="var(--grund)" '
            'stroke-width="2"></circle></svg></div>')
    return (f'<div class="hz-quote"><div class="hz-ziel" style="left:{x(0.8)}"><span>Ziel '
            f'80 %</span></div>{raeume}<div style="display:flex;justify-content:space-between" '
            'class="hz-klein"><span>40 %</span><span>100 %</span></div></div>'
            '<div class="hz-legende"><span><svg width="14" height="14"><circle cx="7" cy="7" r="6.500" '
            'fill="var(--tinte2)"></circle></svg>Modell</span><span><svg width="14" height="14">'
            '<circle cx="7" cy="7" r="5" fill="none" stroke="var(--tinte2)" stroke-width="2">'
            '</circle></svg>Blueprint</span><span><svg width="14" height="14"><rect x="2" y="2" '
            'width="10" height="10" fill="none" stroke="var(--tinte2)" stroke-width="2"></rect>'
            "</svg>bleibt wie jetzt</span></div>")


def bewertung_html(b: dict, horizont: int) -> str:
    spalten = [KURZNAMEN.get(r["raum"], "Alle") for r in b["raeume"]]
    kriterien = [[f"{e(name)}<small>{e(mehr)}</small>"] + [
        ("<b>ja</b>" if r["ok"][i] else '<b class="hz-rot">nein</b>')
        + f'<small>{e(r["werte"][i])}</small>' for r in b["raeume"]]
        for i, (name, mehr) in enumerate(daten.KRITERIEN)]
    mae = [[name] + [f"<b>{e(r['mae'][i])}</b>" if i == 0 else e(r["mae"][i]) for r in b["raeume"]]
           for i, name in enumerate(("Modell", "Blueprint", "bleibt wie jetzt"))]
    n = [["Startpunkte n"] + [str(r["n"]) for r in b["raeume"]]]
    ziel = "" if horizont == 60 else (' <span class="hz-rot">Die Kriterien sind für 60 min '
                                      "festgelegt.</span>")
    return (f'<h1 class="hz-titel" style="font-size:30px;line-height:34px">{e(b["satz"])}</h1>'
            f'<p class="hz-klein">So oft lag die Vorhersage nach {horizont} min höchstens '
            f"0,2 K daneben.{ziel}</p>{quoten_html(b)}"
            '<h2 class="hz-zwischen" style="margin-top:22px">Die vier Kriterien</h2>'
            + tabelle(["", *spalten], kriterien)
            + '<h2 class="hz-zwischen" style="margin-top:22px">Mittlere Abweichung in K</h2>'
            + tabelle(["", *spalten], mae + n))


def verlauf_spec(b: dict, k: str) -> dict | None:
    """Trefferquote je Testtag eines Raums mit „bleibt“ und Blueprint, als Diagrammdaten."""
    v = b["verlauf"].get(k) or []
    if not v:
        return None
    tage = [f"{pd.Timestamp(x['tag']):%d.%m.}" for x in v]
    reihe = lambda n: [[i, 100 * x[n]] for i, x in enumerate(v)]
    linie = lambda n, farbe, breite, strich="", marken=False: {
        "art": "linie", "punkte": reihe(n), "farbe": farbe, "breite": breite, "strich": strich,
        "marken": marken, "name": n}
    ziel = {"art": "linie", "punkte": [[-0.5, 80], [len(v) - 0.5, 80]], "farbe": "var(--tinte)",
            "breite": 1.5, "strich": "6 4", "name": "Ziel"}
    feld = lambda n, name: {"name": name, "art": "linie", "punkte": reihe(n), "stellen": 0,
                            "einheit": " %"}
    return {"x": [-0.5, len(v) - 0.5], "zeit": False, "xname": "Tag",
            "striche": [[i, t] for i, t in enumerate(tage)], "kompakt": True, "hoch": True,
            "name": raumname(k), "beschreibung": f"{raumname(k)}: Trefferquote je Testtag",
            "farbe": RAUMFARBE[k], "linien": [],
            "felder": [{"hoehe": 3.2, "y": [0, 100], "striche": [[0, "0 %"], [50, "50 %"],
                                                               [100, "100 %"]], "name": "",
                        "elemente": [ziel, linie("bleibt", "var(--tinte2)", 1.5),
                                     linie("blueprint", "var(--tinte2)", 1.5, "2 3"),
                                     linie("quote", RAUMFARBE[k], 2.5, "", True)]}],
            "ablesen": [feld("quote", "Modell"), feld("blueprint", "Blueprint"),
                        feld("bleibt", "bleibt"),
                        {"name": "n", "art": "linie", "punkte": [[i, x["n"]] for i, x in enumerate(v)],
                         "stellen": 0, "einheit": ""}]}


def tagesgang_spec(gemeinsam: dict) -> dict:
    """Faktor der Hausheizung über den Tag (1 = Mittel)."""
    s = abfragen.tagesgang(gemeinsam)
    punkte = [[float(x), float(y)] for x, y in s.items()]
    oben = max(2.0, float(s.max()))
    return {"x": [0, 24], "zeit": False, "xname": "Uhr", "kompakt": True, "hoch": True,
            "striche": [[h, str(h)] for h in range(0, 25, 3)], "linien": [],
            "farbe": "var(--tinte2)", "name": "Tagesgang der Hausheizung",
            "felder": [{"hoehe": 3.2, "y": [0, oben], "striche": [[0, "0"], [1, "1"], [2, "2"]],
                        "name": "", "elemente": [{"art": "linie", "punkte": punkte, "breite": 2,
                                                  "farbe": "var(--tinte2)", "name": "Faktor"}]}],
            "ablesen": [{"name": "Faktor", "art": "linie", "punkte": punkte, "stellen": 2,
                         "einheit": ""}]}


def einrichten(eng: Engine) -> None:
    @ui.page(pfad("/modell"))
    async def modell_seite() -> None:
        z = {"quelle": "endmodell", "auswahl": "realistisch", "horizont": 60,
             "situation": "Änderung", "zeitraum": "alle Testtage"}
        offen = {"auswahl": False, "verlauf": False}  # bleibt beim neuen Aufbau erhalten

        def merke(name: str):
            def f(ist_offen: bool) -> None:
                offen[name] = ist_offen
            return f

        @ui.refreshable
        async def parameter() -> None:
            p = await run.io_bound(daten.parameter, eng, z["quelle"])
            if p is None:
                roh('<p class="hz-klein">Noch kein Modell in der Datenbank.</p>')
                return
            roh(kopf_html(p, pd.Timestamp.now(tz=TZ)))
            roh('<h2 class="hz-zwischen" style="margin:24px 0 4px">Alle Parameter</h2>'
                '<p class="hz-klein">Antippen erklärt eine Größe. ± ist eine Standardabweichung und '
                "steht nur, wo der Wert aus der Schätzung stammt. Strich: erlaubter Bereich, dunkel "
                "der erwartete."
                "</p>")
            with ui.element("div").classes("hz-nur-schmal").style("margin:8px 0"):
                wahl(KURZNAMEN, "WZ", lambda k: tafel.classes(
                    replace=f"hz-partafel hz-nur-{k}"), "hz-raeume", "Raum", RAUMFARBE)
            tafel = roh(tabelle_html(p), "hz-partafel hz-nur-WZ")

        @ui.refreshable
        async def bewertung() -> None:
            b = await run.io_bound(daten.bewertung, eng, z["auswahl"], z["horizont"],
                                   z["situation"], z["zeitraum"])
            if b is None:
                roh('<p class="hz-klein">Noch keine Bewertung in der Datenbank.</p>')
                return
            roh(bewertung_html(b, z["horizont"]))
            roh('<div style="height:18px"></div>')
            with (aufklapper("Auswahl ändern", offen["auswahl"], merke("auswahl")),
                  ui.element("div").style("display:grid;gap:12px;grid-template-columns:"
                                          "repeat(auto-fit,minmax(220px,1fr))")):
                auswahlfeld({"realistisch": "realistisch (Maßstab für den Betrieb)",
                             "bekannte Eingänge": "bekannte Eingänge (Modellvergleich)"},
                            z["auswahl"], setze("auswahl"), "Startpunkte")
                auswahlfeld({30: "30 min", 60: "60 min", 120: "120 min"}, z["horizont"],
                            setze("horizont", int), "Vorhersage über")
                auswahlfeld({"Änderung": "mit Änderung", "ruhig": "ruhig", "alle": "alle"},
                            z["situation"], setze("situation"), "Situation")
                auswahlfeld({"alle Testtage": "alle Testtage", **{
                    t: f"{pd.Timestamp(t):%d.%m.%Y}" for t in b["testtage"]},
                    "Training": "Training"}, b["zeitraum"] if z["zeitraum"] not in (
                        *b["testtage"], "Training") else z["zeitraum"], setze("zeitraum"),
                    "Zeitraum")
            with (aufklapper("Verlauf je Testtag", offen["verlauf"], merke("verlauf")),
                  ui.element("div").style("display:grid;gap:18px")):
                for k in RAEUME:
                    if (spec := verlauf_spec(b, k)) is not None:
                        roh(f"<b>{e(raumname(k))}</b>")
                        Diagramm(spec)

        def setze(name: str, art=str):
            async def f(wert) -> None:
                z[name] = art(wert)
                await bewertung.refresh()
            return f

        async def quelle(w: str) -> None:
            z["quelle"] = w
            await parameter.refresh()

        with seite("/modell", "Modell"):
            halb = ui.element("div").classes("hz-haelften hz-zeige-parameter")
            with halb:
                with ui.element("div").classes("hz-nur-schmal"):
                    wahl({"parameter": "Parameter", "bewertung": "Bewertung"}, "parameter",
                         lambda w: halb.classes(replace=f"hz-haelften hz-zeige-{w}"), "hz-raeume",
                         "Ansicht")
                links = ui.element("section").classes("hz-teil-parameter").style("min-width:0")
                rechts = ui.element("section").classes("hz-teil-bewertung").style("min-width:0")
        await ui.context.client.connected()
        with links:
            await parameter()
            wahl({"endmodell": "Endmodell, steuert", "ml": "Schätzung vor dem Nachtraining"},
                 z["quelle"], quelle, name="Welche Werte")
            protokoll = await run.io_bound(dbm.lade_protokoll, eng)
            gemeinsam = (protokoll or {}).get("gemeinsam", {})
            if "a_c1" in gemeinsam:
                roh('<div style="height:16px"></div>')
                with aufklapper("Hausheizung über den Tag"):
                    roh('<p class="hz-klein">Faktor der Wärmelieferung, 1 ist das Mittel.</p>')
                    Diagramm(tagesgang_spec(gemeinsam))
        with rechts:
            await bewertung()

"""Seite „Betrieb“: Ergebnis des Nachtrainings, Läufe, Deploy, Aussehen, Abmelden."""

from __future__ import annotations

from nicegui import run, ui
from sqlalchemy import Engine

from ...ansicht import betrieb as daten
from ...ansicht.worte import zahl
from ...konfig import Konfig
from .rahmen import (
    AUSSEHEN,
    COOKIE_AUSSEHEN,
    aufklappen,
    aussehen,
    e,
    pfad,
    roh,
    seite,
    tabelle,
    wahl,
)

JAHR_S = 365 * 24 * 3600


def training_html(a: dict) -> str:
    n = a["nachtraining"]
    t = f'<h1 class="hz-titel">{e(a["satz"])}</h1><p class="hz-klein">{e(a["unter"])}</p>'
    for p in a["probleme"]:
        t += f'<p class="hz-rot">{e(daten.LAUF_NAMEN.get(p["art"], p["art"]))}: {e(p["meldung"] or p["problem"])}</p>'
    if n is None:
        return t
    reihen = []
    for r in n["raeume"]:
        stand = "aktiv" if r["aktiviert"] else '<b class="hz-rot">nicht aktiviert</b>'
        n_spr = len(r["spruenge"])
        spruenge = "" if not n_spr else (
            f'<small class="hz-rot">{n_spr} Spr{"u" if n_spr == 1 else "ü"}ng{"" if n_spr == 1 else "e"}'
            "</small>")
        mehr = "" if r["bisher"] is not None else f"<small>{e(r['grund'])}</small>"
        reihen.append([f"<b>{e(r['name'])}</b><small>Modell #{r['modell_id']}</small>",
                       zahl(r["bisher"], 2), f"<b>{zahl(r['neu'], 2)}</b>",
                       stand + mehr + spruenge])
    t += ('<h2 class="hz-zwischen" style="margin-top:22px">Nachtraining</h2>'
          f'<p class="hz-klein" style="margin-bottom:8px">{e(a["sicherung"])}</p>'
          + tabelle(["", "bisher, K", "neu, K", "neues Modell"], reihen))
    alle = [f'<div class="hz-zeile hz-leicht"><span>{e(r["name"])}</span><span>{e(s)}</span></div>'
                for r in n["raeume"] for s in r["spruenge"]]
    if alle:
        t += aufklappen("Sprünge um mehr als das Doppelte", "".join(alle), offen=True)
    return t


def laeufe_html(a: dict) -> str:
    reihen = [[e(x["wann"]), e(x["was"]) + (f"<small>{e(x['meldung'])}</small>" if x["meldung"]
                                            else ""), e(x["dauer"]),
               e(x["status"]) if x["status"] != "Fehler" else '<b class="hz-rot">Fehler</b>']
              for x in a["laeufe"]]
    return aufklappen("Letzte Läufe", tabelle(["wann", "was", "Dauer", "Ergebnis"], reihen,
                                              "hz-links"))


def deploy_html(a: dict) -> str:
    d = a["deploy"]
    if not d:
        return ""
    x = d[0]
    t = ('<h2 class="hz-zwischen">Deploy</h2><p style="margin-bottom:12px">Zuletzt '
         f'{e(x["wann"])}, Commit {e(x["commit"])}, '
         + ("in Ordnung" if x["ergebnis"] == "ok" else f'<b class="hz-rot">{e(x["ergebnis"])}</b>')
         + ".</p>")
    reihen = [[e(y["wann"]), e(y["commit"]), e(y["ergebnis"]) + (
        f"<small>{e(y['meldung'])}</small>" if y["meldung"] not in ("", "deployt") else "")]
        for y in d]
    return t + aufklappen("Alle Deploys", tabelle(["wann", "Commit", "Ergebnis"], reihen, "hz-links"))


def einrichten(eng: Engine, konfig: Konfig) -> None:
    @ui.page(pfad("/betrieb"))
    async def betrieb_seite() -> None:
        with seite("/betrieb", "Betrieb") as dunkel, ui.element("div").classes("hz-haelften"):
            links = ui.element("section").style("min-width:0")
            with ui.element("section").style("min-width:0"):
                rechts = roh("")
                with ui.element("div").classes("hz-steuer").style(
                        "border-top:1px solid var(--linie);padding-top:10px"):
                    roh("<b>Aussehen</b>")

                    def setze(w: str) -> None:
                        dunkel.value = AUSSEHEN[w]
                        ui.run_javascript(f'document.cookie = "{COOKIE_AUSSEHEN}={w}; path=/; '
                                          f'max-age={JAHR_S}; samesite=lax"')

                    wahl({"auto": "Automatisch", "hell": "Hell", "dunkel": "Dunkel"},
                         aussehen(), setze, name="Aussehen")
                roh('<p style="border-top:1px solid var(--linie);padding:12px 0"><a '
                    'href="/logout?ziel=neu"><b>Abmelden</b></a></p>')
        await ui.context.client.connected()
        a = await run.io_bound(daten.ansicht, eng, konfig)
        with links:
            roh(training_html(a) + laeufe_html(a))
        rechts.set_content(deploy_html(a))

"""Seite „Jetzt“: ein Satz zur Lage, Störungen, alle Räume. Erneuert sich alle 30 s an Ort und
Stelle, ohne dass die Seite springt."""

from __future__ import annotations

from nicegui import run, ui
from sqlalchemy import Engine

from ...ansicht import jetzt as daten
from ...ansicht.worte import uhr
from .rahmen import Diagramm, e, fehlerhinweis, legende, pfad, roh, seite, zeichen

ERNEUERN_S = 30
WARNUNG = ('<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 1l7.500 '
           '14H.5zM7 6v4h2V6zM7 11.500v1.800h2v-1.800z" fill="var(--rot)" fill-rule="evenodd">'
           "</path></svg>")


def kopf_html(a: dict) -> str:
    unter = " ".join(t for t in (a["regler"], a["stoerungssatz"], a["datenstand"]) if t)
    stoerungen = "".join(
        f"<div>{WARNUNG}<span><strong>{e(s.was)}</strong> <span>{e(s.mehr)}</span></span></div>"
        for s in a["stoerungen"])
    return (f'<h1 class="hz-titel">{e(a["satz"])}</h1><p class="hz-klein">{e(unter)}</p>'
            + (f'<section class="hz-stoer" aria-label="Störungen">{stoerungen}</section>'
               if stoerungen else ""))


def wort_html(r: dict) -> str:
    return r["wort"] if not r["zusatz"] else f"{r['wort']}, {r['zusatz']}"


def oben_html(r: dict) -> str:
    """Name, Wert, Wort und wer steuert (am Handy links neben dem Diagramm)."""
    return (f'<div class="hz-k1"><span class="hz-name">{e(r["name"])}</span>'
            f'<span class="hz-klein">{e(r["steuert"])}</span></div>'
            f'<div class="hz-k2"><div class="hz-grad">{e(r["fuehler"])}<small> °C</small></div>'
            f'<div><div class="hz-wort">{zeichen(r["zeichen"])}{e(r["wort"])}</div>'
            f'<div class="hz-klein">{e(r["soll_text"])}</div></div></div>')


def unten_html(r: dict) -> str:
    """Am Handy ein Satz, am PC Regler-Kurzfassung und letzter Puls."""
    p = r["puls"]
    satz = (f'<div class="hz-satz hz-nur-handy"><div style="display:flex;gap:7px">'
            f'{zeichen(r["zeichen"])}<div><strong>{e(wort_html(r))}.</strong> '
            f'<span>{e(r["steuert"])}: {e(r["grund"])}. {e(r["ventil"])}.</span></div></div></div>')
    if p is None:
        puls = '<div class="hz-block hz-nur-pc"><span>Letzter Puls</span><b>keiner</b></div>'
    else:
        name = "Letzter Puls" if p["gesendet"] else "Zuletzt geplant, nicht gesendet:"
        puls = (f'<div class="hz-block hz-nur-pc"><span>{name} {uhr(p["zeit"])}</span>'
                f'<b>{e(p["was"])}</b><div class="hz-drei"><span>erwartet<b>{e(p["spitze"])}</b>'
                f'</span><span>Grenze 80 %<b>{e(p["grenze"])}</b></span>'
                f'<span>gemessen<b>{e(p["gemessen"])}</b></span></div></div>')
    zusatz = f'{r["zusatz"][:1].upper()}{r["zusatz"][1:]}. ' if r["zusatz"] else ""
    return (satz + f'<div class="hz-block hz-nur-pc" style="min-height:40px"><span>Letzte '
            f'Entscheidung</span><b>{e(r["grund"])}</b></div>'
            f'<div class="hz-block hz-nur-pc"><span>Nächster Puls</span><b>{e(r["naechster"])}</b>'
            f"</div>{puls}"
            f'<div class="hz-block hz-nur-pc"><span>{e(zusatz)}{e(r["ventil"])}</span></div>')


def einrichten(eng: Engine) -> None:
    @ui.page(pfad())
    async def jetzt_seite() -> None:
        with seite("", "Jetzt"):
            kopf = roh('<h1 class="hz-titel">Einen Moment …</h1>')
            karten = ui.element("div").classes("hz-karten")
            fuss = ui.element("div").style("margin-top:16px")
        teile: dict[str, tuple] = {}

        async def laden() -> None:
            try:
                a = await run.io_bound(daten.ansicht, eng)
            except Exception as fehler:  # noqa: BLE001 – die Seite versucht es wieder
                kopf.set_content(fehlerhinweis(fehler))
                return
            if a is None:  # der Server fährt gerade herunter
                return
            kopf.set_content(kopf_html(a))
            if list(teile) != list(a["raeume"]):
                karten.clear()
                fuss.clear()
                teile.clear()
                with karten:
                    for k, r in a["raeume"].items():
                        ziel = pfad(f"/raeume?raum={k}")
                        with ui.element("div").classes("hz-karte"):
                            oben = roh(oben_html(r))
                            dia = Diagramm(r["diagramm"])
                            unten = roh(unten_html(r))
                            roh(f'<a href="{ziel}" aria-label="{e(r["name"])} öffnen"></a>')
                            dia.on("click", js_handler=f'() => {{ window.location.href = "{ziel}" }}')
                        teile[k] = (oben, dia, unten)
                with fuss:
                    roh(legende(("fuehler", "erwartet", "soll", "puls", "fenster", "lueften")))
                return
            for k, r in a["raeume"].items():
                oben, dia, unten = teile[k]
                oben.set_content(oben_html(r))
                dia.setze(r["diagramm"])
                unten.set_content(unten_html(r))

        await ui.context.client.connected()  # erst das Gerüst zeigen, dann rechnen
        await laden()
        ui.timer(ERNEUERN_S, laden)

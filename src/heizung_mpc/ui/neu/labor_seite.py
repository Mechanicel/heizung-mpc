"""Bereich „Labor“ (nie in Prod): Identifizierbarkeit, Störfaktor, Kandidaten, Berichte – dieselben
Auswertungen wie bisher, im Rahmen der neuen Oberfläche."""

from __future__ import annotations

from nicegui import ui
from sqlalchemy import Engine

from .rahmen import e, grundlage, leiste_html, pfad, roh, seite

SEITEN = (
    ("/labor/berichte", "Berichte", "Ergebnisse der Lab-Läufe, mit Abbildungen."),
    ("/labor/kandidaten", "Kandidaten", "Laufende Bewertung der Bausteine je Raum."),
    ("/labor/identifizierbarkeit", "Identifizierbarkeit",
     "Welche Größen die Daten festlegen, und was in den Resten steckt."),
    ("/labor/stoerfaktor", "Störfaktor",
     "Wärme, die das Modell nicht erklärt. Verrät, wann jemand zuhause ist: nicht weitergeben."),
)


def kopf(_pfad: str) -> None:
    """Kopf der Laborseiten: Sie legen ihren Inhalt direkt auf die Seite, daher steht die
    Leiste hier fest daneben."""
    grundlage("Labor")
    ui.query("body").classes("hz-labor")
    roh(f'<div class="hz">{leiste_html("/labor")}</div>')


def einrichten(eng: Engine) -> None:
    from .. import kandidaten_seite, labor_auswertungen, stoerfaktor_seite

    stoerfaktor_seite.einrichten(eng, kopf, pfad("/labor/stoerfaktor"))
    kandidaten_seite.einrichten(kopf, pfad("/labor/kandidaten"))
    labor_auswertungen.identifizierbarkeit(eng, kopf, pfad("/labor/identifizierbarkeit"))
    labor_auswertungen.berichte(kopf, pfad("/labor/berichte"))

    @ui.page(pfad("/labor"))
    def labor_seite() -> None:
        with seite("/labor", "Labor"):
            roh('<h1 class="hz-titel">Labor</h1><p class="hz-klein" style="margin-bottom:18px">'
                "Auswertungen für die Arbeit am Modell. In Prod gibt es diesen Bereich nicht.</p>"
                + "".join(f'<a class="hz-paar" style="text-decoration:none" href="{pfad(p)}"><span>'
                          f"<b>{e(n)}</b><small>{e(t)}</small></span><span><b>Öffnen</b></span></a>"
                          for p, n, t in SEITEN))

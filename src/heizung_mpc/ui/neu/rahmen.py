"""Rahmen der neuen Oberfläche: Leiste, Farben, Aussehen und kleine Bauteile."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from html import escape
from pathlib import Path

from nicegui import app, ui

from ...konfig import Konfig

BASIS = "/neu"  # nach dem Umschalten: ""
ORDNER = Path(__file__).parent
SCHRIFT_ORDNER = ORDNER / "schrift"  # Barlow als woff2, optional (sonst Systemschrift)
SCHRIFT_PFAD = "/schrift"
AUSSEHEN = {"auto": None, "hell": False, "dunkel": True}
COOKIE_AUSSEHEN = "hz_aussehen"
BEREICHE = (("", "Jetzt", "M3 5h18M3 12h18M3 19h18M15 2v20"),
            ("/raeume", "Räume", "M3 4v16h18M7 15h3v-4h4V7h5"),
            ("/modell", "Modell", "M4 7h9M17 7h3M4 17h3M11 17h9M15 5v4M9 15v4"),
            ("/betrieb", "Betrieb", "M4 6h16M4 12h16M4 18h10"))
LABOR = ("/labor", "Labor", "M9 3h6M10 3v6L5 19h14L14 9V3M8 14h8")
_STAND: dict = {"labor": False, "schriften": ""}


def pfad(teil: str = "") -> str:
    return (BASIS + teil) or "/"


def schriften_css(ordner: Path = SCHRIFT_ORDNER) -> str:
    """@font-face für die mitgelieferten Schriftdateien („barlow-500.woff2“,
    „barlow-semi-condensed-600.woff2“); ohne Dateien leer. Nie von außen geladen: Die
    Oberfläche läuft nur im eigenen Netz und fragt keinen fremden Server."""
    erg = []
    for d in sorted(ordner.glob("*.woff2")) if ordner.exists() else []:
        name, _, dicke = d.stem.rpartition("-")
        familie = {"barlow": "Barlow", "barlow-semi-condensed": "Barlow Semi Condensed"}.get(name)
        if familie and dicke.isdigit():
            erg.append(f'@font-face{{font-family:"{familie}";font-weight:{dicke};'
                       f'font-display:swap;src:url({SCHRIFT_PFAD}/{d.name}) format("woff2")}}')
    return "".join(erg)


def vorbereiten(konfig: Konfig) -> None:
    _STAND["labor"] = konfig.app_mode != "prod"
    _STAND["schriften"] = schriften_css()
    if _STAND["schriften"]:
        app.add_static_files(SCHRIFT_PFAD, SCHRIFT_ORDNER)


def aussehen() -> str:
    anfrage = ui.context.client.request
    wert = anfrage.cookies.get(COOKIE_AUSSEHEN, "auto") if anfrage is not None else "auto"
    return wert if wert in AUSSEHEN else "auto"


def leiste_html(aktiv: str) -> str:
    teile = []
    for teil, name, bild in (*BEREICHE, *((LABOR,) if _STAND["labor"] else ())):
        an = ' aria-current="page"' if teil == aktiv else ""
        teile.append(f'<a href="{pfad(teil)}"{an}><svg width="24" height="24" viewBox="0 0 24 24" '
                     'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square" '
                     f'aria-hidden="true"><path d="{bild}"></path></svg><span>{name}</span></a>')
    return f'<nav class="hz-leiste" aria-label="Bereiche"><p>Heizung</p>{"".join(teile)}</nav>'


def grundlage(titel: str) -> ui.dark_mode:
    """Stil, Titel und Aussehen einer Seite (ohne Leiste)."""
    ui.page_title(f"{titel} – Heizung")
    ui.add_css((ORDNER / "stil.css").read_text(encoding="utf-8") + _STAND["schriften"])
    ui.query("body").classes("hz")
    return ui.dark_mode(AUSSEHEN[aussehen()])


@contextmanager
def seite(aktiv: str, titel: str) -> Iterator[ui.dark_mode]:
    dunkel = grundlage(titel)
    with ui.element("div").classes("hz hz-seite"):
        roh(leiste_html(aktiv))
        with ui.element("main").classes("hz-inhalt"):
            yield dunkel


# ---------------------------------------------------------------- Bauteile


def roh(inhalt: str, klasse: str = "") -> ui.html:
    """HTML aus eigenen Texten; alles Fremde vorher durch `e` schicken. Ohne `klasse` zählt die
    Hülle für die Anordnung nicht (`display: contents`)."""
    return ui.html(inhalt, sanitize=False).classes(klasse or "hz-roh")


def e(wert) -> str:
    return escape(str(wert), quote=True)


def knopf(text: str, bei_klick: Callable, klasse: str = "hz-knopf", an: bool | None = None,
          name: str = "") -> ui.element:
    """Ein schlichter <button>; `an`: gedrückt-Zustand, `name`: Name für Vorleser."""
    k = ui.element("button").classes(klasse).props("type=button")
    if an is not None:
        k.props(f'aria-pressed={"true" if an else "false"}')
    if name:
        k.props(f'aria-label="{e(name)}"')
    with k:
        roh(text)
    k.on("click", lambda _: bei_klick())
    return k


def wahl(werte: dict, gewaehlt, bei_wahl: Callable, klasse: str = "", name: str = "Auswahl",
         farben: dict | None = None) -> ui.element:
    """Eine Reihe von Knöpfen, von denen einer gedrückt ist. `setze(wert)` am Ergebnis ändert die
    Auswahl ohne neuen Aufbau."""
    gruppe = ui.element("div").classes(f"hz-wahl {klasse}").props(f'role=group aria-label="{e(name)}"')
    knoepfe = {}

    def setze(wert) -> None:
        for w, k in knoepfe.items():
            k.props(f'aria-pressed={"true" if w == wert else "false"}')

    def klick(wert) -> Callable:
        def f():
            setze(wert)
            return bei_wahl(wert)
        return f

    with gruppe:
        for w, t in werte.items():
            punkt = "" if not farben else (
                f'<span class="hz-punkt" style="background:{farben[w]}"></span>')
            knoepfe[w] = knopf(f"{punkt}<span>{e(t)}</span>", klick(w), "", w == gewaehlt)
    gruppe.setze = setze
    return gruppe


def eingabe(art: str, wert, bei_aenderung: Callable, name: str, kennung: str = "",
            **grenzen) -> ui.element:
    """Ein natives Eingabefeld; meldet den Text beim Verlassen oder mit Enter."""
    f = ui.element("input").classes("hz-feld").props(f'type={art} aria-label="{e(name)}"')
    f._props["value"] = wert
    if kennung:
        f._props["id"] = kennung
    for n, v in grenzen.items():
        f._props[n] = v
    f.on("change", lambda ev: bei_aenderung(ev.args), js_handler="(e) => emit(e.target.value)")

    def setze(neu) -> None:
        if f._props["value"] != neu:
            f._props["value"] = neu
            f.update()

    f.setze = setze
    return f


def auswahlfeld(werte: dict, gewaehlt, bei_wahl: Callable, name: str) -> ui.element:
    """Natives <select> mit sichtbarem Namen."""
    with ui.element("label").style("display:flex;flex-direction:column;gap:4px;font-size:14px"):
        roh(f"<span>{e(name)}</span>")
        s = ui.element("select").classes("hz-feld")
        with s:
            for w, t in werte.items():
                o = ui.element("option").props(f'value="{e(w)}"' + (
                    " selected" if w == gewaehlt else ""))
                with o:
                    roh(e(t))
        s.on("change", lambda ev: bei_wahl(ev.args), js_handler="(e) => emit(e.target.value)")
    return s


ZEICHEN = {
    "passt": ("M7 1.5a5.5 5.5 0 1 0 .01 0z", "var(--tinte)"),
    "heizt": ("M1.5 13V6h3v7zM5.500 13V1h3v12zM9.500 13V4h3v9z", "var(--glut)"),
    "ueber": ("M7 1l6 11H1z", "var(--tinte)"),
    "unter": ("M7 13L1 2h12z", "var(--tinte)"),
    "aus": ("M1 1h12v12H1zM3.500 3.500v7h7v-7z", "var(--tinte)"),
    "fehlt": ("M3 1l4 4 4-4 2 2-4 4 4 4-2 2-4-4-4 4-2-2 4-4-4-4z", "var(--rot)"),
}


def zeichen(art: str) -> str:
    d, farbe = ZEICHEN.get(art, ZEICHEN["fehlt"])
    return (f'<svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true"><path d="{d}" '
            f'fill="{farbe}" fill-rule="evenodd"></path></svg>')


def zeilen(paare, leicht: bool = False) -> str:
    """Name und Wert je Zeile."""
    k = "hz-zeile hz-leicht" if leicht else "hz-zeile"
    return "".join(f'<div class="{k}"><span>{e(a)}</span><span>{e(b)}</span></div>'
                   for a, b in paare)


def aufklappen(titel: str, inhalt: str, offen: bool = False) -> str:
    return (f'<details class="hz-auf"{" open" if offen else ""}><summary>{e(titel)}</summary>'
            f"<div>{inhalt}</div></details>")


@contextmanager
def aufklapper(titel: str, offen: bool = False, bei_wechsel: Callable | None = None
               ) -> Iterator[None]:
    """Wie `aufklappen`, aber mit Bauteilen darin. `bei_wechsel` bekommt, ob offen ist – damit
    er nach einem neuen Aufbau so bleibt."""
    with ui.element("details").classes("hz-auf") as d:
        if offen:
            d.props("open")
        if bei_wechsel is not None:
            d.on("toggle", lambda ev: bei_wechsel(bool(ev.args)),
                 js_handler="(e) => emit(e.target.open)")
        with ui.element("summary"):
            roh(f"<span>{e(titel)}</span>")
        with ui.element("div"):
            yield


def tabelle(kopf: list[str], zeilen_: list[list[str]], klasse: str = "") -> str:
    """Tabelle aus fertigem HTML je Zelle; die erste Spalte ist die Zeilenüberschrift."""
    k = "".join(f'<th scope="col">{x}</th>' for x in kopf)
    z = "".join(f'<tr><th scope="row">{r[0]}</th>' + "".join(f"<td>{x}</td>" for x in r[1:])
                + "</tr>" for r in zeilen_)
    return (f'<div class="hz-tab {klasse}"><table><thead><tr>{k}</tr></thead><tbody>{z}</tbody>'
            "</table></div>")


LEGENDE = {
    "fuehler": ('<path d="M0 6h20" stroke="{f}" stroke-width="3"></path>', "Fühler"),
    "erwartet": (('<rect width="20" height="12" fill="{f}" opacity=".18"></rect>'
                 '<path d="M0 6h20" stroke="{f}" stroke-width="2"></path>'), "erwartet, Band 95 %"),
    "soll": (('<path d="M0 6h20" stroke="var(--tinte)" stroke-width="1.500" '
             'stroke-dasharray="6 4"></path>'), "Soll"),
    "puls": ('<rect x="5" width="9" height="12" fill="var(--glut)"></rect>', "Thermostat heizt"),
    "ventil": (('<path d="M0 10h6V3h8v7h6" stroke="var(--glut)" fill="none" stroke-width="1.300">'
               "</path>"), "Ventil"),
    "fenster": ('<rect width="20" height="12" fill="var(--rot)" opacity=".3"></rect>',
                "Fenster offen"),
    "lueften": (('<path d="M0 12L6 0M7 12L13 0M14 12L20 0" stroke="var(--rot)" '
                'stroke-width="2" opacity=".6"></path>'), "Lüften vermutet"),
    "ohne": ('<path d="M0 6h20" stroke="{f}" stroke-width="1.200" opacity=".6"></path>',
             "ohne den Puls"),
    "blueprint": (('<path d="M0 6h20" stroke="var(--tinte2)" stroke-width="1.500" '
                  'stroke-dasharray="2 3"></path>'), "Blueprint"),
    "bleibt": ('<path d="M0 6h20" stroke="var(--tinte2)" stroke-width="1.500"></path>',
               "bleibt wie jetzt"),
}


def legende(namen, farbe: str = "var(--tinte2)") -> str:
    return '<div class="hz-legende">' + "".join(
        f'<span><svg width="20" height="12" aria-hidden="true">{LEGENDE[n][0].replace("{f}", farbe)}'
        f"</svg>{LEGENDE[n][1]}</span>" for n in namen) + "</div>"


class Diagramm(ui.element, component="diagramm.js"):
    """Zeichnet Daten aus `ansicht.diagramm` (siehe `diagramm.js`). `griff`: Der Zeitpunkt
    lässt sich verschieben; `bei_zeitpunkt` bekommt ihn in ms seit 1970."""

    def __init__(self, spec: dict, griff: bool = False,
                 bei_zeitpunkt: Callable | None = None) -> None:
        super().__init__()
        self._props["spec"], self._props["griff"] = spec, griff
        if bei_zeitpunkt is not None:
            self.on("zeitpunkt", lambda ev: bei_zeitpunkt(
                ev.args[0] if isinstance(ev.args, list) else ev.args))

    def setze(self, spec: dict) -> None:
        if spec != self._props["spec"]:
            self._props["spec"] = spec
            self.update()


def fehlerhinweis(fehler: Exception) -> str:
    return (f'<p class="hz-rot">Das ließ sich gerade nicht laden ({e(type(fehler).__name__)}). '
            "Die Seite versucht es gleich noch einmal.</p>")

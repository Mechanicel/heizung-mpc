"""Seite „Räume“: je Raum Zustand, Regler-Kurzfassung und die eine Zeitleiste mit
verschiebbarem Zeitpunkt; darunter bzw. daneben „Puls durchrechnen“."""

from __future__ import annotations

from datetime import date

import pandas as pd
from nicegui import run, ui
from sqlalchemy import Engine

from ... import abfragen
from ...ansicht import zeitleiste
from ...ansicht.diagramm import RAUMFARBE
from ...ansicht.raum import entscheidung_text, letzter_puls, naechster_puls
from ...ansicht.worte import KURZNAMEN, uhr, wann
from ...entitaeten import RAEUME
from ...konfig import TZ
from ...regler import abbruch
from ...regler.planer import Vorgaben
from .rahmen import (
    Diagramm,
    aufklappen,
    e,
    eingabe,
    fehlerhinweis,
    knopf,
    legende,
    pfad,
    roh,
    seite,
    tabelle,
    wahl,
    zeilen,
)

ERNEUERN_S = 30
WOCHENTAGE = ("Mo", "Di", "Mi", "Do", "Fr", "Sa", "So")
HAKEN, KREUZ = "M2 8.500l4 4L14 4", "M3 3l10 10M13 3L3 13"


def kopfzahl_html(a: dict) -> str:
    wann_ = "" if a["ist_jetzt"] else (f'<div class="hz-klein">um {uhr(a["schnitt"])}, '
                                       f'{a["schnitt"]:%d.%m.}</div>')
    zusatz = f", {a['zusatz']}" if a["zusatz"] else ""
    return (f'<h1 class="hz-grad" style="font-size:64px">{e(a["fuehler"])}<small> °C</small></h1>'
            f'<div>{wann_}<div style="font-weight:700">{e(a["wort"])}{e(zusatz)}</div>'
            f'<div>Soll {e(a["soll"])} °C</div><div class="hz-klein">{e(a["steuert"])} '
            f'{"steuert" if a["ist_jetzt"] else "hat gesteuert"}</div></div>')


def urteil_html(a: dict) -> str:
    u = a["urteil"]
    if u is None:
        return ""
    return (f'<h2><svg width="18" height="18" viewBox="0 0 16 16" fill="none" '
            f'stroke="currentColor" stroke-width="2.5" aria-hidden="true"><path '
            f'd="{HAKEN if a["senden"] else KREUZ}"></path></svg><span>{e(u["satz"])}</span></h2>'
            f'<p>{e(u["grund"])}</p><p class="hz-klein">{e(u["zahlen"])}</p>')


def regler_html(a: dict, stand: dict | None, jetzt: pd.Timestamp) -> str:
    """Kurzfassung: letzte Entscheidung, nächster Puls, letzter Puls, Tagesbilanz."""
    takt, p = (stand or {}).get("takt"), letzter_puls(stand)
    um = (takt or {}).get("zeit") or ((stand or {}).get("letzter") or {}).get("ts")
    paare = [("Letzte Entscheidung", (f"{uhr(um, bool(takt))}: " if um is not None else "")
              + entscheidung_text(takt, (stand or {}).get("letzter"))),
             ("Nächster Puls", naechster_puls(takt))]
    if takt and (takt.get("ventil") is not None):
        heizt = {"heating": "Thermostat heizt", "idle": "Thermostat heizt nicht"}.get(
            takt.get("hvac_action"), "Thermostat meldet nichts")
        paare.append(("Ventil", f"{takt['ventil']:.0f} %, {heizt}"))
    if p:
        paare.append(("Letzter Puls" if p["gesendet"] else "Zuletzt geplant",
                      f"{wann(p['zeit'], jetzt)}, {p['was']}, {p['start']}"
                      + ("" if p["gesendet"] else " (nicht gesendet)")))
    t = ('<h2 class="hz-zwischen">Regler' + ("" if a["ist_jetzt"] else ", Stand jetzt") + "</h2>"
         + zeilen(paare))
    if p:
        t += (f'<div class="hz-drei"><span>erwartete Spitze<b>{e(p["spitze"])}</b></span>'
              f'<span>obere Grenze, 80 %<b>{e(p["grenze"])}</b></span>'
              f'<span>gemessen höchstens<b>{e(p["gemessen"])}</b></span></div>')
    tag = a["tag"]
    heute = tag.date() == jetzt.date()
    return t + (f'<p style="border-top:1px solid var(--linie);padding-top:10px;font-size:15px">'
                f'<b>{"Heute" if heute else f"{WOCHENTAGE[tag.weekday()]}, {tag:%d.%m.}"}:</b> '
                f'{e(a["bilanz"]["text"])}. {e(a["bilanz"]["pulse"])}.</p>').replace("..", ".")


def zahlen_html(a: dict) -> str:
    mit_ohne = any(z["ohne"] for z in a["zahlen"])
    kopf = ["nach", "gemessen", "Modell ± 95 %", "Blueprint", "bleibt"]
    reihen = []
    for z in a["zahlen"]:
        ab = lambda n, z=z: "" if z[n + "_ab"] == "–" else f"<small>{e(z[n + '_ab'])}</small>"
        reihen.append([e(z["nach"]), e(z["ist"]), f"<b>{e(z['modell'])}</b>{ab('modell')}",
                       f"{e(z['blueprint'])}{ab('blueprint')}", f"{e(z['bleibt'])}{ab('bleibt')}"]
                      + ([e(z["ohne"])] if mit_ohne else []))
    s = a["schaetzung"]
    return (tabelle(kopf + (["ohne den Puls"] if mit_ohne else []), reihen)
            + '<p class="hz-klein" style="margin:8px 0">In °C, klein darunter die Abweichung vom '
              "Gemessenen in K.</p>"
            + zeilen([("Geschätzt", f"{s['wert']} um {uhr(s['stand'])}, Modell #{s['modell_id']}"),
                      ("Situation", a["situation"])], leicht=True))


def details_html(a: dict, stand: dict | None, verlauf: list[dict], jetzt: pd.Timestamp) -> str:
    v = Vorgaben()
    arten = {"puls": "Puls", "plan": "", "zurueck": "Raum zurückgegeben", "modell": "Neues Modell",
             "hinweis": "Hinweis", "ausnahme": "Ausnahme", "fehler": "Fehler"}
    eintraege = []
    for x in verlauf:
        d = x["daten"]
        text = (f"Puls {d.get('oeffnung')} % für {d.get('dauer_s')} s"
                + ("" if x["steuert"] else ", nicht gesendet") if x["art"] == "puls" else
                f"Modell #{d.get('neu')} ist aktiv" if x["art"] == "modell" else
                ": ".join(t for t in (arten.get(x["art"], x["art"]), entscheidung_text(
                    {"art": "plan", "grund": d.get("grund") or d.get("fehler")})) if t))
        eintraege.append((wann(x["ts"], jetzt), text))
    annahmen = [
        ("Band und ±", "95 % der Messungen liegen darin; Breite wie im Regler"),
        ("Bekannt", "alle Messungen bis zum Zeitpunkt, danach keine"),
        ("Ventil", ("im Rückblick die gefahrenen Pulse, ab jetzt der Rest eines laufenden Pulses, "
                   "danach geschlossen")),
        ("Wetter", "außen wie zuletzt, keine Sonne"),
        ("Modell", "das heute aktive, auch im Rückblick")]
    grenzen = [
        ("Über Soll", f"mehr als {abbruch.UEBER:.1f} K nach eigenem Heizen".replace(".", ",")),
        ("Unter Soll", (f"länger als {abbruch.UNTER_MINUTEN // 60} h mehr als {abbruch.UNTER:.1f} K"
                        ).replace(".", ",")),
        ("Raumfühler", f"{abbruch.FUEHLER_STUMM_MIN} min ohne Lebenszeichen"),
        ("Einschalten", "nur in Home Assistant, Schalter „Modell steuert“")]
    planer = [
        ("Obere Grenze", f"80 % der Fälle liegen darunter; erlaubt bis Soll + {v.grenze_ueber_soll:.1f}"
                         " K".replace(".", ",")),
        ("Dauer", f"{v.dauer_min_s} bis {v.dauer_max_s} s in {v.dauer_schritt_s}-s-Schritten"),
        ("Öffnung", f"mindestens Totbereich + {100 * v.abstand:.0f} Punkte")]
    return (aufklappen("Genaue Zahlen", zahlen_html(a))
            + aufklappen("Regler heute", zeilen(zeitleiste.regler_details(stand, jetzt), True))
            + aufklappen("Letzte Entscheidungen", zeilen(eintraege, True))
            + aufklappen("Womit die Vorhersage rechnet", zeilen(annahmen, True))
            + aufklappen("Regeln des Planers", zeilen(planer, True))
            + aufklappen("Wann der Regler einen Raum zurückgibt", zeilen(grenzen, True)))


def einrichten(eng: Engine) -> None:
    @ui.page(pfad("/raeume"))
    async def raeume_seite(raum: str = "WZ", zeit: str = "") -> None:
        z: dict = {"raum": raum if raum in RAEUME else "WZ", "zeit": None, "tag": False,
                   "sim": False, "u": 35.0, "d": 85.0, "vergleich": False, "weitere": set(),
                   "nr": 0}
        try:
            z["zeit"] = pd.Timestamp(zeit).tz_localize(TZ) if zeit else None
        except (ValueError, TypeError):
            pass
        f: dict = {}

        async def laden() -> None:
            """Neu rechnen und an Ort und Stelle zeigen; überholte Antworten verfallen."""
            z["nr"] += 1
            nr = z["nr"]
            eigener = (z["u"], z["d"]) if z["sim"] else None
            try:
                a = await run.io_bound(zeitleiste.ansicht, eng, z["raum"], z["zeit"], z["tag"],
                                       eigener, z["vergleich"], tuple(
                                           n for n in zeitleiste.WEITERE if n in z["weitere"]))
                stand = (await run.io_bound(abfragen.regler_stand, eng) or {}).get(z["raum"])
                verlauf = await run.io_bound(abfragen.entscheidungen, eng, z["raum"])
            except Exception as fehler:  # noqa: BLE001 – die Seite versucht es wieder
                f["kopf"].set_content(fehlerhinweis(fehler))
                return
            if nr != z["nr"]:
                return
            if a is None:
                f["kopf"].set_content('<p class="hz-klein">Für diesen Raum gibt es keine Daten.</p>')
                return
            jetzt = pd.Timestamp.now(tz=TZ)
            f["kopf"].set_content(f'<div class="hz-kopfzahl">{kopfzahl_html(a)}</div>')
            if "dia" in f:
                f["dia"].setze(a["diagramm"])
            else:
                with f["platz"]:
                    f["dia"] = Diagramm(a["diagramm"], True, verschoben)
            farbe = RAUMFARBE[z["raum"]]
            f["legende"].set_content(legende(
                ["fuehler", "erwartet", "soll", "puls", "ventil", "fenster", "lueften"]
                + (["ohne"] if z["sim"] else [])
                + (["blueprint", "bleibt"] if z["vergleich"] else []), farbe))
            f["satz"].set_content('<p class="hz-klein">' + (
                ("Ab jetzt mit deinem Puls." if z["sim"] else "Rechts steht, was das Modell ab "
                 "jetzt erwartet, ohne weiteren Puls.") if a["ist_jetzt"] else
                f"Vorhersage ab {uhr(a['schnitt'])} " + (
                    "mit deinem Puls. Die dicke Linie zeigt, was wirklich war." if z["sim"] else
                    "mit den tatsächlich gefahrenen Pulsen. Die dicke Linie zeigt, was wirklich "
                    "war.")) + "</p>")
            f["urteil"].set_content(urteil_html(a))
            f["regler"].set_content(regler_html(a, stand, jetzt))
            f["details"].set_content(details_html(a, stand, verlauf, jetzt))
            f["datum"]._props["min"] = f"{a['erster_tag']:%Y-%m-%d}"
            f["datum"]._props["max"] = f"{a['letzter_tag']:%Y-%m-%d}"
            s = a["schnitt"]
            f["datum"].setze(f"{s:%Y-%m-%d}")
            f["uhr"].setze(f"{s:%H:%M}")
            f["jetzt"].set_visibility(not a["ist_jetzt"])
            z["gezeigt"], z["ende"] = s, a["ende"]

        async def setze(zeitpunkt: pd.Timestamp | None) -> None:
            ende = z.get("ende")
            z["zeit"] = None if zeitpunkt is None or (ende is not None and zeitpunkt >= ende) else (
                zeitpunkt)
            await laden()

        async def verschoben(ms: float) -> None:
            await setze(pd.Timestamp(int(ms), unit="ms", tz="UTC").tz_convert(TZ))

        async def schritt(minuten: int) -> None:
            if "gezeigt" in z:
                await setze(z["gezeigt"] + pd.Timedelta(minutes=minuten))

        async def datum_uhr(datum: str | None = None, uhr_: str | None = None) -> None:
            if "gezeigt" not in z:
                return
            s = z["gezeigt"]
            try:
                d = date.fromisoformat(datum) if datum else s.date()
                h, m = (int(x) for x in uhr_.split(":")[:2]) if uhr_ else (s.hour, s.minute)
                neu = pd.Timestamp(year=d.year, month=d.month, day=d.day, hour=h, minute=m, tz=TZ)
            except (ValueError, TypeError):
                return
            await setze(neu)

        async def raum_waehlen(k: str) -> None:
            z["raum"] = k
            ui.navigate.history.replace(pfad(f"/raeume?raum={k}"))
            await laden()

        async def fenster(w: str) -> None:
            z["tag"] = w == "tag"
            await laden()

        async def schalten() -> None:
            z["sim"] = not z["sim"]
            f["schalter"].props(f'aria-checked={"true" if z["sim"] else "false"}')
            f["regler_puls"].set_visibility(z["sim"])
            await laden()

        async def puls(u: float | None = None, d: float | None = None) -> None:
            """Öffnung und Dauer in den Grenzen des Puls-Skripts; die Dauer sekundengenau."""
            if u is not None:
                z["u"] = float(min(max(round(u), 1), 100))
            if d is not None:
                z["d"] = float(min(max(round(d), 1), Vorgaben().dauer_max_s))
            f["u"].setze(int(z["u"]))
            f["d"].setze(int(z["d"]))
            await laden()

        def getippt(name: str):
            async def lies(text: str) -> None:
                try:
                    await puls(**{name: float(str(text).replace(",", "."))})
                except ValueError:
                    await puls()
            return lies

        async def umschalten(name: str, an: bool) -> None:
            if name == "vergleich":
                z["vergleich"] = an
            else:
                (z["weitere"].add if an else z["weitere"].discard)(name)
            await laden()

        def haken(name: str, text: str) -> None:
            with ui.element("label"):
                k = ui.element("input").props("type=checkbox")
                k.on("change", lambda ev, n=name: umschalten(n, bool(ev.args)),
                     js_handler="(e) => emit(e.target.checked)")
                roh(e(text))

        with seite("/raeume", "Räume"):
            wahl(KURZNAMEN, z["raum"], raum_waehlen, "hz-raeume", "Raum", RAUMFARBE)
            with ui.element("div").classes("hz-zwei"):
                with ui.element("div").style("min-width:0"):
                    f["kopf"] = roh('<p class="hz-klein">Einen Moment …</p>')
                    with ui.element("div").classes("hz-steuer"):
                        with ui.element("div"):
                            f["datum"] = eingabe("date", "", lambda t: datum_uhr(datum=t), "Datum")
                            f["uhr"] = eingabe("time", "", lambda t: datum_uhr(uhr_=t), "Uhrzeit")
                            f["jetzt"] = knopf("Jetzt", lambda: setze(None))
                            f["jetzt"].set_visibility(False)
                        wahl({"7h": "7 h", "tag": "Tag"}, "7h", fenster, name="Zeitraum")
                    f["platz"] = ui.element("div").style("min-height:420px")
                    f["satz"] = roh("")
                    with ui.element("div").classes("hz-haken"):
                        haken("vergleich", "Blueprint und „bleibt wie jetzt“")
                        for n, (name, *_x) in zeitleiste.WEITERE.items():
                            haken(n, name)
                    with ui.element("div").classes("hz-wahl").props(
                            'role=group aria-label="Zeitpunkt verschieben"'):
                        for text, minuten in (("−1 Tag", -1440), ("−1 h", -60), ("−10 min", -10),
                                              ("+10 min", 10), ("+1 h", 60), ("+1 Tag", 1440)):
                            knopf(text, lambda m=minuten: schritt(m))
                    f["legende"] = roh("", "hz-b")
                with ui.element("div").classes("hz-seitlich"):
                    with ui.element("section").classes("hz-kasten").props(
                            'aria-label="Puls durchrechnen"'):
                        f["schalter"] = ui.element("button").classes("hz-schalter").props(
                            "type=button role=switch aria-checked=false")
                        with f["schalter"]:
                            roh("<span>Puls durchrechnen</span><i></i>")
                        f["schalter"].on("click", schalten)
                        f["regler_puls"] = ui.element("div")
                        with f["regler_puls"]:
                            for name, kurz, einheit, hoechst, feld in (
                                    ("Öffnung", "u", "%", 100, 5), ("Dauer", "d", "s", 1800, 5)):
                                with ui.element("div").classes("hz-stell"):
                                    roh(f'<label for="hz-{kurz}">{name}</label>')
                                    with ui.element("div"):
                                        knopf("−", lambda n=kurz, s=feld: puls(**{n: z[n] - s}),
                                              "hz-runde", name=f"{name} {feld} {einheit} kleiner")
                                        with ui.element("span"):
                                            f[kurz] = eingabe(
                                                "number", int(z[kurz]), getippt(kurz), name,
                                                f"hz-{kurz}", min=1, max=hoechst, step=1)
                                            roh(f"<em>{einheit}</em>")
                                        knopf("+", lambda n=kurz, s=feld: puls(**{n: z[n] + s}),
                                              "hz-runde", name=f"{name} {feld} {einheit} größer")
                            f["urteil"] = roh("", "hz-urteil").props("aria-live=polite")
                            roh('<p class="hz-klein">Nur gerechnet. Ans Thermostat geht nichts.</p>')
                        f["regler_puls"].set_visibility(False)
                    f["regler"] = roh("", "hz-b")
                    f["details"] = roh("", "hz-b")

        async def erneuern() -> None:
            if z["zeit"] is None and not z["sim"]:  # beim Durchrechnen nichts unter den Fingern ändern
                await laden()

        await ui.context.client.connected()
        await laden()
        ui.timer(ERNEUERN_S, erneuern)

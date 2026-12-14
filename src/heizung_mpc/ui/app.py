"""NiceGUI-Oberfläche: Anmeldung, Übersicht, Tag ansehen.

Lauscht nur auf UI_HOST:UI_PORT (Standard 127.0.0.1:8080). Home Assistant wird nur gelesen;
„Daten aktualisieren“ startet export → aufbereiten → bewerten (mit Sperre gegen
gleichzeitige Läufe).
"""

from __future__ import annotations

import html
import json
import math
import threading
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from fastapi import Form, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse
from nicegui import app, run, ui
from sqlalchemy import Engine
from starlette.middleware.base import BaseHTTPMiddleware

from .. import abfragen
from ..db import modelle as dbm
from ..entitaeten import RAEUME, RAUMNAMEN
from ..konfig import DB, TZ, UI, Konfig, lade_konfig
from ..modelltabelle import modelltabelle
from . import anmeldung as anm
from .abbildungen import (
    acf_figur,
    profil2d_figur,
    profil_figur,
    tag_figur,
    tagesgang_figur,
    verlauf_figur,
    vorhersage_figur,
)

OFFENE_PFADE = ("/login", "/setup", "/healthz", "/_nicegui", "/favicon")
SEITEN = (("/", "Übersicht"), ("/tag", "Tag ansehen"), ("/bewertung", "Bewertung"),
          ("/vorhersage", "Vorhersage"), ("/modell", "Modell"),
          ("/identifizierbarkeit", "Identifizierbarkeit"))

_STIL = """
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:#f6f7f9;
color:#1d2433;display:flex;min-height:100vh;align-items:center;justify-content:center;margin:0}
form{background:#fff;padding:2rem 2.2rem;border-radius:10px;box-shadow:0 1px 3px #0002;
width:min(360px,90vw)}
h1{font-size:1.25rem;margin:0 0 1.2rem}label{display:block;font-size:.9rem;margin:.8rem 0 .3rem}
input{width:100%;box-sizing:border-box;padding:.55rem .6rem;border:1px solid #c8ccd4;
border-radius:6px;font-size:1rem}button{margin-top:1.3rem;width:100%;padding:.6rem;border:0;
border-radius:6px;background:#1f5fbf;color:#fff;font-size:1rem;cursor:pointer}
.fehler{color:#b3261e;font-size:.9rem;margin-top:.8rem}.hinweis{color:#5b6475;font-size:.85rem}
"""


def _formular(titel: str, felder: str, fehler: str = "", hinweis: str = "") -> HTMLResponse:
    f = f'<p class="fehler">{html.escape(fehler)}</p>' if fehler else ""
    h = f'<p class="hinweis">{html.escape(hinweis)}</p>' if hinweis else ""
    return HTMLResponse(
        f'<!doctype html><html lang="de"><head><meta charset="utf-8"><meta name="viewport" '
        f'content="width=device-width,initial-scale=1"><title>Heizungs-MPC – {titel}</title>'
        f'<style>{_STIL}</style></head><body><form method="post"><h1>{titel}</h1>{h}{felder}'
        f'<button type="submit">Weiter</button>{f}</form></body></html>')


def _anmeldung_einrichten(eng: Engine, konfig: Konfig) -> None:
    fehlversuche = anm.Fehlversuche()
    geheim = konfig.ui_session_secret

    class AnmeldungPflicht(BaseHTTPMiddleware):
        async def dispatch(self, request: Request, call_next):
            if request.url.path.startswith(OFFENE_PFADE):
                return await call_next(request)
            if not anm.ist_eingerichtet(eng):
                return RedirectResponse("/setup", status_code=303)
            if not anm.cookie_gueltig(geheim, anm.generation(eng),
                                      request.cookies.get(anm.COOKIE)):
                return RedirectResponse("/login", status_code=303)
            return await call_next(request)

    app.add_middleware(AnmeldungPflicht)

    def angemeldet() -> RedirectResponse:
        antwort = RedirectResponse("/", status_code=303)
        antwort.set_cookie(anm.COOKIE, anm.erzeuge_cookie(geheim, anm.generation(eng)),
                           max_age=anm.SITZUNG_S, httponly=True, samesite="lax",
                           secure=konfig.ui_cookie_secure)
        return antwort

    pw_feld = ('<label for="p">Passwort</label>'
               '<input id="p" name="passwort" type="password" autocomplete="current-password" '
               'autofocus required>')

    @app.get("/healthz")
    def healthz() -> PlainTextResponse:
        return PlainTextResponse("ok")

    @app.get("/setup")
    def setup_seite():
        if anm.ist_eingerichtet(eng):
            return RedirectResponse("/login", status_code=303)
        return _formular("Passwort festlegen", _setup_felder(),
                         hinweis=f"Erster Start: mindestens {anm.MIN_LAENGE} Zeichen.")

    @app.post("/setup")
    def setup(passwort: str = Form(...), wiederholung: str = Form(...)):
        if anm.ist_eingerichtet(eng):  # nur beim allerersten Start möglich
            return RedirectResponse("/login", status_code=303)
        if passwort != wiederholung:
            return _formular("Passwort festlegen", _setup_felder(),
                             "Die Passwörter stimmen nicht überein.")
        try:
            anm.setze_passwort(eng, passwort)
        except ValueError as e:
            return _formular("Passwort festlegen", _setup_felder(), str(e))
        return angemeldet()

    @app.get("/login")
    def login_seite():
        if not anm.ist_eingerichtet(eng):
            return RedirectResponse("/setup", status_code=303)
        return _formular("Anmelden", pw_feld)

    @app.post("/login")
    def login(request: Request, passwort: str = Form(...)):
        ip = request.client.host if request.client else "?"
        if fehlversuche.gesperrt(ip):
            return _formular("Anmelden", pw_feld, "Zu viele Fehlversuche – bitte in einigen "
                                                  "Minuten erneut versuchen.")
        if anm.passwort_richtig(eng, passwort):
            fehlversuche.erfolgreich(ip)
            return angemeldet()
        fehlversuche.fehlgeschlagen(ip)
        return _formular("Anmelden", pw_feld, "Passwort falsch.")

    @app.get("/logout")
    def logout():
        antwort = RedirectResponse("/login", status_code=303)
        antwort.delete_cookie(anm.COOKIE)
        return antwort


def _setup_felder() -> str:
    return ('<label for="p">Neues Passwort</label><input id="p" name="passwort" '
            'type="password" autocomplete="new-password" autofocus required>'
            '<label for="w">Wiederholen</label><input id="w" name="wiederholung" '
            'type="password" autocomplete="new-password" required>')


# ---------------------------------------------------------------- gemeinsame Teile


_navigation: dict = {"eng": None}  # die Engine der laufenden Oberfläche (für `_seiten`)


def _stoerfaktor_sichtbar() -> bool:
    """Die Seite „Störfaktor“ erscheint nur mit gesetztem Passwort und vorhandenen Werten."""
    from .stoerfaktor_seite import sichtbar

    return _navigation["eng"] is not None and sichtbar(_navigation["eng"])


def _seiten() -> tuple[tuple[str, str], ...]:
    """Navigation: in der Prod-Instanz ohne Versuchsseiten, mit Deploy-Status falls vorhanden."""
    konfig = lade_konfig()
    seiten = tuple(s for s in SEITEN
                   if not (konfig.app_mode == "prod" and s[0] == "/identifizierbarkeit"))
    if _stoerfaktor_sichtbar():
        seiten += (("/stoerfaktor", "Störfaktor"),)
    if _navigation["eng"] is not None:
        from .regler_seite import sichtbar as regler_sichtbar

        if regler_sichtbar(_navigation["eng"]):
            seiten += (("/regler", "Regler"),)
    if konfig.app_mode != "prod":
        from .kandidaten_seite import sichtbar as kandidaten_sichtbar

        if kandidaten_sichtbar():
            seiten += (("/kandidaten", "Kandidaten"),)
        seiten += (("/berichte", "Berichte"),)
    if konfig.deploy_protokoll is not None:
        seiten += (("/deploy", "Deploy"),)
    return seiten


def _berichte_seite() -> None:
    """Berichte aus dem Datenordner (Markdown, mit ihren Abbildungen) in der Oberfläche lesen –
    nur Entwicklung/Labor. Die Abbildungen liegen neben dem Bericht und werden über
    /berichte-dateien ausgeliefert (wie alle Seiten nur nach Anmeldung)."""
    import re
    from urllib.parse import quote

    ordner = lade_konfig().data_dir / "modell"
    ordner.mkdir(parents=True, exist_ok=True)
    app.add_static_files("/berichte-dateien", str(ordner))

    def mit_bildern(p: Path) -> str:
        rel = p.parent.relative_to(ordner).as_posix()
        basis = "/berichte-dateien" + ("" if rel == "." else "/" + quote(rel))
        stand = int(p.stat().st_mtime)
        return re.sub(r"!\[([^\]]*)\]\((?!https?:|/)([^)\s]+)\)",
                      lambda m: f"![{m[1]}]({basis}/{quote(m[2])}?v={stand})",
                      p.read_text(encoding="utf-8"))

    @ui.page("/berichte")
    def berichte_seite() -> None:
        _kopf("/berichte")
        ui.add_head_html("<style>.bericht img{max-width:100%;height:auto}</style>")
        dateien = sorted(ordner.rglob("*.md"), key=lambda p: p.stat().st_mtime,
                         reverse=True) if ordner.exists() else []
        with ui.column().classes("w-full max-w-7xl mx-auto p-4 gap-3"):
            if not dateien:
                ui.label("Noch keine Berichte.")
                return
            namen = {str(p): f"{p.relative_to(ordner)}  ·  "
                             f"{pd.Timestamp(p.stat().st_mtime, unit='s', tz='UTC').tz_convert(TZ):%d.%m. %H:%M}"
                     for p in dateien}
            wahl = ui.select(namen, value=str(dateien[0]), label="Bericht").classes("w-full")

            @ui.refreshable
            def inhalt() -> None:
                ui.markdown(mit_bildern(Path(wahl.value))).classes("text-sm bericht")

            wahl.on_value_change(lambda _e: inhalt.refresh())
            inhalt()


def _deploy_seite(konfig: Konfig) -> None:
    @ui.page("/deploy")
    def deploy_seite() -> None:
        _kopf("/deploy")
        zeilen = []
        datei = konfig.deploy_protokoll
        if datei is not None and datei.exists():
            for z in datei.read_text(encoding="utf-8").splitlines()[-60:]:
                try:
                    e = json.loads(z)
                except ValueError:
                    continue
                zeilen.append({"zeit": str(e.get("zeit", "")), "commit": str(e.get("commit", ""))[:10],
                               "ergebnis": str(e.get("ergebnis", "")),
                               "meldung": str(e.get("meldung", ""))[:200]})
        with ui.column().classes("w-full max-w-5xl mx-auto p-4 gap-3"):
            ui.label("Deploy-Protokoll (neueste zuerst)").classes("text-lg")
            if not zeilen:
                ui.label("Noch kein Deploy protokolliert.")
                return
            ui.table(columns=[{"name": n, "label": t, "field": n, "align": "left"}
                              for n, t in (("zeit", "Zeit"), ("commit", "Commit"),
                                           ("ergebnis", "Ergebnis"), ("meldung", "Meldung"))],
                     rows=zeilen[::-1]).classes("w-full")


def _kopf(aktiv: str) -> None:
    with ui.header().classes("bg-white text-slate-800 shadow-sm items-center gap-6 px-6"):
        ui.label("Heizungs-MPC").classes("text-lg font-semibold mr-4")
        for pfad, name in _seiten():
            ui.link(name, pfad).classes(
                "no-underline " + ("text-blue-700 font-semibold" if pfad == aktiv
                                   else "text-slate-600"))
        ui.space()
        ui.link("Abmelden", "/logout").classes("no-underline text-slate-500 text-sm")


def _zahl(wert, einheit: str = "", stellen: int = 1) -> str:
    if wert is None or pd.isna(wert):
        return "–"
    return f"{wert:.{stellen}f}".replace(".", ",") + (f" {einheit}" if einheit else "")


def simulation_text(sim: dict, start: pd.Timestamp) -> list[str]:
    """Zeilen zum simulierten Puls der Seite „Vorhersage“ (ohne Oberfläche, damit prüfbar)."""
    zeilen = [
        f"Simulierter Puls ab {start:%H:%M}: {sim['oeffnung']:.0f} % für {sim['dauer_s']:.0f} s. "
        f"Das Modell erwartet höchstens {_zahl(sim['spitze'], '°C', 2)} nach "
        f"{sim['spitze_min']} min"
        + (" (am Ende des Horizonts, die Kurve steigt dort noch)" if sim["steigt_am_ende"]
           else "")
        + ". Was ab dem Zeitpunkt tatsächlich gefahren wurde, zählt in dieser Kurve nicht."]
    if sim["im_totbereich"]:
        zeilen.append(f"Hinweis: Die Öffnung liegt im Totbereich des Ventils (laut Modell bis "
                      f"{_zahl(sim['totbereich'], '%', 0)}) – im Modell fließt dabei kein "
                      "Wasser.")
    if sim["nachtpause"]:
        zeilen.append("Hinweis: Zu diesem Zeitpunkt ist laut Modell die Nachtpause der "
                      "Hausheizung – ein Puls bringt dann kaum Wärme.")
    return zeilen


def _alter(ts: pd.Timestamp | None) -> str:
    if ts is None:
        return "–"
    minuten = int((pd.Timestamp.now(tz=TZ) - ts).total_seconds() // 60)
    if minuten < 60:
        return f"vor {minuten} min"
    return f"vor {minuten // 60} h {minuten % 60} min"


# ---------------------------------------------------------------- Seiten


def _seiten_einrichten(eng: Engine) -> None:
    aktualisierung = {"laeuft": False, "meldungen": [], "fehler": None}
    sperre = threading.Lock()

    def aktualisieren_im_hintergrund() -> None:
        from ..ablauf import aktualisieren
        from ..daten.ha import HaClient
        from ..db import LaeuftSchon

        def ausgabe(s: str) -> None:
            aktualisierung["meldungen"].append(s)

        try:
            with HaClient() as ha:
                aktualisieren(eng, ha, ausgabe=ausgabe)
            ausgabe("Fertig.")
        except LaeuftSchon as e:
            aktualisierung["fehler"] = str(e)
        except Exception as e:  # noqa: BLE001 – Meldung in der Oberfläche statt Absturz
            from ..daten.ha import fehlertext

            aktualisierung["fehler"] = fehlertext(e)[0]
        finally:
            aktualisierung["laeuft"] = False

    @ui.page("/")
    async def uebersicht_seite() -> None:
        _kopf("/")
        live: dict = {"an": False, "werte": None, "fehler": None}

        @ui.refreshable
        def karten() -> None:
            daten = abfragen.uebersicht(eng)
            stand = daten["export_stand"]
            if lade_konfig().app_mode == "prod":
                for problem in abfragen.taeglicher_lauf(eng):
                    ui.label(f"Täglicher Lauf: {problem}").classes(
                        "w-full bg-red-100 text-red-800 font-semibold p-3 rounded")
            ui.label(f"Datenstand: {stand:%d.%m.%Y %H:%M} ({_alter(stand)})"
                     if stand is not None else "Noch keine Daten in der Datenbank."
                     ).classes("text-slate-600")
            with ui.row().classes("w-full gap-4"):
                for k, r in daten["raeume"].items():
                    with ui.card().classes("w-64"):
                        ui.label(r["name"]).classes("text-base font-semibold")
                        ui.label(_zahl(r["temperatur"], "°C")).classes("text-3xl")
                        ui.label("Thermostat aus (Fenster)" if r["thermostat_aus"]
                                 else f"Soll {_zahl(r['soll'], '°C')}").classes("text-slate-600")
                        ui.label(f"Ventil {_zahl(r['ventil'], '%', 0)}"
                                 + (" · heizt" if r["heizt"] else "")
                                 + (" · Fenster offen" if r["fenster_offen"] else ""))
                        ui.label(f"Feuchte {_zahl(r['feuchte'], '%', 0)}").classes(
                            "text-slate-500 text-sm")
                        m = daten["modelle"].get(k)
                        ui.label(f"Modell {m['struktur']} vom {m['erstellt']:%d.%m.}"
                                 if m else "kein Modell").classes("text-slate-400 text-xs")
                        if not r["fuehler_lebt"]:
                            ui.label("Fühler ohne Lebenszeichen").classes("text-red-700 text-sm")
                        if live["an"] and live["werte"]:
                            lv = live["werte"].get(k, {})
                            ui.separator()
                            ui.label("Live aus Home Assistant").classes("text-xs text-blue-700")
                            ui.label(f"{_zahl(lv.get('temperatur'), '°C')} · Soll "
                                     f"{_zahl(lv.get('soll'), '°C')} · Ventil "
                                     f"{_zahl(lv.get('ventil'), '%', 0)}").classes("text-sm")
                            ui.label(f"{lv.get('modus') or '–'} / {lv.get('hvac_action') or '–'}"
                                     ).classes("text-xs text-slate-500")
            if live["fehler"]:
                ui.label(f"Live-Werte nicht abrufbar: {live['fehler']}").classes("text-red-700")

        @ui.refreshable
        def laeufe() -> None:
            df = abfragen.letzte_laeufe(eng)
            zeilen = [{"id": int(z.id), "art": z.art, "start": f"{z.start:%d.%m. %H:%M}",
                       "dauer": "" if pd.isna(z.ende) else
                       f"{(z.ende - z.start).total_seconds():.0f} s",
                       "status": z.status, "meldung": z.meldung or ""}
                      for z in df.itertuples()]
            spalten = [{"name": n, "label": t, "field": n, "align": "left"} for n, t in
                       (("id", "Lauf"), ("art", "Art"), ("start", "Start"), ("dauer", "Dauer"),
                        ("status", "Status"), ("meldung", "Meldung"))]
            ui.table(columns=spalten, rows=zeilen, row_key="id").classes("w-full").props(
                "dense flat")

        async def live_holen() -> None:
            if not live["an"]:
                return
            from ..daten.ha import HaClient, fehlertext

            def holen():
                with HaClient() as ha:
                    return abfragen.live_werte(ha)

            try:
                live["werte"], live["fehler"] = await run.io_bound(holen), None
            except Exception as e:  # noqa: BLE001
                live["fehler"], abgelehnt = fehlertext(e)
                if abgelehnt:
                    # nicht jede Minute weiter anfragen: sonst sperrt Home Assistant die Adresse
                    live["an"] = False
                    live["fehler"] += " Der Abruf ist angehalten."
                    schalter.set_value(False)
            karten.refresh()

        async def live_umschalten(e) -> None:
            if not e.value:
                if live["an"]:  # von Hand ausgeschaltet (nicht nach einer Ablehnung)
                    live["fehler"] = None
                live["an"] = False
                karten.refresh()
                return
            live["an"], live["fehler"] = True, None
            await live_holen()

        def starten() -> None:
            with sperre:
                if aktualisierung["laeuft"]:
                    ui.notify("Läuft bereits.", type="warning")
                    return
                aktualisierung.update(laeuft=True, meldungen=[], fehler=None)
            knopf.disable()
            protokoll.clear()
            protokoll.set_visibility(True)
            threading.Thread(target=aktualisieren_im_hintergrund, daemon=True).start()

        gezeigt = {"n": 0, "lief": False}

        def fortschritt() -> None:
            meldungen = aktualisierung["meldungen"]
            for m in meldungen[gezeigt["n"]:]:
                protokoll.push(m)
            gezeigt["n"] = len(meldungen)
            if gezeigt["lief"] and not aktualisierung["laeuft"]:
                knopf.enable()
                if aktualisierung["fehler"]:
                    ui.notify(aktualisierung["fehler"], type="negative", multi_line=True)
                else:
                    ui.notify("Daten aktualisiert.", type="positive")
                karten.refresh()
                laeufe.refresh()
            gezeigt["lief"] = aktualisierung["laeuft"]

        with ui.column().classes("w-full max-w-6xl mx-auto p-4 gap-4"):
            with ui.row().classes("items-center gap-4"):
                knopf = ui.button("Daten aktualisieren", on_click=starten)
                schalter = ui.switch("Live aus Home Assistant (nur lesend, alle 60 s)",
                                     on_change=live_umschalten)
            if aktualisierung["laeuft"]:
                knopf.disable()
            protokoll = ui.log(max_lines=200).classes("w-full h-32 text-xs")
            protokoll.set_visibility(aktualisierung["laeuft"])  # nur während eines Laufs
            karten()
            ui.label("Letzte Läufe").classes("text-base font-semibold mt-4")
            laeufe()
        ui.timer(0.5, fortschritt)
        ui.timer(60, live_holen)

    @ui.page("/tag")
    def tag_seite(raum: str = "WZ", datum: str = "") -> None:
        _kopf("/tag")
        bereich = abfragen.zeitraum_der_daten(eng)
        heute = bereich[1] if bereich else date.today()
        try:
            gewaehlt = date.fromisoformat(datum) if datum else heute
        except ValueError:
            gewaehlt = heute
        zustand = {"raum": raum if raum in RAEUME else "WZ", "datum": gewaehlt}

        @ui.refreshable
        def diagramm() -> None:
            df = abfragen.tag(eng, zustand["raum"], zustand["datum"])
            if df.empty:
                ui.label("Für diesen Tag gibt es keine Daten.").classes("text-slate-600")
                return
            # als reines JSON übergeben (Plotly wandelt Zeitstempel und Arrays selbst um)
            fig = json.loads(tag_figur(df, zustand["raum"], zustand["datum"]).to_json())
            ui.plotly(fig).classes("w-full")

        def setze(raum_neu: str | None = None, tage: int = 0, datum_neu: str | None = None):
            if raum_neu:
                zustand["raum"] = raum_neu
            if datum_neu:
                zustand["datum"] = date.fromisoformat(datum_neu)
            zustand["datum"] += timedelta(days=tage)
            datum_feld.value = zustand["datum"].isoformat()
            diagramm.refresh()

        with ui.column().classes("w-full max-w-7xl mx-auto p-4 gap-2"):
            with ui.row().classes("items-end gap-4"):
                ui.select({k: RAUMNAMEN[k] for k in RAEUME}, value=zustand["raum"], label="Raum",
                          on_change=lambda e: setze(raum_neu=e.value)).classes("w-48")
                ui.button("◀", on_click=lambda: setze(tage=-1)).props("flat")
                datum_feld = ui.input("Datum", value=zustand["datum"].isoformat()).props(
                    "type=date")
                datum_feld.on("change", lambda e: setze(datum_neu=datum_feld.value)
                              if datum_feld.value else None)
                ui.button("▶", on_click=lambda: setze(tage=1)).props("flat")
                if bereich:
                    ui.label(f"Daten vom {bereich[0]:%d.%m.} bis {bereich[1]:%d.%m.%Y}").classes(
                        "text-slate-500 text-sm")
            ui.label("Zoomen: Bereich mit der Maus aufziehen, Doppelklick setzt zurück. "
                     "Einträge in der Legende blenden Kurven und Markierungen ein und aus."
                     ).classes("text-slate-500 text-sm")
            diagramm()


def _plotly(fig) -> None:
    """Abbildung als reines JSON übergeben (Plotly wandelt Zeitstempel und Arrays selbst um)."""
    ui.plotly(json.loads(fig.to_json())).classes("w-full")


def _prozent(v) -> str:
    return "–" if v is None or pd.isna(v) else f"{v * 100:.0f} %"


def _zeitraum_text(z: str) -> str:
    return z if z in ("Training", "alle Testtage") else f"{date.fromisoformat(z):%d.%m.%Y}"


def _auswertungsseiten_einrichten(eng: Engine) -> None:
    @ui.page("/bewertung")
    async def bewertung_seite() -> None:
        _kopf("/bewertung")
        zustand = {"auswahl": "realistisch", "horizont": 60, "situation": "ruhig/Änderung",
                   "zeitraum": "Testtage"}

        @ui.refreshable
        async def inhalt() -> None:
            bew = await run.io_bound(abfragen.bewertung, eng, zustand["auswahl"],
                                     zustand["horizont"])
            if bew.empty:
                ui.label("Noch keine Bewertung in der Datenbank – erst „Daten aktualisieren“ "
                         "bzw. `heizung-mpc bewerten`.").classes("text-slate-600")
                return
            _plotly(verlauf_figur(bew))
            t = bew
            if zustand["situation"] == "ruhig/Änderung":
                t = t[t["situation"] != "alle"]
            if zustand["zeitraum"] == "Testtage":
                t = t[t["zeitraum"] != "Training"]
            zeilen = [{
                "id": i, "raum": "alle Räume" if z.raum == "alle" else RAUMNAMEN[z.raum],
                "zeitraum": _zeitraum_text(z.zeitraum), "situation": z.situation, "n": int(z.n),
                "band": _prozent(z["Modell ±0,2"]), "mae": _zahl(z["Modell MAE"], "K", 2),
                "trifft": _prozent(z["Intervall trifft"]),
                "breite": "±" + _zahl(z["Intervall ±"], "K", 2),
                "bleibt": f"{_prozent(z['bleibt ±0,2'])} / {_zahl(z['bleibt MAE'], 'K', 2)}",
                "blueprint": f"{_prozent(z['Blueprint ±0,2'])} / "
                             f"{_zahl(z['Blueprint MAE'], 'K', 2)}",
                "kriterien": z["Kriterien"]} for i, z in t.iterrows()]
            spalten = [{"name": n, "label": l, "field": n, "align": "left"} for n, l in (
                ("raum", "Raum"), ("zeitraum", "Zeitraum"), ("situation", "Situation"),
                ("n", "n"), ("band", "Modell ±0,2"), ("mae", "Modell mittl. Abw."),
                ("trifft", "Intervall trifft"), ("breite", "Intervall"),
                ("bleibt", "„bleibt“ ±0,2 / Abw."), ("blueprint", "Blueprint ±0,2 / Abw."),
                ("kriterien", "Kriterien"))]
            ui.table(columns=spalten, rows=zeilen, row_key="id").classes("w-full").props(
                "dense flat")

        def setze(**neu) -> None:
            zustand.update(neu)
            inhalt.refresh()

        with ui.column().classes("w-full max-w-7xl mx-auto p-4 gap-3"):
            with ui.row().classes("items-end gap-4"):
                ui.select({"realistisch": "realistisch (Maßstab für den Betrieb)",
                           "bekannte Eingänge": "bekannte Eingänge (Modellvergleich)"},
                          value=zustand["auswahl"], label="Auswahl der Startzeitpunkte",
                          on_change=lambda e: setze(auswahl=e.value)).classes("w-80")
                ui.select({60: "60 min", 30: "30 min", 120: "120 min"}, value=60, label="Horizont",
                          on_change=lambda e: setze(horizont=e.value)).classes("w-32")
                ui.select(["ruhig/Änderung", "alle Situationen"], value=zustand["situation"],
                          label="Situationen",
                          on_change=lambda e: setze(situation=e.value)).classes("w-48")
                ui.select(["Testtage", "mit Training"], value=zustand["zeitraum"],
                          label="Zeiträume",
                          on_change=lambda e: setze(zeitraum=e.value)).classes("w-40")
            ui.markdown(
                "**Kriterien** (in dieser Reihenfolge): ① mindestens 80 % innerhalb ±0,2 K · "
                "② 95-%-Intervall trifft 90–97 % · ③ Intervall höchstens ±0,4 K · "
                "④ klar besser als „bleibt wie jetzt“ und Blueprint (mittlere Abweichung "
                "höchstens 80 % des besseren Vergleichs und ±0,2-Quote mindestens 10 "
                "Prozentpunkte höher). Maßstab für die Entscheidung: **mit Änderung**, "
                "realistisch, an den Testtagen."
            ).classes("text-sm text-slate-600")
            await ui.context.client.connected()  # erst Gerüst zeigen, dann rechnen
            await inhalt()

    @ui.page("/vorhersage")
    async def vorhersage_seite(raum: str = "WZ", zeit: str = "") -> None:
        _kopf("/vorhersage")
        bereich = abfragen.zeitraum_der_daten(eng)
        try:
            zp = pd.Timestamp(zeit).tz_localize(TZ) if zeit else None
        except ValueError:
            zp = None
        if zp is None:  # Standard: jüngster Zeitpunkt mit Daten → Blick in die Zukunft
            ende = abfragen.letzter_zeitpunkt(eng)
            zp = (ende if ende is not None else pd.Timestamp.now(tz=TZ)).floor("10min")
        zustand = {"raum": raum if raum in RAEUME else "WZ", "zeit": zp, "sim": False,
                   "oeffnung": 50.0, "dauer": 300.0}

        @ui.refreshable
        async def inhalt() -> None:
            puls = (zustand["oeffnung"], zustand["dauer"]) if zustand["sim"] else None
            try:
                erg = await run.io_bound(abfragen.vorhersage_verlauf, eng, zustand["raum"],
                                         zustand["zeit"], puls=puls)
            except RuntimeError as e:
                ui.label(str(e)).classes("text-red-700")
                return
            if erg is None:
                ui.label("Für diesen Zeitpunkt gibt es keine Daten.").classes("text-slate-600")
                return
            merkmale = [n for n, an in (("Puls", erg["puls"]), ("morgens", erg["morgens"]),
                                        ("nach Lüften", erg["nach_lueften"])) if an]
            ui.label(f"Situation: {erg['situation']}"
                     + (f" ({', '.join(merkmale)})" if merkmale else "")
                     + ("" if erg["fit_ok"] else " · Zeitpunkt liegt außerhalb des Fits "
                        "(z. B. Fenster offen oder Ausschluss)")).classes("text-slate-600")
            if erg["verlauf"].index[-1] > erg["daten_ende"]:
                ui.label(
                    f"Die Daten reichen bis {erg['daten_ende']:%H:%M}. Danach nimmt die Rechnung "
                    "an: kein weiteres Heizen (Ventil 0), Außentemperatur wie zuletzt, keine "
                    "Sonne. Geplante Pulse sind hier nicht berücksichtigt; „tatsächlich“ gibt "
                    "es dort noch nicht.").classes("text-amber-800 text-sm")
            sim = erg["simulation"]
            if sim:
                for zeile in simulation_text(sim, erg["start"]):
                    ui.label(zeile).classes("text-orange-800 text-sm")
            _plotly(vorhersage_figur(erg, zustand["raum"]))
            zeilen = []
            for h, w in erg["werte"].items():
                zeilen.append({
                    "h": f"{h} min", "ist": _zahl(w["ist"], "°C"),
                    "puls": (f"{_zahl(w['puls'], '°C', 2)} ± {_zahl(w['puls_intervall'], '', 2)}"
                             if sim else ""),
                    "modell": f"{_zahl(w['modell'], '°C', 2)} ± {_zahl(w['intervall'], '', 2)}",
                    "abw_m": _zahl(w["modell"] - w["ist"], "K", 2),
                    "blueprint": _zahl(w["blueprint"], "°C", 2),
                    "abw_b": _zahl(w["blueprint"] - w["ist"], "K", 2),
                    "bleibt": _zahl(w["bleibt"], "°C"),
                    "abw_p": _zahl(w["bleibt"] - w["ist"], "K", 2)})
            spalten = [{"name": n, "label": l, "field": n, "align": "left"} for n, l in (
                ("h", "nach"), ("ist", "tatsächlich"), ("modell", "Modell (95 %)"),
                ("abw_m", "Abw."), ("blueprint", "Blueprint"), ("abw_b", "Abw."),
                ("bleibt", "„bleibt“"), ("abw_p", "Abw."),
                *((("puls", "Modell mit simuliertem Puls (95 %)"),) if sim else ()))]
            ui.table(columns=spalten, rows=zeilen, row_key="h").props("dense flat")

        def simuliere() -> None:
            """Schalter und Felder der Puls-Simulation übernehmen (in den Grenzen, die auch
            für einen Puls des Reglers gelten) und neu rechnen."""
            if oeffnung_feld.value is None or dauer_feld.value is None:
                return
            neu = {"sim": bool(sim_schalter.value),
                   "oeffnung": min(max(float(oeffnung_feld.value), 10.0), 100.0),
                   "dauer": min(max(float(dauer_feld.value), 5.0), 1800.0)}
            oeffnung_feld.value, dauer_feld.value = neu["oeffnung"], neu["dauer"]
            if any(zustand[n] != w for n, w in neu.items()):  # nur bei einer Änderung rechnen
                zustand.update(neu)
                inhalt.refresh()

        def setze(raum_neu: str | None = None, minuten: int = 0,
                  datum_neu: str | None = None, uhr_neu: str | None = None) -> None:
            if raum_neu:
                zustand["raum"] = raum_neu
            z = zustand["zeit"]
            if datum_neu:
                d = date.fromisoformat(datum_neu)
                z = pd.Timestamp(year=d.year, month=d.month, day=d.day, hour=z.hour,
                                 minute=z.minute, tz=TZ)
            if uhr_neu:
                hh, mm = (int(x) for x in uhr_neu.split(":"))
                z = z.replace(hour=hh, minute=mm)
            zustand["zeit"] = z + pd.Timedelta(minutes=minuten)
            datum_feld.value = f"{zustand['zeit']:%Y-%m-%d}"
            uhr_feld.value = f"{zustand['zeit']:%H:%M}"
            inhalt.refresh()

        with ui.column().classes("w-full max-w-7xl mx-auto p-4 gap-2"):
            with ui.row().classes("items-end gap-3"):
                ui.select({k: RAUMNAMEN[k] for k in RAEUME}, value=zustand["raum"], label="Raum",
                          on_change=lambda e: setze(raum_neu=e.value)).classes("w-44")
                datum_feld = ui.input("Datum", value=f"{zp:%Y-%m-%d}").props("type=date")
                datum_feld.on("change", lambda e: setze(datum_neu=datum_feld.value)
                              if datum_feld.value else None)
                uhr_feld = ui.input("Uhrzeit", value=f"{zp:%H:%M}").props("type=time step=600")
                uhr_feld.on("change", lambda e: setze(uhr_neu=uhr_feld.value)
                            if uhr_feld.value else None)
                for text, minuten in (("−1 h", -60), ("−10 min", -10), ("+10 min", 10),
                                      ("+1 h", 60)):
                    ui.button(text, on_click=lambda m=minuten: setze(minuten=m)).props(
                        "flat dense")
                if bereich:
                    ui.label(f"Daten vom {bereich[0]:%d.%m.} bis {bereich[1]:%d.%m.%Y}").classes(
                        "text-slate-500 text-sm")
            with ui.row().classes("items-end gap-3"):
                sim_schalter = ui.switch("Puls simulieren", value=False, on_change=simuliere)
                oeffnung_feld = ui.number("Öffnung", value=zustand["oeffnung"], min=10, max=100,
                                          step=5, suffix="%").classes("w-28")
                dauer_feld = ui.number("Dauer", value=zustand["dauer"], min=5, max=1800, step=5,
                                       suffix="s").classes("w-28")
                for feld in (oeffnung_feld, dauer_feld):
                    feld.bind_enabled_from(sim_schalter, "value")
                    feld.on("change", simuliere)  # beim Verlassen des Felds oder mit Enter
            ui.label("Gerechnet mit den tatsächlich gefahrenen Ventilbefehlen; der Filter kennt "
                     "alle Messungen bis zum Zeitpunkt (gestrichelte Linie). „Puls simulieren“ "
                     "rechnet zusätzlich, was das Modell erwartet, wenn zum Zeitpunkt ein Puls "
                     "mit dieser Öffnung und Dauer ausgelöst wird und danach nichts mehr; "
                     "gesendet wird dabei nichts."
                     ).classes("text-slate-500 text-sm")
            await ui.context.client.connected()  # erst Gerüst zeigen, dann rechnen
            await inhalt()

    @ui.page("/modell")
    async def modell_seite() -> None:
        _kopf("/modell")
        ui.add_head_html(_TABELLEN_STIL)
        zustand = {"quelle": "endmodell", "vergleich": False, "versuch": False}

        @ui.refreshable
        async def tabelle() -> None:
            daten = await run.io_bound(modelltabelle, eng, zustand["quelle"],
                                       zustand["vergleich"], zustand["versuch"])
            if not daten["raeume"]:
                ui.label("Keinen Versuch in der Datenbank." if zustand["versuch"]
                         else "Noch kein Modell in der Datenbank – erst `heizung-mpc fit`.")
                return
            ids = ", ".join(f"{k} #{i}" for k, i in daten["modell_ids"].items())
            if zustand["versuch"]:
                namen = {n for n in daten["versuch"].values() if n}
                ui.label(f"VERSUCH, nicht aktiv ({'; '.join(sorted(namen))}) – {ids}. Das aktive "
                         "Modell steht unter „Aktives Modell“; Änderungen beziehen sich darauf."
                         ).classes("text-sm bg-amber-100 p-2 rounded w-full")
            else:
                ui.label(f"Aktives Modell – {ids}").classes("text-sm text-slate-600")
            ui.html(_modell_html(daten, zustand["vergleich"]), sanitize=False)
            with ui.expansion("Alle Parameter roh (interne Werte für die Fehlersuche)").classes(
                    "w-full"):
                ui.code(json.dumps(daten["roh"], indent=1, ensure_ascii=False,
                                   default=float)).classes("w-full text-xs")

        def setze(**neu) -> None:
            zustand.update(neu)
            tabelle.refresh()

        with ui.column().classes("w-full max-w-[96rem] mx-auto p-4 gap-3"):
            with ui.row().classes("items-center gap-6"):
                ui.toggle({"endmodell": "Endmodell", "ml": "ML-Schätzung (vor dem Nachtraining)"},
                          value="endmodell", on_change=lambda e: setze(quelle=e.value))
                if lade_konfig().app_mode != "prod":  # Versuche gibt es nur in der Entwicklung
                    ui.toggle({False: "Aktives Modell", True: "Versuch"}, value=False,
                              on_change=lambda e: setze(versuch=bool(e.value)))
                ui.switch("Änderung zum vorherigen Modell (beim Versuch: zum aktiven)",
                          on_change=lambda e: setze(vergleich=bool(e.value)))
            await ui.context.client.connected()
            await tabelle()
            protokoll = await run.io_bound(dbm.lade_protokoll, eng)
            gem = (protokoll or {}).get("gemeinsam", {})
            if "a_c1" in gem:
                ui.label("Tagesgang der Hausheizung (Faktor, 1 = Mittel)").classes(
                    "text-sm text-slate-600 mt-2")
                _plotly(tagesgang_figur(abfragen.tagesgang(gem)))
            if protokoll:
                from ..bewertung.bericht import modellbau_abschnitt

                alle = await run.io_bound(abfragen.vorhersagen_aktiv, eng, "bekannte Eingänge",
                                          60)
                with ui.expansion("Modellbau: Stufen und Tests").classes("w-full"):
                    ui.markdown("\n".join(modellbau_abschnitt(protokoll, alle))).classes(
                        "text-sm")


_PROFIL_GROESSEN = (
    ("tau_la", "Verlustzeit Luft → außen (k_verlust = 1/τ)", 1.0, "min", True),
    ("verlust_tag", "Gesamtverlust bei 17 °C, Hausheizung an", 1.0, "K/h", False),
    ("k_steig", "Steigleitung", 60.0, "K/h", False),
    ("g_sonne", "Sonne bei voller Einstrahlung", 60.0, "K/h", False),
    ("gamma", "Ventilkennlinie γ", 1.0, "", False),
    ("totzeit", "Totzeit Ventil → Heizkörper", 1.0, "min", False),
    ("r_h", "Heizkörper/Luft-Kapazität (Ersatz für Luftkapazität)", 1.0, "", True),
    ("tau_lw", "Kopplungszeit Luft ↔ Wand", 1.0, "min", True),
    ("r_w", "Massenverhältnis Wand/Luft", 1.0, "", True),
    ("tau_wand", "Einschwingzeit Wand (τ_lw · r_w)", 1.0, "h", False),
)


def _identifizierbarkeit_seite(eng: Engine) -> None:
    @ui.page("/identifizierbarkeit")
    async def identifizierbarkeit_seite() -> None:
        _kopf("/identifizierbarkeit")
        await ui.context.client.connected()
        prof = {}
        diag = {}
        for k in RAEUME:
            if (p := await run.io_bound(dbm.lade_diagnose, eng, k, "profil")):
                prof[k] = p
            if (dd := await run.io_bound(dbm.lade_diagnose, eng, k, "diagnose")):
                diag[k] = dd
        with ui.column().classes("w-full max-w-7xl mx-auto p-4 gap-3"):
            ui.markdown("Profil-Likelihood der aktiven Modelle (Training): ein Parameter wird "
                        "festgehalten, der Rest neu optimiert. **Kurve über der gestrichelten "
                        "95-%-Linie auf beiden Seiten = identifizierbar**; auf einer Seite offen "
                        "= praktisch nicht identifizierbar; flach = strukturell nicht "
                        "identifizierbar. Rauten = Schätzwert. Erzeugt mit "
                        "`heizung-mpc diagnose`.")
            if not prof:
                ui.label("Noch keine Profile in der Datenbank – `heizung-mpc diagnose`.")
            else:
                with ui.grid(columns=2).classes("w-full"):
                    for name, titel, faktor, einheit, logx in _PROFIL_GROESSEN:
                        if any(name in (v["parameter"] | v["abgeleitet"]) for v in prof.values()):
                            with ui.card().classes("p-1"):
                                _plotly(profil_figur(prof, name, titel, faktor, einheit, logx))
                for k, v in prof.items():
                    if "2d_verlust_steig" in v:
                        _plotly(profil2d_figur(v, k))
            if diag:
                ui.label("Residuen (Bacher & Madsen)").classes("text-lg mt-4")
                phase = ui.select(["alle", "Ventil offen", "Ventil zu", "Sonne", "Nacht",
                                   "Pause Hausheizung", "Rampe Hausheizung"], value="alle",
                                  label="Phase")

                @ui.refreshable
                def acf() -> None:
                    _plotly(acf_figur(diag, phase.value))

                phase.on_value_change(lambda _e: acf.refresh())
                acf()


_TABELLEN_STIL = """<style>
table.mt{border-collapse:collapse;width:100%;font-size:.85rem}
table.mt th,table.mt td{border-bottom:1px solid #e3e6ec;padding:.3rem .5rem;text-align:left;
vertical-align:top}
table.mt th{position:sticky;top:0;background:#fff;z-index:1}
table.mt tr.g td{background:#eef1f6;font-weight:600;padding-top:.5rem}
table.mt td.num{white-space:nowrap}
table.mt td.rand{background:#fff3cd}
table.mt td.aus{background:#f8d7da}
table.mt td.rand.aus{background:linear-gradient(90deg,#fff3cd,#f8d7da)}
table.mt .sig{color:#6b7385;font-size:.78rem}
table.mt .chg{color:#2b6cb0;font-size:.75rem;display:block}
table.mt .tag{font-size:.7rem;color:#8a5a00;margin-left:.3rem}
table.mt .stell{font-size:.7rem;color:#6b7385;margin-left:.3rem;border:1px solid #c9ced8;
border-radius:.25rem;padding:0 .2rem}
table.mt .def{color:#6b7385;cursor:help;border-bottom:1px dotted #aab}
table.mt .code{color:#9aa1b2;font-size:.72rem;margin-left:.3rem}
table.mt .erw{color:#4a5262;font-size:.78rem}
p.leg{font-size:.8rem;color:#4a5262;margin:.3rem 0}
</style>"""


def _zahl_text(z, wert: float) -> str:
    """Anzeige eines Zellwerts (Uhrzeit für Stunden, sonst Dezimalzahl mit Komma)."""
    if z.name in ("p_start", "p_ende"):
        return f"{int(wert) % 24:02d}:{round((wert % 1) * 60) % 60:02d}"
    if abs(wert) >= 1000:
        return f"{wert:,.0f}".replace(",", ".")
    return f"{wert:.{z.stellen}f}".replace(".", ",")


def _modell_html(daten: dict, vergleich: bool) -> str:
    """Vergleichstabelle: Zeilen = Parameter, Spalten = Räume; Werte am Rand gelb, außerhalb
    der Erwartung rot. Alle Texte werden maskiert (nur eigene Konstanten und Zahlen)."""
    e = html.escape
    kopf = "".join(f"<th>{e(daten['namen'][k])}<br><span class='code'>"
                   f"{e(daten['strukturen'][k])}</span></th>" for k in daten["raeume"])
    zeilen = [(f"<table class='mt'><thead><tr><th>Parameter</th><th>Einheit</th>{kopf}"
               "<th>Erlaubter Bereich</th><th>Erwartung</th></tr></thead><tbody>")]
    spalten = 4 + len(daten["raeume"])
    for g in daten["gruppen"]:
        zeilen.append(f"<tr class='g'><td colspan='{spalten}'>{e(g['gruppe'])}</td></tr>")
        for eintrag in g["zeilen"]:
            z = eintrag["zeile"]
            code = "" if z.abgeleitet or z.name in ("sonnenstunden", "c_ruhig", "c_aenderung") \
                else f"<span class='code'>{e(z.name)}</span>"
            tip = e(z.definition + (f" [Code-Name: {z.name}]" if code else ""), quote=True)
            zellen = []
            for k in daten["raeume"]:
                c = eintrag["zellen"][k]
                if c.wert is None:
                    zellen.append("<td class='num' style='color:#b0b6c3'>–</td>")
                    continue
                klassen = ["num"] + (["rand"] if c.rand else []) + (["aus"] if c.ausserhalb
                                                                    else [])
                inhalt = e(_zahl_text(z, c.wert))
                if c.sigma is not None:
                    sig = "±?" if math.isinf(c.sigma) else "±" + _zahl_text(z, c.sigma)
                    inhalt += f" <span class='sig'>{e(sig)}</span>"
                if c.rand:
                    inhalt += (f"<span class='tag'>Rand "
                               f"{'↓' if c.rand == 'unten' else '↑'}</span>")
                if c.stellgroesse:
                    inhalt += "<span class='stell'>Stellgröße</span>"
                if vergleich and c.aenderung is not None and abs(c.aenderung) > 1e-12:
                    inhalt += (f"<span class='chg'>Δ {'+' if c.aenderung > 0 else '−'}"
                               f"{e(_zahl_text(z, abs(c.aenderung)))}</span>")
                hinweis = []
                if c.rand:
                    hinweis.append("liegt am Rand des erlaubten Bereichs")
                if c.ausserhalb:
                    hinweis.append("außerhalb der Erwartung")
                if c.stellgroesse:
                    hinweis.append("Stellgröße des Filters: sagt, wie stark der Filter dem "
                                   "Modell misstraut – keine Wärme, kein physikalischer Wert; "
                                   "Rand und Erwartung werden nicht gewertet")
                titel = f" title='{e('; '.join(hinweis), quote=True)}'" if hinweis else ""
                zellen.append(f"<td class='{' '.join(klassen)}'{titel}>{inhalt}</td>")
            zeilen.append(
                f"<tr><td><span class='def' title='{tip}'>{e(z.label)}</span>{code}</td>"
                f"<td>{e(z.einheit)}</td>{''.join(zellen)}<td class='erw'>"
                f"{e(eintrag['bereich'])}</td><td class='erw'>{e(z.erwartung_text)}</td></tr>")
    zeilen.append("</tbody></table>")
    leg = ("<p class='leg'>Gelb = am Rand des erlaubten Bereichs · Rot = außerhalb der "
           "physikalischen Erwartung · „Stellgröße“ = Prozessrauschen des Filters, wird "
           "nicht als Physik gewertet (weder gelb noch rot) · Mauszeiger auf einem Namen zeigt "
           "die Definition. "
           "± = Unsicherheit (1σ) aus der Maximum-Likelihood-Schätzung; bei abgeleiteten "
           "Größen aus Stichproben der Kovarianz; „±?“ = nicht bestimmbar (Parameter am Rand "
           "oder flache Likelihood).")
    if vergleich:
        leg += " Blau = Änderung gegenüber dem vorherigen Endmodell."
    return "".join(zeilen) + leg + "</p>"


def starte(eng: Engine | None = None) -> None:
    """Oberfläche starten (blockiert). Braucht Datenbank und UI_SESSION_SECRET."""
    from ..db import engine

    konfig = lade_konfig(DB + UI)
    eng = eng or engine()
    _anmeldung_einrichten(eng, konfig)
    _seiten_einrichten(eng)
    from .stoerfaktor_seite import einrichten as stoerfaktor_einrichten

    _navigation["eng"] = eng
    stoerfaktor_einrichten(eng, _kopf)
    from .regler_seite import einrichten as regler_einrichten

    regler_einrichten(eng, _kopf)
    _auswertungsseiten_einrichten(eng)
    if konfig.app_mode != "prod":
        from .kandidaten_seite import einrichten as kandidaten_einrichten

        _identifizierbarkeit_seite(eng)
        kandidaten_einrichten(_kopf)
        _berichte_seite()
    if konfig.deploy_protokoll is not None:
        _deploy_seite(konfig)
    print(f"Oberfläche: http://{konfig.ui_host}:{konfig.ui_port} ({konfig.app_mode})",
          flush=True)
    # hinter einem HTTPS-Reverse-Proxy: X-Forwarded-Header auswerten (Schema, Client-Adresse)
    proxy = {"proxy_headers": True, "forwarded_allow_ips": "*"} if konfig.ui_hinter_proxy else {}
    ui.run(host=konfig.ui_host, port=konfig.ui_port, title="Heizungs-MPC", language="de",
           reload=False, show=False, show_welcome_message=False, **proxy)

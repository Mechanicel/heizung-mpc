"""NiceGUI-Oberfläche: Anmeldung, Übersicht, Tag ansehen.

Lauscht nur auf UI_HOST:UI_PORT (Standard 127.0.0.1:8080). Home Assistant wird nur gelesen;
„Daten aktualisieren“ startet export → aufbereiten → bewerten (mit Sperre gegen
gleichzeitige Läufe).
"""

from __future__ import annotations

import html
import json
import threading
from datetime import date, timedelta

import pandas as pd
from fastapi import Form, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse
from nicegui import app, run, ui
from sqlalchemy import Engine
from starlette.middleware.base import BaseHTTPMiddleware

from .. import abfragen
from ..entitaeten import RAEUME, RAUMNAMEN
from ..konfig import DB, TZ, UI, Konfig, lade_konfig
from . import anmeldung as anm
from .abbildungen import tag_figur

OFFENE_PFADE = ("/login", "/setup", "/healthz", "/_nicegui", "/favicon")
SEITEN = (("/", "Übersicht"), ("/tag", "Tag ansehen"))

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


def _kopf(aktiv: str) -> None:
    with ui.header().classes("bg-white text-slate-800 shadow-sm items-center gap-6 px-6"):
        ui.label("Heizungs-MPC").classes("text-lg font-semibold mr-4")
        for pfad, name in SEITEN:
            ui.link(name, pfad).classes(
                "no-underline " + ("text-blue-700 font-semibold" if pfad == aktiv
                                   else "text-slate-600"))
        ui.space()
        ui.link("Abmelden", "/logout").classes("no-underline text-slate-500 text-sm")


def _zahl(wert, einheit: str = "", stellen: int = 1) -> str:
    if wert is None or pd.isna(wert):
        return "–"
    return f"{wert:.{stellen}f}".replace(".", ",") + (f" {einheit}" if einheit else "")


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
            aktualisierung["fehler"] = f"{type(e).__name__}: {e}"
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
            if live["an"] and live["fehler"]:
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
            from ..daten.ha import HaClient

            def holen():
                with HaClient() as ha:
                    return abfragen.live_werte(ha)

            try:
                live["werte"], live["fehler"] = await run.io_bound(holen), None
            except Exception as e:  # noqa: BLE001
                live["fehler"] = f"{type(e).__name__}: {e}"
            karten.refresh()

        async def live_umschalten(e) -> None:
            live["an"] = bool(e.value)
            if live["an"]:
                await live_holen()
            else:
                karten.refresh()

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
                ui.switch("Live aus Home Assistant (nur lesend, alle 60 s)",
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


def starte(eng: Engine | None = None) -> None:
    """Oberfläche starten (blockiert). Braucht Datenbank und UI_SESSION_SECRET."""
    from ..db import engine

    konfig = lade_konfig(DB + UI)
    eng = eng or engine()
    _anmeldung_einrichten(eng, konfig)
    _seiten_einrichten(eng)
    print(f"Oberfläche: http://{konfig.ui_host}:{konfig.ui_port}", flush=True)
    ui.run(host=konfig.ui_host, port=konfig.ui_port, title="Heizungs-MPC", language="de",
           reload=False, show=False, show_welcome_message=False)

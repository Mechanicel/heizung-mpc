"""Seite „Störfaktor“: die unbekannte Zusatzwärme je Raum und Minute ansehen.

Nur hinter der Anmeldung (wie alle Seiten) und nur in der Navigation, wenn ein Passwort
gesetzt ist und die Tabelle Werte enthält. Die Reihe verrät, wann jemand zuhause ist.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date, timedelta

import numpy as np
import pandas as pd
from nicegui import ui
from sqlalchemy import Engine

from .. import abfragen
from .. import stoerfaktor as sf
from ..bewertung.vorpruefung import nach_heizen_felder
from ..db import rohwerte
from ..entitaeten import RAEUME, RAUMNAMEN
from ..konfig import TZ
from . import anmeldung as anm
from .abbildungen import (
    stoer_kurven_figur,
    stoer_raster_figur,
    stoer_rueckprall_figur,
    stoer_tag_figur,
)

PFAD = "/stoerfaktor"


def sichtbar(eng: Engine) -> bool:
    """In die Navigation nur mit gesetztem Passwort und vorhandenen Werten."""
    try:
        return anm.ist_eingerichtet(eng) and sf.vorhanden(eng)
    except Exception:  # noqa: BLE001 – Datenbank ohne die Tabelle: Seite ausblenden
        return False


def _plotly(fig) -> None:
    ui.plotly(json.loads(fig.to_json()) | {"config": {"displayModeBar": False}}).classes("w-full")


def _z(v, stellen: int = 2, vz: bool = True) -> str:
    if v is None or pd.isna(v):
        return "–"
    return f"{v:{'+' if vz else ''}.{stellen}f}".replace(".", ",")


def raum_daten(alle: pd.DataFrame, minuten: pd.DataFrame, ohne: bool) -> dict:
    """Aufbereitung für einen Raum (ohne Oberfläche, damit prüfbar): Reihe, bekannte
    Ereignisse, die für die Kennzahlen gültige Reihe (`ohne`: ohne Minuten mit bekannten
    Ereignissen), wirksame Öffnung und Soll je Minute."""
    s = alle.sort_index()
    m = minuten.reindex(s.index)
    ereignisse = sf.bekannte_ereignisse(m)
    bekannt = ereignisse["bekannt"]
    werte = s["geglaettet"].where(~bekannt) if ohne else s["geglaettet"]
    u = (m["ventil"] / 100).where(m["heizt"].fillna(False).astype(bool), 0.0).fillna(0.0)
    return {"reihe": s, "minuten": m, "ereignisse": ereignisse, "bekannt": bekannt,
            "werte": werte, "u": u.to_numpy(dtype=float),
            "soll": m["soll"].to_numpy(dtype=float)}


def einrichten(eng: Engine, kopf: Callable[[str], None], pfad: str = PFAD) -> None:
    @ui.page(pfad)
    def stoerfaktor_seite(raum: str = "WZ", datum: str = "") -> None:
        kopf(pfad)
        if not sichtbar(eng):
            ui.label("Noch kein Störfaktor gerechnet.").classes("p-6 text-slate-600")
            return
        namen = sf.varianten(eng)
        zustand: dict = {"variante": namen[0], "raum": raum, "datum": None, "ohne": False}
        geladen: dict = {}

        def lade() -> None:
            """Reihen der gewählten Variante und das Minutenraster dazu (einmal je Variante)."""
            v = zustand["variante"]
            if v not in geladen:
                alle = sf.lade(eng, variante=v)
                raeume = [k for k in RAEUME if k in set(alle["raum"])]
                minuten = {k: rohwerte.lade_minuten(
                    eng, k, alle.index.min(), alle.index.max() + pd.Timedelta(minutes=1))
                    for k in raeume}
                geladen[v] = {"alle": alle, "raeume": raeume, "minuten": minuten,
                              "meta": sf.meta(eng, v)}
            g = geladen[v]
            if zustand["raum"] not in g["raeume"]:
                zustand["raum"] = g["raeume"][0]
            if zustand["datum"] is None:
                try:
                    zustand["datum"] = date.fromisoformat(datum) if datum else None
                except ValueError:
                    zustand["datum"] = None
                zustand["datum"] = zustand["datum"] or g["alle"].index.max().date()

        def je_raum(k: str) -> dict:
            g = geladen[zustand["variante"]]
            return raum_daten(g["alle"][g["alle"]["raum"] == k], g["minuten"][k],
                              zustand["ohne"])

        @ui.refreshable
        def kopfzeile() -> None:
            meta = geladen[zustand["variante"]]["meta"]
            ui.label(
                f"Variante „{zustand['variante']}“, aufgebaut auf "
                f"„{meta.get('aufbauend_auf', '–')}“. {meta.get('stand', '')}. Positiv: Der Raum "
                "bekommt mehr Wärme, als das Modell erklärt; negativ: weniger. „Gefiltert“ kennt "
                "nur die Vergangenheit (so viel weiß ein Regler), „geglättet“ auch die Zukunft "
                "(für die Analyse). Der Fühler meldet in 0,2-K-Stufen: Ein Ereignis verschmiert "
                "auf grob 15 bis 30 min."
                + (" Detektor: Das Rauschen der Störgröße ist in allen Räumen gleich und fest; "
                   "die Reihe dient nur der Analyse." if meta.get("detektor") else "")
            ).classes("text-sm text-slate-600")
            if meta.get("regel_erfuellt") is False and not meta.get("detektor"):
                ui.label("Achtung: Keine Variante mit Heizkörper-Priors hat die Regel erfüllt. "
                         "Die Störgröße kann deshalb Fehler des Heizkörpers im Modell aufsaugen."
                         ).classes("text-sm text-red-700")

        @ui.refreshable
        def raum_teil() -> None:
            k = zustand["raum"]
            rd = je_raum(k)
            s, werte = rd["reihe"], rd["werte"]
            ui.label(f"{RAUMNAMEN[k]}: Uhrzeit × Datum (geglättet, Mittel je halbe Stunde)"
                     ).classes("text-base font-semibold")
            markiert = sf.raster(rd["bekannt"].astype(float)) >= 0.5
            _plotly(stoer_raster_figur(sf.raster(werte), "", markiert=markiert))
            st = sf.streuung(s["geglaettet"], rd["bekannt"])
            m = rd["minuten"]
            zus = sf.zusammenhang(werte, {"a(t)": s["a"], "Außentemperatur": m["aussen"],
                                          "Sonne": m["sonne"], "Bewölkung": m["bewoelkung"]})
            voll = (geladen[zustand["variante"]]["meta"].get("heizleistung_voll") or {}).get(k)
            ui.label(
                f"Bekannte Ereignisse (Leck/Ausfall, Kalibrierung, Lüften, Kochen): "
                f"{100 * rd['bekannt'].mean():.0f} % der Zeit, im Raster als Kreuz. Streuung über "
                f"alle Minuten {_z(st['streuung'], 2, False)} K/h, ohne bekannte Ereignisse "
                f"{_z(st['streuung_ohne'], 2, False)} K/h (Mittel {_z(st['mittel_ohne'])} K/h)"
                + (f"; die Heizkörperleistung bei Ventil 100 % ist {_z(voll, 1, False)} K/h laut "
                   "Modell" if voll else "")
                + ". Zusammenhang (Korrelation"
                + (", ohne bekannte Ereignisse" if zustand["ohne"] else ", alle Minuten")
                + f") mit a(t) {_z(zus['a(t)'])}, Außentemperatur "
                f"{_z(zus['Außentemperatur'])}, Sonne {_z(zus['Sonne'])}, Bewölkung "
                f"{_z(zus['Bewölkung'])}. Bei so wenigen Tagen sind das Hinweise, keine Belege."
            ).classes("text-sm")
            ui.label("Mittel je Wochentag und Stunde").classes("text-base font-semibold")
            wt = sf.je_wochentag(werte)
            ui.label("Tage je Wochentag: " + ", ".join(
                f"{t} {int(n)}" for t, n in wt["Tage"].items())
                + ". Das ist ein Tagesbild, kein Muster.").classes("text-slate-500 text-sm")
            _plotly(stoer_raster_figur(wt.drop(columns="Tage"), ""))
            ui.label("Rückprall-Test").classes("text-base font-semibold")
            rp = sf.rueckprall(s["geglaettet"].to_numpy())
            if len(rp):
                bekannt = rd["bekannt"].to_numpy()
                rp["bekannt"] = [bool(bekannt[a:e].any())
                                 for a, e in zip(rp["beginn"], rp["ende"], strict=True)]
                rp["zeit"] = [f"{s.index[a]:%d.%m. %H:%M}" + (" *" if b else "")
                              for a, b in zip(rp["beginn"], rp["bekannt"], strict=True)]
                frei = rp[~rp["bekannt"]]
                ui.label(
                    f"{len(rp)} positive Phasen (über {sf.SCHWELLE_PHASE} K/h, mindestens "
                    f"{sf.PHASE_MIN} min), davon {len(frei)} ohne bekanntes Ereignis. "
                    "Verhältnis negative Fläche danach / positive Fläche im Median: "
                    f"{_z(rp['verhaeltnis'].median(), 2, False)} (alle), "
                    f"{_z(frei['verhaeltnis'].median(), 2, False)} (ohne bekannte Ereignisse). "
                    "Zwischen 0,7 und 1,3 gilt der Rückprall als Artefakt: Störgröße und "
                    "Wandspeicher teilen sich dieselbe Wärme. * = mit bekanntem Ereignis."
                ).classes("text-sm")
                _plotly(stoer_rueckprall_figur(rp))
            else:
                ui.label("Keine positive Phase gefunden.").classes("text-sm text-slate-600")

        @ui.refreshable
        def tag_teil() -> None:
            g = geladen[zustand["variante"]]
            k, tag = zustand["raum"], zustand["datum"]
            von = pd.Timestamp(tag, tz=TZ)
            a = g["alle"]
            s = a[(a["raum"] == k) & (a.index >= von) & (a.index < von + pd.Timedelta(days=1))]
            _plotly(stoer_tag_figur(s, abfragen.tag(eng, k, tag), k, tag))

        @ui.refreshable
        def vergleich_teil() -> None:
            g = geladen[zustand["variante"]]
            raeume = g["raeume"]
            je = {k: je_raum(k) for k in raeume}
            breit = pd.DataFrame({k: je[k]["werte"] for k in raeume})
            ui.label("Vergleich der Räume").classes("text-base font-semibold mt-2")
            rv = sf.raumvergleich(breit)
            korr = rv["korrelation"]
            ui.table(
                columns=[{"name": "raum", "label": "", "field": "raum", "align": "left"},
                         *({"name": k, "label": k, "field": k} for k in raeume)],
                rows=[{"raum": a, **{b: _z(korr.loc[a, b]) for b in raeume}} for a in raeume],
                row_key="raum").props("dense flat").classes("w-96")
            ui.label(
                f"Erhöht heißt: über {_z(sf.ERHOEHT, 1, False)} K/h. In mindestens drei Räumen "
                f"gleichzeitig erhöht: {100 * rv['anteil_mind_3']:.0f} % der Zeit; in genau "
                f"einem Raum: {100 * rv['anteil_genau_1']:.0f} %; in keinem: "
                f"{100 * rv['anteil_je_anzahl'].get(0, 0.0):.0f} %. Gleichzeitig in allen Räumen "
                "spricht für Haus oder Hausheizung, nur in einem Raum für Menschen oder Geräte."
            ).classes("text-sm")
            ui.label("Selbstkontrolle: Verlauf nach dem Heizende, getrennt nach Auslöser"
                     ).classes("text-base font-semibold mt-2")
            kurven, zeit = {}, np.arange(0)
            for k in raeume:
                rd = je[k]
                # Heizphasen mit bekannten Ereignissen im Fenster zählen nie mit
                v = nach_heizen_felder(rd["u"], rd["soll"], ~rd["bekannt"].to_numpy(),
                                       {"Störgröße": rd["reihe"]["geglaettet"].to_numpy()})
                zeit = np.array(v["zeit"])
                for art in ("Soll-Sprung", "Puls des Reglers"):
                    if v[art]["n"]:
                        kurven[f"{k} {art} ({v[art]['n']})"] = np.array(v[art]["Störgröße"])
            _plotly(stoer_kurven_figur(zeit, kurven, ""))
            ui.label("Der Regler heizt gerade dann, wenn der Raum unerwartet abkühlt; nach "
                     "seinen Pulsen kehrt die Störgröße deshalb schon von selbst zum Mittel "
                     "zurück. Steigt sie auch nach einem Soll-Sprung aus dem Zeitplan, stimmt "
                     "der Heizkörper im Modell nicht (zu wenig oder zu späte Wärme)."
                     ).classes("text-sm text-slate-600")

        def alles_neu() -> None:
            lade()
            for teil in (kopfzeile, raum_teil, tag_teil, vergleich_teil):
                teil.refresh()

        def setze(raum_neu: str | None = None, tage: int = 0, datum_neu: str | None = None):
            if raum_neu:
                zustand["raum"] = raum_neu
                raum_teil.refresh()
            if datum_neu:
                zustand["datum"] = date.fromisoformat(datum_neu)
            zustand["datum"] += timedelta(days=tage)
            datum_feld.value = zustand["datum"].isoformat()
            tag_teil.refresh()

        def setze_variante(name: str) -> None:
            zustand["variante"] = name
            alles_neu()

        def setze_ohne(wert: bool) -> None:
            zustand["ohne"] = bool(wert)
            raum_teil.refresh()
            vergleich_teil.refresh()

        lade()
        with ui.column().classes("w-full max-w-7xl mx-auto p-4 gap-3"):
            ui.label("Störfaktor: unbekannte Zusatzwärme auf die Raumluft").classes(
                "text-lg font-semibold")
            kopfzeile()
            ui.label("Diese Reihe verrät, wann jemand zuhause ist. Keine Bilder oder Auszüge "
                     "weitergeben oder ins Repo legen.").classes("text-sm text-slate-500")
            with ui.row().classes("items-end gap-4"):
                ui.select(namen, value=zustand["variante"], label="Variante",
                          on_change=lambda e: setze_variante(e.value)).classes("w-48")
                ui.select({k: RAUMNAMEN[k] for k in geladen[zustand["variante"]]["raeume"]},
                          value=zustand["raum"], label="Raum",
                          on_change=lambda e: setze(raum_neu=e.value)).classes("w-48")
                ui.switch("ohne bekannte Ereignisse",
                          on_change=lambda e: setze_ohne(e.value))
                ui.button("◀", on_click=lambda: setze(tage=-1)).props("flat")
                datum_feld = ui.input("Tag", value=zustand["datum"].isoformat()).props(
                    "type=date")
                datum_feld.on("change", lambda e: setze(datum_neu=datum_feld.value)
                              if datum_feld.value else None)
                ui.button("▶", on_click=lambda: setze(tage=1)).props("flat")
            raum_teil()
            ui.label("Tagesansicht").classes("text-base font-semibold mt-2")
            ui.label("Bekannte Ereignisse sind im obersten Feld farbig hinterlegt (Legende)."
                     ).classes("text-slate-500 text-sm")
            tag_teil()
            vergleich_teil()

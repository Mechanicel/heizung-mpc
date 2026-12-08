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
from ..db import rohwerte
from ..entitaeten import RAEUME, RAUMNAMEN
from ..konfig import TZ
from ..modell.stoergroesse import um_heizende
from . import anmeldung as anm
from .abbildungen import stoer_kurven_figur, stoer_raster_figur, stoer_tag_figur

PFAD = "/stoerfaktor"


def sichtbar(eng: Engine) -> bool:
    """In die Navigation nur mit gesetztem Passwort und vorhandenen Werten."""
    try:
        return anm.ist_eingerichtet(eng) and sf.vorhanden(eng)
    except Exception:  # noqa: BLE001 – Datenbank ohne die Tabelle: Seite ausblenden
        return False


def _plotly(fig) -> None:
    ui.plotly(json.loads(fig.to_json())).classes("w-full")


def _z(v, stellen: int = 2, vz: bool = True) -> str:
    if v is None or pd.isna(v):
        return "–"
    return f"{v:{'+' if vz else ''}.{stellen}f}".replace(".", ",")


def einrichten(eng: Engine, kopf: Callable[[str], None]) -> None:
    @ui.page(PFAD)
    def stoerfaktor_seite(raum: str = "WZ", datum: str = "") -> None:
        kopf(PFAD)
        if not sichtbar(eng):
            ui.label("Noch kein Störfaktor gerechnet.").classes("p-6 text-slate-600")
            return
        alle = sf.lade(eng)
        meta = sf.meta(eng)
        raeume = [k for k in RAEUME if k in set(alle["raum"])]
        letzter = alle.index.max().date()
        try:
            gewaehlt = date.fromisoformat(datum) if datum else letzter
        except ValueError:
            gewaehlt = letzter
        zustand = {"raum": raum if raum in raeume else raeume[0], "datum": gewaehlt}
        breit = alle.pivot_table(index=alle.index, columns="raum", values="geglaettet")
        breit = breit[raeume]
        minuten = {k: rohwerte.lade_minuten(eng, k, alle.index.min(),
                                            alle.index.max() + pd.Timedelta(minutes=1))
                   for k in raeume}

        @ui.refreshable
        def raum_teil() -> None:
            k = zustand["raum"]
            s = alle[alle["raum"] == k]
            ui.label(f"{RAUMNAMEN[k]}: Uhrzeit × Datum (geglättet, Mittel je halbe Stunde)"
                     ).classes("text-base font-semibold")
            _plotly(stoer_raster_figur(sf.raster(s["geglaettet"]), ""))
            ui.label("Mittel je Wochentag und Stunde").classes("text-base font-semibold")
            wt = sf.je_wochentag(s["geglaettet"])
            ui.label("Tage je Wochentag: " + ", ".join(
                f"{t} {int(n)}" for t, n in wt["Tage"].items())
                + ". Bei so wenigen Tagen ist das ein Tagesbild, kein Muster.").classes(
                "text-slate-500 text-sm")
            _plotly(stoer_raster_figur(wt.drop(columns="Tage"), ""))
            m = minuten[k]
            zus = sf.zusammenhang(s["geglaettet"], {"a(t)": s["a"], "Außentemperatur":
                                                    m["aussen"], "Sonne": m["sonne"]})
            voll = (meta.get("heizleistung_voll") or {}).get(k)
            streu = float(s["geglaettet"].std())
            ui.label(
                f"Mittel {_z(s['geglaettet'].mean())} K/h, Streuung {_z(streu, 2, False)} K/h"
                + (f" (das sind {100 * streu / voll:.0f} % der Heizkörperleistung bei Ventil "
                   f"100 %, {_z(voll, 1, False)} K/h laut Modell)" if voll else "")
                + f". Zusammenhang (Korrelation) mit a(t) {_z(zus['a(t)'])}, mit der "
                f"Außentemperatur {_z(zus['Außentemperatur'])}, mit der Sonne "
                f"{_z(zus['Sonne'])}. Folgt die Störgröße stark a(t), fehlt etwas bei "
                "Steigleitung oder Hausheizprofil.").classes("text-sm")

        @ui.refreshable
        def tag_teil() -> None:
            k, tag = zustand["raum"], zustand["datum"]
            von = pd.Timestamp(tag, tz=TZ)
            s = alle[(alle["raum"] == k) & (alle.index >= von)
                     & (alle.index < von + pd.Timedelta(days=1))]
            _plotly(stoer_tag_figur(s, abfragen.tag(eng, k, tag), k, tag))

        def setze(raum_neu: str | None = None, tage: int = 0, datum_neu: str | None = None):
            if raum_neu:
                zustand["raum"] = raum_neu
                raum_teil.refresh()
            if datum_neu:
                zustand["datum"] = date.fromisoformat(datum_neu)
            zustand["datum"] += timedelta(days=tage)
            datum_feld.value = zustand["datum"].isoformat()
            tag_teil.refresh()

        with ui.column().classes("w-full max-w-7xl mx-auto p-4 gap-3"):
            ui.label("Störfaktor: unbekannte Zusatzwärme auf die Raumluft").classes(
                "text-lg font-semibold")
            regel = meta.get("regel_erfuellt")
            ui.label(
                f"Variante „{meta.get('variante', '–')}“, aufgebaut auf "
                f"„{meta.get('aufbauend_auf', '–')}“. {meta.get('stand', '')}. Positiv: Der Raum "
                "bekommt mehr Wärme, als das Modell aus Heizkörper, Hausheizung, Sonne und "
                "Verlusten erklärt; negativ: weniger. „Gefiltert“ kennt nur die Vergangenheit "
                "(so viel weiß ein Regler), „geglättet“ auch die Zukunft (für die Analyse). Der "
                "Fühler meldet in 0,2-K-Stufen: Ein Ereignis verschmiert auf grob 15 bis 30 min."
            ).classes("text-sm text-slate-600")
            if regel is False:
                ui.label("Achtung: Keine Variante mit Heizkörper-Priors hat die Regel erfüllt. "
                         "Die Störgröße kann deshalb Fehler des Heizkörpers im Modell aufsaugen."
                         ).classes("text-sm text-red-700")
            ui.label("Diese Reihe verrät, wann jemand zuhause ist. Keine Bilder oder Auszüge "
                     "weitergeben oder ins Repo legen.").classes("text-sm text-slate-500")
            with ui.row().classes("items-end gap-4"):
                ui.select({k: RAUMNAMEN[k] for k in raeume}, value=zustand["raum"],
                          label="Raum", on_change=lambda e: setze(raum_neu=e.value)
                          ).classes("w-48")
                ui.button("◀", on_click=lambda: setze(tage=-1)).props("flat")
                datum_feld = ui.input("Tag", value=zustand["datum"].isoformat()).props(
                    "type=date")
                datum_feld.on("change", lambda e: setze(datum_neu=datum_feld.value)
                              if datum_feld.value else None)
                ui.button("▶", on_click=lambda: setze(tage=1)).props("flat")
            raum_teil()
            ui.label("Tagesansicht").classes("text-base font-semibold mt-2")
            tag_teil()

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

            ui.label("Selbstkontrolle: Verlauf um das Ende der Heizphasen").classes(
                "text-base font-semibold mt-2")
            kurven, zeit = {}, np.arange(0)
            for k in raeume:
                s, m = alle[alle["raum"] == k], minuten[k]
                u = (m["ventil"] / 100).where(m["heizt"].fillna(False).astype(bool), 0.0)
                u = u.reindex(s.index).fillna(0.0).to_numpy()
                zeit, mittel, n = um_heizende(s["geglaettet"].to_numpy(), u)
                kurven[f"{k} ({n} Heizphasen)"] = mittel
            _plotly(stoer_kurven_figur(zeit, kurven, ""))
            ui.label("Springt die Störgröße regelmäßig nach dem Heizen nach oben, stimmt der "
                     "Heizkörper im Modell nicht (zu wenig oder zu späte Wärme) – dann ist es "
                     "keine Störung von außen.").classes("text-sm text-slate-600")

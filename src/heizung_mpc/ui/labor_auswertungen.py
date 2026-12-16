"""Auswertungen nur für Entwicklung und Labor: Berichte lesen, Identifizierbarkeit. Der Aufrufer
gibt Kopf und Pfad der Seite vor."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from nicegui import app, run, ui
from sqlalchemy import Engine

from ..db import modelle as dbm
from ..entitaeten import RAEUME
from ..konfig import TZ, lade_konfig
from .abbildungen import acf_figur, profil2d_figur, profil_figur

DATEIEN = "/berichte-dateien"  # Abbildungen der Berichte
_EINGEHAENGT: set[str] = set()


def _plotly(fig) -> None:
    """Abbildung als reines JSON, ohne Werkzeugleiste."""
    ui.plotly(json.loads(fig.to_json()) | {"config": {"displayModeBar": False}}).classes("w-full")


def berichte(kopf: Callable[[str], None], pfad: str = "/berichte") -> None:
    """Berichte aus dem Datenordner (Markdown, mit ihren Abbildungen) in der Oberfläche lesen –
    nur Entwicklung/Labor. Die Abbildungen liegen neben dem Bericht und werden über
    `DATEIEN` ausgeliefert (wie alle Seiten nur nach Anmeldung)."""
    import re
    from urllib.parse import quote

    ordner = lade_konfig().data_dir / "modell"
    ordner.mkdir(parents=True, exist_ok=True)
    if DATEIEN not in _EINGEHAENGT:
        app.add_static_files(DATEIEN, str(ordner))
        _EINGEHAENGT.add(DATEIEN)

    def mit_bildern(p: Path) -> str:
        rel = p.parent.relative_to(ordner).as_posix()
        basis = DATEIEN + ("" if rel == "." else "/" + quote(rel))
        stand = int(p.stat().st_mtime)
        return re.sub(r"!\[([^\]]*)\]\((?!https?:|/)([^)\s]+)\)",
                      lambda m: f"![{m[1]}]({basis}/{quote(m[2])}?v={stand})",
                      p.read_text(encoding="utf-8"))

    @ui.page(pfad)
    def berichte_seite() -> None:
        kopf(pfad)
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


def identifizierbarkeit(eng: Engine, kopf: Callable[[str], None],
                        pfad: str = "/identifizierbarkeit") -> None:
    @ui.page(pfad)
    async def identifizierbarkeit_seite() -> None:
        kopf(pfad)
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

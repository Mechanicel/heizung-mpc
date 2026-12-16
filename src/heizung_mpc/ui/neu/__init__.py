"""Neue Oberfläche: Jetzt, Räume, Modell, Betrieb (im Labor zusätzlich „Labor“).

Läuft parallel zu den alten Seiten unter `rahmen.BASIS`. Zeigt nur an: Was gezeigt wird, rechnet
`heizung_mpc.ansicht`; geschaltet und gesendet wird nichts.
"""

from __future__ import annotations

from sqlalchemy import Engine

from ...konfig import Konfig


def einrichten(eng: Engine, konfig: Konfig) -> None:
    from . import betrieb_seite, jetzt_seite, labor_seite, modell_seite, raeume_seite, rahmen

    rahmen.vorbereiten(konfig)
    jetzt_seite.einrichten(eng)
    raeume_seite.einrichten(eng)
    modell_seite.einrichten(eng)
    betrieb_seite.einrichten(eng, konfig)
    if konfig.app_mode != "prod":
        labor_seite.einrichten(eng)

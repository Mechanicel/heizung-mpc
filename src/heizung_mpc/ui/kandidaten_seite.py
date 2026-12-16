"""Seite „Kandidaten“ (nur Labor): laufende Bewertung der Kombinationen je Raum gegen das
aktive Modell „Basis“ – Regelstatus, Hauptkennzahl, Stufe 1, Zahl der Testtage.

Die Zahlen schreibt der nächtliche Lab-Lauf (`heizung-mpc kandidaten --schritte nacht`); die
Seite liest nur den abgelegten Stand. Sie zeigt Kennzahlen der Modelle, keine Verlaufsdaten.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from nicegui import ui

from .. import abfragen
from ..entitaeten import RAEUME, RAUMNAMEN
from ..konfig import lade_konfig

PFAD = "/kandidaten"
TESTTAGE_FUER_ENTSCHEIDUNG = 9  # PLAN.md „Bausteine je Raum“


def sichtbar() -> bool:
    """Nur im Labor/in der Entwicklung und nur, wenn ein Stand abgelegt ist."""
    return lade_konfig().app_mode != "prod" and abfragen.kandidaten_stand() is not None


def _z(v, stellen: int = 3, vz: bool = False) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    return f"{v:{'+' if vz else ''}.{stellen}f}".replace(".", ",")


def _intervall(z: dict, kurz: str) -> str:
    if z.get(f"{kurz}_diff") is None or not math.isfinite(z[f"{kurz}_diff"]):
        return "–"
    return (f"{_z(z[f'{kurz}_diff'], 3, True)} [{_z(z[f'{kurz}_von'], 3, True)}; "
            f"{_z(z[f'{kurz}_bis'], 3, True)}]")


def raum_zeilen(stand: dict, raum: str) -> list[dict]:
    """Tabellenzeilen eines Raums (ohne Oberfläche, damit prüfbar): zuerst „Basis“, dann die
    Kandidaten nach der Hauptkennzahl."""
    basis = stand["basis"].get(raum)
    if basis is None:
        return []
    wahl = stand["auswahl"].get(raum, {})
    gewaehlt, beste = wahl.get("gewaehlt"), wahl.get("beste")
    zeilen = [{"name": "Basis (aktiv)", "haupt": _z(basis["haupt"]), "gegen": "–",
               "regel": "–", "spitze": "–", "groessen": "–", "gegen_beste": "–",
               "stufe1": f"{basis['stufe1']:.0%}",
               "alle": _z(basis["abweichung"]), "starts": str(int(basis["n_ungestoert"]))}]
    kandidaten = sorted((z for z in stand["zeilen"] if z["raum"] == raum),
                        key=lambda z: z["haupt"] if math.isfinite(z["haupt"]) else 9.0)
    for z in kandidaten:
        zeilen.append({
            "name": z["name"] + (" ← gewählt" if z["name"] == gewaehlt else ""),
            "haupt": _z(z["haupt"]), "gegen": _intervall(z, "ungestoert"),
            "regel": "erfüllt" if z.get("erfuellt") else "nicht erfüllt",
            "spitze": ("ja (beste)" if z["name"] == beste else "ja") if z.get("spitze")
            else "–",
            "groessen": str(z["groessen"]) if z.get("groessen") is not None else "–",
            "gegen_beste": _intervall(z, "beste"),
            "stufe1": f"{z['stufe1']:.0%}" if math.isfinite(z["stufe1"]) else "–",
            "alle": _z(z["abweichung"]), "starts": str(int(z["n_ungestoert"]))})
    return zeilen


SPALTEN = (("name", "Kombination"), ("haupt", "ohne gestörte Starts (K)"),
           ("gegen", "Differenz gegen Basis [90 %]"), ("regel", "Regel gegen Basis"),
           ("spitze", "Spitzengruppe"), ("groessen", "geschätzte Größen"),
           ("gegen_beste", "Differenz gegen die beste [90 %]"), ("stufe1", "Stufe 1"),
           ("alle", "mit Änderung, alle Starts (K)"), ("starts", "Starts"))


def einrichten(kopf: Callable[[str], None], pfad: str = PFAD) -> None:
    @ui.page(pfad)
    def kandidaten_seite() -> None:
        kopf(pfad)
        stand = abfragen.kandidaten_stand()
        if stand is None:
            ui.label("Noch keine Kandidaten bewertet.").classes("p-6 text-slate-600")
            return
        tage = stand["testtage"]
        with ui.column().classes("p-6 gap-4 w-full"):
            ui.label("Kandidaten je Raum").classes("text-xl font-semibold")
            ui.label(
                f"{len(tage)} von {TESTTAGE_FUER_ENTSCHEIDUNG} Testtagen für die Entscheidung "
                f"({', '.join(t[8:] + '.' + t[5:7] + '.' for t in tage)}). {stand['stand']}. "
                f"Gerechnet am {stand['erzeugt']}.").classes("text-slate-600")
            ui.label(
                "Hauptkennzahl: mittlere Abweichung der Vorhersage nach 60 min, Starts mit "
                "Änderung, ohne gestörte Starts (Kochen, Fenster, Lüften bis zum Ziel). "
                "Spitzengruppe: alle Kombinationen, die gegen „Basis“ nicht schlechter sind "
                "und deren Differenz zur besten eine obere 90-%-Grenze von höchstens +0,02 K hat. "
                "Gewählt ist daraus die Kombination mit den wenigsten geschätzten Größen (bei "
                "Gleichstand die mit der kleineren Hauptkennzahl). Negative Differenz = besser."
            ).classes("text-slate-600 text-sm")
            prod = stand.get("prod") or {}
            if prod:
                with ui.card().classes("w-full"):
                    ui.label("Labor gegen Prod").classes("text-lg font-semibold")
                    ui.label("Das Labor wählt nachts frei; Prod folgt nicht automatisch, "
                             "sondern nur über die Aktivierungsregel und mit dem OK des "
                             "Nutzers.").classes("text-slate-600 text-sm")
                    for e in prod.values():
                        ui.label(e["zeile"]).classes(
                            "text-sm " + ("text-amber-700" if e["weicht_ab"] else ""))
            aktiv = stand.get("aktiv_labor") or {}
            for raum in RAEUME:
                zeilen = raum_zeilen(stand, raum)
                if not zeilen:
                    continue
                wahl = stand["auswahl"].get(raum, {})
                with ui.card().classes("w-full"):
                    ui.label(f"{RAUMNAMEN[raum]}: gewählt „{wahl.get('gewaehlt', '–')}“"
                             + (f", im Labor aktiv „{aktiv[raum]}“" if raum in aktiv else "")
                             ).classes("text-lg font-semibold")
                    spitze = wahl.get("spitze") or []
                    ui.label(
                        f"Beste Hauptkennzahl: „{wahl.get('beste', '–')}“. Spitzengruppe "
                        f"({len(spitze)}): " + (", ".join(
                            f"{s['name']} ({s['groessen']} Größen)" for s in spitze) or "–")
                    ).classes("text-slate-600 text-sm")
                    ui.table(columns=[{"name": n, "label": t, "field": n, "align": "left"}
                                      for n, t in SPALTEN], rows=zeilen).classes("w-full")

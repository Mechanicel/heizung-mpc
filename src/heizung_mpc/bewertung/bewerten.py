"""Bewerten der aktiven Endmodelle (ohne neu zu schätzen).

`bewerten`: Vorhersagetest auf Training und allen Testtagen (neue Tage kommen automatisch
dazu) → Tabellen `vorhersagen` und `bewertungen`, Bericht und Testtag-Plots unter
<daten_ordner>/modell/. `neu_kalibrieren`: nur die Intervall-Faktoren neu bestimmen.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .. import db
from ..db import modelle as dbm
from ..konfig import daten_ordner
from ..modell import raummodell as rm
from ..modell.mehrschritt import kalibriere
from ..modell.modellbau import kalibrier_text
from ..modell.raumdaten import TRAIN, lade_raumdaten, testtage
from ..modell.schaetzung import Modell
from . import vorhersagetest as vt
from .bericht import bericht_vorhersage


def modell_ordner() -> Path:
    """Berichte und Plots zum Modell (die Modelle selbst liegen in der Datenbank)."""
    return daten_ordner() / "modell"


def aktives_modell(eng, k: str) -> tuple[Modell, dict, int]:
    """Aktives Endmodell eines Raums: (Modell, Kalibrierfaktoren, modell_id)."""
    fin = dbm.lade_final(eng, k)
    if fin is None:
        raise RuntimeError(f"Kein Endmodell für {k} in der Datenbank – erst `fit`.")
    return Modell(rm.STRUKTUREN[fin["struktur"]], fin["werte"]), fin["c"], fin["id"]


def neu_kalibrieren(eng, raeume: list[str], ausgabe=print) -> None:
    """Kalibrierfaktoren der aktiven Endmodelle neu berechnen (ohne neu zu schätzen)."""
    for k in raeume:
        fin = dbm.lade_final(eng, k)
        m = Modell(rm.STRUKTUREN[fin["struktur"]], fin["werte"])
        c = kalibriere(m, lade_raumdaten(k, eng=eng), fin["train"])
        dbm.setze_kalibrierung(eng, fin["id"], c)
        ausgabe(kalibrier_text(k, c))


def _vorhersagen_raum(d, m: Modell, c: dict, plot_ordner: Path) -> pd.DataFrame:
    """Vorhersagetest eines Raums: Training und jeder Testtag, je „bekannte Eingänge“ und
    „realistisch“; dazu ein Plot je Testtag. Eine Zeile je Start."""
    from ..plots import plot_vorhersage_tag

    teile = []

    def sammle(v: pd.DataFrame, zeitraum: str) -> pd.DataFrame:
        if len(v):
            v["zeitraum"] = zeitraum
            teile.append(v)
        return v

    for real in (False, True):
        sammle(vt.vergleich(d, m, c, *TRAIN, "Training", realistisch=real), "Training")
    for von, bis in testtage(d.index):
        tag = f"{von:%Y-%m-%d}"
        v = sammle(vt.vergleich(d, m, c, von, bis, f"Test {von:%d.%m.}"), tag)
        sammle(vt.vergleich(d, m, c, von, bis, f"Test {von:%d.%m.}", realistisch=True), tag)
        plot_vorhersage_tag(d, m, v, von, bis,
                            plot_ordner / f"{d.kuerzel}_vorhersage_{von:%Y-%m-%d}.png")
    return pd.concat(teile, ignore_index=True)


def bewerten(eng, raeume: list[str], ausgabe=print) -> Path:
    """Vorhersagetest mit den aktiven Endmodellen auf Training und allen Testtagen (neue Tage
    kommen automatisch dazu, ohne neu zu schätzen). Ergebnisse: Tabellen `vorhersagen` und
    `bewertungen` sowie der Bericht unter privat/data/modell/."""
    ordner = modell_ordner()
    zeilen = []
    with db.lauf(eng, "bewerten", {"raeume": raeume}) as lauf:
        for k in raeume:
            m, c, modell_id = aktives_modell(eng, k)
            wide = _vorhersagen_raum(lade_raumdaten(k, eng=eng), m, c, ordner / "plots")
            n_v = dbm.schreibe_vorhersagen(lauf.conn, modell_id, k, wide)
            n_b = dbm.schreibe_bewertungen(
                lauf.conn, modell_id, vt.bewertungen_berechnen(wide, modell_id, lauf.id))
            ausgabe(f"  {k}: {n_v} Vorhersagen, {n_b} Bewertungen in der Datenbank")
            zeilen.append(wide)
        lauf.melde(f"{len(raeume)} Räume bewertet")
    text = bericht_vorhersage(pd.concat(zeilen, ignore_index=True), raeume,
                              dbm.lade_protokoll(eng))
    datei = ordner / "bericht_vorhersage.md"
    datei.parent.mkdir(parents=True, exist_ok=True)
    datei.write_text(text, encoding="utf-8")
    ausgabe(f"Bericht: {datei}")
    return datei

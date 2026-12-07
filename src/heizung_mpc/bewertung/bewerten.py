"""Bewerten der aktiven Endmodelle (ohne neu zu schätzen).

`bewerten`: Vorhersagetest auf Training und allen Testtagen (neue Tage kommen automatisch
dazu) → Tabellen `vorhersagen` und `bewertungen`, Bericht und Testtag-Plots unter
<daten_ordner>/modell/. `neu_kalibrieren`: nur die Intervall-Faktoren neu bestimmen.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sqlalchemy import text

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


def aktives_modell(eng, k: str, versuch: bool | str = False) -> tuple[Modell, dict, int]:
    """Aktives Endmodell eines Raums (oder neuester Versuch): (Modell, Kalibrierung, modell_id)."""
    fin = dbm.lade_final(eng, k, versuch=bool(versuch)) or (
        dbm.lade_final(eng, k) if versuch == "oder_aktiv" else None)
    if fin is None:
        raise RuntimeError(f"Kein {'Versuchs-' if versuch else ''}Endmodell für {k} in der "
                           "Datenbank – erst `fit`.")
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


def bewerten(eng, raeume: list[str], ausgabe=print, versuch: bool | str = False) -> Path:
    """Vorhersagetest mit den aktiven Endmodellen auf Training und allen Testtagen (neue Tage
    kommen automatisch dazu, ohne neu zu schätzen). Ergebnisse: Tabellen `vorhersagen` und
    `bewertungen` sowie der Bericht unter privat/data/modell/."""
    ordner = modell_ordner()
    zeilen = []
    with db.lauf(eng, "bewerten", {"raeume": raeume}) as lauf:
        for k in raeume:
            m, c, modell_id = aktives_modell(eng, k, versuch)
            wide = _vorhersagen_raum(lade_raumdaten(k, eng=eng), m, c, ordner / "plots")
            n_v = dbm.schreibe_vorhersagen(lauf.conn, modell_id, k, wide)
            n_b = dbm.schreibe_bewertungen(
                lauf.conn, modell_id, vt.bewertungen_berechnen(wide, modell_id, lauf.id))
            ausgabe(f"  {k}: {n_v} Vorhersagen, {n_b} Bewertungen in der Datenbank")
            zeilen.append(wide)
        lauf.melde(f"{len(raeume)} Räume bewertet")
    text = bericht_vorhersage(pd.concat(zeilen, ignore_index=True), raeume,
                              dbm.lade_protokoll(eng))
    datei = ordner / ("bericht_vorhersage_versuch.md" if versuch is True else "bericht_vorhersage.md")
    datei.parent.mkdir(parents=True, exist_ok=True)
    datei.write_text(text, encoding="utf-8")
    ausgabe(f"Bericht: {datei}")
    return datei


def vergleiche_versuch(eng, raum: str) -> dict:
    """Bewertung des Versuchs gegen das aktive Modell: Trefferquote ±0,2 K (Horizont 60 min,
    Auswahl „realistisch“, nur Testtage), gewichtet mit der Zahl der Starts, getrennt nach
    „ruhig“ und „Änderung“. Beide Modelle müssen bewertet sein (`bewerten`, `--versuch`)."""
    akt, ver = dbm.lade_final(eng, raum), dbm.lade_final(eng, raum, versuch=True)
    if ver is None:
        raise RuntimeError(f"Kein Versuch für {raum}.")
    erg = {"aktiv_id": akt["id"], "versuch_id": ver["id"]}
    for name, mid in (("aktiv", akt["id"]), ("versuch", ver["id"])):
        with eng.connect() as c:
            z = c.execute(text(
                "SELECT situation, sum(band_02 * n) / nullif(sum(n), 0) AS q, sum(n) AS n "
                "FROM bewertungen WHERE modell_id = :m AND auswahl = 'realistisch' "
                "AND horizont = 60 AND zeitraum <> 'Training' AND situation IN "
                "('ruhig', 'Änderung') GROUP BY situation"), {"m": mid}).all()
        erg[name] = {s: (q, n) for s, q, n in z}
    erg["nicht_schlechter"] = bool(erg["aktiv"]) and all(
        s in erg["versuch"] and erg["versuch"][s][0] >= erg["aktiv"][s][0] - 1e-9
        for s in erg["aktiv"])
    return erg


def aktiviere_versuch(eng, raeume: list[str], erzwingen: bool = False, ausgabe=print) -> None:
    """Versuch eines Raums aktiv setzen: nur, wenn die Bewertung (Testtage, realistisch, 60 min,
    ruhig und Änderung) nicht schlechter ist, oder mit `erzwingen` (Freigabe des Nutzers)."""
    for k in raeume:
        v = vergleiche_versuch(eng, k)
        zeile = ", ".join(f"{s}: {v['aktiv'][s][0]:.3f} → "
                          f"{v['versuch'].get(s, (float('nan'), 0))[0]:.3f}" for s in v["aktiv"])
        if v["nicht_schlechter"] or erzwingen:
            dbm.aktiviere(eng, v["versuch_id"])
            ausgabe(f"  {k}: Versuch {v['versuch_id']} ist jetzt aktiv ({zeile})"
                    + ("" if v["nicht_schlechter"] else " – erzwungen"))
        else:
            ausgabe(f"  {k}: Versuch {v['versuch_id']} bleibt Versuch, schlechter als das "
                    f"aktive Modell ({zeile})")

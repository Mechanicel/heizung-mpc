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


def _train_von(fin: dict) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Trainingszeitraum eines gespeicherten Modells in lokaler Zeit."""
    return (pd.Timestamp(fin["train"][0]).tz_convert(TRAIN[0].tz),
            pd.Timestamp(fin["train"][1]).tz_convert(TRAIN[0].tz))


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


def _vorhersagen_raum(d, m: Modell, c: dict, plot_ordner: Path,
                      train: tuple[pd.Timestamp, pd.Timestamp] = TRAIN) -> pd.DataFrame:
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
        sammle(vt.vergleich(d, m, c, *train, "Training", realistisch=real), "Training")
    for von, bis in testtage(d.index, train[1]):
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
            train = _train_von(dbm.lade_modell(eng, modell_id))
            wide = _vorhersagen_raum(lade_raumdaten(k, eng=eng), m, c, ordner / "plots", train)
            n_v = dbm.schreibe_vorhersagen(lauf.conn, modell_id, k, wide)
            n_b = dbm.schreibe_bewertungen(
                lauf.conn, modell_id, vt.bewertungen_berechnen(wide, modell_id, lauf.id))
            ausgabe(f"  {k}: {n_v} Vorhersagen, {n_b} Bewertungen in der Datenbank")
            zeilen.append(wide)
        lauf.melde(f"{len(raeume)} Räume bewertet")
    text = bericht_vorhersage(pd.concat(zeilen, ignore_index=True), raeume,
                              dbm.lade_protokoll(eng))
    datei = ordner / ("bericht_vorhersage_versuch.md" if versuch else "bericht_vorhersage.md")
    datei.parent.mkdir(parents=True, exist_ok=True)
    datei.write_text(text, encoding="utf-8")
    ausgabe(f"Bericht: {datei}")
    return datei


AUSWAHL_TEXT = "nur Testtage, realistisch, 60 min"
# „deutlich schlechter“ (Aktivierungsregel): ±0,2-Quote um mehr als 2 Prozentpunkte, mittlere
# Abweichung um mehr als 5 %, Intervall-Treffer um mehr als 3 Prozentpunkte, mehr als ein
# zusätzlicher Randwert.
TOL_QUOTE, TOL_MAE, TOL_INTERVALL, TOL_RAND = 0.02, 0.05, 0.03, 1


def vergleiche_versuch(eng, raum: str) -> dict:
    """Bewertung des Versuchs gegen das aktive Modell (`AUSWAHL_TEXT`), gewichtet mit der Zahl
    der Starts, getrennt nach „ruhig“ und „Änderung“: Quote ±0,2 K, mittlere Abweichung (MAE),
    Intervall-Treffer; dazu die Zahl der Randwerte. Beide Modelle müssen bewertet sein
    (`bewerten`, `--versuch`). `schlechter` listet, was deutlich schlechter wurde."""
    from ..modelltabelle import modelltabelle

    akt, ver = dbm.lade_final(eng, raum), dbm.lade_final(eng, raum, versuch=True)
    if ver is None:
        raise RuntimeError(f"Kein Versuch für {raum}.")
    erg: dict = {"aktiv_id": akt["id"], "versuch_id": ver["id"], "auswahl": AUSWAHL_TEXT}
    for name, mid in (("aktiv", akt["id"]), ("versuch", ver["id"])):
        with eng.connect() as c:
            z = c.execute(text(
                "SELECT situation, sum(band_02 * n) / nullif(sum(n), 0) AS q, "
                "sum(mae * n) / nullif(sum(n), 0) AS mae, "
                "sum(intervall_trifft * n) / nullif(sum(n), 0) AS iv, sum(n) AS n "
                "FROM bewertungen WHERE modell_id = :m AND auswahl = 'realistisch' "
                "AND horizont = 60 AND zeitraum <> 'Training' AND situation IN "
                "('ruhig', 'Änderung') GROUP BY situation"), {"m": mid}).all()
        erg[name] = {s: {"quote": q, "mae": m, "intervall": iv, "n": n}
                     for s, q, m, iv, n in z}
        erg[name]["rand"] = modelltabelle(eng, versuch=(name == "versuch"))["gruppen"][-1][
            "zeilen"][0]["zellen"][raum].wert
    schlechter = []
    for sit, a in erg["aktiv"].items():
        if sit == "rand":
            continue
        v = erg["versuch"].get(sit)
        if v is None:
            schlechter.append(f"{sit}: keine Bewertung")
            continue
        if v["quote"] < a["quote"] - TOL_QUOTE:
            schlechter.append(f"{sit}: ±0,2-Quote {a['quote']:.3f} → {v['quote']:.3f}")
        if v["mae"] > a["mae"] * (1 + TOL_MAE):
            schlechter.append(f"{sit}: mittlere Abweichung {a['mae']:.3f} → {v['mae']:.3f} K")
        if v["intervall"] < a["intervall"] - TOL_INTERVALL:
            schlechter.append(f"{sit}: Intervall-Treffer {a['intervall']:.3f} → "
                              f"{v['intervall']:.3f}")
    if erg["versuch"]["rand"] > erg["aktiv"]["rand"] + TOL_RAND:
        schlechter.append(f"Randwerte {erg['aktiv']['rand']:.0f} → {erg['versuch']['rand']:.0f}")
    erg["schlechter"] = schlechter
    erg["nicht_schlechter"] = bool(erg["aktiv"]) and not schlechter
    return erg


def aktiviere_versuch(eng, raeume: list[str], erzwingen: bool = False, ausgabe=print) -> None:
    """Versuch eines Raums aktiv setzen: nur, wenn keine Kennzahl (Quote ±0,2 K, mittlere
    Abweichung, Intervall-Treffer, Zahl der Randwerte) deutlich schlechter wird, oder mit
    `erzwingen` (Freigabe des Nutzers). Die Kennzahlen gelten für `AUSWAHL_TEXT`."""
    for k in raeume:
        v = vergleiche_versuch(eng, k)
        if v["nicht_schlechter"] or erzwingen:
            dbm.aktiviere(eng, v["versuch_id"])
            ausgabe(f"  {k}: Versuch {v['versuch_id']} ist jetzt aktiv ({v['auswahl']})"
                    + ("" if v["nicht_schlechter"] else " – erzwungen trotz: "
                       + "; ".join(v["schlechter"])))
        else:
            ausgabe(f"  {k}: Versuch {v['versuch_id']} bleibt Versuch ({v['auswahl']}), "
                    "deutlich schlechter: " + "; ".join(v["schlechter"]))

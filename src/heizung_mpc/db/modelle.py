"""Modelle, Vorhersagen und Bewertungen in der Datenbank.

- Zwischenstände des Modellbaus (Stufen A, B, B2, B3, C, C2, D, E) und das Protokoll liegen
  in `modelle` (Stufe 'protokoll', Raum 'alle'); der gesamte Inhalt einer Stufe steht in
  `zusatz`, die wichtigsten Teile zusätzlich in eigenen Spalten.
- Das Endmodell je Raum ist die Zeile mit Stufe 'final' und `aktiv`.
- `vorhersagen`: je Start und Horizont ein Eintrag (lange Form).
- `bewertungen`: Kennzahlen je Raum, Zeitraum (Training oder Testtag), Situation, Auswahl
  und Horizont (berechnet in `bewertung.vorhersagetest.bewertungen_berechnen`). „Alle Räume
  zusammen“ steht nur im Bericht, weil jeder Raum ein eigenes Modell hat; die Oberfläche
  rechnet es bei Bedarf aus `vorhersagen`.
"""

from __future__ import annotations

import re

import pandas as pd
from sqlalchemy import Engine, text
from sqlalchemy.engine import Connection

from .. import db
from ..jsonwerte import als_json, json_sicher

Train = tuple[pd.Timestamp, pd.Timestamp]


# ---------------------------------------------------------------- Zwischenstände


def speichere_stufe(conn: Connection, lauf_id: int, raum: str, stufe: str, inhalt: dict,
                    train: Train) -> int:
    fit = inhalt.get("fit") or {}
    werte = fit.get("werte") or inhalt.get("werte") or {}
    struktur = fit.get("struktur") or inhalt.get("gewaehlt") or inhalt.get("struktur") or ""
    with conn.begin():
        return conn.execute(text(
            "INSERT INTO modelle (lauf_id, raum, stufe, struktur, werte, frei, sigma, "
            "korrelation, am_rand, ll, n_mess, kalibrierung, gemeinsam, zusatz, train_von, "
            "train_bis, code_version) VALUES (:l, :r, :s, :st, CAST(:w AS jsonb), "
            "CAST(:f AS jsonb), CAST(:si AS jsonb), CAST(:ko AS jsonb), CAST(:ar AS jsonb), "
            ":ll, :n, CAST(:ka AS jsonb), CAST(:ge AS jsonb), CAST(:z AS jsonb), :v, :b, :cv) "
            "RETURNING id"),
            {"l": lauf_id, "r": raum, "s": stufe, "st": struktur, "w": als_json(werte),
             "f": als_json(fit.get("frei")), "si": als_json(fit.get("sigma")),
             "ko": als_json(fit.get("korrelation")), "ar": als_json(fit.get("am_rand")),
             "ll": json_sicher(fit.get("ll")), "n": fit.get("n_mess"),
             "ka": als_json(inhalt.get("c")), "ge": als_json(inhalt.get("gemeinsam")),
             "z": als_json(inhalt), "v": train[0].to_pydatetime(),
             "b": train[1].to_pydatetime(), "cv": db.code_version()}).scalar_one()


def lade_stufen(eng: Engine, stufe: str, raeume: list[str], train: Train,
                lauf_id: int | None = None) -> dict[str, dict] | None:
    """Neueste Zwischenergebnisse einer Stufe für alle Räume (gleicher Trainingszeitraum);
    mit `lauf_id` nur aus diesem Lauf. `None`, wenn nicht für alle Räume vorhanden."""
    sql = ("SELECT DISTINCT ON (raum) raum, zusatz FROM modelle WHERE stufe = :s "
           "AND raum = ANY(:r) AND train_von = :v AND train_bis = :b"
           + (" AND lauf_id = :l" if lauf_id is not None else "")
           + " ORDER BY raum, erstellt DESC, id DESC")
    params = {"s": stufe, "r": raeume, "v": train[0].to_pydatetime(),
              "b": train[1].to_pydatetime(), "l": lauf_id}
    with eng.connect() as c:
        zeilen = c.execute(text(sql), params).all()
    erg = {z.raum: z.zusatz for z in zeilen}
    return erg if set(erg) == set(raeume) else None


def speichere_final(conn: Connection, lauf_id: int, raum: str, struktur: str, werte: dict,
                    kalibrierung: dict, zusatz: dict, train: Train) -> int:
    """Endmodell speichern und aktiv setzen (das bisherige wird inaktiv)."""
    with conn.begin():
        conn.execute(text("UPDATE modelle SET aktiv = false WHERE raum = :r "
                          "AND stufe = 'final' AND aktiv"), {"r": raum})
        return conn.execute(text(
            "INSERT INTO modelle (lauf_id, raum, stufe, struktur, werte, kalibrierung, zusatz, "
            "train_von, train_bis, code_version, aktiv) VALUES (:l, :r, 'final', :st, "
            "CAST(:w AS jsonb), CAST(:k AS jsonb), CAST(:z AS jsonb), :v, :b, :cv, true) "
            "RETURNING id"),
            {"l": lauf_id, "r": raum, "st": struktur, "w": als_json(werte),
             "k": als_json(kalibrierung), "z": als_json(zusatz), "v": train[0].to_pydatetime(),
             "b": train[1].to_pydatetime(), "cv": db.code_version()}).scalar_one()


def lade_final(eng: Engine, raum: str) -> dict | None:
    """Aktives Endmodell: id, struktur, werte, c (Kalibrierung), zusatz, train, erstellt."""
    with eng.connect() as c:
        z = c.execute(text(
            "SELECT id, struktur, werte, kalibrierung, zusatz, train_von, train_bis, erstellt "
            "FROM modelle WHERE raum = :r AND stufe = 'final' AND aktiv "
            "ORDER BY erstellt DESC LIMIT 1"), {"r": raum}).first()
    if z is None:
        return None
    return {"id": z.id, "struktur": z.struktur, "werte": z.werte, "c": z.kalibrierung,
            "zusatz": z.zusatz, "train": (pd.Timestamp(z.train_von), pd.Timestamp(z.train_bis)),
            "erstellt": z.erstellt}


def setze_kalibrierung(eng: Engine, modell_id: int, kalibrierung: dict) -> None:
    """Kalibrierfaktoren eines gespeicherten Modells ersetzen (ohne neu zu schätzen)."""
    with eng.begin() as conn:
        conn.execute(text("UPDATE modelle SET kalibrierung = CAST(:c AS jsonb) WHERE id = :i"),
                     {"c": als_json(kalibrierung), "i": modell_id})


def speichere_protokoll(conn: Connection, lauf_id: int, prot: dict, train: Train) -> int:
    return speichere_stufe(conn, lauf_id, "alle", "protokoll", prot, train)


def lade_protokoll(eng: Engine) -> dict | None:
    with eng.connect() as c:
        z = c.execute(text("SELECT zusatz FROM modelle WHERE stufe = 'protokoll' "
                           "ORDER BY erstellt DESC, id DESC LIMIT 1")).first()
    return None if z is None else z.zusatz


# ---------------------------------------------------------------- Vorhersagen, Bewertungen


def vorhersagen_lang(wide: pd.DataFrame, modell_id: int) -> pd.DataFrame:
    """Vorhersagetest (je Start eine Zeile, Horizonte als Spalten m30, m60 …) → lange Form."""
    horizonte = sorted(int(c[1:]) for c in wide.columns if re.fullmatch(r"m\d+", c))
    teile = []
    for h in horizonte:
        teile.append(pd.DataFrame({
            "modell_id": modell_id, "raum": wide["raum"].to_numpy(),
            "start": pd.to_datetime(wide["start"], utc=True).to_numpy(),
            "horizont": h, "auswahl": wide["auswahl"].to_numpy(),
            "wert": wide[f"m{h}"].to_numpy(), "intervall_halb": wide[f"hw{h}"].to_numpy(),
            "puls": wide["Puls"].to_numpy(), "morgens": wide["morgens"].to_numpy(),
            "nach_lueften": wide["nach Lüften"].to_numpy(),
            "aenderung": wide["Änderung"].to_numpy(), "blueprint": wide[f"bp{h}"].to_numpy(),
            "bleibt": wide["pers"].to_numpy(), "ist": wide[f"y{h}"].to_numpy(),
            "soll": wide["soll"].to_numpy(),
        }))
    out = pd.concat(teile, ignore_index=True)
    out["start"] = pd.to_datetime(out["start"], utc=True)
    return out


def schreibe_vorhersagen(conn: Connection, modell_id: int, raum: str, wide: pd.DataFrame) -> int:
    """Vorhersagen eines Modells ersetzen (löschen + COPY) in einer Transaktion."""
    lang = vorhersagen_lang(wide, modell_id)
    with conn.begin():
        conn.execute(text("DELETE FROM vorhersagen WHERE modell_id = :m AND raum = :r"),
                     {"m": modell_id, "r": raum})
        return db.kopiere(conn, "vorhersagen", lang)


def schreibe_bewertungen(conn: Connection, modell_id: int, df: pd.DataFrame) -> int:
    with conn.begin():
        conn.execute(text("DELETE FROM bewertungen WHERE modell_id = :m"), {"m": modell_id})
        return db.kopiere(conn, "bewertungen", df)

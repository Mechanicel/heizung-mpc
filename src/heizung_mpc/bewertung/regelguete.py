"""Regelgüte: Wie gut erreicht und hält ein Regler das Soll? (PLAN.md, „Zielkennzahl“, Stufe 2)

Gerechnet wird nur aus dem Minutenraster eines Raums: Fühler, Soll, Ventil, „heizt“ und die
Markierungen der Aufbereitung. Für den heutigen Regler kommt es aus dem Verlauf (das ist die
Vergleichsbasis); ein simulierter oder im Schatten laufender Regler lässt sich später mit
denselben Funktionen bewerten.

Regelziel: Ab der Minute, in der ein höheres Soll gilt, wird geheizt. Der Raum soll so schnell
wie möglich aufs Soll kommen, nicht darüber hinausschießen und dort bleiben, ohne zu pendeln –
mit einer Ventilöffnung für eine berechnete Dauer statt vieler Nachstell-Schritte, nie mit
weniger als 10 % Öffnung und mit möglichst wenigen Bewegungen des Ventilmotors.

Begriffe:
- **am Soll:** Die Fühlermeldung ist die Stufe des Solls (bei ganzen Soll-Graden und dem
  0,2-K-Raster des Fühlers: genau das Soll). Darüber: **Überschwingen**, darunter: **zu kalt**.
- **Aufheizvorgang:** Das Soll steigt um mindestens 0,5 K und der Raum liegt darunter. Die
  Rückkehr aus „Thermostat aus“ (Fenster) zählt nicht, das ist kein Zeitplan.
- **Anheizzeit:** vom Soll-Sprung bis zur ersten Meldung am Soll (oder darüber).
- **Haltezeit:** je Abschnitt mit gleichem Soll die Zeit ab der ersten Meldung am Soll. Minuten
  mit offenem Fenster, vermutetem Lüften und die halbe Stunde danach zählen nicht mit.
- **Überschwingen vom eigenen Heizen:** über dem Soll, und der Heizkörper war in der letzten
  Stunde offen. Sonst kommt die Wärme von außen (Sonne, Kochen, Steigleitung, Nachbarn).
- **Pendeln:** Wechsel zwischen „zu kalt“ und „Überschwingen“ innerhalb der Haltezeit.
- **Wirksame Ventilstellung:** die Öffnung, solange das Thermostat heizt, sonst 0. Jede
  Änderung ist eine **Bewegung** des Motors: öffnen, nachstellen (offen → anders offen),
  schließen. Eine **Heizphase** reicht vom Öffnen bis zum Schließen; ideal sind 2 Bewegungen.

Das Raster hat eine Minute: Mehrere Bewegungen in derselben Minute zählen als eine.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .. import db
from ..konfig import TZ, daten_ordner
from ..modell.raumdaten import minuten

# Der Haltepuls des heutigen Reglers läuft seit dem 05.12.2026 17:42; davor regelte er anders
AB_STANDARD = pd.Timestamp("2026-12-05 18:00", tz=TZ)


@dataclass(frozen=True)
class Regel:
    """Festlegungen der Auswertung (Standard: wie in PLAN.md festgelegt)."""

    toleranz: float = 0.1  # halbe Fühlerstufe: „am Soll“ = die dem Soll nächste Stufe
    sprung_min: float = 0.5  # ab so viel Kelvin nach oben beginnt ein Aufheizvorgang
    nachlauf_min: int = 120  # so lange nach dem Erreichen zählt die Spitze zum Aufheizen
    nachwirkung_min: int = 60  # so lange nach dem Schließen gilt Wärme als „eigenes Heizen“
    mindest_oeffnung: float = 10.0  # darunter soll das Ventil nie öffnen (in %)


STANDARD = Regel()
RUNDUNG = 1e-6  # K: 19,6 − 19,5 ist für den Rechner etwas mehr als 0,1


def zustand(fuehler, soll, regel: Regel = STANDARD) -> np.ndarray:
    """Die eine Definition von „am Soll“: 0, wenn der Fühler höchstens `toleranz` neben dem Soll
    liegt (er meldet die dem Soll nächste Stufe), +1 darüber, −1 darunter, NaN ohne Wert. Sie
    gilt für die Kennzahlen hier und für die Wörter der Oberfläche („passt“, „0,2 K über Soll“)."""
    d = np.asarray(fuehler, dtype=float) - np.asarray(soll, dtype=float)
    with np.errstate(invalid="ignore"):
        return np.where(np.isnan(d), np.nan,
                        np.where(np.abs(d) <= regel.toleranz + RUNDUNG, 0.0, np.sign(d)))


def _bool(df: pd.DataFrame, name: str) -> np.ndarray:
    if name not in df:
        return np.zeros(len(df), dtype=bool)
    return df[name].fillna(False).to_numpy(dtype=bool)


def stellung(df: pd.DataFrame) -> np.ndarray:
    """Wirksame Ventilstellung je Minute in Prozent: die Öffnung, solange das Thermostat
    heizt, sonst 0. NaN, wo unbekannt ist, ob geheizt wird, oder die Öffnung beim Heizen fehlt
    (eine Lücke ist keine geschlossene Stellung)."""
    ventil = df["ventil"].to_numpy(dtype=float)
    heizt = df["heizt"]
    u = np.where(heizt.fillna(False).to_numpy(dtype=bool), ventil, 0.0)
    u[heizt.isna().to_numpy()] = np.nan
    if "offen_anteil" in df and "offen_ventil" in df:
        # mit Öffnungsanteil: Auch ein Puls innerhalb einer Minute zählt, mit der Öffnung der
        # offenen Zeit (der Zustand zum Minutenbeginn zeigt ihn nicht)
        anteil = df["offen_anteil"].to_numpy(dtype=float)
        offen = df["offen_ventil"].to_numpy(dtype=float)
        genau = ~np.isnan(anteil) & ~np.isnan(offen)
        u = np.where(genau, np.where(anteil > 0, offen, 0.0), u)
    return u


def _abschnitte(soll: np.ndarray, aus: np.ndarray) -> np.ndarray:
    """Nummer des Abschnitts je Minute; ein neuer beginnt, wenn sich das Soll ändert, das
    Thermostat aus- oder angeht oder das Soll fehlt."""
    wert = np.where(aus | np.isnan(soll), np.nan, soll)
    gleich = (wert[1:] == wert[:-1]) | (np.isnan(wert[1:]) & np.isnan(wert[:-1]))
    return np.cumsum(np.r_[True, ~gleich]) - 1


def _grenzen(nummer: np.ndarray) -> list[tuple[int, int]]:
    start = np.flatnonzero(np.r_[True, nummer[1:] != nummer[:-1]])
    return list(zip(start, np.r_[start[1:], len(nummer)], strict=True))


def _felder(df: pd.DataFrame) -> dict[str, np.ndarray]:
    fuehler = df["fuehler"].to_numpy(dtype=float)
    soll = df["soll"].to_numpy(dtype=float)
    aus = _bool(df, "thermostat_aus")
    lebt = _bool(df, "fuehler_lebt") if "fuehler_lebt" in df else np.ones(len(df), dtype=bool)
    return {
        "fuehler": fuehler, "soll": soll, "aus": aus, "u": stellung(df),
        "abschnitt": _abschnitte(soll, aus),
        # hier kann der Regler nichts dafür: Fenster offen, Lüften vermutet, halbe Stunde danach
        "gestoert": (_bool(df, "fenster_offen") | _bool(df, "lueften_vermutet")
                     | _bool(df, "nach_lueften")),
        "gueltig": (~np.isnan(fuehler) & ~np.isnan(soll) & ~aus & lebt
                    & ~_bool(df, "ausschluss")),
        "pause": _bool(df, "hausheizung_pause_annahme"),
    }


def _bewegungen(u: np.ndarray) -> dict[str, np.ndarray]:
    """Je Minute: Hat sich die wirksame Stellung gegenüber der Minute davor geändert, und wie?
    Über eine Lücke hinweg wird nichts gezählt."""
    vor, nach = u[:-1], u[1:]
    bekannt = ~np.isnan(vor) & ~np.isnan(nach)
    anders = np.zeros(len(u), dtype=bool)
    anders[1:] = bekannt & (np.abs(np.nan_to_num(nach) - np.nan_to_num(vor)) >= 0.5)
    war_offen = np.r_[False, np.nan_to_num(vor) > 0]
    ist_offen = np.nan_to_num(u) > 0
    return {"bewegung": anders, "oeffnen": anders & ~war_offen & ist_offen,
            "nachstellen": anders & war_offen & ist_offen,
            "schliessen": anders & war_offen & ~ist_offen}


def aufheizen(df: pd.DataFrame, regel: Regel = STANDARD) -> pd.DataFrame:
    """Je Aufheizvorgang eine Zeile: Beginn, Soll, Rückstand, Anheizzeit, Spitze über dem Soll,
    Bewegungen des Ventils bis zum Erreichen und ob der Vorgang gestört war (Lüften)."""
    x = _felder(df)
    f, s, u = x["fuehler"], x["soll"], x["u"]
    bew = _bewegungen(u)
    zeilen = []
    for i0, i1 in _grenzen(x["abschnitt"]):
        if i0 == 0 or np.isnan(s[i0]) or x["aus"][i0]:
            continue
        if x["aus"][i0 - 1] or np.isnan(s[i0 - 1]):  # Rückkehr aus „aus“ oder aus einer Lücke
            continue
        if s[i0] - s[i0 - 1] < regel.sprung_min:
            continue
        if np.isnan(f[i0]) or f[i0] >= s[i0] - regel.toleranz - RUNDUNG:  # liegt schon am Soll
            continue
        da = np.flatnonzero(f[i0:i1] >= s[i0] - regel.toleranz - RUNDUNG)
        erreicht = len(da) > 0
        r = i0 + int(da[0]) if erreicht else i1
        offen = np.flatnonzero(np.nan_to_num(u[i0:r]) > 0)
        spitze = np.nan
        if erreicht:
            bis = min(r + regel.nachlauf_min, i1)
            spitze = max(float(np.nanmax(f[r:bis]) - s[i0]), 0.0)
        zeilen.append({
            "beginn": df.index[i0], "soll": s[i0], "sprung": s[i0] - s[i0 - 1],
            "rueckstand": s[i0] - f[i0], "erreicht": erreicht,
            "anheizzeit_min": float(r - i0) if erreicht else np.nan,
            "abschnitt_min": int(i1 - i0),
            "verzug_min": float(offen[0]) if len(offen) else np.nan,  # bis das Ventil öffnet
            "spitze_ueber_soll": spitze,
            "bewegungen": int(bew["bewegung"][i0:r + 1].sum()),
            "nachstellen": int(bew["nachstellen"][i0:r + 1].sum()),
            "gestoert": bool(x["gestoert"][i0:r].any() or np.isnan(f[i0:r]).any()
                             or not x["gueltig"][i0:r].all()),
        })
    spalten = ["beginn", "soll", "sprung", "rueckstand", "erreicht", "anheizzeit_min",
               "abschnitt_min", "verzug_min", "spitze_ueber_soll", "bewegungen", "nachstellen",
               "gestoert"]
    return pd.DataFrame(zeilen, columns=spalten)


def je_minute(df: pd.DataFrame, regel: Regel = STANDARD) -> pd.DataFrame:
    """Je Minute: gehört sie zur Haltezeit, in welchem Zustand ist der Raum (−1 zu kalt,
    0 am Soll, +1 Überschwingen), kommt die Wärme vom eigenen Heizen, und was tat das Ventil."""
    x = _felder(df)
    f, s, u = x["fuehler"], x["soll"], x["u"]
    n = len(df)
    ok = x["gueltig"]
    lage = np.where(ok, zustand(f, s, regel), np.nan)
    halten = np.zeros(n, dtype=bool)
    for i0, i1 in _grenzen(x["abschnitt"]):
        da = np.flatnonzero(lage[i0:i1] == 0)
        if len(da):
            halten[i0 + da[0]:i1] = True
    halten &= ok & ~x["gestoert"]
    # Minuten seit dem letzten Heizen (unbekannte Stellung zählt wie „nicht geheizt“)
    seit = np.full(n, np.inf)
    letzte = -np.inf
    offen = np.nan_to_num(u) > 0
    for i in range(n):
        if offen[i]:
            letzte = i
        seit[i] = i - letzte
    bew = _bewegungen(u)
    return pd.DataFrame({
        "halten": halten, "zustand": lage, "eigen": seit <= regel.nachwirkung_min,
        "pause": x["pause"], "kochen": _bool(df, "kochen"), "abschnitt": x["abschnitt"],
        "fuehler": f, "stellung": u, **bew}, index=df.index)


def _pendeln(m: pd.DataFrame) -> tuple[int, int]:
    """(Wechsel zwischen „zu kalt“ und „Überschwingen“, Wechsel der Fühlerstufe) in der
    Haltezeit; über Abschnittsgrenzen hinweg wird nicht gezählt."""
    wechsel = stufen = 0
    for _, g in m[m["halten"]].groupby("abschnitt"):
        z = g["zustand"].to_numpy()
        z = z[z != 0]
        wechsel += int((z[1:] != z[:-1]).sum())
        w = g["fuehler"].to_numpy()
        stufen += int((np.abs(w[1:] - w[:-1]) > 1e-9).sum())
    return wechsel, stufen


def _heizphasen(m: pd.DataFrame, regel: Regel) -> pd.DataFrame:
    """Je Heizphase (öffnen bis schließen): Dauer, Bewegungen, kleinste und größte Öffnung."""
    u = np.nan_to_num(m["stellung"].to_numpy())
    offen = u > 0
    start = np.flatnonzero(offen & ~np.r_[False, offen[:-1]])
    ende = np.flatnonzero(offen & ~np.r_[offen[1:], False]) + 1
    zeilen = []
    for a, e in zip(start, ende, strict=True):
        nach = int(m["nachstellen"].to_numpy()[a:e].sum())
        zeilen.append({"beginn": m.index[a], "dauer_min": int(e - a), "nachstellen": nach,
                       "bewegungen": 2 + nach, "kleinste": float(u[a:e].min()),
                       "groesste": float(u[a:e].max()),
                       "unter_mindest": bool(u[a:e].min() < regel.mindest_oeffnung)})
    return pd.DataFrame(zeilen, columns=["beginn", "dauer_min", "nachstellen", "bewegungen",
                                         "kleinste", "groesste", "unter_mindest"])


def _anteile(m: pd.DataFrame) -> dict[str, float]:
    h = m[m["halten"]]
    n = max(len(h), 1)
    kalt, ueber = h["zustand"] < 0, h["zustand"] > 0
    return {
        "halte_min": float(len(h)),
        "am_soll": float((h["zustand"] == 0).sum()) / n,
        "zu_kalt": float(kalt.sum()) / n,
        "zu_kalt_pause": float((kalt & h["pause"]).sum()) / n,  # Hausheizung aus: nicht regelbar
        "ueber": float(ueber.sum()) / n,
        "ueber_eigen": float((ueber & h["eigen"]).sum()) / n,
        "ueber_fremd": float((ueber & ~h["eigen"]).sum()) / n,
    }


def kennzahlen(df: pd.DataFrame, regel: Regel = STANDARD) -> dict:
    """Alle Kennzahlen eines Raums über den Zeitraum von `df`."""
    m = je_minute(df, regel)
    a = aufheizen(df, regel)
    sauber = a[~a["gestoert"].astype(bool)]
    fertig = sauber[sauber["erreicht"].astype(bool)]
    phasen = _heizphasen(m, regel)
    tage = max(len(df) / 1440.0, 1e-9)
    wechsel, stufen = _pendeln(m)
    erg = _anteile(m)
    stunden = max(erg["halte_min"] / 60.0, 1e-9)
    rate = fertig["rueckstand"] / (fertig["anheizzeit_min"].clip(lower=1.0) / 60.0)
    erg |= {
        "tage": tage,
        "aufheizen": len(a), "aufheizen_gestoert": int(a["gestoert"].astype(bool).sum()),
        "aufheizen_nicht_erreicht": int((~sauber["erreicht"].astype(bool)).sum()),
        "anheizzeit_median": float(fertig["anheizzeit_min"].median()) if len(fertig) else np.nan,
        "anheizrate_median": float(rate.median()) if len(fertig) else np.nan,  # K je Stunde
        "verzug_median": float(sauber["verzug_min"].median()) if len(sauber) else np.nan,
        "spitze_median": float(fertig["spitze_ueber_soll"].median()) if len(fertig) else np.nan,
        "spitze_max": float(fertig["spitze_ueber_soll"].max()) if len(fertig) else np.nan,
        "aufheizen_mit_ueberschwingen": int(
            (fertig["spitze_ueber_soll"] > regel.toleranz + RUNDUNG).sum()),
        "aufheizen_sauber": len(fertig),
        "pendeln_je_h": wechsel / stunden, "stufen_je_h": stufen / stunden,
        "bewegungen_je_tag": float(m["bewegung"].sum()) / tage,
        "nachstellen_je_tag": float(m["nachstellen"].sum()) / tage,
        "heizphasen_je_tag": len(phasen) / tage,
        "bewegungen_je_heizphase": (float(phasen["bewegungen"].mean()) if len(phasen)
                                    else np.nan),
        "heizphasen_ohne_nachstellen": (float((phasen["nachstellen"] == 0).mean())
                                        if len(phasen) else np.nan),
        "heizphasen_unter_mindest": (float(phasen["unter_mindest"].mean()) if len(phasen)
                                     else np.nan),
        "heizdauer_median": float(phasen["dauer_min"].median()) if len(phasen) else np.nan,
    }
    return erg


def je_tag(df: pd.DataFrame, regel: Regel = STANDARD) -> pd.DataFrame:
    """Dieselben Anteile und Zählungen je Kalendertag (für den späteren gepaarten Vergleich)."""
    m = je_minute(df, regel)
    zeilen = []
    for tag, g in m.groupby(m.index.normalize()):
        zeilen.append({"tag": tag, **_anteile(g), "bewegungen": int(g["bewegung"].sum()),
                       "nachstellen": int(g["nachstellen"].sum()),
                       "heizphasen": int(g["oeffnen"].sum()), "minuten": len(g)})
    return pd.DataFrame(zeilen).set_index("tag") if zeilen else pd.DataFrame()


def nach_regler(df: pd.DataFrame, regel: Regel = STANDARD) -> dict[str, dict]:
    """Kennzahlen getrennt danach, wer gesteuert hat („Modell“: Schalter „Modell steuert“ an,
    sonst „Blueprint“). Leer, wenn das Modell im Zeitraum nie gesteuert hat. Haltezeit und
    Stufenwechsel zählen nur innerhalb zusammenhängender Zeiten desselben Reglers."""
    if "modell_steuert" not in df.columns:
        return {}
    modell = df["modell_steuert"].fillna(False).to_numpy(dtype=bool)
    if not modell.any():
        return {}
    m = je_minute(df, regel)
    # beim Wechsel des Reglers beginnt ein neuer Abschnitt (kein Zählen über den Wechsel)
    wechsel_nr = np.r_[0, np.cumsum(modell[1:] != modell[:-1])]
    m["abschnitt"] = m["abschnitt"].to_numpy() * 100000 + wechsel_nr
    erg = {}
    for name, maske in (("Modell", modell), ("Blueprint", ~modell)):
        g = m[maske]
        if g.empty:
            continue
        a = _anteile(g)
        tage = len(g) / 1440.0
        stunden = max(a["halte_min"] / 60.0, 1e-9)
        pendeln, stufen = _pendeln(g)
        ueber = g["fuehler"].to_numpy() - df["soll"].to_numpy(dtype=float)[maske]
        eigen = g["halten"].to_numpy() & g["eigen"].to_numpy()
        erg[name] = a | {
            "tage": tage, "bewegungen_je_tag": float(g["bewegung"].sum()) / tage,
            "heizphasen_je_tag": float(g["oeffnen"].sum()) / tage,
            "nachstellen_je_tag": float(g["nachstellen"].sum()) / tage,
            "pendeln_je_h": pendeln / stunden, "stufen_je_h": stufen / stunden,
            "ueber_max_eigen": (float(np.nanmax(ueber[eigen])) if eigen.any()
                                and np.isfinite(ueber[eigen]).any() else np.nan)}
    return erg


def nach_regler_je_tag(df: pd.DataFrame, regel: Regel = STANDARD) -> pd.DataFrame:
    """Dasselbe je Kalendertag, ab dem ersten Tag, an dem das Modell gesteuert hat: eine Zeile
    je Tag und Regler."""
    if "modell_steuert" not in df.columns or not df["modell_steuert"].fillna(False).any():
        return pd.DataFrame()
    erster = df.index[df["modell_steuert"].fillna(False).to_numpy(dtype=bool)][0].normalize()
    zeilen = []
    for tag, g in df[df.index >= erster].groupby(df[df.index >= erster].index.normalize()):
        for name, k in nach_regler(g, regel).items():
            zeilen.append({"tag": tag, "regler": name, **k})
        if not g["modell_steuert"].fillna(False).any():
            k = kennzahlen_kurz(g, regel)
            zeilen.append({"tag": tag, "regler": "Blueprint", **k})
    return pd.DataFrame(zeilen)


def kennzahlen_kurz(df: pd.DataFrame, regel: Regel = STANDARD) -> dict:
    """Die Kennzahlen von `nach_regler` für einen Zeitraum mit nur einem Regler."""
    m = je_minute(df, regel)
    a = _anteile(m)
    tage = len(m) / 1440.0
    stunden = max(a["halte_min"] / 60.0, 1e-9)
    pendeln, stufen = _pendeln(m)
    return a | {"tage": tage, "bewegungen_je_tag": float(m["bewegung"].sum()) / tage,
                "heizphasen_je_tag": float(m["oeffnen"].sum()) / tage,
                "nachstellen_je_tag": float(m["nachstellen"].sum()) / tage,
                "pendeln_je_h": pendeln / stunden, "stufen_je_h": stufen / stunden,
                "ueber_max_eigen": np.nan}


# ---------------------------------------------------------------- Bericht


def _zahl(v: float, stellen: int = 0, einheit: str = "") -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return f"{v:.{stellen}f}".replace(".", ",") + einheit


def _prozent(v: float) -> str:
    return _zahl(100.0 * v, 0, " %")


def _tabelle(kopf: list[str], zeilen: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(kopf) + " |", "|" + "---|" * len(kopf),
            *("| " + " | ".join(z) + " |" for z in zeilen), ""]


REGLER_KOPF = ["Regler", "Zeit", "Haltezeit", "am Soll", "zu kalt", "davon in der Pause",
               "Überschwingen eigen", "höchster Wert über Soll (eigen)", "Überschwingen fremd",
               "Stufenwechsel je h", "Bewegungen je Tag", "Heizphasen je Tag",
               "Nachstellen je Tag"]


def _regler_zeile(erste: str, k) -> list[str]:
    wert = k.get if isinstance(k, dict) else lambda n: getattr(k, n)
    return [erste, _zahl(wert("tage") * 24, 1, " h"), _zahl(wert("halte_min") / 60, 1, " h"),
            _prozent(wert("am_soll")), _prozent(wert("zu_kalt")),
            _prozent(wert("zu_kalt_pause")), _prozent(wert("ueber_eigen")),
            _zahl(wert("ueber_max_eigen"), 1, " K"), _prozent(wert("ueber_fremd")),
            _zahl(wert("stufen_je_h"), 2), _zahl(wert("bewegungen_je_tag"), 0),
            _zahl(wert("heizphasen_je_tag"), 0), _zahl(wert("nachstellen_je_tag"), 0)]


def modellwechsel(eng, von: pd.Timestamp) -> dict[str, list[tuple]]:
    """Mit welchem Modell der Regler geplant hat: je Raum (Zeit, altes Modell, neues Modell)
    aus dem Protokoll des Reglers; leer, wenn es das Protokoll nicht gibt."""
    from sqlalchemy import text

    from ..konfig import TZ

    try:
        with eng.connect() as c:
            zeilen = c.execute(text(
                "SELECT raum, ts, daten FROM regler_protokoll WHERE art = 'modell' "
                "AND ts >= :t ORDER BY ts"), {"t": von.tz_convert("UTC")}).all()
    except Exception:  # noqa: BLE001 – Datenbank ohne die Tabelle
        return {}
    erg: dict[str, list[tuple]] = {}
    for z in zeilen:
        erg.setdefault(z.raum, []).append((pd.Timestamp(z.ts).tz_convert(TZ),
                                           z.daten.get("alt"), z.daten.get("neu")))
    return erg


def regler_abschnitt(regler: dict[str, dict[str, dict]],
                     regler_tage: dict[str, pd.DataFrame],
                     wechsel: dict[str, list[tuple]] | None = None) -> list[str]:
    """Abschnitt „Modell-Regler neben Blueprint“ des Berichts (leer, solange das Modell nie
    gesteuert hat)."""
    if not any(regler.values()):
        return []
    t = ["## Modell-Regler neben Blueprint", "",
         ("Dieselben Kennzahlen getrennt danach, wer gesteuert hat: „Modell“ sind die Minuten "
          "mit eingeschaltetem Schalter „Modell steuert“, „Blueprint“ alle übrigen des "
          "Zeitraums. Anteile beziehen sich auf die Haltezeit des jeweiligen Reglers; "
          "Bewegungen und Heizphasen sind auf einen Tag (24 h) seiner Zeit hochgerechnet. Bei "
          "wenigen Stunden sind die Zahlen noch nicht belastbar."), ""]
    for r, k in regler.items():
        if not k:
            continue
        t += [f"### {r}", ""]
        liste = (wechsel or {}).get(r) or []
        if liste:
            t += ["Modell des Reglers: " + "; ".join(
                f"{zeit:%d.%m. %H:%M} " + (f"#{alt} → #{neu}" if alt is not None
                                           else f"#{neu} (Start des Dienstes)")
                for zeit, alt, neu in liste) + ".", ""]
        t += _tabelle(REGLER_KOPF, [_regler_zeile(name, werte) for name, werte in k.items()])
        d = regler_tage.get(r)
        if d is not None and len(d):
            t += _tabelle(["Tag", *REGLER_KOPF],
                          [[f"{z.tag:%d.%m.}", *_regler_zeile(z.regler, z)]
                           for z in d.itertuples()])
    return t


def bericht(kenn: dict[str, dict], vorgaenge: dict[str, pd.DataFrame],
            tage: dict[str, pd.DataFrame], von: pd.Timestamp, bis: pd.Timestamp,
            regel: Regel = STANDARD, regler: dict[str, dict[str, dict]] | None = None,
            regler_tage: dict[str, pd.DataFrame] | None = None,
            wechsel: dict[str, list[tuple]] | None = None) -> str:
    """Bericht in Markdown: eine Tabelle je Kennzahlgruppe, Räume als Zeilen."""
    raeume = list(kenn)
    t = ["# Regelgüte des heutigen Reglers (Vergleichsbasis)", "", db.stand_zeile(), "",
         (f"Zeitraum: {von:%d.%m.%Y %H:%M} bis {bis:%d.%m.%Y %H:%M} "
          f"({_zahl((bis - von).total_seconds() / 86400, 1)} Tage). Begriffe und Regelziel: "
          "`bewertung/regelguete.py` und PLAN.md („Zielkennzahl“)."), "",
         *regler_abschnitt(regler or {}, regler_tage or {}, wechsel),
         "## Aufheizen", "",
         ("Vom Soll-Sprung nach oben bis zur ersten Meldung am Soll. Gestörte Vorgänge "
          "(Lüften, Lücken) stehen nur in der Zahl; die übrigen Spalten zählen die "
          "ungestörten."), ""]
    t += _tabelle(
        ["Raum", "Vorgänge", "gestört", "nicht erreicht", "Anheizzeit (Median)",
         "Rate (Median)", "Verzug bis Ventil offen", "Spitze über Soll (Median / größte)",
         "mit Überschwingen"],
        [[r, str(k["aufheizen"]), str(k["aufheizen_gestoert"]),
          str(k["aufheizen_nicht_erreicht"]), _zahl(k["anheizzeit_median"], 0, " min"),
          _zahl(k["anheizrate_median"], 2, " K/h"), _zahl(k["verzug_median"], 0, " min"),
          f"{_zahl(k['spitze_median'], 1)} / {_zahl(k['spitze_max'], 1, ' K')}",
          f"{k['aufheizen_mit_ueberschwingen']} von {k['aufheizen_sauber']}"]
         for r, k in kenn.items()])
    t += ["## Halten", "",
          ("Anteile an der Haltezeit (ab der ersten Meldung am Soll je Soll-Abschnitt, ohne "
           "Lüften). „In der Pause“: Die Hausheizung liefert nach der Annahme kein warmes "
           "Wasser, der Regler kann nicht heizen. „Eigen“: Der Heizkörper war in den letzten "
           f"{regel.nachwirkung_min} min offen."), ""]
    t += _tabelle(
        ["Raum", "Haltezeit", "am Soll", "zu kalt", "davon in der Pause", "Überschwingen",
         "davon eigen", "davon fremd", "Pendeln je h", "Stufenwechsel je h"],
        [[r, _zahl(k["halte_min"] / 60, 1, " h"), _prozent(k["am_soll"]), _prozent(k["zu_kalt"]),
          _prozent(k["zu_kalt_pause"]), _prozent(k["ueber"]), _prozent(k["ueber_eigen"]),
          _prozent(k["ueber_fremd"]), _zahl(k["pendeln_je_h"], 2), _zahl(k["stufen_je_h"], 2)]
         for r, k in kenn.items()])
    t += ["## Ventil", "",
          ("Bewegungen der wirksamen Stellung (öffnen, nachstellen, schließen). Ideal wären "
           f"zwei je Heizphase und keine Öffnung unter {_zahl(regel.mindest_oeffnung)} %."),
          ""]
    t += _tabelle(
        ["Raum", "Bewegungen je Tag", "Heizphasen je Tag", "Nachstellen je Tag",
         "Bewegungen je Heizphase", "Heizphasen ohne Nachstellen",
         f"Heizphasen unter {_zahl(regel.mindest_oeffnung)} %", "Dauer (Median)"],
        [[r, _zahl(k["bewegungen_je_tag"], 0), _zahl(k["heizphasen_je_tag"], 0),
          _zahl(k["nachstellen_je_tag"], 0), _zahl(k["bewegungen_je_heizphase"], 1),
          _prozent(k["heizphasen_ohne_nachstellen"]), _prozent(k["heizphasen_unter_mindest"]),
          _zahl(k["heizdauer_median"], 0, " min")] for r, k in kenn.items()])
    t += ["## Aufheizvorgänge im Einzelnen", ""]
    for r in raeume:
        a = vorgaenge[r]
        if a.empty:
            continue
        t += [f"### {r}", ""]
        t += _tabelle(
            ["Beginn", "Soll", "Rückstand", "Anheizzeit", "Verzug", "Spitze über Soll",
             "Bewegungen", "davon Nachstellen", "gestört"],
            [[f"{z.beginn:%d.%m. %H:%M}", _zahl(z.soll, 0), _zahl(z.rueckstand, 1, " K"),
              _zahl(z.anheizzeit_min, 0, " min") if z.erreicht else "nicht erreicht",
              _zahl(z.verzug_min, 0, " min"), _zahl(z.spitze_ueber_soll, 1, " K"),
              str(z.bewegungen), str(z.nachstellen), "ja" if z.gestoert else ""]
             for z in a.itertuples()])
    t += ["## Je Tag", ""]
    for r in raeume:
        d = tage[r]
        if d.empty:
            continue
        t += [f"### {r}", ""]
        t += _tabelle(
            ["Tag", "Haltezeit", "am Soll", "zu kalt", "Überschwingen eigen",
             "Überschwingen fremd", "Bewegungen", "Heizphasen", "Nachstellen"],
            [[f"{tag:%d.%m.}", _zahl(z.halte_min / 60, 1, " h"), _prozent(z.am_soll),
              _prozent(z.zu_kalt), _prozent(z.ueber_eigen), _prozent(z.ueber_fremd),
              str(z.bewegungen), str(z.heizphasen), str(z.nachstellen)]
             for tag, z in zip(d.index, d.itertuples(), strict=True)])
    return "\n".join(t)


def lauf(eng, raeume: list[str], von: pd.Timestamp | None = None,
         bis: pd.Timestamp | None = None, ausgabe=print) -> Path:
    """Kennzahlen aller Räume rechnen und den Bericht schreiben (liest nur)."""
    von = AB_STANDARD if von is None else von
    kenn, vorgaenge, tage = {}, {}, {}
    regler, regler_tage = {}, {}
    ende = von
    for r in raeume:
        df = minuten(r, eng)
        if df is None:
            ausgabe(f"  {r}: keine Daten")
            continue
        df = df[(df.index >= von) & ((df.index < bis) if bis is not None else True)]
        if df.empty:
            ausgabe(f"  {r}: keine Daten im Zeitraum")
            continue
        kenn[r], vorgaenge[r], tage[r] = kennzahlen(df), aufheizen(df), je_tag(df)
        regler[r], regler_tage[r] = nach_regler(df), nach_regler_je_tag(df)
        for name, k in regler[r].items():
            ausgabe(f"  {r} {name}: {_zahl(k['tage'] * 24, 1)} h, am Soll "
                    f"{_prozent(k['am_soll'])}, Überschwingen eigen {_prozent(k['ueber_eigen'])}, "
                    f"{_zahl(k['bewegungen_je_tag'], 0)} Bewegungen je Tag")
        ende = max(ende, df.index[-1] + pd.Timedelta(minutes=1))
        k = kenn[r]
        ausgabe(f"  {r}: am Soll {_prozent(k['am_soll'])}, Überschwingen eigen "
                f"{_prozent(k['ueber_eigen'])}, {_zahl(k['bewegungen_je_tag'], 0)} Bewegungen "
                f"je Tag, {_zahl(k['bewegungen_je_heizphase'], 1)} je Heizphase")
    ziel = daten_ordner() / "regelguete" / "bericht_regelguete.md"
    ziel.parent.mkdir(parents=True, exist_ok=True)
    ziel.write_text(bericht(kenn, vorgaenge, tage, von, ende, regler=regler,
                            regler_tage=regler_tage, wechsel=modellwechsel(eng, von)),
                    encoding="utf-8")
    return ziel

"""Eigene Pulse: Trifft der Regler mit seinen Pulsen, was er vorhergesagt hat?

Unter der direkten Steuerung (PLAN.md) setzt das Modell klar abgegrenzte Pulse: eine Öffnung
für eine Dauer in Sekunden, dann zu. Zu jedem ausgelösten Puls hält das Protokoll des Reglers
fest, was er erwartet hat (geschätzte Temperatur, vorhergesagte Spitze, Minuten bis dahin,
obere Grenze, Verlauf). Hier steht das neben den Meldungen des Fühlers.

- **Fenster:** von der Minute des Pulsbeginns bis zum nächsten Puls des Raums, höchstens
  `FENSTER_MAX_MIN` Minuten und bis zum Datenende.
- **Gemessene Spitze:** höchste Fühlermeldung im Fenster; **Zeit bis zur Spitze:** erste
  Minute dieser Stufe. **Anstieg:** Spitze minus letzte Meldung vor dem Puls (vorhergesagt:
  Spitze minus geschätzte Temperatur beim Start).
- **Fehler der Spitze:** vorhergesagte minus gemessene Spitze. Negativ heißt: Der Raum wurde
  wärmer als vorhergesagt, der Regler hat zu niedrig gezielt. Der Fühler meldet in
  0,2-K-Stufen, die wahre Spitze liegt bis zu 0,1 K neben der Meldung. Deshalb zusätzlich
  **in Stufen**: die vorhergesagte Spitze auf das Raster gelegt minus die Meldung.
- **Gewertet** wird ein Puls, wenn sein Fenster bis zur vorhergesagten Spitze reicht, im
  Fenster nicht gelüftet oder gekocht wurde und kein Ausschluss gilt. Die übrigen stehen mit
  Grund in der Liste.
- **Folgepuls:** Der vorige Puls des Raums endete höchstens `FOLGE_MIN` Minuten vor dem
  Beginn – seine Wärme kommt noch an und überlagert sich.
- **Verlauf je Tag:** Die Haltepulse stehen zusätzlich je Tag, einzeln gegen Folgepuls –
  daran zeigt sich, ob ein Fehler bei Folgepulsen noch besteht, wenn das Modell weiter
  gelernt hat. (Eine Folgepuls-Sperre galt nur am 10.12. von 20:06 bis 20:27 Uhr; sie ist
  abgeschaltet, PLAN.md.)
- **Vorher und nachher (Rezept):** Seit dem 11.12.2026 bleibt im Wohnzimmer der Exponent γ
  der Ventilkennlinie im Nachtraining, wie die Schätzung ihn findet (Entscheidung des Nutzers,
  PLAN.md „Folgepulse im Wohnzimmer“). Ob das Modell eines Pulses so trainiert wurde, steht
  im Modell selbst; die Pulse stehen danach getrennt.
- **Im Minutenraster:** Mit dem Öffnungsanteil (`offen_anteil`) steht jeder Puls
  sekundengenau im Raster. Der Bericht weist für jeden Puls die offenen Sekunden nach – auch
  für die, die im Zustand zum Minutenbeginn fehlen.
- **Unsicherheit:** 90-%-Intervall des Mittels aus `ZIEHUNGEN` Ziehungen mit Zurücklegen über
  die Pulse. Pulse eines Tages hängen zusammen (Wetter, Hausheizung, Modellstand); die
  Intervalle sind deshalb eher zu schmal.

Die Liste der einzelnen Pulse enthält echte Verlaufsdaten und bleibt im Datenordner.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text

from .. import db
from ..db import modelle as dbm
from ..entitaeten import RAEUME
from ..konfig import TZ, modell_ordner
from ..modell.raumdaten import minuten

FENSTER_MAX_MIN = 120  # längstes Fenster nach dem Pulsbeginn (Horizont des Planers)
FOLGE_MIN = 30  # voriger Puls endete höchstens so viele Minuten vorher: Folgepuls
STUFE = 0.2  # Raster des Fühlers in K
AUFHEIZEN_AB = 0.5  # so viel unter dem Soll (geschätzt): Aufheizen, sonst Halten
AM_SOLL = 0.1  # höchstens so viel unter dem Soll: „am Soll“
ZIEHUNGEN = 2000
MIN_FUER_INTERVALL = 3
OEFFNUNG_KLASSEN = ((40, "bis 40 %"), (70, "über 40 bis 70 %"), (100, "über 70 %"))
DAUER_KLASSEN = ((90, "bis 90 s"), (300, "über 90 bis 300 s"), (10**9, "über 300 s"))
LAGEN = ("am Soll", "bis 0,5 K darunter", "Aufheizen")
REZEPTE = ("bisher", "γ im Nachtraining fest")  # womit das Modell des Pulses trainiert wurde
FELDER = ("oeffnung", "dauer_s", "soll", "temperatur", "spitze", "spitze_min", "oben",
          "ohne_puls", "modell_id", "grund", "verlauf", "versuch")
# Arme des Versuchs „Folgepuls auf warmem Heizkörper“ (regler.planer, PLAN.md)
VERSUCH = ("voll", "teil")
ERGEBNIS_SPALTEN = ("t_start", "fenster_min", "raster_min", "offen_s", "spitze_gem", "hub_gem",
                    "spitze_gem_min", "fehler", "fehler_stufen", "fehler_hub", "ueber_soll",
                    "ueber_oben", "zeitfehler")
STOERUNGEN = (("fenster_offen", "Fenster offen"), ("lueften_vermutet", "Lüften vermutet"),
              ("kochen", "Kochen"), ("ausschluss", "Ausschluss"))


def lade_pulse(eng, ab: pd.Timestamp | None = None) -> pd.DataFrame:
    """Ausgelöste Pulse des Modells aus dem Protokoll des Reglers (eine Zeile je Puls)."""
    sql = ("SELECT ts, raum, daten FROM regler_protokoll WHERE art = 'puls' AND steuert"
           + (" AND ts >= :a" if ab is not None else "") + " ORDER BY ts")
    with eng.connect() as c:
        zeilen = c.execute(text(sql), {} if ab is None else
                           {"a": ab.tz_convert("UTC").to_pydatetime()}).all()
    pulse = pd.DataFrame(
        [{"raum": z.raum, "beginn": pd.Timestamp(z.ts).tz_convert(TZ),
          **{f: z.daten.get(f) for f in FELDER}} for z in zeilen],
        columns=["raum", "beginn", *FELDER])
    # im Puls nachgestellt (regler.dienst, Art „fuehren“): die Dauer, mit der er dann lief
    with eng.connect() as c:
        gefuehrt = c.execute(text(
            "SELECT ts, raum, daten FROM regler_protokoll WHERE art = 'fuehren'"
            + (" AND ts >= :a" if ab is not None else "") + " ORDER BY ts"),
            {} if ab is None else {"a": ab.tz_convert("UTC").to_pydatetime()}).all()
    pulse["nachgestellt_s"] = nachgestellt(
        pulse, [(z.raum, pd.Timestamp(z.ts).tz_convert(TZ), z.daten.get("neu_s"))
                for z in gefuehrt])
    return pulse


def nachgestellt(pulse: pd.DataFrame, gefuehrt: list[tuple]) -> list[float]:
    """Je Puls die Dauer nach dem letzten Nachstellen (NaN: lief wie geplant). `gefuehrt`:
    (Raum, Zeit, neue Dauer in s) aus dem Protokoll; ein Eintrag gehört zum letzten Puls des
    Raums, der höchstens 31 min vor ihm begann."""
    erg = [float("nan")] * len(pulse)
    for raum, zeit, neu in gefuehrt:
        if neu is None:
            continue
        passend = [i for i, (r, b) in enumerate(zip(pulse["raum"], pulse["beginn"], strict=True))
                   if r == raum and b <= zeit <= b + pd.Timedelta(minutes=31)]
        if passend:
            erg[passend[-1]] = float(neu)
    return erg


def auf_raster(wert: float) -> float:
    """Temperatur auf dem 0,2-K-Raster des Fühlers."""
    return round(round(wert / STUFE) * STUFE, 1)


def _spalte(m: pd.DataFrame, name: str) -> np.ndarray:
    if name not in m:
        return np.zeros(len(m), dtype=bool)
    return m[name].fillna(False).to_numpy(dtype=bool)


def werte_puls(m: pd.DataFrame, p: dict, naechster: pd.Timestamp | None = None,
               voriges_ende: pd.Timestamp | None = None) -> dict:
    """Kennzahlen eines Pulses. `m`: Minutenraster des Raums (Index = Zeit), `p`: Zeile aus
    `lade_pulse`, `naechster`: Beginn des nächsten Pulses im Raum, `voriges_ende`: Ende des
    vorigen."""
    beginn = p["beginn"]
    start = beginn.floor("min")
    dauer_s = int(p["dauer_s"])
    # im Puls nachgestellt: Er lief kürzer oder länger als geplant. Die Vorhersage vom
    # Pulsbeginn gilt dann für einen anderen Puls – er wird nicht gewertet.
    nach = p.get("nachgestellt_s")
    nach = float(nach) if nach is not None and pd.notna(nach) else None
    ende_puls = beginn + pd.Timedelta(seconds=dauer_s if nach is None else nach)
    soll, temperatur, spitze = float(p["soll"]), float(p["temperatur"]), float(p["spitze"])
    spitze_min = int(p["spitze_min"])
    z = {
        "raum": p["raum"], "beginn": beginn, "oeffnung": int(p["oeffnung"]), "dauer_s": dauer_s,
        "soll": soll, "temperatur": temperatur, "spitze": spitze, "spitze_min": spitze_min,
        "oben": float(p["oben"]) if p.get("oben") is not None else np.nan,
        "modell_id": p.get("modell_id"), "hub_vorh": spitze - temperatur,
        "versuch": p.get("versuch") if p.get("versuch") in VERSUCH else "",
        "folge": bool(voriges_ende is not None
                      and beginn - voriges_ende <= pd.Timedelta(minutes=FOLGE_MIN)),
        "gewertet": False, "grund": "",
    }
    bis = start + pd.Timedelta(minutes=FENSTER_MAX_MIN)
    if naechster is not None:
        bis = min(bis, naechster.floor("min"))
    w = m[(m.index >= start) & (m.index <= bis)]
    davor = m["fuehler_korr"][(m.index <= start)
                              & (m.index > start - pd.Timedelta(minutes=240))].dropna()
    if len(w) < 2 or davor.empty:
        return z | {"grund": "keine Daten"}
    t_start = float(davor.iloc[-1])
    z["t_start"] = t_start
    z["fenster_min"] = int((w.index[-1] - start).total_seconds() // 60)
    # im Minutenraster sichtbare Heizminuten des Pulses (das Raster zeigt den Zustand zum
    # Minutenbeginn: ein Puls innerhalb einer Minute fehlt dort ganz)
    um_puls = m[(m.index >= start) & (m.index <= ende_puls.ceil("min") + pd.Timedelta(minutes=2))]
    z["raster_min"] = int((_spalte(um_puls, "heizt")
                           & (um_puls["ventil"].fillna(0.0).to_numpy() > 0)).sum())
    # offene Sekunden nach dem Öffnungsanteil des Rasters (NaN, wo das Raster ihn nicht kennt)
    bis_ende = um_puls[um_puls.index <= (ende_puls + pd.Timedelta(seconds=5)).floor("min")]
    if "offen_anteil" in bis_ende and len(bis_ende) and bis_ende["offen_anteil"].notna().all():
        z["offen_s"] = float(60.0 * bis_ende["offen_anteil"].sum())
    gruende = [name for spalte, name in STOERUNGEN if _spalte(w, spalte).any()]
    if nach is not None:
        z["nachgestellt_s"] = nach
        gruende.append(f"im Puls nachgestellt ({dauer_s} → {nach:.0f} s)")
    f = w["fuehler_korr"].to_numpy(dtype=float)[1:]
    if np.isnan(f).all():
        gruende.append("Fühler fehlt")
    if z["fenster_min"] < spitze_min:
        gruende.append("läuft noch" if naechster is None or naechster.floor("min") > w.index[-1]
                       else "nächster Puls vor der vorhergesagten Spitze")
    if gruende:
        return z | {"grund": ", ".join(gruende)}
    spitze_gem = float(np.nanmax(f))
    gestiegen = spitze_gem > t_start + 1e-9
    z |= {
        "gewertet": True, "spitze_gem": spitze_gem, "hub_gem": max(spitze_gem - t_start, 0.0),
        "spitze_gem_min": float(np.flatnonzero(f >= spitze_gem - 1e-9)[0] + 1)
        if gestiegen else np.nan,
        "fehler": spitze - spitze_gem,
        "fehler_stufen": round((auf_raster(spitze) - spitze_gem) / STUFE),
        "ueber_soll": spitze_gem - soll,
        # der Fühler meldet die Stufe schon ab ihrer unteren Grenze: sicher über der oberen
        # Grenze der Vorhersage war der Raum erst, wenn auch diese darüber liegt
        "ueber_oben": bool(spitze_gem - STUFE / 2 > z["oben"]) if np.isfinite(z["oben"])
        else False,
    }
    z["fehler_hub"] = z["hub_vorh"] - z["hub_gem"]
    verlauf = p.get("verlauf")
    verlauf = (np.asarray(verlauf, dtype=float) if isinstance(verlauf, (list, tuple, np.ndarray))
               else np.empty(0))
    if gestiegen and len(verlauf):
        # Zeitfehler auf dem Raster: erste Minute der höchsten Stufe der Vorhersage
        stufen = np.round(verlauf / STUFE)
        z["zeitfehler"] = float(np.flatnonzero(stufen == np.nanmax(stufen))[0] + 1
                                - z["spitze_gem_min"])
    return z


def _klasse(wert: float, klassen: tuple) -> str:
    return next(name for grenze, name in klassen if wert <= grenze)


def modelle_gamma_fest(eng, ids) -> set[int]:
    """Die Modelle aus `ids`, die mit festem γ im Nachtraining trainiert wurden (so steht es
    im Modell; ältere Modelle kennen die Angabe nicht und zählen als „bisher“)."""
    def fest(i: int) -> list:
        try:
            return (dbm.lade_modell(eng, i)["zusatz"] or {}).get("nachtraining_fest") or []
        except Exception:  # noqa: BLE001 – Modell nicht (mehr) in dieser Datenbank
            return []

    return {i for i in {int(i) for i in ids if pd.notna(i)} if "gamma" in fest(i)}


def werte_alle(pulse: pd.DataFrame, raster: dict[str, pd.DataFrame],
               gamma_fest: set[int] | None = None) -> pd.DataFrame:
    """Alle Pulse bewerten; `raster`: Minutenraster je Raum. Dazu die Klassen (Öffnung, Dauer,
    Lage zum Soll beim Start) und das Rezept des Modells (`gamma_fest`: Modelle, die mit
    festem γ im Nachtraining trainiert wurden)."""
    zeilen = []
    for raum, g in pulse.groupby("raum", sort=False):
        m = raster.get(raum)
        if m is None or m.empty:
            continue
        g = g.sort_values("beginn").reset_index(drop=True)
        for i, p in g.iterrows():
            naechster = g["beginn"].iloc[i + 1] if i + 1 < len(g) else None
            voriges = (g["beginn"].iloc[i - 1] + pd.Timedelta(seconds=int(g["dauer_s"].iloc[i - 1]))
                       if i > 0 else None)
            zeilen.append(werte_puls(m, p.to_dict(), naechster, voriges))
    alle = pd.DataFrame(zeilen)
    if alle.empty:
        return alle
    for spalte in ERGEBNIS_SPALTEN:  # auch wenn kein Puls gewertet wurde
        if spalte not in alle:
            alle[spalte] = np.nan
    alle["oeffnung_klasse"] = [_klasse(v, OEFFNUNG_KLASSEN) for v in alle["oeffnung"]]
    alle["dauer_klasse"] = [_klasse(v, DAUER_KLASSEN) for v in alle["dauer_s"]]
    unter = alle["soll"] - alle["temperatur"]
    alle["lage"] = np.where(unter >= AUFHEIZEN_AB, LAGEN[2],
                            np.where(unter <= AM_SOLL, LAGEN[0], LAGEN[1]))
    alle["tag"] = alle["beginn"].dt.strftime("%d.%m.")
    mit = pd.to_numeric(alle["modell_id"], errors="coerce").isin(gamma_fest or set())
    alle["rezept"] = np.where(mit, REZEPTE[1], REZEPTE[0])
    return alle.sort_values(["raum", "beginn"]).reset_index(drop=True)


def mittel_mit_intervall(x: np.ndarray, rng: np.random.Generator | None = None
                         ) -> tuple[float, float, float]:
    """Mittel und 90-%-Intervall (Ziehen mit Zurücklegen über die Pulse); ohne Intervall
    (NaN) bei weniger als `MIN_FUER_INTERVALL` Werten."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    if len(x) < MIN_FUER_INTERVALL:
        return (float(x.mean()), np.nan, np.nan)
    rng = rng or np.random.default_rng(20261210)
    mittel = x[rng.integers(0, len(x), size=(ZIEHUNGEN, len(x)))].mean(axis=1)
    return (float(x.mean()), float(np.quantile(mittel, 0.05)), float(np.quantile(mittel, 0.95)))


def kennzahlen(g: pd.DataFrame) -> dict:
    """Kennzahlen einer Gruppe gewerteter Pulse."""
    fehler, unten, oben = mittel_mit_intervall(g["fehler"].to_numpy())
    stufen = g["fehler_stufen"].to_numpy(dtype=float)
    zeit = g["zeitfehler"].dropna()
    return {
        "n": len(g), "hub_vorh": float(g["hub_vorh"].mean()),
        "hub_gem": float(g["hub_gem"].mean()), "fehler": fehler, "fehler_unten": unten,
        "fehler_oben": oben, "betrag": float(g["fehler"].abs().mean()),
        "waermer": float((stufen <= -1).mean()), "gleich": float((stufen == 0).mean()),
        "kaelter": float((stufen >= 1).mean()),
        "ueber_oben": float(g["ueber_oben"].astype(float).mean()),
        "ueber_soll_stufe": float((g["ueber_soll"] >= STUFE - 1e-9).mean()),
        "zeitfehler": float(zeit.mean()) if len(zeit) else np.nan, "n_zeit": len(zeit),
    }


def tabelle(alle: pd.DataFrame, nach: list[str]) -> pd.DataFrame:
    """Kennzahlen der gewerteten Pulse je Gruppe (`nach`: Spalten der Gruppierung)."""
    g = alle[alle["gewertet"]] if len(alle) else alle
    if g.empty:
        return pd.DataFrame()
    return pd.DataFrame([dict(zip(nach, schluessel if isinstance(schluessel, tuple)
                                  else (schluessel,), strict=True)) | kennzahlen(teil)
                         for schluessel, teil in g.groupby(nach, sort=False)])


# ---------------------------------------------------------------- Bericht


def _z(v, stellen: int = 2, einheit: str = "", vz: bool = False) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    return f"{{:{'+' if vz else ''}.{stellen}f}}".format(v).replace(".", ",") + einheit


def _reihenfolge(t: pd.DataFrame, nach: list[str]) -> pd.DataFrame:
    """Zeilen in fester Reihenfolge: Räume wie in der Konfiguration, Klassen aufsteigend."""
    ordnung = {"raum": list(RAEUME), "oeffnung_klasse": [n for _, n in OEFFNUNG_KLASSEN],
               "dauer_klasse": [n for _, n in DAUER_KLASSEN], "lage": list(LAGEN),
               "folge": [False, True], "tag": sorted(t["tag"].unique()) if "tag" in t else [],
               "rezept": list(REZEPTE), "versuch": list(VERSUCH)}
    rang = lambda spalte: t[spalte].map(
        lambda v: ordnung[spalte].index(v) if v in ordnung.get(spalte, []) else 99)
    return t.assign(**{f"_{s}": rang(s) for s in nach}).sort_values(
        [f"_{s}" for s in nach]).drop(columns=[f"_{s}" for s in nach])


KOPF = ("Pulse", "Anstieg vorhergesagt", "Anstieg gemessen", "Fehler der Spitze (Mittel)",
        "90-%-Intervall", "mittlerer Betrag", "wärmer als vorhergesagt (≥ 1 Stufe)",
        "dieselbe Stufe", "kälter (≥ 1 Stufe)", "über der oberen Grenze",
        "Zeit bis zur Spitze: Vorhersage − Messung")


def _zeilen(alle: pd.DataFrame, nach: list[str], namen: list[str]) -> list[str]:
    t = tabelle(alle, nach)
    if t.empty:
        return ["Keine gewerteten Pulse.", ""]
    t = _reihenfolge(t, nach)
    text_ = lambda v: ("ja" if v else "nein") if isinstance(v, (bool, np.bool_)) else str(v)
    aus = ["| " + " | ".join([*namen, *KOPF]) + " |", "|" + "---|" * (len(namen) + len(KOPF))]
    for z in t.itertuples():
        intervall = (f"{_z(z.fehler_unten, 2, '', True)} bis {_z(z.fehler_oben, 2, ' K', True)}"
                     if np.isfinite(z.fehler_unten) else "–")
        aus.append("| " + " | ".join([
            *(text_(getattr(z, s)) for s in nach), str(z.n), _z(z.hub_vorh, 2, " K", True),
            _z(z.hub_gem, 2, " K", True), _z(z.fehler, 2, " K", True), intervall,
            _z(z.betrag, 2, " K"), _z(100 * z.waermer, 0, " %"), _z(100 * z.gleich, 0, " %"),
            _z(100 * z.kaelter, 0, " %"), _z(100 * z.ueber_oben, 0, " %"),
            (_z(z.zeitfehler, 0, " min", True) + f" (n = {z.n_zeit})") if z.n_zeit else "–",
        ]) + " |")
    return [*aus, ""]


def _rezept_abschnitt(alle: pd.DataFrame) -> list[str]:
    """Vorher/nachher für die Räume, in denen schon ein Puls mit einem Modell lief, das mit
    festem γ trainiert wurde."""
    t = ["## Vorher und nachher: γ im Nachtraining fest", "",
         ("Im Wohnzimmer bleibt seit dem 11.12. der Exponent γ der Ventilkennlinie im "
          "Nachtraining, wie die Schätzung ihn findet. Erwartung: Kleine Öffnungen kommen "
          "nicht mehr zu warm, große nicht mehr zu kalt heraus. „bisher“ sind die Pulse mit "
          "den Modellen davor."), ""]
    raeume = sorted(alle.loc[alle["rezept"] == REZEPTE[1], "raum"].unique())
    if not raeume:
        return [*t, "Noch kein Puls mit einem so trainierten Modell.", ""]
    g = alle[alle["raum"].isin(raeume)]
    return [*t, "### Nach Öffnung", "",
            *_zeilen(g, ["raum", "rezept", "oeffnung_klasse"], ["Raum", "Rezept", "Öffnung"]),
            "### Nach Lage zum Soll", "",
            *_zeilen(g, ["raum", "rezept", "lage"], ["Raum", "Rezept", "Lage"]),
            "### Haltepulse: einzeln gegen Folgepuls", "",
            *_zeilen(g[g["lage"] != LAGEN[2]], ["raum", "rezept", "folge"],
                     ["Raum", "Rezept", "Folgepuls"])]


def _versuch_abschnitt(alle: pd.DataFrame) -> list[str]:
    """Kennzahl des Versuchs „Folgepuls auf warmem Heizkörper“: Pulse, bei denen der
    Heizkörper im Modell noch warm war, getrennt nach voller Öffnung und Planung wie sonst."""
    t = ["## Versuch: Folgepuls auf warmem Heizkörper", "",
         ("Gilt der Heizkörper im Modell beim Planen noch als warm, plant der Regler an geraden "
          "Tagen des Jahres nur mit voller Öffnung („voll“), an ungeraden wie sonst („teil“). "
          "Frage: Hängt es an der Öffnung, dass solche Pulse mehr bringen als gerechnet? Dann "
          "liegt der Fehler der Spitze bei „voll“ nahe 0 und bei „teil“ deutlich im Minus (Raum "
          "wärmer als vorhergesagt). Liegen beide im Minus, ist es nicht die Öffnung."), ""]
    g = alle[alle["versuch"].isin(VERSUCH)] if "versuch" in alle else alle.iloc[0:0]
    if g.empty:
        return [*t, "Noch kein Puls im Versuch.", ""]
    return [*t, *_zeilen(g, ["raum", "versuch"], ["Raum", "Arm"]),
            "### Je Tag", "", *_zeilen(g, ["raum", "tag", "versuch"], ["Raum", "Tag", "Arm"])]


def ordner() -> Path:
    return modell_ordner() / "regler"


def bericht(alle: pd.DataFrame) -> Path:
    """Bericht in Markdown unter `<daten>/modell/regler/` (enthält die Liste der Pulse)."""
    t = ["# Eigene Pulse: Vorhersage des Reglers gegen die Messung", "", db.stand_zeile(), ""]
    if alle.empty:
        t += ["Im Protokoll des Reglers steht kein ausgelöster Puls.", ""]
    else:
        gew = alle[alle["gewertet"]]
        nicht = alle[~alle["gewertet"]]
        gross = alle[alle["oeffnung"] > 70]
        t += [(f"{len(alle)} Pulse vom {alle['beginn'].min():%d.%m. %H:%M} bis "
               f"{alle['beginn'].max():%d.%m. %H:%M}, davon {len(gew)} gewertet. Nicht gewertet: "
               + (", ".join(f"{n}× {g}" for g, n in nicht["grund"].value_counts().items())
                  or "keiner") + "."), "",
              ("Fehler = Vorhersage minus Messung. **Negativ: Der Raum wurde wärmer als "
               "vorhergesagt** (zu niedrig gezielt), positiv: kälter. Der Fühler meldet in "
               "0,2-K-Stufen; ein Fehler bis 0,1 K ist nicht von 0 zu unterscheiden. Die "
               "Intervalle (90 %) stammen aus Ziehungen über die Pulse und sind eher zu "
               "schmal, weil Pulse eines Tages zusammenhängen; unter "
               f"{MIN_FUER_INTERVALL} Pulsen steht keines."), "",
              ("Pulse mit über 70 % Öffnung: " + (
                  ", ".join(f"{tag:%d.%m.} {n}×" for tag, n in
                            gross.groupby(gross["beginn"].dt.normalize()).size().items())
                  if len(gross) else "keine")
               + ". Seit den Öffnungskosten (10.12.) wählt der Planer sie kaum noch; die "
               "Zeilen „über 70 %“ beschreiben deshalb nur diese Tage."), "",
              "## Verlauf je Tag: einzelner Haltepuls gegen Folgepuls", "",
              (f"Nur Pulse, die nicht „Aufheizen“ sind. Folgepuls: Der vorige Puls des Raums "
               f"endete höchstens {FOLGE_MIN} min vorher – seine Wärme überlagert sich. Diese "
               "Tabelle ist die Kennzahl dafür, ob das Modell die Überlagerung gelernt hat: "
               "Der Fehler der Folgepulse soll sich dem der einzelnen Pulse nähern."), "",
              *_zeilen(alle[alle["lage"] != LAGEN[2]], ["raum", "tag", "folge"],
                       ["Raum", "Tag", "Folgepuls"]),
              *_rezept_abschnitt(alle),
              *_versuch_abschnitt(alle),
              "## Je Raum", "", *_zeilen(alle, ["raum"], ["Raum"]),
              "## Je Raum und Öffnung", "",
              *_zeilen(alle, ["raum", "oeffnung_klasse"], ["Raum", "Öffnung"]),
              "## Je Raum und Dauer", "",
              *_zeilen(alle, ["raum", "dauer_klasse"], ["Raum", "Dauer"]),
              "## Je Raum und Lage zum Soll beim Start", "",
              (f"„Am Soll“: geschätzte Temperatur höchstens {_z(AM_SOLL, 1)} K unter dem Soll; "
               f"„Aufheizen“: mindestens {_z(AUFHEIZEN_AB, 1)} K darunter."), "",
              *_zeilen(alle, ["raum", "lage"], ["Raum", "Lage"]),
              "## Haltepulse: einzeln gegen Folgepuls", "",
              (f"Nur Pulse, die nicht „Aufheizen“ sind. Folgepuls: Der vorige Puls des Raums "
               f"endete höchstens {FOLGE_MIN} min vorher (Überlagerung)."), "",
              *_zeilen(alle[alle["lage"] != LAGEN[2]], ["raum", "folge"], ["Raum", "Folgepuls"]),
              "### Je Raum, Öffnung und einzeln/Folgepuls", "",
              *_zeilen(alle[alle["lage"] != LAGEN[2]], ["raum", "oeffnung_klasse", "folge"],
                       ["Raum", "Öffnung", "Folgepuls"]),
              "## Alle Räume zusammen", "",
              *_zeilen(alle, ["oeffnung_klasse"], ["Öffnung"]),
              *_zeilen(alle, ["lage"], ["Lage"]),
              "## Sichtbarkeit im Minutenraster", "",
              ("Der Zustand zum Minutenbeginn (Ventil und „heizt“) zeigt einen Puls nur in "
               "ganzen Minuten; liegt er innerhalb einer Minute, fehlt er dort ganz. Der "
               "Öffnungsanteil rechnet aus den Zeitstempeln der Meldungen, wie lange das "
               "Ventil in jeder Minute offen war – daraus lernt das Modell. „Offen“ ist die "
               "Zeit von der Meldung „heizt“ bis zum Schließen; sie liegt wegen der "
               "Funklaufzeit wenige Sekunden unter der befohlenen Dauer."), "",
              ("| Raum | Pulse | im Zustand zum Minutenbeginn unsichtbar | Minuten dort / "
               "Dauer (Mittel) | mit Öffnungsanteil gerechnet | davon ohne offene Zeit | "
               "offen / befohlen (Mittel) | offen − befohlen (Median) |"), "|" + "---|" * 8]
        for raum, g in alle[alle["raster_min"].notna()].groupby("raum", sort=False):
            verh = 60.0 * g["raster_min"] / g["dauer_s"]
            genau = g[g["offen_s"].notna()]
            t.append(f"| {raum} | {len(g)} | {int((g['raster_min'] == 0).sum())} | "
                     f"{_z(verh.mean(), 2)} | {len(genau)} | "
                     f"{int((genau['offen_s'] < 1.0).sum())} | "
                     f"{_z((genau['offen_s'] / genau['dauer_s']).mean(), 2)} | "
                     f"{_z((genau['offen_s'] - genau['dauer_s']).median(), 1, ' s', True)} |")
        fehlend = alle[(alle["raster_min"] == 0)]
        if len(fehlend):
            t += ["", ("Pulse, die im Zustand zum Minutenbeginn fehlen, und ihre offene Zeit "
                       "nach dem Öffnungsanteil:"), "",
                  "| Raum | Beginn | Öffnung | befohlen | offen laut Öffnungsanteil |",
                  "|---|---|---|---|---|"]
            t += [f"| {z.raum} | {z.beginn:%d.%m. %H:%M:%S} | {z.oeffnung} % | {z.dauer_s} s | "
                  f"{_z(z.offen_s, 1, ' s')} |" for z in fehlend.itertuples()]
        t += ["", "## Alle Pulse", "",
              ("| Raum | Beginn | Öffnung | Dauer | Soll | geschätzt | letzte Meldung | Spitze "
               "vorhergesagt (nach min) | Spitze gemessen (nach min) | Fehler | in Stufen | "
               "obere Grenze | Folgepuls | Modell | nicht gewertet |"), "|" + "---|" * 15]
        for z in alle.itertuples():
            gem = (f"{_z(z.spitze_gem, 1)} ({_z(z.spitze_gem_min, 0)})"
                   if z.gewertet else "–")
            t.append(
                f"| {z.raum} | {z.beginn:%d.%m. %H:%M} | {z.oeffnung} % | {z.dauer_s} s | "
                f"{_z(z.soll, 1)} | {_z(z.temperatur, 2)} | {_z(z.t_start, 1)} "
                f"| {_z(z.spitze, 2)} ({z.spitze_min}) | {gem} | "
                f"{_z(z.fehler, 2, '', True) if z.gewertet else '–'} | "
                f"{_z(z.fehler_stufen, 0, '', True) if z.gewertet else '–'} | {_z(z.oben, 2)} | "
                f"{'ja' if z.folge else ''} | #{z.modell_id} | {z.grund} |")
    ordner().mkdir(parents=True, exist_ok=True)
    datei = ordner() / "bericht_eigene_pulse.md"
    datei.write_text("\n".join(t) + "\n", encoding="utf-8")
    return datei


def lauf(eng, raeume: list[str] | None = None, ab: pd.Timestamp | None = None,
         ausgabe=print) -> Path:
    """Pulse aus dem Protokoll bewerten, Tabelle und Bericht ablegen (liest nur)."""
    pulse = lade_pulse(eng, ab)
    if raeume:
        pulse = pulse[pulse["raum"].isin(raeume)]
    alle = werte_alle(pulse, {k: minuten(k, eng) for k in pulse["raum"].unique()},
                      modelle_gamma_fest(eng, pulse["modell_id"]) if len(pulse) else None)
    ordner().mkdir(parents=True, exist_ok=True)
    if len(alle):
        alle.to_parquet(ordner() / "eigene_pulse.parquet")
        for z in _reihenfolge(tabelle(alle, ["raum"]), ["raum"]).itertuples():
            ausgabe(f"  {z.raum}: {z.n} Pulse gewertet, Fehler der Spitze im Mittel "
                    f"{_z(z.fehler, 2, ' K', True)} [{_z(z.fehler_unten, 2, '', True)}; "
                    f"{_z(z.fehler_oben, 2, '', True)}], wärmer als vorhergesagt "
                    f"{_z(100 * z.waermer, 0, ' %')}")
    return bericht(alle)

"""Der Regler als Dienst: jede Minute Daten holen, je Raum planen, Puls auslösen, Abbruch-
Kriterien prüfen, alles protokollieren (PLAN.md „Direkte Steuerung mit dem Modell“).

Ablauf einer Runde:
1. Zustände aus Home Assistant lesen (Schalter „Modell steuert“, Soll-Hilfswert, „Puls läuft“).
2. Lebenszeichen drücken (der Wächter in Home Assistant gibt sonst nach 5 min alle Räume an
   den Blueprint zurück).
3. Neues aus dem Verlauf holen und das Minutenraster fortschreiben (wie der tägliche Lauf,
   nur für die letzten Minuten). Hält gerade ein anderer Datenlauf die Sperre, wartet die
   Runde bis zu `SPERRE_WARTEN_S` und plant sonst mit den vorhandenen Daten (solange sie
   nicht älter als `MAX_ALTER_MIN` sind); das Lebenszeichen wird trotzdem gedrückt.
   Am Ende der Runde wird je Raum der „letzte Takt“ abgelegt (Datei im Datenordner, jede
   Runde überschrieben): Die Seite „Regler“ zeigt daraus den Stand von jetzt, das Protokoll
   in der Datenbank hält weiter nur Änderungen fest.
4. Je Raum mit dem aktiven Modell planen. Nur wenn der Schalter des Raums an ist, wird das
   Puls-Skript gestartet; sonst wird nur protokolliert („Probe“). Läuft in einem gesteuerten
   Raum schon ein Puls, wird stattdessen sein Ende nachgestellt (`_fuehre`): kürzen oder
   verlängern nach dem, was der Fühler seit dem Öffnen zeigt, und schließen, wenn gar keine
   Wirkung ankommt.
5. Für gesteuerte Räume die Abbruch-Kriterien prüfen; bei einem Treffer den Raum zurückgeben.

Ohne private Konfiguration der Helfer (`regler.toml`) läuft der Dienst nur als Probe und
schreibt nichts nach Home Assistant. Geöffnet und geschlossen wird das Ventil ausschließlich
vom Puls-Skript in Home Assistant; der Dienst verschiebt höchstens die Zeit, zu der es schließt.
"""

from __future__ import annotations

import dataclasses
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text

from .. import db
from ..bewertung.bewerten import aktives_modell
from ..daten.aufbereitung import bereite_auf
from ..daten.export import exportiere_db
from ..daten.ha import fehlertext
from ..entitaeten import RAEUME
from ..konfig import TZ, daten_ordner, modell_ordner
from ..modell.raumdaten import lade_raumdaten, zwischenspeicher
from . import abbruch
from .namen import Namen
from .planer import Entscheidung, Vorgaben, fuehre, plane
from .schreiben import Schreiber
from .sperre import SOLL_SPRUNG, soll_hebt_auf, sperre_bis, wartegrund  # noqa: F401

TAKT_S = 60
VERSATZ_S = 10  # so viele Sekunden nach der vollen Minute beginnt eine Runde
MAX_ALTER_MIN = 4  # ältere Daten: nicht planen
ZIEL_RECHENZEIT_S = 2.0  # Planung aller Räume je Runde; darüber wird es gemeldet
DATEN_FEHLEN_MIN = 6  # so lange ohne frische Daten: gesteuerten Raum zurückgeben
NICHT_GESTEUERT_MIN = 5  # Schalter an, aber der Dienst kann den Raum so lange nicht steuern
RUNDE_BIS_PULS_S = 2.0  # vom Beginn einer Runde bis zum Auslösen eines Pulses (gemessen)
SPERRE_WARTEN_S = 30.0  # so lange wartet eine Runde auf die Sperre „datenlauf“
WARTEN_NEU_MIN = 15  # ein unveränderter Grund fürs Warten wird so oft neu protokolliert
RUECKBLICK_MIN = 360  # Minuten für die Abbruch-Kriterien


@dataclass
class RaumZustand:
    gesperrt_bis: pd.Timestamp | None = None  # bis die vorhergesagte Spitze vorbei ist
    pulse: list[tuple[pd.Timestamp, int]] = field(default_factory=list)  # (Start, Dauer s)
    letzter_grund: str = ""
    letzter_eintrag: pd.Timestamp | None = None
    kontrolle: dict | None = None  # ausgelöster Puls, der noch geprüft wird
    steuert_seit: pd.Timestamp | None = None  # seit wann der Schalter (für den Dienst) an ist
    schalter: str | None = None  # zuletzt gelesener Zustand des Schalters
    schalter_unbekannt_seit: pd.Timestamp | None = None
    letzter_erfolg: pd.Timestamp | None = None  # letzte Runde, die den Raum behandelt hat
    takt: dict = field(default_factory=dict)  # Stand dieser Runde (für die Seite „Regler“)
    modell_id: int | None = None  # Modell, mit dem zuletzt geplant wurde
    soll_bei_puls: float | None = None  # Soll, für das der letzte Puls geplant war
    zaehler: dict = field(default_factory=dict)  # Entscheidungen des Tages nach Art und Grund
    zaehler_tag: str = ""  # lokales Datum, zu dem die Zähler gehören
    hinweis_zeit: pd.Timestamp | None = None  # letzter Hinweis „steigt ohne Puls“
    ausnahme: bool = False  # „Überschwingen“ wird gerade nicht gewertet (Kochen): schon notiert


def json_fest(wert):
    """Für die Ablage als JSON: Nicht-Zahlen (NaN, ±∞) werden zu null, numpy-Zahlen zu
    gewöhnlichen."""
    if isinstance(wert, dict):
        return {str(k): json_fest(v) for k, v in wert.items()}
    if isinstance(wert, (list, tuple)):
        return [json_fest(v) for v in wert]
    if isinstance(wert, (bool, np.bool_)):
        return bool(wert)
    if isinstance(wert, (float, np.floating)):
        return float(wert) if np.isfinite(wert) else None
    if isinstance(wert, np.integer):
        return int(wert)
    return wert


def takt_datei() -> Path:
    return modell_ordner() / "regler" / "letzter_takt.json"


def grund_kurz(grund: str) -> str:
    """Grund ohne wechselnde Zahlen, damit gleiche Entscheidungen zusammen gezählt werden."""
    for anfang, kurz in (("Puls in", "Puls geplant"), ("Daten ", "Daten zu alt"),
                         ("wartet auf die vorhergesagte Spitze", "wartet auf die Spitze")):
        if grund.startswith(anfang):
            return kurz
    return grund


def _zaehle(z: RaumZustand, jetzt: pd.Timestamp) -> None:
    """Die Entscheidung dieser Runde zum Zähler des Tages (lokale Zeit) nehmen."""
    tag = f"{jetzt:%Y-%m-%d}"
    if z.zaehler_tag != tag:
        z.zaehler, z.zaehler_tag = {}, tag
    art = z.takt.get("art") or "unbekannt"
    schluessel = art if art in ("puls", "probe", "fehler", "zurueck") else (
        f"{art}: {grund_kurz(z.takt.get('grund') or '')}")
    z.zaehler[schluessel] = z.zaehler.get(schluessel, 0) + 1


def schreibe_takt(zustand: dict[str, RaumZustand], jetzt: pd.Timestamp, dauer_s: float,
                  lebenszeichen: bool | None, daten_frisch: bool = True) -> None:
    """Stand aller Räume nach dieser Runde ablegen (überschreibt die vorige Runde). Ein Fehler
    beim Schreiben darf die Regelung nicht aufhalten."""
    stand = {"zeit": jetzt.isoformat(), "dauer_s": round(dauer_s, 2),
             "lebenszeichen": lebenszeichen, "daten_frisch": daten_frisch,
             "raeume": {k: z.takt | {"zaehler": z.zaehler, "zaehler_tag": z.zaehler_tag}
                        for k, z in zustand.items() if z.takt}}
    datei = takt_datei()
    try:
        datei.parent.mkdir(parents=True, exist_ok=True)
        neu = datei.with_suffix(".neu")
        neu.write_text(json.dumps(json_fest(stand), default=str, allow_nan=False,
                                  ensure_ascii=False), encoding="utf-8")
        os.replace(neu, datei)
    except OSError:
        pass


def lade_zaehler(zustand: dict[str, RaumZustand], jetzt: pd.Timestamp) -> None:
    """Nach einem Neustart die Zähler von heute aus dem letzten Takt übernehmen."""
    try:
        stand = json.loads(takt_datei().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    for k, r in (stand.get("raeume") or {}).items():
        if k in zustand and r.get("zaehler_tag") == f"{jetzt:%Y-%m-%d}":
            zustand[k].zaehler, zustand[k].zaehler_tag = dict(r.get("zaehler") or {}), r[
                "zaehler_tag"]


def protokolliere(eng, raum: str, art: str, steuert: bool, daten: dict) -> None:
    with eng.begin() as c:
        c.execute(text("INSERT INTO regler_protokoll (raum, art, steuert, daten) "
                       "VALUES (:r, :a, :s, CAST(:d AS jsonb))"),
                  {"r": raum, "a": art, "s": bool(steuert),
                   "d": json.dumps(json_fest(daten), default=str, allow_nan=False)})


def lade_pulse(eng, seit: pd.Timestamp) -> dict[str, list[tuple[pd.Timestamp, int]]]:
    """Ausgelöste Modell-Pulse seit `seit` aus dem Protokoll (nach einem Neustart)."""
    with eng.connect() as c:
        zeilen = c.execute(text(
            "SELECT raum, ts, daten FROM regler_protokoll WHERE art = 'puls' AND steuert "
            "AND ts >= :t ORDER BY ts"), {"t": seit.tz_convert("UTC")}).all()
    erg: dict[str, list] = {k: [] for k in RAEUME}
    for z in zeilen:
        erg.setdefault(z.raum, []).append((pd.Timestamp(z.ts).tz_convert(TZ),
                                           int(z.daten.get("dauer_s", 0))))
    return erg


def lade_sperren(eng, seit: pd.Timestamp) -> dict[str, tuple[pd.Timestamp, float | None]]:
    """Je Raum: bis wann nach dem letzten ausgelösten Puls kein neuer kommen darf (Start +
    Minuten bis zur vorhergesagten Spitze) und für welches Soll er geplant war. Nach einem
    Neustart weiß der Dienst das nur aus dem Protokoll – ohne diese Sperre käme sonst gleich
    der nächste Puls."""
    with eng.connect() as c:
        zeilen = c.execute(text(
            "SELECT DISTINCT ON (raum) raum, ts, daten FROM regler_protokoll "
            "WHERE art = 'puls' AND steuert AND ts >= :t ORDER BY raum, ts DESC"),
            {"t": seit.tz_convert("UTC")}).all()
    return {z.raum: (sperre_bis(pd.Timestamp(z.ts).tz_convert(TZ), z.daten.get("spitze_min")),
                     z.daten.get("soll")) for z in zeilen}


def lade_hinweise(eng, seit: pd.Timestamp) -> dict[str, pd.Timestamp]:
    """Je Raum der Zeitpunkt des letzten Hinweises seit `seit` (nach einem Neustart: damit
    der Abstand zwischen zwei Hinweisen gewahrt bleibt)."""
    with eng.connect() as c:
        zeilen = c.execute(text(
            "SELECT raum, max(ts) AS ts FROM regler_protokoll WHERE art = 'hinweis' "
            "AND ts >= :t GROUP BY raum"), {"t": seit.tz_convert("UTC")}).all()
    return {z.raum: pd.Timestamp(z.ts).tz_convert(TZ) for z in zeilen}


TESTDATEI = "regler_test.json"


def testwert(k: str) -> dict | None:
    """Abbruch-Test mit Testwert: Liegt im Datenordner die Datei `regler_test.json` mit
    {"raum": "<Kürzel>", "fuehler_alter_min": <Minuten>}, gilt für diesen Raum einmal dieser
    Wert als Alter des letzten Lebenszeichens des Fühlers. Die Datei wird dabei gelöscht."""
    datei = daten_ordner() / TESTDATEI
    try:
        if not datei.exists():
            return None
        test = json.loads(datei.read_text(encoding="utf-8"))
        if test.get("raum") != k or "fuehler_alter_min" not in test:
            return None
        datei.unlink()
        return test
    except (OSError, ValueError):
        return None


def _zahl(zustaende: dict, entitaet: str, attribut: str | None = None) -> float:
    s = zustaende.get(entitaet) or {}
    wert = (s.get("attributes") or {}).get(attribut) if attribut else s.get("state")
    try:
        return float(wert)
    except (TypeError, ValueError):
        return float("nan")


def _motor(zustaende: dict, raum: str) -> dict:
    """Rückmeldung des Geräts zum Ventilmotor: Spannung beim letzten Lauf und wann sie zuletzt
    gemeldet wurde. Die Ventilöffnung in Home Assistant zeigt nur den Befehl; dieser Sensor
    ändert sich, wenn der Motor wirklich gelaufen ist."""
    s = zustaende.get(f"sensor.thermostat_{raum}_valve_motor_running_voltage") or {}
    return {"motor_mv": _zahl(zustaende, f"sensor.thermostat_{raum}_valve_motor_running_voltage"),
            "motor_gemeldet": s.get("last_reported") or s.get("last_updated")}


def ventil_hinweis(motor: dict, d) -> str:
    """Für den Grund „steigt ohne Puls“: Spannung des Ventilmotors beim letzten Lauf (mit
    Zeitpunkt der Meldung) und Zeitpunkt der letzten Kalibrierung des Ventils."""
    mv, gemeldet = motor.get("motor_mv"), motor.get("motor_gemeldet")
    teil = "Motorspannung unbekannt"
    if mv is not None and np.isfinite(mv):
        teil = f"Motorspannung zuletzt {mv:.0f} mV"
        if gemeldet:
            teil += f" (gemeldet {pd.Timestamp(gemeldet).tz_convert(TZ):%d.%m. %H:%M})"
    kal = d.kalibrier_minuten()
    return teil + (f", letzte Kalibrierung {d.index[int(kal[-1])].tz_convert(TZ):%d.%m. %H:%M}"
                   if len(kal) else ", keine Kalibrierung im Datenbestand")


HINWEIS_LAENGE = 250  # so viel fasst der Helfer des Raums


def hinweis_text(hinweis: str, jetzt: pd.Timestamp) -> str:
    """Text des Hinweises für den Helfer des Raums. Er beginnt mit dem Hinweis selbst
    („Steigt ohne Puls …“) – daran erkennt ihn die Automation in Home Assistant. Die Uhrzeit
    am Ende bleibt auch bei einem langen Text erhalten: Mit ihr ändert sich der Helfer bei
    jedem Hinweis, und nur eine Änderung löst die Benachrichtigung aus."""
    ende = f" – Modell steuert weiter ({jetzt:%d.%m. %H:%M})"
    return hinweis[:HINWEIS_LAENGE - len(ende)] + ende


def motor_bewegt(gemeldet: str | None, seit: pd.Timestamp) -> bool | None:
    """Hat das Gerät seit `seit` einen Motorlauf gemeldet? None, wenn es die Angabe nicht gibt."""
    if not gemeldet:
        return None
    return bool(pd.Timestamp(gemeldet).tz_convert(TZ) >= seit - pd.Timedelta(seconds=5))


def soll_wert(zustaende: dict, kuerzel: str, namen: Namen | None) -> float:
    """Soll des Raums: der Hilfswert des Blueprints; fehlt er, das Soll am Thermostat (nur im
    Modus heat – bei offenem Fenster zeigt es den Frostschutz)."""
    if namen is not None:
        wert = _zahl(zustaende, namen.soll[kuerzel])
        if np.isfinite(wert) and wert > 0:
            return wert
    klima = f"climate.thermostat_{RAEUME[kuerzel]}"
    if (zustaende.get(klima) or {}).get("state") == "heat":
        return _zahl(zustaende, klima, "temperature")
    return float("nan")


def lage(d, m, soll_jetzt: float, pulse: list[tuple[pd.Timestamp, int]],
         steuert_seit: pd.Timestamp | None = None) -> abbruch.Lage:
    """Die letzten Stunden eines Raums für die Abbruch-Kriterien."""
    n = min(RUECKBLICK_MIN, len(d.u))
    df = d.df.iloc[-n:]
    fuehler = pd.Series(d.fuehler[-n:]).ffill().to_numpy()
    soll = df["soll"].where(~df["thermostat_aus"].fillna(False).astype(bool)).ffill().to_numpy(
        dtype=float).copy()
    if np.isfinite(soll_jetzt):
        soll[-1] = soll_jetzt
    lueften = m.fenster(d)[-n:] | d.lueften_erkannt()[0][-n:]
    pause = m.a_verlauf(d)[-n:] < Vorgaben().pause_a
    puls = np.zeros(n, dtype=bool)
    zeit = d.index[-n:]
    for start, dauer in pulse:
        puls |= np.asarray((zeit >= start.floor("min"))
                           & (zeit <= start + pd.Timedelta(seconds=dauer)))
    alter = df["lebenszeichen_alter_min"].iloc[-1] if "lebenszeichen_alter_min" in df else 0.0
    gesteuert = (np.asarray(zeit >= steuert_seit) if steuert_seit is not None
                 else np.ones(n, dtype=bool))
    kochen = (df["kochen"].fillna(False).to_numpy(dtype=bool) if "kochen" in df
              else np.zeros(n, dtype=bool))
    return abbruch.Lage(fuehler, soll, lueften, pause, puls, gesteuert,
                        float(alter) if pd.notna(alter) else 0.0, d.u[-n:] > 0, kochen)


def runde(eng, ha, schreiber: Schreiber | None, namen: Namen | None,
          zustand: dict[str, RaumZustand], jetzt: pd.Timestamp, ausgabe=print,
          daten_holen: bool = True) -> dict[str, Entscheidung | None]:
    """Eine Runde für alle Räume. Rückgabe: Entscheidung je Raum (None = nicht geplant).

    Der Schalter „Modell steuert“ wird in jeder Runde frisch aus Home Assistant gelesen. Das
    Lebenszeichen wird erst am Ende einer vollständigen Runde gedrückt: Scheitert die Runde
    (kein Zugriff auf Home Assistant, kein Datenabruf), bleibt es aus, und der Wächter gibt
    nach 5 min alle Räume zurück. Kann der Dienst einen einzelnen eingeschalteten Raum länger
    als `NICHT_GESTEUERT_MIN` nicht steuern oder dessen Schalter nicht lesen, gibt er ihn
    selbst zurück."""
    zustaende = {s["entity_id"]: s for s in ha.get("/api/states")}
    frisch = True
    if daten_holen:
        frisch = hole_daten(ha, eng)
        if not frisch:
            ausgabe("Datenlauf belegt – diese Runde plant mit den vorhandenen Daten")
    erg: dict[str, Entscheidung | None] = {}
    beginn = time.perf_counter()
    schreibend = namen is not None and schreiber is not None
    # geladene Minuten für diese Runde behalten: Jeder Raum braucht auch die Fühler der
    # anderen Räume; ohne den Zwischenspeicher würde jede Tabelle viermal gelesen
    with zwischenspeicher():
        for k in RAEUME:
            z = zustand.setdefault(k, RaumZustand())
            schalter = (zustaende.get(namen.schalter[k]) or {}).get("state") if namen else None
            steuert = schreibend and schalter == "on"
            puls_laeuft = namen is not None and (
                zustaende.get(namen.puls[k]) or {}).get("state") == "on"
            z.schalter = schalter
            z.steuert_seit = (z.steuert_seit or jetzt) if steuert else None
            z.takt = {
                "zeit": jetzt.isoformat(), "schalter": schalter, "steuert": bool(steuert),
                "schalter_seit": (zustaende.get(namen.schalter[k]) or {}).get("last_changed")
                if namen else None,
                "steuert_seit": z.steuert_seit, "puls_laeuft": bool(puls_laeuft),
                "art": "fehler", "grund": "",
                "letzter_puls": z.pulse[-1][0] if z.pulse else None}
            if schreibend and schalter not in ("on", "off"):
                z.takt |= {"art": "warten", "grund": "Schalter nicht lesbar"}
                _zaehle(z, jetzt)
                # Schalter nicht lesbar: Nach 5 min vorsorglich ausschalten (löst den Push aus)
                z.schalter_unbekannt_seit = z.schalter_unbekannt_seit or jetzt
                if _minuten(jetzt, z.schalter_unbekannt_seit) > NICHT_GESTEUERT_MIN:
                    _gib_zurueck(eng, schreiber, k, jetzt, ausgabe,
                                 f"Schalterzustand seit {NICHT_GESTEUERT_MIN} min nicht lesbar")
                    z.schalter_unbekannt_seit = jetzt
                erg[k] = None
                continue
            z.schalter_unbekannt_seit = None
            try:
                erg[k] = _raum(eng, k, z, steuert, puls_laeuft, zustaende, schreiber, namen,
                               jetzt, ausgabe)
                z.letzter_erfolg = jetzt
                frei = max(z.gesperrt_bis, jetzt) if z.gesperrt_bis is not None else jetzt
                z.takt |= {"naechster_puls_ab": frei,
                           "letzter_puls": z.pulse[-1][0] if z.pulse else None}
                _zaehle(z, jetzt)
            except Exception as e:  # noqa: BLE001 – ein Raum darf die anderen nicht aufhalten
                erg[k] = None
                fehler = f"{type(e).__name__}: {e}"[:300]
                ausgabe(f"{k}: Fehler {fehler}")
                protokolliere(eng, k, "fehler", steuert, {"fehler": fehler})
                z.takt |= {"art": "fehler", "grund": fehler}
                _zaehle(z, jetzt)
                seit = z.letzter_erfolg or z.steuert_seit or jetzt
                if steuert and _minuten(jetzt, max(seit, z.steuert_seit or seit)) > \
                        NICHT_GESTEUERT_MIN:
                    _gib_zurueck(eng, schreiber, k, jetzt, ausgabe,
                                 f"Dienst kann den Raum seit über {NICHT_GESTEUERT_MIN} min "
                                 f"nicht steuern ({type(e).__name__})")
    dauer = time.perf_counter() - beginn
    if dauer > ZIEL_RECHENZEIT_S:
        ausgabe(f"Planung aller Räume brauchte {dauer:.1f} s (Ziel: unter "
                f"{ZIEL_RECHENZEIT_S:.0f} s)")
    gedrueckt = None
    if schreiber is not None:
        try:
            schreiber.lebenszeichen()
            gedrueckt = True
        except Exception as e:  # noqa: BLE001 – ohne Lebenszeichen übernimmt der Wächter
            gedrueckt = False
            ausgabe(f"Lebenszeichen fehlgeschlagen: {type(e).__name__}")
    schreibe_takt(zustand, jetzt, dauer, gedrueckt, frisch)
    return erg


def hole_daten(ha, eng, warte_s: float | None = None) -> bool:
    """Neues aus Home Assistant holen und das Minutenraster fortschreiben. Hält ein anderer
    Datenlauf die Sperre, wird bis zu `warte_s` gewartet; False, wenn es dabei bleibt (dann
    plant die Runde mit den vorhandenen Daten)."""
    still = lambda s: None
    ende = time.monotonic() + (SPERRE_WARTEN_S if warte_s is None else warte_s)
    rest = lambda: max(ende - time.monotonic(), 0.0)
    try:
        exportiere_db(ha, eng, parquet=False, ausgabe=still, warten=rest())
        bereite_auf(eng, ausgabe=still, warten=rest())
    except db.LaeuftSchon:
        return False
    return True


def _minuten(jetzt: pd.Timestamp, seit: pd.Timestamp) -> float:
    return (jetzt - seit).total_seconds() / 60.0


def _gib_zurueck(eng, schreiber: Schreiber, k: str, jetzt: pd.Timestamp, ausgabe,
                 grund: str) -> None:
    """Raum an den Blueprint zurückgeben (Grund in den Helfer, Schalter aus) und festhalten."""
    try:
        schreiber.zurueck(k, f"{jetzt:%d.%m. %H:%M} Dienst: {grund}")
    except Exception as e:  # noqa: BLE001 – dann bleibt nur der Wächter
        ausgabe(f"{k}: Rückschaltung fehlgeschlagen ({type(e).__name__}) – {grund}")
        return
    protokolliere(eng, k, "zurueck", True, {"grund": grund})
    ausgabe(f"{k}: zurück an den Blueprint – {grund}")


def _raum(eng, k: str, z: RaumZustand, steuert: bool, puls_laeuft: bool, zustaende: dict,
          schreiber: Schreiber | None, namen: Namen | None, jetzt: pd.Timestamp,
          ausgabe) -> Entscheidung | None:
    d = lade_raumdaten(k, eng=eng)
    alter = (jetzt - d.index[-1]).total_seconds() / 60
    m, c, modell_id = aktives_modell(eng, k)
    if modell_id != z.modell_id:
        # festhalten, mit welchem Modell geplant wird – auch den Wechsel mitten am Tag nach
        # dem Nachtraining (alt = None: erste Runde nach dem Start des Dienstes)
        protokolliere(eng, k, "modell", steuert, {"alt": z.modell_id, "neu": modell_id})
        if z.modell_id is not None:
            ausgabe(f"{k}: aktives Modell gewechselt: #{z.modell_id} → #{modell_id}")
        z.modell_id = modell_id
    soll = soll_wert(zustaende, k, namen)
    r = RAEUME[k]
    ist = {"ventil": _zahl(zustaende, f"number.thermostat_{r}_valve_opening_degree"),
           "hvac_action": ((zustaende.get(f"climate.thermostat_{r}") or {})
                           .get("attributes") or {}).get("hvac_action"),
           "fuehler": _zahl(zustaende, f"sensor.temperatursensor_{r}_temperature"),
           **_motor(zustaende, r)}
    z.takt |= {"soll": soll, "fuehler": ist["fuehler"], "ventil": ist["ventil"],
               "hvac_action": ist["hvac_action"], "daten_alter_min": round(alter, 1),
               "modell_id": modell_id}
    # ausgelösten Puls prüfen: Hat das Ventil geöffnet, heizt das Thermostat, ist wieder zu?
    if z.kontrolle is not None:
        ende = z.kontrolle["start"] + pd.Timedelta(seconds=z.kontrolle["dauer_s"])
        phase = "läuft" if jetzt < ende else "danach"
        # echte Rückmeldung: Hat der Motor nach dem Öffnen bzw. nach dem Schließen gemeldet?
        bewegt = motor_bewegt(ist["motor_gemeldet"],
                              z.kontrolle["start"] if phase == "läuft" else ende)
        protokolliere(eng, k, "kontrolle", steuert, {
            "phase": phase, **ist, "puls_laeuft": puls_laeuft, "motor_bewegt": bewegt})
        if phase == "danach" and bewegt is False and jetzt >= ende + pd.Timedelta(minutes=1):
            ausgabe(f"{k}: Achtung – nach dem Schließen-Befehl keine Meldung des Ventilmotors")
        if jetzt >= ende + pd.Timedelta(minutes=2):
            z.kontrolle = None
    # Abbruch-Kriterien nur für gesteuerte Räume
    if steuert and schreiber is not None and alter <= MAX_ALTER_MIN:
        lg = lage(d, m, soll, z.pulse, z.steuert_seit)
        test = testwert(k)
        if test is not None:  # Abbruch-Test: ein vorgegebener Wert statt des gemessenen
            lg = dataclasses.replace(lg, fuehler_alter_min=float(test["fuehler_alter_min"]))
        grund = abbruch.pruefe(lg)
        if grund and test is not None:
            grund += " (Abbruch-Test mit Testwert)"
        if grund:
            text_ = f"{jetzt:%d.%m. %H:%M} Dienst: {grund}"
            schreiber.zurueck(k, text_)
            protokolliere(eng, k, "zurueck", True, {"grund": grund})
            ausgabe(f"{k}: zurück an den Blueprint – {grund}")
            z.takt |= {"art": "zurueck", "grund": grund}
            return None
        # Über dem Soll nach einem Puls, aber seit dem Puls wurde gekocht: Der Raum bleibt beim
        # Modell. Einmal je Vorfall festhalten, damit man später sieht, wie oft das greift.
        ausnahme = abbruch.ausnahme(lg)
        if ausnahme and not z.ausnahme:
            protokolliere(eng, k, "ausnahme", True, {"grund": ausnahme})
            ausgabe(f"{k}: {ausnahme}")
        z.ausnahme = bool(ausnahme)
        # Hinweis ohne Rückschaltung: Der Raum steigt ohne eigenes Heizen (Ventil prüfen)
        hinweis = abbruch.hinweis(lg)
        if hinweis and (z.hinweis_zeit is None or _minuten(jetzt, z.hinweis_zeit)
                        >= abbruch.HINWEIS_ABSTAND_MIN):
            hinweis += "; " + ventil_hinweis(ist, d)
            z.hinweis_zeit = jetzt
            try:
                schreiber.hinweis(k, hinweis_text(hinweis, jetzt))
            except Exception as e:  # noqa: BLE001 – ein Hinweis darf die Regelung nicht aufhalten
                ausgabe(f"{k}: Hinweis nicht geschrieben ({type(e).__name__})")
            protokolliere(eng, k, "hinweis", True, {"grund": hinweis})
            ausgabe(f"{k}: Hinweis – {hinweis}")
    elif not steuert:
        z.ausnahme = False  # der Blueprint steuert: ein späterer Vorfall wird wieder notiert
    if alter > MAX_ALTER_MIN:
        if steuert and schreiber is not None and alter > DATEN_FEHLEN_MIN:
            grund = f"seit {alter:.0f} min keine frischen Daten"
            _gib_zurueck(eng, schreiber, k, jetzt, ausgabe, grund)
            z.takt |= {"art": "zurueck", "grund": grund}
            return None
        _warten(eng, k, z, steuert, jetzt, f"Daten {alter:.0f} min alt", {})
        z.takt |= {"art": "warten", "grund": f"Daten {alter:.0f} min alt"}
        return None
    if soll_hebt_auf(z.gesperrt_bis, jetzt, puls_laeuft, soll, z.soll_bei_puls):
        # höheres Soll als beim letzten Puls: Das ist ein neuer Auftrag. Nicht auf die Spitze
        # des alten Pulses warten (seine Wärme kennt das Modell und rechnet sie mit).
        ausgabe(f"{k}: Soll von {z.soll_bei_puls:.1f} auf {soll:.1f} °C erhöht – Sperre "
                f"bis {z.gesperrt_bis:%H:%M} aufgehoben")
        z.gesperrt_bis = None
    if warten := wartegrund(jetzt, z.gesperrt_bis, puls_laeuft):
        # ein Puls läuft oder wirkt nach: nicht neu planen. Läuft er noch, sein Ende nachstellen
        z.takt |= {"art": "warten", "grund": warten}
        if puls_laeuft and steuert and schreiber is not None and namen is not None:
            try:
                _fuehre(eng, k, z, d, m, c, soll, zustaende, schreiber, namen, jetzt, ausgabe)
            except Exception as e:  # noqa: BLE001 – dann endet der Puls, wie er geplant war
                ausgabe(f"{k}: Nachstellen im Puls fehlgeschlagen ({type(e).__name__}: {e})")
        return None
    seit_puls = (_minuten(jetzt, z.pulse[-1][0] + pd.Timedelta(seconds=z.pulse[-1][1]))
                 if z.pulse else None)
    # so viele Sekunden nach dem Beginn der letzten Datenminute würde ein Puls ausgelöst
    versatz = max((jetzt - d.index[-1]).total_seconds() + RUNDE_BIS_PULS_S, 0.0)
    e = plane(d, m, c, soll, seit_puls_min=seit_puls, versatz_s=versatz)
    kurve = [x for x in e.verlauf[:90] if np.isfinite(x)]
    z.takt |= {"art": "kein_puls", "grund": e.grund, "temperatur": e.temperatur,
               "hoechster": max(kurve) if kurve else None,
               "tiefster": min(kurve) if kurve else None, "rechenzeit_ms": e.rechenzeit_ms}
    if e.art != "puls":
        _warten(eng, k, z, steuert, jetzt, e.grund, {
            "soll": soll, "temperatur": e.temperatur, "ohne_puls": e.ohne_puls,
            "kosten": e.kosten, "kosten_nichts": e.kosten_nichts, "kandidaten": e.kandidaten,
            "modell_id": modell_id,
            "rechenzeit_ms": e.rechenzeit_ms, "ram_mb": e.ram_mb, "plaene": e.plaene})
        return e
    daten = e.als_dict() | {"modell_id": modell_id, "vorher": ist}
    if steuert and schreiber is not None:
        schreiber.puls(k, e.oeffnung, e.dauer_s)
        z.pulse.append((jetzt, e.dauer_s))
        # für die Kontrolle danach und fürs Nachstellen im Puls (`_fuehre`): was geplant war
        # und was die Vorhersage vom Pulsbeginn je Minute erwartet
        z.kontrolle = {"start": jetzt, "dauer_s": e.dauer_s, "plan_s": e.dauer_s,
                       "oeffnung": e.oeffnung, "temperatur": e.temperatur,
                       "verlauf": list(e.verlauf), "start_ha": None}
    protokolliere(eng, k, "puls", steuert, daten)
    z.gesperrt_bis = sperre_bis(jetzt, e.spitze_min)
    z.soll_bei_puls = soll if np.isfinite(soll) else None
    z.takt |= {"art": "puls" if steuert and schreiber is not None else "probe",
               "grund": f"{e.oeffnung} % für {e.dauer_s} s", "spitze": e.spitze,
               "spitze_min": e.spitze_min, "oben": e.oben}
    z.letzter_grund = ""
    ausgabe(f"{k}: {'Puls' if steuert else 'Probe'} {e.oeffnung} % für {e.dauer_s} s "
            f"(jetzt {e.temperatur:.2f}, Soll {soll:.1f}, Spitze {e.spitze:.2f} in "
            f"{e.spitze_min} min, obere Grenze {e.oben:.2f})")
    return e


FUEHREN_FRUEHESTENS_S = 45  # so kurz nach dem Auslösen wird noch nicht nachgestellt
SOFORT_S = 3.0  # „jetzt schließen“: Ende so viele Sekunden nach dem Zeitpunkt der Rechnung
# So weit darf der Beginn des Pulses laut Home Assistant von dem des Dienstes abweichen. Weicht
# er weiter ab, gehört das Ende im Helfer nicht zu diesem Puls (z. B. Skript ohne den Helfer).
UHR_TOLERANZ_S = 90.0


def gestiegen_seit(d, start: pd.Timestamp) -> bool:
    """Hat der Fühler seit dem Beginn des Pulses (ab dessen Minute) eine steigende Meldung
    geschickt – einen Wert über dem letzten davor?"""
    ab = int(d.index.searchsorted(start.floor("min")))
    vorher = d.fuehler[:ab]
    vorher = vorher[np.isfinite(vorher)]
    seitdem = d.fuehler[ab:]
    seitdem = seitdem[np.isfinite(seitdem)]
    return bool(len(vorher) and len(seitdem) and float(seitdem.max()) > float(vorher[-1]) + 0.05)


def _fuehre(eng, k: str, z: RaumZustand, d, m, c: dict, soll: float, zustaende: dict,
            schreiber: Schreiber, namen: Namen, jetzt: pd.Timestamp, ausgabe,
            v: Vorgaben | None = None) -> None:
    """Den laufenden Puls nachstellen (PLAN.md „Der Regler führt den Puls“).

    Jede Runde, in der der Puls noch läuft: mit den Meldungen des Fühlers seit dem Öffnen die
    beste Restdauer rechnen (`planer.fuehre`) und das Ende im Helfer von Home Assistant neu
    setzen, wenn es sich um mindestens `fuehren_schritt_s` verschiebt. Das Puls-Skript
    schließt zu der Zeit im Helfer; ohne Nachricht des Dienstes bleibt es beim geplanten Ende.
    - Kürzen geht immer. Verlängern nur, wenn der Fühler seit dem Öffnen gestiegen ist.
    - „Ohne Wirkung“: Die Vorhersage vom Pulsbeginn erwartet schon `ohne_wirkung_k`, der
      Fühler ist aber nicht gestiegen. Dann schließen und nach `ohne_wirkung_sperre_min`
      neu planen (statt bis zur vorhergesagten Spitze zu warten).
    Der Beginn des Pulses nach der Uhr von Home Assistant ergibt sich aus dem Ende, das das
    Skript beim Start selbst gesetzt hat (Ende − geplante Dauer); das neue Ende wird von dort
    aus gezählt, die Uhren von Dienst und Home Assistant müssen also nicht gleich gehen."""
    v = v or Vorgaben()
    lauf = z.kontrolle
    if (not v.fuehren or lauf is None or "oeffnung" not in lauf or not namen.puls_ende
            or not np.isfinite(soll)):
        return
    ende_ha = _zahl(zustaende, namen.puls_ende[k], "timestamp")
    if not np.isfinite(ende_ha):
        return
    start = lauf["start"]
    if lauf.get("start_ha") is None:
        start_ha = ende_ha - float(lauf["dauer_s"])
        if abs(start_ha - start.timestamp()) > UHR_TOLERANZ_S:
            return
        lauf["start_ha"] = start_ha
    offen_s = (jetzt - start).total_seconds()
    alt = float(lauf["dauer_s"])
    if offen_s < FUEHREN_FRUEHESTENS_S or offen_s >= alt - 5.0:
        return
    gestiegen = gestiegen_seit(d, start)
    verlauf = lauf.get("verlauf") or []
    erwartet = (float(verlauf[min(int(offen_s // 60), len(verlauf) - 1)] - lauf["temperatur"])
                if verlauf else 0.0)

    def setze(neu: float, art: str, daten: dict, text_: str) -> None:
        schreiber.puls_ende(k, lauf["start_ha"], neu)
        lauf["dauer_s"] = neu
        if z.pulse and z.pulse[-1][0] == start:
            z.pulse[-1] = (start, round(neu))
        protokolliere(eng, k, "fuehren", True, {
            "art": art, "alt_s": alt, "neu_s": neu, "plan_s": lauf.get("plan_s"),
            "offen_s": offen_s, "soll": soll, "gestiegen": gestiegen, "erwartet": erwartet,
            **daten})
        z.takt |= {"grund": f"Puls läuft – {text_}"}
        ausgabe(f"{k}: {text_}")

    if not gestiegen and erwartet >= v.ohne_wirkung_k:
        neu = max(offen_s + SOFORT_S, 5.0)
        setze(neu, "ohne_wirkung", {},
              f"Puls ohne Wirkung – Ventil zu nach {neu:.0f} s statt {alt:.0f} s (erwartet "
              f"+{erwartet:.1f} K, keine steigende Meldung)")
        z.gesperrt_bis = jetzt + pd.Timedelta(minutes=v.ohne_wirkung_sperre_min)
        return
    versatz = max((jetzt - d.index[-1]).total_seconds() + RUNDE_BIS_PULS_S, 0.0)
    f = fuehre(d, m, c, soll, lauf["oeffnung"] / 100.0, offen_s, v, versatz,
               max_rest_s=v.dauer_max_s - offen_s)
    neu = offen_s + (f.rest_s if f.rest_s >= v.fuehren_raster_s else SOFORT_S)
    neu = float(min(max(neu, 5.0), v.dauer_max_s))
    z.takt |= {"fuehren": {"rest_s": f.rest_s, "spitze": f.spitze, "dauer_s": alt,
                           "spitze_sofort": f.spitze_sofort}}
    if abs(neu - alt) < v.fuehren_schritt_s or (neu > alt and not gestiegen):
        return
    setze(neu, "kuerzen" if neu < alt else "verlaengern", {
        "rest_s": f.rest_s, "temperatur": f.temperatur, "spitze": f.spitze,
        "spitze_min": f.spitze_min, "oben": f.oben, "spitze_sofort": f.spitze_sofort},
        f"Puls {'verkürzt' if neu < alt else 'verlängert'}: {alt:.0f} → {neu:.0f} s (jetzt "
        f"{f.temperatur:.2f}, Soll {soll:.1f}, Spitze {f.spitze:.2f} in {f.spitze_min} min, "
        f"obere Grenze {f.oben:.2f})")
    z.gesperrt_bis = sperre_bis(jetzt, f.spitze_min)


def _warten(eng, k: str, z: RaumZustand, steuert: bool, jetzt: pd.Timestamp, grund: str,
            daten: dict) -> None:
    """Warten nur protokollieren, wenn sich der Grund ändert oder alle 15 min („Puls in
    … min geplant“ zählt dabei als ein Grund)."""
    alt = z.letzter_eintrag is None or (jetzt - z.letzter_eintrag) >= pd.Timedelta(
        minutes=WARTEN_NEU_MIN)
    kurz = lambda g: "Puls geplant" if g.startswith("Puls in") else g
    if kurz(grund) != kurz(z.letzter_grund) or alt:
        protokolliere(eng, k, "plan", steuert, {"grund": grund, **daten})
        z.letzter_grund, z.letzter_eintrag = grund, jetzt


def lauf(eng, ha, schreiber: Schreiber | None, namen: Namen | None, ausgabe=print,
         runden: int | None = None, schlafe=time.sleep) -> None:
    """Die Schleife des Dienstes. `runden`: nach so vielen Runden enden (Tests, Probe)."""
    jetzt = pd.Timestamp.now(tz=TZ)
    zustand = {k: RaumZustand(pulse=p) for k, p in lade_pulse(
        eng, jetzt - pd.Timedelta(minutes=RUECKBLICK_MIN)).items()}
    lade_zaehler(zustand, jetzt)
    sperren = lade_sperren(eng, jetzt - pd.Timedelta(minutes=RUECKBLICK_MIN))
    for k, (bis, soll_puls) in sperren.items():
        if k in zustand and bis > jetzt:
            zustand[k].gesperrt_bis, zustand[k].soll_bei_puls = bis, soll_puls
            ausgabe(f"{k}: nach dem Puls vor dem Neustart gesperrt bis {bis:%H:%M}")
    for k, zeit in lade_hinweise(eng, jetzt - pd.Timedelta(
            minutes=abbruch.HINWEIS_ABSTAND_MIN)).items():
        if k in zustand:
            zustand[k].hinweis_zeit = zeit
    ausgabe("Regler gestartet: " + ("mit Schreibzugriff über die Erlaubnisliste"
                                    if schreiber is not None else "nur Probe, kein Schreiben"))
    n = 0
    while runden is None or n < runden:
        jetzt = pd.Timestamp.now(tz=TZ)
        try:
            runde(eng, ha, schreiber, namen, zustand, jetzt, ausgabe)
        except Exception as e:
            if fehlertext(e)[1]:
                raise  # Zugang abgelehnt: nicht weiter versuchen (Sperre der Adresse)
            ausgabe(f"Runde fehlgeschlagen: {type(e).__name__}: {e}")
        n += 1
        if runden is not None and n >= runden:
            break
        jetzt = pd.Timestamp.now(tz=TZ)
        schlafe(max(5.0, TAKT_S - (jetzt.second + jetzt.microsecond / 1e6) + VERSATZ_S)
                if jetzt.second >= VERSATZ_S else VERSATZ_S - jetzt.second)

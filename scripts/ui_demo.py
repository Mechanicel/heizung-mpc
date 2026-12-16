"""Neue Oberfläche mit erfundenen Daten ansehen – ohne Datenbank, Home Assistant und Anmeldung.

    python scripts/ui_demo.py [port]        (Standard 8099, nur 127.0.0.1)
    python scripts/ui_demo.py 8099 stoerung (Rückgabe, stummer Fühler, gescheiterter Lauf …)

Ersetzt nur die Abfragen; Planer, Regelgüte und Seiten sind die echten.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

WURZEL = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(WURZEL / "src"), str(WURZEL / "tests")]
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8099
STOERUNG = "stoerung" in sys.argv[2:]
os.environ["APP_MODE"] = "prod" if STOERUNG or "prod" in sys.argv[2:] else "dev"
os.environ.pop("DEPLOY_PROTOKOLL", None)

import beispielraum as bsp
from fastapi.responses import HTMLResponse
from nicegui import app, ui

from heizung_mpc import abfragen
from heizung_mpc.ansicht import betrieb, jetzt, modell, zeitleiste
from heizung_mpc.konfig import TZ, lade_konfig
from heizung_mpc.modelltabelle import baue_tabelle
from heizung_mpc.regler.planer import KEIN_PULS

JETZT = pd.Timestamp.now(tz=TZ).floor("min")
m = lambda h, mi=0: 60 * h + mi
nun = JETZT.hour * 60 + JETZT.minute
RAEUME = {
    "WZ": bsp.raum(JETZT, saat=3),
    "SZ": bsp.raum(JETZT, soll=((0, 16.0), (m(8), 18.0), (m(23), 16.0)), leistung=4.0, verlust=0.22,
                   fenster=(m(8, 50), m(9, 5)), saat=8),
    "KU": bsp.raum(JETZT, soll=((0, 17.0), (max(nun - 24, 1), 19.0)), kochen=(m(12, 48), m(13, 26)),
                   saat=5),
    "AZ": bsp.raum(JETZT, soll=((0, 17.0), (m(10), 20.0)), verlust=0.34,
                   blueprint_ab=JETZT - pd.Timedelta(hours=3), saat=11)}
D = {k: bsp.raumdaten(k, r.df) for k, r in RAEUME.items()}
MODELL = bsp.modell()


def protokoll(k: str) -> list[dict]:
    ab = JETZT - pd.Timedelta(hours=3)
    return [{"ts": p["ts"], "art": "puls", "steuert": not (k == "AZ" and p["ts"] >= ab), "daten": p}
            for p in RAEUME[k].pulse]


def letzter_puls(_eng, k, bis):
    return next((p for p in reversed(protokoll(k)) if p["ts"] < bis), None)


def regler_takt():
    if not STOERUNG and os.environ["APP_MODE"] != "prod":
        return {}
    jetzt_ = pd.Timestamp.now(tz=TZ)
    r = {}
    for k, d in D.items():
        an = not (k == "AZ" or (STOERUNG and k == "WZ"))
        r[k] = {"zeit": jetzt_.isoformat(), "schalter": "on" if an else "off", "steuert": an,
                "schalter_seit": (JETZT - pd.Timedelta(hours=3)).isoformat(), "art": "kein_puls",
                "grund": "Fühler meldet über Soll" if k == "SZ" else KEIN_PULS, "ventil": 0.0,
                "hvac_action": "idle", "daten_alter_min": 0.2, "puls_laeuft": False,
                "naechster_puls_ab": (jetzt_ + pd.Timedelta(minutes=9 if k == "WZ" else 0)).isoformat(),
                "fuehler": float(d.fuehler[-1]), "zaehler_tag": f"{jetzt_:%Y-%m-%d}",
                "zaehler": {f"kein_puls: {KEIN_PULS}": 182, "warten: wartet auf die Spitze": 96}}
    return {"zeit": jetzt_.isoformat(), "lebenszeichen": True, "daten_frisch": True, "raeume": r}


def regler_stand(_eng):
    takt, erg = regler_takt(), {}
    for k in RAEUME:
        p = protokoll(k)
        erg[k] = {"letzter": p[-1] if p else None, "puls": p[-1] if p else None, "zurueck": None,
                  "heute": {"pulse": 5, "probe": 0, "fehler": 0, "zurueck": 0},
                  "takt": (takt.get("raeume") or {}).get(k), "runde": takt,
                  "gemessen_max": float(D[k].fuehler[-60:].max())}
    return erg


def rueckgaben(_eng, _takt=None):
    if not STOERUNG:
        return {}
    return {"WZ": {"ts": JETZT - pd.Timedelta(minutes=8),
                   "grund": "Überschwingen: 20,6 °C bei Soll 20,0 °C nach eigenem Heizen"}}


def tabelle(_eng, quelle="endmodell", vergleich=False, versuch=False):
    werte = {"WZ": {"tau_hk": 16.0}, "SZ": {"tau_hk": 29.0}, "KU": {"g_sonne": 0.0}, "AZ": {}}
    mo = {k: {"struktur": "LHW", "werte": MODELL.werte | w, "sigma": {}, "zusatz": ["u0"],
              "c": bsp.KALIBRIERUNG} for k, w in werte.items()}
    alt = {k: x | {"werte": x["werte"] | {"tau_lade": x["werte"]["tau_lade"] * 1.2}}
           for k, x in mo.items()}
    return {"raeume": list(mo), "namen": {}, "gruppen": baue_tabelle(mo, alt), "roh": {},
            "erstellt": dict.fromkeys(mo, JETZT - pd.Timedelta(hours=5)),
            "strukturen": dict.fromkeys(mo, "LHW"), "modell_ids": dict(zip(mo, (49, 50, 51, 52),
                                                                         strict=True)),
            "versuch": {}}


def bewertung(_eng, _auswahl="realistisch", _horizont=60):
    roh = {"WZ": (212, .83, .13, .94, .38, .58, .27, .61, .24, "✔ ✔ ✔ ✔"),
           "SZ": (205, .92, .09, .95, .29, .77, .16, .74, .17, "✔ ✔ ✔ ✔"),
           "KU": (198, .75, .17, .91, .44, .63, .24, .66, .23, "✘ ✔ ✘ ✘"),
           "AZ": (201, .81, .15, .88, .36, .70, .18, .66, .17, "✔ ✘ ✔ ✘")}
    namen = ("n", "Modell ±0,2", "Modell MAE", "Intervall trifft", "Intervall ±", "bleibt ±0,2",
             "bleibt MAE", "Blueprint ±0,2", "Blueprint MAE", "Kriterien")
    z = []
    for k, w in roh.items():
        for i, zr in enumerate(("alle Testtage", "2030-01-10", "2030-01-11", "2030-01-12",
                                "2030-01-13", "Training")):
            for sit in ("Änderung", "ruhig", "alle"):
                x = dict(zip(namen, w, strict=True))
                x["Modell ±0,2"] += 0.02 * (i - 2) if i else 0
                z.append({"raum": k, "zeitraum": zr, "situation": sit, **x})
    return pd.DataFrame(z)


def nachtraining(_eng):
    r = [{"raum": k, "name": n, "modell_id": i, "aktiviert": True, "bisher": a, "neu": b,
          "grund": "", "spruenge": ["Rauschen Heizkörper von 0,08 auf 0,31 K/√min"]
          if STOERUNG and k == "KU" else []}
         for k, n, i, a, b in (("WZ", "Wohnzimmer", 49, .20, .19), ("SZ", "Schlafzimmer", 50, .09, .09),
                               ("KU", "Küche", 51, .19, .18), ("AZ", "Arbeitszimmer", 52, .16, .16))]
    return {"start": JETZT, "ende": JETZT.normalize() + pd.Timedelta(hours=4, minutes=32), "raeume": r}


def laeufe(_eng, _n=8, naechtlich=False):
    t = JETZT.normalize() + pd.Timedelta(hours=4, minutes=30)
    return pd.DataFrame([{"id": 2, "art": "nachtraining", "start": t, "ende": t + pd.Timedelta(
        seconds=41), "status": "ok", "meldung": "4 Räume nachtrainiert"},
        {"id": 1, "art": "bewerten", "start": t, "ende": t + pd.Timedelta(seconds=11),
         "status": "fehler" if STOERUNG else "ok", "meldung": "4 Räume bewertet"}])


abfragen.letzter_puls, abfragen.regler_takt, abfragen.regler_stand = letzter_puls, regler_takt, regler_stand
abfragen.offene_rueckgaben, abfragen.letzte_laeufe = rueckgaben, laeufe
abfragen.entscheidungen = lambda _e, k, _n=12: list(reversed(protokoll(k)[-8:]))
abfragen.letzter_zeitpunkt = lambda _e: D["WZ"].index[-1]
abfragen.lauf_probleme = lambda _e, _j=None: [] if not STOERUNG else [
    {"art": "bewerten", "start": JETZT.normalize() + pd.Timedelta(hours=4, minutes=30),
     "meldung": "ValueError: Beispiel", "problem": "fehler"}]
abfragen.bewertung = bewertung
abfragen.deploy_eintraege = lambda _d, _n=60: [
    {"zeit": JETZT - pd.Timedelta(hours=14), "commit": "abc1234", "ergebnis": "ok",
     "meldung": "deployt"}]
for modul in (jetzt, zeitleiste):
    modul.raumdaten = lambda _e: D
    modul.aktives_modell = lambda _e, _k: (MODELL, bsp.KALIBRIERUNG, 49)
betrieb.nachtraining, modell.modelltabelle = nachtraining, tabelle

from heizung_mpc.ui.neu import betrieb_seite, jetzt_seite, modell_seite, raeume_seite, rahmen
from heizung_mpc.ui.neu.anmeldung import formular

modell_seite.dbm.lade_protokoll = lambda _e: {"gemeinsam": {"a_c1": 0.1, "a_s1": -0.1, "a_c2": 0.05,
                                                            "a_s2": 0.02}}
if STOERUNG:
    D["AZ"].df.loc[D["AZ"].df.index[-1], "lebenszeichen_alter_min"] = 185.0
konfig = lade_konfig()
rahmen.vorbereiten(konfig)
jetzt_seite.einrichten(None)
raeume_seite.einrichten(None)
modell_seite.einrichten(None)
betrieb_seite.einrichten(None, konfig)
if konfig.app_mode != "prod":
    from heizung_mpc.ui import kandidaten_seite, labor_auswertungen, stoerfaktor_seite
    from heizung_mpc.ui.neu import labor_seite

    kandidaten_seite.abfragen.kandidaten_stand = lambda: None
    stoerfaktor_seite.sichtbar = lambda _e: False
    labor_auswertungen.dbm.lade_diagnose = lambda _e, _k, _s: None
    labor_seite.einrichten(None)


@app.get("/login")
def login() -> HTMLResponse:  # nur ansehen: prüft und speichert nichts
    feld = ('<label for="p">Passwort</label><input id="p" name="passwort" type="password" '
            'autocomplete="current-password" required>')
    return HTMLResponse(formular("Anmelden", feld))


ui.run(host="127.0.0.1", port=PORT, title="Heizung", language="de", reload=False, show=False,
       show_welcome_message=False)

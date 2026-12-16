"""Abfragen für die Oberfläche – ohne UI-Abhängigkeit (liefern Tabellen und Werte).

Die Oberfläche (`ui/`) ruft nur diese und die übrigen Paketfunktionen auf.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

import pandas as pd
from sqlalchemy import Engine, text

from .db import rohwerte
from .entitaeten import FENSTER, RAEUME, RAUMNAMEN, eigene_fensterkontakte
from .konfig import TZ


def uebersicht(eng: Engine) -> dict:
    """Stand der Datenbank: letzte Minute je Raum, Export-Stand, aktive Modelle."""
    with eng.connect() as c:
        zeilen = c.execute(text(
            "SELECT DISTINCT ON (raum) raum, ts, fuehler_korr, soll, thermostat_aus, ventil, "
            "heizt, fenster_offen, feuchte, modus, hvac_action, fuehler_lebt "
            "FROM minuten ORDER BY raum, ts DESC")).mappings().all()
        modelle = c.execute(text(
            "SELECT raum, struktur, erstellt FROM modelle WHERE stufe = 'final' AND aktiv"
        )).mappings().all()
    raeume = {}
    for z in zeilen:
        raeume[z["raum"]] = {
            "name": RAUMNAMEN.get(z["raum"], z["raum"]),
            "ts": pd.Timestamp(z["ts"]).tz_convert(TZ),
            "temperatur": z["fuehler_korr"],
            "soll": None if z["thermostat_aus"] else z["soll"],
            "thermostat_aus": bool(z["thermostat_aus"]),
            "ventil": z["ventil"], "heizt": bool(z["heizt"]),
            "fenster_offen": bool(z["fenster_offen"]), "feuchte": z["feuchte"],
            "fuehler_lebt": bool(z["fuehler_lebt"]),
        }
    stand = rohwerte.export_ende(eng)
    return {
        "raeume": {k: raeume[k] for k in RAEUME if k in raeume},
        "export_stand": None if stand is None else stand.tz_convert(TZ),
        "modelle": {m["raum"]: {"struktur": m["struktur"],
                                "erstellt": pd.Timestamp(m["erstellt"]).tz_convert(TZ)}
                    for m in modelle},
    }


def letzte_laeufe(eng: Engine, anzahl: int = 8, naechtlich: bool = False) -> pd.DataFrame:
    """Letzte Datenläufe. `naechtlich`: ohne die Abrufe und Aufbereitungen, die der Regler
    jede Minute startet (sonst stünde nur das in der Liste) – außer sie sind gescheitert."""
    bedingung = ("WHERE art NOT IN ('export', 'aufbereiten') OR status = 'fehler' "
                 if naechtlich else "")
    with eng.connect() as c:
        df = pd.read_sql(text(
            "SELECT id, art, start, ende, status, meldung FROM laeufe " + bedingung
            + "ORDER BY id DESC LIMIT :n"), c, params={"n": anzahl})
    for spalte in ("start", "ende"):
        df[spalte] = pd.to_datetime(df[spalte], utc=True).dt.tz_convert(TZ)
    return df


TAEGLICH = ("export", "aufbereiten", "bewerten", "nachtraining")
TAEGLICH_MAX_ALTER_H = 26


def lauf_probleme(eng: Engine, jetzt: pd.Timestamp | None = None) -> list[dict]:
    """Was beim täglichen Lauf gerade nicht stimmt (je Schritt zählt nur der jüngste Lauf):
    problem = „fehler“ (gescheitert), „haengt“ (seit über 6 h nicht fertig), „alt“ (letzter
    erfolgreicher Abruf älter als 26 h, oder noch keiner) oder „hinweis“ (Nachtraining: Modell
    nicht aktiviert oder Größe gesprungen); dazu art, start, meldung."""
    jetzt = jetzt or pd.Timestamp.now(tz=TZ)
    with eng.connect() as c:
        zeilen = c.execute(text(
            "SELECT DISTINCT ON (art) art, status, start, meldung FROM laeufe "
            "WHERE art = ANY(:a) ORDER BY art, id DESC"), {"a": list(TAEGLICH)}).all()
        letzter_ok = c.execute(text(
            "SELECT max(start) FROM laeufe WHERE art = 'export' AND status = 'ok'")).scalar()
    erg = []
    for z in zeilen:
        start = pd.Timestamp(z.start).tz_convert(TZ)
        eintrag = {"art": z.art, "start": start, "meldung": z.meldung or ""}
        if z.art == "nachtraining" and z.status == "ok" and any(
                marke in (z.meldung or "") for marke in ("nicht aktiviert", "Sprünge")):
            # Sicherung beim Nachtraining: abgelehntes Modell oder Sprung einer Größe
            erg.append(eintrag | {"problem": "hinweis"})
        if z.status == "fehler":
            erg.append(eintrag | {"problem": "fehler"})
        elif z.status != "ok" and jetzt - start > pd.Timedelta(hours=6):
            erg.append(eintrag | {"problem": "haengt"})
    letzter = None if letzter_ok is None else pd.Timestamp(letzter_ok).tz_convert(TZ)
    if letzter is None or jetzt - letzter > pd.Timedelta(hours=TAEGLICH_MAX_ALTER_H):
        erg.append({"art": "export", "start": letzter, "meldung": "", "problem": "alt"})
    return erg


def taeglicher_lauf(eng: Engine, jetzt: pd.Timestamp | None = None) -> list[str]:
    """Probleme des täglichen Laufs der Prod-Instanz als Text (leer = alles in Ordnung)."""
    jetzt = jetzt or pd.Timestamp.now(tz=TZ)
    probleme = []
    for p in lauf_probleme(eng, jetzt):
        start, art = p["start"], p["art"]
        if p["problem"] == "hinweis":
            probleme.append(f"Nachtraining am {start:%d.%m. %H:%M}: {p['meldung'][:400]}")
        elif p["problem"] == "fehler":
            probleme.append(f"{art} am {start:%d.%m. %H:%M} fehlgeschlagen: {p['meldung'][:160]}")
        elif p["problem"] == "haengt":
            probleme.append(f"{art} seit {start:%d.%m. %H:%M} nicht abgeschlossen")
        elif start is None:
            probleme.append("noch kein erfolgreicher Abruf aus Home Assistant")
        else:
            stunden = (jetzt - start).total_seconds() / 3600
            probleme.append(f"letzter erfolgreicher Abruf vor {stunden:.0f} Stunden "
                            "(erwartet: täglich)")
    return probleme


def deploy_eintraege(datei, anzahl: int = 60) -> list[dict]:
    """Deploy-Protokoll, neueste zuerst: zeit, commit (kurz), ergebnis, meldung."""
    import json

    if datei is None or not datei.exists():
        return []
    erg = []
    for z in datei.read_text(encoding="utf-8").splitlines()[-anzahl:]:
        try:
            e = json.loads(z)
            zeit = pd.Timestamp(e["zeit"]).tz_convert(TZ)
        except (ValueError, KeyError, TypeError):
            continue
        erg.append({"zeit": zeit, "commit": str(e.get("commit", ""))[:7],
                    "ergebnis": str(e.get("ergebnis", "")),
                    "meldung": str(e.get("meldung", ""))[:300]})
    return erg[::-1]


def letzter_zeitpunkt(eng: Engine) -> pd.Timestamp | None:
    """Letzte Minute mit aufbereiteten Daten (lokal)."""
    with eng.connect() as c:
        z = c.execute(text("SELECT max(ts) FROM minuten")).scalar()
    return None if z is None else pd.Timestamp(z).tz_convert(TZ)


def zeitraum_der_daten(eng: Engine) -> tuple[date, date] | None:
    """Erster und letzter Tag (lokal) mit aufbereiteten Daten."""
    with eng.connect() as c:
        z = c.execute(text("SELECT min(ts), max(ts) FROM minuten")).first()
    if z is None or z[0] is None:
        return None
    return (pd.Timestamp(z[0]).tz_convert(TZ).date(), pd.Timestamp(z[1]).tz_convert(TZ).date())


def tag(eng: Engine, raum: str, datum: date) -> pd.DataFrame:
    """Minutenraster eines Raums für einen lokalen Kalendertag."""
    von = datetime.combine(datum, time(0), tzinfo=TZ)
    return rohwerte.lade_minuten(eng, raum, pd.Timestamp(von),
                                 pd.Timestamp(von + timedelta(days=1)))


def live_werte(ha) -> dict[str, dict]:
    """Aktuelle Werte je Raum direkt aus Home Assistant (nur lesend: GET /api/states)."""
    zustaende = {s["entity_id"]: s for s in ha.get("/api/states")}

    def zahl(eid: str, attribut: str | None = None) -> float | None:
        s = zustaende.get(eid)
        if s is None:
            return None
        wert = s.get("attributes", {}).get(attribut) if attribut else s.get("state")
        try:
            return float(wert)
        except (TypeError, ValueError):
            return None

    erg = {}
    eigene = eigene_fensterkontakte()
    for k, r in RAEUME.items():
        klima = zustaende.get(f"climate.thermostat_{r}", {})
        # raumeigene Kontakte der privaten Konfiguration: offen, wenn mindestens einer offen ist
        kontakte = [zustaende.get(e, {}).get("state") for e in eigene.get(k, ())]
        fenster = ("on" if "on" in kontakte else "off") if any(
            z in ("on", "off") for z in kontakte) else zustaende.get(FENSTER[k], {}).get("state")
        erg[k] = {
            "temperatur": zahl(f"sensor.temperatursensor_{r}_temperature"),
            "soll": zahl(f"climate.thermostat_{r}", "temperature"),
            "modus": klima.get("state"),
            "hvac_action": klima.get("attributes", {}).get("hvac_action"),
            "ventil": zahl(f"number.thermostat_{r}_valve_opening_degree"),
            "fenster_offen": fenster == "on",
            "zeit": pd.Timestamp(klima["last_updated"]).tz_convert(TZ)
            if klima.get("last_updated") else None,
        }
    return erg


# ---------------------------------------------------------------- Bewertung

SITUATIONEN = ("ruhig", "Änderung", "alle")


def vorhersagen_aktiv(eng: Engine, auswahl: str, horizont: int) -> pd.DataFrame:
    """Vorhersagen der aktiven Endmodelle in der Form, die `vorhersagetest.kennzahlen` erwartet
    (y{h}, m{h}, hw{h}, bp{h}, pers, Situationen), mit Spalte `zeitraum` (Training/Testtag)."""
    from .db import modelle

    teile = []
    for k in RAEUME:
        fin = modelle.lade_final(eng, k)
        if fin is None:
            continue
        train_bis = pd.Timestamp(fin["train"][1]).tz_convert(TZ)
        with eng.connect() as c:
            # Vorhersagen des aktiven Modells, dazu die Testtage früherer aktiver Modelle
            # (nachts nachtrainiert): Jeder Tag zählt vom Modell, das zu seinem Beginn am
            # weitesten trainiert war – also immer ein Tag, den das Modell nicht kannte.
            v = pd.read_sql(text(
                "SELECT v.raum, v.start, v.wert, v.intervall_halb, v.blueprint, v.bleibt, "
                "v.ist, v.puls, v.morgens, v.nach_lueften, v.aenderung, m.train_bis, "
                "m.id AS modell_id FROM vorhersagen v JOIN modelle m ON m.id = v.modell_id "
                "WHERE m.raum = :r AND m.stufe = 'final' AND v.auswahl = :a "
                "AND v.horizont = :h AND (m.id = :m OR (NOT (m.zusatz ? 'versuch') "
                "AND m.zusatz ->> 'quelle' = 'nachtraining' AND v.start >= m.train_bis))"), c,
                params={"r": k, "m": fin["id"], "a": auswahl, "h": horizont})
        if v.empty:
            continue
        start = pd.to_datetime(v["start"], utc=True).dt.tz_convert(TZ)
        v["tag"] = start.dt.normalize()
        v["mtrain"] = pd.to_datetime(v["train_bis"], utc=True).dt.tz_convert(TZ)
        test = v[start >= v["mtrain"]]
        # je Tag das Modell mit dem spätesten Trainingsende, das den Tag noch nicht kannte
        bestes = test[test["mtrain"] <= test["tag"]].groupby("tag")["mtrain"].transform("max")
        behalten = (v["modell_id"] == fin["id"]) & (start < train_bis)
        behalten.loc[bestes.index] |= (test.loc[bestes.index, "mtrain"] == bestes)
        v, start = v[behalten], start[behalten]
        teile.append(pd.DataFrame({
            "raum": v["raum"], "start": start,
            "zeitraum": [("Training" if s < train_bis else f"{s:%Y-%m-%d}") for s in start],
            "satz": [("Training" if s < train_bis else f"Test {s:%d.%m.}") for s in start],
            f"y{horizont}": v["ist"], f"m{horizont}": v["wert"],
            f"hw{horizont}": v["intervall_halb"], f"bp{horizont}": v["blueprint"],
            "pers": v["bleibt"], "Puls": v["puls"].astype(bool),
            "morgens": v["morgens"].astype(bool), "nach Lüften": v["nach_lueften"].astype(bool),
            "Änderung": v["aenderung"].astype(bool), "ruhig": ~v["aenderung"].astype(bool),
            "alle": True,
        }))
    return pd.concat(teile, ignore_index=True) if teile else pd.DataFrame()


def bewertung(eng: Engine, auswahl: str = "realistisch", horizont: int = 60) -> pd.DataFrame:
    """Kennzahlen je Raum (und „alle“) × Zeitraum (Training, jeder Testtag, alle Testtage) ×
    Situation – mit denselben Formeln wie der Bericht (`vorhersagetest.kennzahlen`)."""
    from .bewertung.vorhersagetest import kennzahlen

    v = vorhersagen_aktiv(eng, auswahl, horizont)
    if v.empty:
        return pd.DataFrame()
    testtage = sorted(z for z in v["zeitraum"].unique() if z != "Training")
    zeitraeume = ["Training", *testtage] + (["alle Testtage"] if len(testtage) > 1 else [])
    zeilen = []
    for raum in [*[k for k in RAEUME if k in set(v["raum"])], "alle"]:
        vr = v if raum == "alle" else v[v["raum"] == raum]
        for zr in zeitraeume:
            vz = vr[vr["zeitraum"] != "Training"] if zr == "alle Testtage" else \
                vr[vr["zeitraum"] == zr]
            for sit in SITUATIONEN:
                t = vz[vz[sit]]
                k = kennzahlen(t, horizont) if len(t) else {"n": 0}
                if k["n"]:  # 0: Horizont reicht für alle Starts über das Datenende
                    zeilen.append({"raum": raum, "zeitraum": zr, "situation": sit, **k})
    return pd.DataFrame(zeilen)


# ---------------------------------------------------------------- Vorhersage zu einem Zeitpunkt

_RAUMDATEN: dict[tuple[str, object], object] = {}


def _raumdaten(eng: Engine, raum: str):
    """Raumdaten mit Cache je Datenstand (das Laden dauert etwa eine Sekunde)."""
    from .modell.raumdaten import lade_raumdaten

    schluessel = (raum, rohwerte.export_ende(eng))
    if schluessel not in _RAUMDATEN:
        for k in [k for k in _RAUMDATEN if k[0] == raum]:
            del _RAUMDATEN[k]
        _RAUMDATEN[schluessel] = lade_raumdaten(raum, eng=eng)
    return _RAUMDATEN[schluessel]


def puls_vorhersage(d, m, c, s: int, horizont: int, oeffnung: float, dauer_s: float) -> dict:
    """Was das Modell erwartet, wenn zum Beginn der Minute `s` ein Puls ausgelöst wird
    (`oeffnung` in Prozent, `dauer_s` in Sekunden) und danach nichts mehr: Vorhersage je
    Minute mit 95-%-Intervall, das Ventil dazu und die Spitze. Was ab `s` tatsächlich gefahren
    wurde, entfällt (`regler.planer.mit_puls`); der Filter kennt dieselben Messungen wie die
    Vorhersage ohne Simulation. Das Intervall nutzt die Faktoren für „Änderung“, wie der
    Planer des Reglers. Ohne Datenbank; `d` muss über `s + horizont` hinausreichen."""
    import numpy as np

    from .modell import raummodell as rm
    from .modell.raumdaten import VAR_STUFE
    from .regler.planer import Vorgaben, mit_puls

    v = Vorgaben()
    dp = mit_puls(d, s, oeffnung / 100.0, dauer_s, v)
    h = np.arange(1, horizont + 1, dtype=np.int64)
    mu, var = m.vorhersage(dp, np.array([s], dtype=np.int64), True, h)
    faktoren = c["Änderung"] if isinstance(c, dict) else c
    halb = np.sqrt(var[0] + VAR_STUFE) * np.interp(h, [30, 60], faktoren[:2])
    zeiten = d.index[s] + pd.to_timedelta(h, unit="min")
    verlauf = pd.DataFrame({"puls": mu[0], "puls_unten": mu[0] - halb,
                            "puls_oben": mu[0] + halb}, index=zeiten)
    bis = min(s + horizont + 1, len(dp.u))
    ventil = pd.Series(100.0 * dp.u[s:bis], index=d.index[s:bis])
    u0 = rm.totbereich_verlauf(m.werte, dp.abschnitt)
    u0 = float(u0[s]) if np.ndim(u0) else float(u0)
    gueltig = np.isfinite(mu[0])
    k = int(np.nanargmax(mu[0])) if gueltig.any() else 0
    return {"oeffnung": float(oeffnung), "dauer_s": float(dauer_s), "verlauf": verlauf,
            "ventil": ventil, "totbereich": 100.0 * u0,
            "im_totbereich": bool(oeffnung / 100.0 <= u0),
            "nachtpause": bool(m.a_verlauf(dp)[s] < v.pause_a),
            "spitze": float(mu[0][k]) if gueltig.any() else float("nan"),
            "spitze_min": k + 1, "steigt_am_ende": bool(gueltig.any() and k == horizont - 1)}


def blueprint_verlauf(d, raum: str, s: int, horizont: int):
    """Vorhersage des Blueprints je Minute nach der Minute `s`, mit den tatsächlichen
    Befehlen; über das Datenende hinaus bleiben Restwärme und Faktor, wie sie sind."""
    import numpy as np

    from .modell import blueprint as bp

    df = d.df
    v17, vpg = bp.lade_verlust(raum)
    te = bp.te_verlauf(d.fuehler, df["restwaerme"].to_numpy(float),
                       df["nachheiz_faktor"].to_numpy(float), df["ventil"].to_numpy(float),
                       v17, vpg)
    zu = horizont + 2 if s + horizont >= len(d.index) - 1 else 0
    rest = np.pad(df["restwaerme"].to_numpy(float), (0, zu), mode="edge")
    faktor = np.pad(df["nachheiz_faktor"].to_numpy(float), (0, zu), mode="edge")
    return bp.vorhersage(np.pad(te, (0, zu), mode="edge"), rest, faktor, v17, vpg,
                         np.array([s], dtype=np.int64),
                         np.arange(1, horizont + 1, dtype=np.int64))[0]


def vorhersage_verlauf(eng: Engine, raum: str, zeitpunkt: pd.Timestamp,
                       vorher_min: int = 120, horizont: int = 60,
                       puls: tuple[float, float] | None = None) -> dict | None:
    """Vorhersage Minute für Minute ab `zeitpunkt` mit kalibriertem 95-%-Intervall, dazu
    Blueprint-Vorhersage, „bleibt wie jetzt“ und das tatsächliche Zeitfenster.

    Das Intervall nutzt die Kalibrierfaktoren der Situation zum Zeitpunkt; zwischen 30 und
    60 min wird linear interpoliert, vor 30 min gilt der 30-min-Faktor.

    `puls` (Öffnung in Prozent, Dauer in Sekunden): zusätzlich die Vorhersage mit einem
    simulierten Puls ab dem Zeitpunkt (`puls_vorhersage`, im Ergebnis unter „simulation“).
    """
    import numpy as np

    from .bewertung.bewerten import aktives_modell
    from .modell.mehrschritt import situationen
    from .modell.raumdaten import VAR_STUFE

    m, c, _ = aktives_modell(eng, raum)
    d = _raumdaten(eng, raum)
    zp = pd.Timestamp(zeitpunkt).tz_convert(TZ).floor("min")
    s = int(d.index.searchsorted(zp))
    if s >= len(d.index) or d.index[s] != zp:
        return None
    h = np.arange(1, horizont + 1, dtype=np.int64)
    daten_ende = d.index[-1]
    # Reicht der Horizont über das Datenende hinaus, wird mit Annahmen weitergerechnet
    # (kein weiteres Heizen, Außen wie zuletzt, keine Sonne) – siehe RaumDaten.verlaengere.
    ueber_ende = s + horizont >= len(d.index) - 1
    d_rechnen = d.verlaengere(horizont + 2) if ueber_ende else d
    mu, var = m.vorhersage(d_rechnen, np.array([s], dtype=np.int64), True, h)
    sit = situationen(d, np.array([s]))
    klasse = "Änderung" if bool(sit["Änderung"].iloc[0]) else "ruhig"
    faktoren = c[klasse] if isinstance(c, dict) else c
    halb = np.sqrt(var[0] + VAR_STUFE) * np.interp(h, [30, 60], faktoren[:2])
    df = d.df
    bpv = blueprint_verlauf(d, raum, s, horizont)
    zeiten = d.index[s] + pd.to_timedelta(h, unit="min")
    verlauf = pd.DataFrame({"modell": mu[0], "unten": mu[0] - halb, "oben": mu[0] + halb,
                            "blueprint": bpv, "bleibt": d.fuehler[s]}, index=zeiten)
    fenster = df.iloc[max(0, s - vorher_min): s + horizont + 1]
    werte = {}
    for hz in (30, 60):
        ist = d.fuehler[s + hz] if s + hz < len(d.fuehler) else np.nan
        werte[hz] = {"modell": float(mu[0][hz - 1]), "intervall": float(halb[hz - 1]),
                     "blueprint": float(bpv[hz - 1]), "bleibt": float(d.fuehler[s]),
                     "ist": float(ist)}
    simulation = None
    if puls is not None:
        simulation = puls_vorhersage(d_rechnen, m, c, s, horizont, *puls)
        verlauf = verlauf.join(simulation.pop("verlauf"))
        for hz, w in werte.items():
            w["puls"] = float(verlauf["puls"].iloc[hz - 1])
            w["puls_intervall"] = float(
                verlauf["puls_oben"].iloc[hz - 1] - verlauf["puls"].iloc[hz - 1])
    return {"start": d.index[s], "daten_ende": daten_ende, "situation": klasse,
            "simulation": simulation,
            "puls": bool(sit["Puls"].iloc[0]), "morgens": bool(sit["morgens"].iloc[0]),
            "nach_lueften": bool(sit["nach Lüften"].iloc[0]), "fit_ok": bool(d.fit_ok[s]),
            "verlauf": verlauf, "fenster": fenster, "werte": werte}


# ---------------------------------------------------------------- Modell


def regler_takt() -> dict:
    """Der letzte Takt des Reglers (vom Dienst jede Runde überschrieben); leer, wenn es ihn
    nicht gibt."""
    import json

    from .konfig import modell_ordner

    try:
        return json.loads((modell_ordner() / "regler" / "letzter_takt.json").read_text(
            encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def letzter_puls(eng: Engine, raum: str, bis: pd.Timestamp) -> dict | None:
    """Letzter (auch nur geplanter) Puls eines Raums, der vor `bis` ausgelöst wurde."""
    with eng.connect() as c:
        z = c.execute(text(
            "SELECT ts, steuert, daten FROM regler_protokoll WHERE raum = :r AND art = 'puls' "
            "AND ts < :b ORDER BY ts DESC LIMIT 1"),
            {"r": raum, "b": bis.tz_convert("UTC").to_pydatetime()}).first()
    return None if z is None else {"ts": pd.Timestamp(z.ts).tz_convert(TZ),
                                   "steuert": bool(z.steuert), "daten": z.daten}


def offene_rueckgaben(eng: Engine, takt: dict | None = None) -> dict[str, dict]:
    """Je Raum die letzte Rückgabe an den Blueprint, nach der das Modell den Raum nicht wieder
    gesteuert hat (laut Protokoll und letztem Takt): ts, grund."""
    with eng.connect() as c:
        zeilen = c.execute(text(
            "SELECT DISTINCT ON (z.raum) z.raum, z.ts, z.daten FROM regler_protokoll z "
            "WHERE z.art = 'zurueck' AND NOT EXISTS (SELECT 1 FROM regler_protokoll p "
            "WHERE p.raum = z.raum AND p.id > z.id AND p.steuert AND p.art <> 'zurueck') "
            "ORDER BY z.raum, z.id DESC")).all()
    wieder = {k for k, r in ((takt or {}).get("raeume") or {}).items()
              if r.get("steuert") and r.get("art") != "zurueck"}
    erg = {z.raum: {"ts": pd.Timestamp(z.ts).tz_convert(TZ),
                    "grund": str((z.daten or {}).get("grund", ""))}
           for z in zeilen if z.raum not in wieder}
    return {k: erg[k] for k in RAEUME if k in erg}


def entscheidungen(eng: Engine, raum: str, anzahl: int = 12) -> list[dict]:
    """Die letzten Einträge des Reglers zu einem Raum (ohne die Kontrollen des Ventils)."""
    with eng.connect() as c:
        zeilen = c.execute(text(
            "SELECT ts, art, steuert, daten FROM regler_protokoll WHERE raum = :r "
            "AND art <> 'kontrolle' ORDER BY id DESC LIMIT :n"), {"r": raum, "n": anzahl}).all()
    return [{"ts": pd.Timestamp(z.ts).tz_convert(TZ), "art": z.art, "steuert": bool(z.steuert),
             "daten": z.daten or {}} for z in zeilen]


def regler_stand(eng: Engine) -> dict | None:
    """Stand der direkten Steuerung je Raum aus dem Protokoll des Reglers: letzter Eintrag,
    letzter (geplanter) Puls mit Vorhersage und Messung seither, letzte Rückschaltung, Zahlen
    von heute. None, wenn noch nichts protokolliert ist."""
    with eng.connect() as c:
        if c.execute(text("SELECT count(*) FROM regler_protokoll")).scalar() == 0:
            return None

        def letzter(raum: str, bedingung: str = "") -> dict | None:
            z = c.execute(text(
                "SELECT ts, art, steuert, daten FROM regler_protokoll WHERE raum = :r "
                + bedingung + " ORDER BY id DESC LIMIT 1"), {"r": raum}).first()
            return None if z is None else {
                "ts": pd.Timestamp(z.ts).tz_convert(TZ), "art": z.art, "steuert": z.steuert,
                "daten": z.daten}

        heute = pd.Timestamp.now(tz=TZ).normalize().tz_convert("UTC")
        erg: dict = {}
        for k in RAEUME:
            s = {"letzter": letzter(k), "puls": letzter(k, "AND art = 'puls'"),
                 "zurueck": letzter(k, "AND art = 'zurueck'"),
                 "hinweis": letzter(k, "AND art = 'hinweis'"),
                 "ausnahme": letzter(k, "AND art = 'ausnahme'")}
            if s["letzter"] is None:
                continue
            z = c.execute(text(
                "SELECT count(*) FILTER (WHERE art = 'puls' AND steuert) AS pulse, "
                "count(*) FILTER (WHERE art = 'puls' AND NOT steuert) AS probe, "
                "count(*) FILTER (WHERE art = 'fehler') AS fehler, "
                "count(*) FILTER (WHERE art = 'zurueck') AS zurueck FROM regler_protokoll "
                "WHERE raum = :r AND ts >= :t"), {"r": k, "t": heute}).first()
            s["heute"] = {"pulse": z.pulse, "probe": z.probe, "fehler": z.fehler,
                          "zurueck": z.zurueck}
            erg[k] = s
    takt = regler_takt()
    for k, s in erg.items():
        s["takt"] = (takt.get("raeume") or {}).get(k)
        s["runde"] = {x: takt.get(x) for x in ("zeit", "dauer_s", "lebenszeichen",
                                               "daten_frisch")}
    for k, s in erg.items():
        puls = s["puls"]
        if puls is None or not puls["daten"].get("verlauf"):
            continue
        start = puls["ts"].floor("min")
        vorhersage = puls["daten"]["verlauf"]
        zeit = start + pd.to_timedelta(range(1, len(vorhersage) + 1), unit="min")
        m = rohwerte.lade_minuten(eng, k, start, zeit[-1] + pd.Timedelta(minutes=1))
        gemessen = m["fuehler_korr"].ffill().reindex(zeit) if len(m) else pd.Series(
            float("nan"), index=zeit)
        s["verlauf"] = pd.DataFrame({"vorhersage": vorhersage, "gemessen": gemessen.to_numpy()},
                                    index=zeit)
        werte = gemessen.dropna()
        s["gemessen_max"] = float(werte.max()) if len(werte) else None
    return erg or None


def kandidaten_stand() -> dict | None:
    """Stand der laufenden Kandidaten-Bewertung im Labor (vom Lauf `kandidaten --schritte
    nacht` abgelegt), dazu was im Labor aktiv geschaltet ist; None, wenn nichts vorliegt."""
    import json

    from .konfig import modell_ordner

    ordner = modell_ordner() / "kandidaten"
    datei = ordner / "stand.json"
    if not datei.exists():
        return None
    stand = json.loads(datei.read_text(encoding="utf-8"))
    aktiv = ordner / "aktiv_labor.json"
    if aktiv.exists():
        stand["aktiv_labor"] = json.loads(aktiv.read_text(encoding="utf-8")).get("aktiv", {})
    return stand


def tagesgang(gemeinsam: dict) -> pd.Series:
    """Faktor der Hausheizung über den Tag (1 = Mittel), je Stunde."""
    import numpy as np

    stunden = np.arange(0, 24, 0.25)
    om = 2 * np.pi * stunden / 24
    g = {n: gemeinsam.get(n, 0.0) for n in ("a_c1", "a_s1", "a_c2", "a_s2")}
    f = 1 + g["a_c1"] * np.cos(om) + g["a_s1"] * np.sin(om) + g["a_c2"] * np.cos(2 * om) \
        + g["a_s2"] * np.sin(2 * om)
    return pd.Series(f, index=stunden)

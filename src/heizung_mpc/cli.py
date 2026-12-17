"""Kommandozeile von heizung-mpc (`uv run heizung-mpc <befehl>`).

Home Assistant wird nur gelesen. Alle Daten liegen in der PostgreSQL-Datenbank.
Jeder Befehl ist eine Funktion `_<befehl>(args) -> Exit-Code`; schwere Module (numba,
matplotlib, scipy) werden erst im Befehl geladen.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date

from .entitaeten import RAEUME


def _ausgabe(s: str) -> None:
    print(s, flush=True)


def _engine():
    from .db import engine

    return engine()


def _check(args) -> int:
    import httpx

    from .daten.ha import HaClient

    try:
        with HaClient() as ha:
            meldung = ha.api_status()
    except httpx.HTTPStatusError as e:
        print(f"Fehler: HTTP {e.response.status_code}", file=sys.stderr)
        return 1
    except httpx.HTTPError as e:
        print(f"Fehler: keine Verbindung ({type(e).__name__})", file=sys.stderr)
        return 1
    print(f"Home Assistant: {meldung}")
    return 0 if meldung == "API running." else 1


def _export(args) -> int:
    from .daten.export import exportiere_db
    from .daten.ha import HaClient

    with HaClient() as ha:
        erg = exportiere_db(ha, _engine(), von=args.von, voll=args.voll, ausgabe=_ausgabe)
    print(f"Export fertig: {erg['neu']} neue Zeilen, Stand {erg['bis']:%d.%m. %H:%M} UTC")
    return _bericht(args)


def _bericht(args) -> int:
    from .daten.bericht import bericht_aus_db
    from .konfig import daten_ordner

    datei = daten_ordner() / "bericht_export.md"
    datei.parent.mkdir(parents=True, exist_ok=True)
    datei.write_text(bericht_aus_db(_engine()), encoding="utf-8")
    print(f"Bericht: {datei}")
    return 0


def _standort(args) -> int:
    from .daten.ha import HaClient
    from .konfig import KONFIG_ORDNER

    with HaClient() as ha:
        c = ha.get("/api/config")
    KONFIG_ORDNER.mkdir(parents=True, exist_ok=True)
    datei = KONFIG_ORDNER / "standort.toml"
    datei.write_text(
        "# Standort für die Sonnenhöhe (aus HA /api/config). Privat, nicht ins Repo.\n"
        f"breite = {round(c['latitude'], 3)}\nlaenge = {round(c['longitude'], 3)}\n"
        f'zeitzone = "{c["time_zone"]}"\n',
        encoding="utf-8",
    )
    print(f"Standort gespeichert: {datei}")
    return 0


def _aufbereiten(args) -> int:
    from .daten.aufbereitung import bereite_auf

    ab = None
    if args.ab:
        import pandas as pd

        from .konfig import TZ

        ab = pd.Timestamp(args.ab, tz=TZ)
    bereite_auf(_engine(), voll=args.voll, ausgabe=_ausgabe, ab=ab, warten=90.0)
    return _plots(args) if args.plots else 0


def _plots(args) -> int:
    from .plots import erstelle_plots

    erstelle_plots(_engine(), ausgabe=_ausgabe)
    return 0


def _fit(args) -> int:
    from .bewertung.bewerten import bewerten
    from .konfig import nur_dev
    from .modell.modellbau import modellbau

    nur_dev("Der Modellbau (fit)")
    eng = _engine()
    modellbau(eng, args.raum, tage=args.tage, kerne=args.kerne, neu=args.neu, ab=args.ab,
              ausgabe=_ausgabe, versuch=args.name)
    if args.tage is None:
        bewerten(eng, args.raum, ausgabe=_ausgabe, versuch="oder_aktiv")
    return 0


def _bewerten(args) -> int:
    from .bewertung.bewerten import bewerten, neu_kalibrieren

    eng = _engine()
    if args.versuch:
        from .konfig import nur_dev

        nur_dev("Das Bewerten eines Versuchs")
    if args.kalibrieren:
        neu_kalibrieren(eng, args.raum, ausgabe=_ausgabe)
    bewerten(eng, args.raum, ausgabe=_ausgabe, versuch=args.versuch)
    return 0


def _nachtraining(args) -> int:
    from .aktive_modelle import nachtrainieren

    ende = None
    if args.bis_jetzt:
        import pandas as pd

        from .konfig import TZ

        ende = pd.Timestamp.now(tz=TZ).floor("min")
    nachtrainieren(_engine(), args.raum, ausgabe=_ausgabe, ende=ende,
                   sicherung=not args.ohne_sicherung)
    return 0


def _modelle_exportieren(args) -> int:
    """Aktive Modelle der Entwicklungs-DB als Rezepte nach config/aktive_modelle.toml."""
    from .aktive_modelle import schreibe_rezepte
    from .bewertung.walkforward import rezept_aus_modell
    from .konfig import nur_dev

    nur_dev("Das Exportieren der Modelle")
    eng = _engine()
    rezepte = {k: rezept_aus_modell(eng, k, args.variante, tuple(args.nachtraining_fest))
               for k in args.raum}
    print(f"Geschrieben: {schreibe_rezepte(rezepte)}")
    return 0


def _walkforward(args) -> int:
    """Rollierendes Testen einer Variante; mit --gegen der gepaarte Vergleich als Bericht."""
    from .aktive_modelle import lade_rezepte
    from .bewertung import walkforward as wf
    from .konfig import nur_dev

    nur_dev("Der Walk-Forward")
    eng = _engine()
    if not args.nur_bericht:
        if args.quelle == "rezept":
            rezepte = {k: r for k, r in lade_rezepte().items() if k in args.raum}
        else:
            rezepte = {k: wf.rezept_aus_modell(eng, k, args.name, (),
                                               versuch=args.quelle == "versuch")
                       for k in args.raum}
        for r in rezepte.values():
            r.name = args.name
            r.totbereich = args.totbereich
            if args.nachtraining_fest is not None:
                r.nachtraining_fest = tuple(args.nachtraining_fest)
            elif args.quelle != "rezept":
                r.nachtraining_fest = ("fuehler_versatz", "k_nw")
        wf.walkforward(eng, list(rezepte), rezepte, kerne=args.kerne, ausgabe=_ausgabe)
    if args.gegen:
        print(f"Bericht: {wf.bericht(args.gegen, [args.name])}")
    elif args.nur_bericht:
        print(f"Bericht: {wf.bericht(args.name, [])}")
    return 0


def _rezept_pruefung(args) -> int:
    """Neues Rezept aus dem Modellbau prüfen (Hausheizprofil, Walk-Forward); nur Labor."""
    from . import rezeptpruefung
    from .konfig import nur_dev

    nur_dev("Die Rezept-Prüfung")
    rezeptpruefung.lauf(_engine(), args.schritte, kerne=args.kerne, ausgabe=_ausgabe,
                        nur=args.nur)
    return 0


def _map_pruefung(args) -> int:
    """Schritt 1 des Literatur-Plans: MAP mit Gebäude-Priors; nur Labor."""
    from . import mappruefung
    from .konfig import nur_dev

    nur_dev("Die MAP-Prüfung")
    mappruefung.lauf(_engine(), args.schritte, profil=args.profil, kerne=args.kerne,
                     ausgabe=_ausgabe)
    return 0


def _struktur_pruefung(args) -> int:
    """Schritt 2 des Literatur-Plans: Strukturauswahl nach Regel; nur Labor."""
    from . import strukturpruefung
    from .konfig import nur_dev

    nur_dev("Die Strukturauswahl")
    strukturpruefung.lauf(_engine(), args.schritte, kerne=args.kerne, ausgabe=_ausgabe,
                          raeume=args.raum)
    return 0


def _anregung(args) -> int:
    """Schritt 4: erwarteter Nutzen eines Anregungsexperiments (nur Simulation); nur Labor."""
    from . import anregung
    from .konfig import nur_dev

    nur_dev("Die Simulation des Anregungsexperiments")
    anregung.lauf(args.schritte, kerne=args.kerne, ausgabe=_ausgabe, raeume=args.raum)
    return 0


def _regelguete(args) -> int:
    """Regelgüte des heutigen Reglers aus dem Verlauf (liest nur)."""
    import pandas as pd

    from .bewertung import regelguete
    from .konfig import TZ

    von = pd.Timestamp(args.ab, tz=TZ) if args.ab else None
    bis = pd.Timestamp(args.bis, tz=TZ) if args.bis else None
    print(f"Bericht: {regelguete.lauf(_engine(), args.raum, von, bis, ausgabe=_ausgabe)}")
    return 0


def _pulsantwort(args) -> int:
    """Spitze nach jeder Heizphase, vorhergesagt gegen gemessen (Training je Tag ohne den
    Tag); nur Labor."""
    import pandas as pd

    from .aktive_modelle import lade_rezepte
    from .bewertung import pulsantwort
    from .konfig import nur_dev

    nur_dev("Die Pulsantwort")
    if args.nur_bericht:
        alle = pd.read_parquet(pulsantwort.ordner() / "ereignisse.parquet")
    else:
        rezepte = {k: r for k, r in lade_rezepte().items() if k in args.raum}
        alle = pulsantwort.rechne(_engine(), rezepte, kerne=args.kerne, ausgabe=_ausgabe)
    print(f"Bericht: {pulsantwort.bericht(alle)}")
    return 0


def _eigene_pulse(args) -> int:
    """Pulse des Modell-Reglers: Vorhersage aus dem Protokoll gegen die Messung (liest nur)."""
    import pandas as pd

    from .bewertung import eigene_pulse
    from .konfig import TZ

    ab = pd.Timestamp(args.ab, tz=TZ) if args.ab else None
    print(f"Bericht: {eigene_pulse.lauf(_engine(), args.raum, ab, ausgabe=_ausgabe)}")
    return 0


def _heizkoerper_pruefung(args) -> int:
    """Heizkörper-Priors nach Größe: MAP, Walk-Forward, Pulsantwort, Profil; nur Labor."""
    from . import heizkoerperpruefung
    from .konfig import nur_dev

    nur_dev("Die Heizkörper-Prüfung")
    heizkoerperpruefung.lauf(_engine(), args.schritte, args.varianten, kerne=args.kerne,
                             ausgabe=_ausgabe)
    return 0


def _kandidaten(args) -> int:
    """Bausteine je Raum: Kombinationen schätzen und bewerten, je Raum auswählen, laufende
    Bewertung, Aktivschalten im Labor; nur Labor."""
    from . import kandidaten
    from .konfig import nur_dev

    nur_dev("Die Kandidaten-Bewertung")
    wahl = dict(w.split("=", 1) for w in args.wahl) if args.wahl else None
    kandidaten.lauf(_engine(), args.schritte, args.varianten, kerne=args.kerne,
                    ausgabe=_ausgabe, wahl=wahl)
    return 0


def _stoerprofil(args) -> int:
    """Baustein „Störprofil“ in WZ und AZ gegen die aktiven Rezepte prüfen; nur Labor."""
    from . import stoerprofilpruefung
    from .konfig import nur_dev

    nur_dev("Die Prüfung des Störprofils")
    stoerprofilpruefung.lauf(_engine(), args.schritte, kerne=args.kerne, ausgabe=_ausgabe)
    return 0


def _fremdwaerme_pruefung(args) -> int:
    """Ventilkennlinie und Fremdwärme von innen gegen die aktiven Rezepte prüfen; nur Labor."""
    from . import fremdwaermepruefung
    from .konfig import nur_dev

    nur_dev("Die Prüfung von Kennlinie und Fremdwärme")
    fremdwaermepruefung.lauf(_engine(), args.schritte, args.varianten, kerne=args.kerne,
                             ausgabe=_ausgabe)
    return 0


def _folgepuls_pruefung(args) -> int:
    """Folgepulse: Abkühlzeit des Heizkörpers, Fühlerstufen, Minutenraster; nur Labor."""
    from . import folgepulspruefung
    from .konfig import nur_dev

    nur_dev("Die Prüfung der Folgepulse")
    folgepulspruefung.lauf(_engine(), args.schritte, args.varianten, args.raeume,
                           kerne=args.kerne, ausgabe=_ausgabe, weitere=args.weitere)
    return 0


def _regler(args) -> int:
    """Direkte Steuerung mit dem Modell: der Dienst (PLAN.md). Ohne private Konfiguration der
    Helfer oder mit --probe wird nur geplant und protokolliert, nichts geschrieben."""
    from .daten.ha import HaClient, fehlertext
    from .regler import dienst, namen
    from .regler.schreiben import Schreiber

    n = namen.lade()
    schreiber = None if (n is None or args.probe) else Schreiber(n)
    with HaClient() as ha:
        try:
            dienst.lauf(_engine(), ha, schreiber, n, ausgabe=_ausgabe, runden=args.runden)
        except Exception as e:
            meldung, abgelehnt = fehlertext(e)
            if not abgelehnt:
                raise
            # kein Neustart in der Schleife: Wiederholte Fehlversuche sperren die Adresse
            print(f"Home Assistant lehnt den Zugang ab ({meldung}) – Regler beendet.",
                  file=sys.stderr)
    return 0


def _einmessen(args) -> int:
    """Einen neuen Raum einmessen: feste Pulstabelle statt Planer (PLAN.md „Einmess-Tag“)."""
    import pandas as pd

    from .daten.ha import HaClient, fehlertext
    from .konfig import TZ
    from .regler import einmessen, namen
    from .regler.schreiben import Schreiber

    raeume = einmessen.RAEUME_NEU
    n = namen.lade(raeume=raeume)
    if n is None:
        print("Ohne private Konfiguration der Helfer (regler.toml) kein Einmessen.",
              file=sys.stderr)
        return 1
    schreiber = None if args.probe else Schreiber(n, raeume=raeume)
    with HaClient() as ha:
        try:
            einmessen.lauf(ha, schreiber, n, args.raum, pd.Timestamp(args.tag, tz=TZ),
                           args.von, args.bis, args.obergrenze, ausgabe=_ausgabe)
        except Exception as e:
            meldung, abgelehnt = fehlertext(e)
            if not abgelehnt:
                raise
            # kein Neustart in der Schleife: Wiederholte Fehlversuche sperren die Adresse
            print(f"Home Assistant lehnt den Zugang ab ({meldung}) – Einmessen beendet.",
                  file=sys.stderr)
    return 0


def _regler_probe(args) -> int:
    """Planer im geschlossenen Kreis auf den bisherigen Tagen (ohne Home Assistant)."""
    from .regler import probe

    eigene = {n: w for n, w in (("folge_sperre_min", args.folge_sperre),
                                ("abstand", args.abstand),
                                ("abstand_frisch", args.abstand)) if w is not None}
    print("Bericht:", probe.rechne(_engine(), tage=args.tage, kerne=args.kerne, ausgabe=_ausgabe,
                                   ziel_unter_soll=args.ziel_unter_soll,
                                   gewicht_oeffnung=args.gewicht_oeffnung,
                                   eigene=eigene or None))
    return 0


def _vorpruefung(args) -> int:
    """Vorprüfungen ohne Modell: Verzug, Hub je Öffnung, Nachbarräume, Verlauf nach dem Heizen
    (PLAN.md „Unerklärte Wärme erklären“, Schritt 2); nur Labor."""
    from . import heizkoerperpruefung as hp
    from . import stoerfaktor as sf
    from .bewertung import vorpruefung
    from .konfig import nur_dev

    nur_dev("Die Vorprüfung")
    if not args.nur_bericht:
        eng = _engine()
        e1, b2 = hp._lade("map", "E1"), hp._lade("map", hp.V_B2)
        if e1 is None or b2 is None:
            print("Fehler: erst B2 und E1 schätzen (heizkoerper-pruefung --schritte map).",
                  file=sys.stderr)
            return 1
        vorpruefung.rechne(
            eng, {k: hp._zahlen(f["werte"]) for k, f in e1["fits"].items()},
            {k: (b2["strukturen"][k], hp._zahlen(f["werte"])) for k, f in b2["fits"].items()},
            float(b2["gem_profil"]["p_ende"]), sf.lade(eng) if sf.vorhanden(eng) else None,
            ausgabe=_ausgabe)
    print(f"Bericht: {vorpruefung.bericht()}")
    return 0


def _messen(args) -> int:
    """Referenzläufe für Laufzeit und Regressionstest auf eingefrorenem Datenstand; nur Labor."""
    from pathlib import Path

    from . import messung
    from .konfig import nur_dev

    nur_dev("Die Messläufe")
    if args.was == "vergleich":
        if len(args.dateien) != 2:
            print("Fehler: --dateien A B", file=sys.stderr)
            return 2
        bericht = messung.vergleich(Path(args.dateien[0]), Path(args.dateien[1]))
        ziel = messung.ordner() / (f"vergleich_{Path(args.dateien[0]).stem}_gegen_"
                                   f"{Path(args.dateien[1]).stem}.md")
        ziel.write_text(bericht, encoding="utf-8")
        print(bericht)
        print(f"Bericht: {ziel}")
        return 0
    eng = None if args.was in messung.OHNE_DATENBANK else _engine()
    if args.was == "einfrieren":
        messung.einfrieren(eng, args.datenstand, ausgabe=_ausgabe)
        return 0
    messung.lauf(eng, args.was, args.datenstand, kerne=args.kerne, punkte=args.punkte,
                 ausgabe=_ausgabe)
    return 0


def _diagnose(args) -> int:
    from .bericht_identifizierbarkeit import schreibe_bericht
    from .konfig import nur_dev
    from .modell.diagnoselauf import diagnostiziere

    nur_dev("Die Diagnose")
    eng = _engine()
    if not args.nur_bericht:
        diagnostiziere(eng, args.raum, mit_profil=not args.ohne_profil, ausgabe=_ausgabe)
    print(f"Bericht: {schreibe_bericht(eng, args.raum)}")
    return 0


def _aktivieren(args) -> int:
    from .bewertung.bewerten import aktiviere_versuch
    from .konfig import nur_dev

    nur_dev("Das Aktivieren eines Versuchs")
    aktiviere_versuch(_engine(), args.raum, erzwingen=args.erzwingen, ausgabe=_ausgabe)
    return 0


def _aktualisieren(args) -> int:
    from .ablauf import aktualisieren
    from .daten.ha import HaClient

    with HaClient() as ha:
        aktualisieren(_engine(), ha, ausgabe=_ausgabe)
    return 0


def _db_migrieren(args) -> int:
    from .db import migriere

    migriere()
    print("Datenbank ist auf dem neuesten Schema.")
    return 0


def _db_import(args) -> int:
    from .daten.archiv import importiere_parquet, pruefe_import, raw_ordner
    from .konfig import daten_ordner

    raw = raw_ordner()
    eng = _engine()
    erg = importiere_parquet(eng, raw)
    print(f"Import fertig: {erg['neu']} neue Zeilen, Daten bis {erg['bis']}")
    abw = pruefe_import(eng, raw)
    bericht = daten_ordner() / "bericht_db_import.md"
    if abw.empty:
        text = "# Prüfung DB-Import\n\nKeine Abweichungen: Anzahl je Entität und Tag gleich.\n"
        print("Prüfung: keine Abweichungen (Anzahl je Entität und Tag in DB = Parquet).")
    else:
        text = "# Prüfung DB-Import\n\n" + abw.to_markdown(index=False) + "\n"
        print(f"Prüfung: {len(abw)} Abweichungen, siehe {bericht}")
    bericht.write_text(text, encoding="utf-8")
    return 0 if abw.empty else 1


def _db_status(args) -> int:
    from sqlalchemy import text

    with _engine().connect() as c:
        version = c.execute(text("SELECT version_num FROM alembic_version")).scalar()
        print(f"Schema-Version: {version}")
        for t in ("entitaeten", "rohwerte", "minuten", "modelle", "vorhersagen", "bewertungen",
                  "laeufe"):
            n = c.execute(text(f"SELECT count(*) FROM {t}")).scalar()
            print(f"  {t:12s} {n:>10,d} Zeilen".replace(",", "."))
        stand = c.execute(text("SELECT min(geholt_bis) FROM export_stand")).scalar()
        if stand:
            from .konfig import TZ

            print(f"  Export-Stand: {stand.astimezone(TZ):%d.%m.%Y %H:%M} Uhr")
        for z in c.execute(text("SELECT id, art, start, status, meldung FROM laeufe "
                                "ORDER BY id DESC LIMIT 6")):
            print(f"  Lauf {z.id}: {z.art}, {z.start:%d.%m. %H:%M}, {z.status}"
                  + (f" – {z.meldung}" if z.meldung else ""))
    return 0


def _ui(args) -> int:
    try:
        from .ui.app import starte
    except ImportError as e:
        print("Die Oberfläche braucht das Extra „ui“: "
              "uv sync --extra ui  (Fehler: " + str(e) + ")", file=sys.stderr)
        return 1
    starte()
    return 0


def _passwort_zuruecksetzen(args) -> int:
    from getpass import getpass

    from .ui import anmeldung as anm

    eng = _engine()
    if args.loeschen:
        anm.loesche_passwort(eng)
        print("Passwort gelöscht. Beim nächsten Aufruf der Oberfläche wird ein neues festgelegt.")
        return 0
    neu = getpass(f"Neues Passwort (mindestens {anm.MIN_LAENGE} Zeichen): ")
    if neu != getpass("Wiederholen: "):
        print("Fehler: Die Passwörter stimmen nicht überein.", file=sys.stderr)
        return 1
    try:
        anm.setze_passwort(eng, neu)
    except ValueError as e:
        print(f"Fehler: {e}", file=sys.stderr)
        return 1
    print("Passwort gesetzt. Alle bisherigen Sitzungen sind abgemeldet.")
    return 0


def _parser() -> argparse.ArgumentParser:
    raeume = list(RAEUME)
    parser = argparse.ArgumentParser(prog="heizung-mpc")
    unter = parser.add_subparsers(dest="befehl", required=True)

    def befehl(name: str, fn, hilfe: str) -> argparse.ArgumentParser:
        p = unter.add_parser(name, help=hilfe)
        p.set_defaults(fn=fn)
        return p

    befehl("check", _check, "Verbindung zu Home Assistant testen")
    p = befehl("export", _export, "Neues aus Home Assistant in die Datenbank holen")
    p.add_argument("--von", type=date.fromisoformat, default=None, help="Beginn bei --voll")
    p.add_argument("--voll", action="store_true", help="alles ab --von erneut holen (idempotent)")
    befehl("bericht", _bericht, "Export-Bericht aus der Datenbank")
    befehl("standort", _standort, "Standort aus HA nach privat/config/ holen")
    p = befehl("aufbereiten", _aufbereiten, "Minutenraster je Raum (inkrementell)")
    p.add_argument("--voll", action="store_true", help="alles neu berechnen")
    p.add_argument("--ab", default=None, help="alles ab diesem Zeitpunkt neu berechnen, z. B. "
                   "2026-12-09T21:32 (lokale Zeit)")
    p.add_argument("--plots", action="store_true", help="danach Übersichtsplots erzeugen")
    befehl("plots", _plots, "Übersichtsplots je Raum und Tag")
    p = befehl("fit", _fit, "Raummodell schätzen und bewerten")
    p.add_argument("--raum", nargs="+", default=raeume)
    p.add_argument("--tage", type=int, default=None,
                   help="nur die letzten n Trainingstage (schneller Entwicklungslauf)")
    p.add_argument("--kerne", type=int, default=None,
                   help="Anzahl paralleler Prozesse (Standard: ein Prozess je Raum)")
    p.add_argument("--neu", action="store_true", help="Zwischenergebnisse nicht wiederverwenden")
    p.add_argument("--name", default=None,
                   help="Name des Versuchs (neue Endmodelle werden nicht automatisch aktiv)")
    p.add_argument("--ab", default=None, metavar="STUFE",
                   help="nur diese Stufe (A, B, B2, B3, C, C2, D, E) und spätere neu rechnen")
    p = befehl("bewerten", _bewerten, "Vorhersagetest mit den aktiven Modellen "
               "(neue Tage kommen automatisch dazu)")
    p.add_argument("--raum", nargs="+", default=raeume)
    p.add_argument("--kalibrieren", action="store_true",
                   help="Intervalle vorher neu kalibrieren (ohne neu zu schätzen)")
    p.add_argument("--versuch", action="store_true",
                   help="den neuesten Versuch statt des aktiven Modells bewerten")
    p = befehl("nachtraining", _nachtraining, "aktive Modelle (config/aktive_modelle.toml) "
               "auf den eigenen Daten neu schätzen und aktiv setzen – nur wenn das neue "
               "Modell den Vortag nicht schlechter vorhersagt als das bisherige")
    p.add_argument("--raum", nargs="+", default=raeume)
    p.add_argument("--ohne-sicherung", action="store_true",
                   help="das neue Modell auch dann aktiv setzen, wenn es den Vortag schlechter "
                        "vorhersagt (nur nach Freigabe)")
    p.add_argument("--bis-jetzt", action="store_true",
                   help="auch mit den Daten des laufenden Tages (Standard: bis heute 00:00 "
                        "Uhr), z. B. direkt nach einem Einmess-Tag")
    p = befehl("modelle-exportieren", _modelle_exportieren,
               "aktive Modelle als Rezepte nach config/aktive_modelle.toml (nur Entwicklung)")
    p.add_argument("--raum", nargs="+", default=raeume)
    p.add_argument("--variante", default="Basis")
    p.add_argument("--nachtraining-fest", nargs="*", default=["fuehler_versatz", "k_nw"],
                   help="Parameter, die im Nachtraining bei der ML-Schätzung bleiben")
    p = befehl("walkforward", _walkforward, "rollierendes Testen einer Variante (PLAN.md); "
               "nur Entwicklung/Labor")
    p.add_argument("--name", required=True, help="Name der Variante (Dateiname der Ergebnisse)")
    p.add_argument("--quelle", choices=("rezept", "aktiv", "versuch"), default="rezept",
                   help="Rezept aus config/aktive_modelle.toml, aktives Modell oder neuester "
                        "Versuch der Datenbank")
    p.add_argument("--raum", nargs="+", default=raeume)
    p.add_argument("--totbereich", choices=("", "b"), default="",
                   help="b = Totbereich je Kalibrier-Abschnitt mit Prior")
    p.add_argument("--nachtraining-fest", nargs="*", default=None)
    p.add_argument("--kerne", type=int, default=None)
    p.add_argument("--gegen", default=None, help="gepaarter Vergleich gegen diese Variante")
    p.add_argument("--nur-bericht", action="store_true")
    p = befehl("rezept-pruefung", _rezept_pruefung, "neues Rezept aus dem Modellbau prüfen: "
               "Hausheizprofil (Profil-Likelihood, Gegenprobe), Walk-Forward; nur Labor")
    p.add_argument("--schritte", nargs="+", default=["gegenprobe", "walkforward", "profil"],
                   choices=("gegenprobe", "walkforward", "profil", "nachwaerme", "bericht"))
    p.add_argument("--nur", nargs="*", default=None, help="nur diese Varianten im Walk-Forward")
    p.add_argument("--kerne", type=int, default=4)
    p = befehl("map-pruefung", _map_pruefung, "MAP mit Gebäude-Priors statt harter Grenzen, "
               "mehrere Startpunkte, Walk-Forward; nur Labor")
    p.add_argument("--schritte", nargs="+", default=["map", "lhs", "walkforward"],
                   choices=("map", "lhs", "walkforward", "bericht"))
    p.add_argument("--profil", choices=("basis", "neu"), default="neu",
                   help="Hausheizprofil: aus dem Rezept im Repo oder aus dem letzten Modellbau")
    p.add_argument("--kerne", type=int, default=4)
    p = befehl("struktur-pruefung", _struktur_pruefung, "Strukturauswahl nach Regel "
               "(LR-Test, Residuen, Walk-Forward) mit MAP; nur Labor")
    p.add_argument("--schritte", nargs="+", default=["wahl", "walkforward"],
                   choices=("wahl", "wahl-ohne-wf", "wahl-nur-lr", "walkforward",
                            "walkforward-vergleich", "kriterium", "kriterium-basis", "bericht"))
    p.add_argument("--raum", nargs="+", default=raeume)
    p.add_argument("--kerne", type=int, default=4)
    p = befehl("anregung", _anregung, "Anregungsexperiment simulieren und Profil-Intervalle "
               "mit dem Normalbetrieb vergleichen (ändert nichts in Home Assistant); nur Labor")
    p.add_argument("--schritte", nargs="+", default=["rechnen"], choices=("rechnen", "bericht"))
    p.add_argument("--raum", nargs="+", default=raeume)
    p.add_argument("--kerne", type=int, default=4)
    p = befehl("regelguete", _regelguete, "Regelgüte des heutigen Reglers: Aufheizen, Halten, "
               "Überschwingen, Ventilbewegungen (Vergleichsbasis, liest nur)")
    p.add_argument("--raum", nargs="+", default=raeume)
    p.add_argument("--ab", default=None, help="Beginn, z. B. 2026-12-05T18:00 (Standard: seit "
                   "dem Haltepuls)")
    p.add_argument("--bis", default=None, help="Ende (Standard: bis zum Datenende)")
    p = befehl("pulsantwort", _pulsantwort, "Spitze nach jeder Heizphase: Vorhersage ab "
               "Pulsbeginn gegen die Messung, aktive Rezepte, Training je Tag ohne den Tag; "
               "nur Labor")
    p.add_argument("--raum", nargs="+", default=raeume)
    p.add_argument("--kerne", type=int, default=4)
    p.add_argument("--nur-bericht", action="store_true", help="nichts rechnen, Bericht neu")
    p = befehl("eigene-pulse", _eigene_pulse, "Pulse des Modell-Reglers: vorhergesagte gegen "
               "gemessene Spitze je Raum, Öffnung, Dauer und Lage zum Soll (liest nur)")
    p.add_argument("--raum", nargs="+", default=raeume)
    p.add_argument("--ab", default=None, help="Beginn, z. B. 2026-12-09T21:32 (Standard: alle)")
    p = befehl("heizkoerper-pruefung", _heizkoerper_pruefung, "Heizkörper-Priors nach Größe "
               "(Basis 2, B1, B2) schätzen und bewerten; nur Labor")
    p.add_argument("--schritte", nargs="+", default=["bericht"],
                   choices=("map", "walkforward", "pulsantwort", "profil", "residuen",
                            "abschnitte", "stoerung", "stoerfaktor", "detektor", "bericht"))
    p.add_argument("--varianten", nargs="+", default=["Basis 2", "B1", "B2"],
                   help="Basis 2, B1, B2 oder „ohne“ (die bessere von B1/B2 ohne Totbereich)")
    p.add_argument("--kerne", type=int, default=4)
    p = befehl("stoerprofil", _stoerprofil, "Baustein „Störprofil“ (erwartete Zusatzwärme je "
               "Uhrzeit) in WZ und AZ gegen die aktiven Rezepte prüfen; nur Labor")
    p.add_argument("--schritte", nargs="+", default=["bericht"],
                   choices=("walkforward", "profil", "bericht"))
    p.add_argument("--kerne", type=int, default=4)
    p = befehl("fremdwaerme-pruefung", _fremdwaerme_pruefung, "Ventilkennlinie (Sättigung, "
               "gemeinsames γ) und Fremdwärme von innen (Tagesprofil, Störzustand) gegen die "
               "aktiven Rezepte prüfen; nur Labor")
    p.add_argument("--schritte", nargs="+", default=["bericht"],
                   choices=("walkforward", "werte", "pulse", "bericht"))
    p.add_argument("--varianten", nargs="*", default=[],
                   help="z. B. Basis+K1 Basis+W2 (Standard: alle)")
    p.add_argument("--kerne", type=int, default=4)
    p = befehl("folgepuls-pruefung", _folgepuls_pruefung, "Folgepulse: Abkühlzeit des "
               "Heizkörpers (frei, Prior 60–90 min), Zustand des Filters bei der Entscheidung, "
               "Fühlerstufen, Minutenraster; nur Labor")
    p.add_argument("--schritte", nargs="+", default=["bericht"],
                   choices=("walkforward", "werte", "pulse", "zustand", "kalibrierung",
                            "bericht"))
    p.add_argument("--varianten", nargs="*", default=[],
                   help="Basis+T1 Basis+T2 Basis+Q1 Basis+Q2 (Standard: alle)")
    p.add_argument("--raeume", nargs="*", default=[],
                   help="Räume für die Varianten (Standard: WZ)")
    p.add_argument("--weitere", nargs="*", default=[],
                   help="Kombinationen der Kandidaten, z. B. E1+E3+H1 (Heizkörper mit "
                        "Wasserspeicher)")
    p.add_argument("--kerne", type=int, default=4)
    p = befehl("kandidaten", _kandidaten, "Bausteine je Raum kombinieren, je Raum auswählen, "
               "laufend bewerten, im Labor aktiv schalten; nur Labor")
    p.add_argument("--schritte", nargs="+", default=["bericht"],
                   choices=("map", "walkforward", "pulsantwort", "auswahl", "profil",
                            "totbereich", "obergrenze", "nacht", "aktivieren", "bericht"))
    p.add_argument("--varianten", nargs="*", default=[],
                   help="Kombinationen wie E1+E3+H1 (Standard: alle)")
    p.add_argument("--wahl", nargs="*", default=[], metavar="RAUM=KOMBINATION",
                   help="für `aktivieren`: z. B. WZ=E1+E3 (Standard: Auswahl nach der Regel)")
    p.add_argument("--kerne", type=int, default=4)
    p = befehl("regler", _regler, "direkte Steuerung mit dem Modell: planen, Pulse auslösen "
               "(nur in Räumen mit eingeschaltetem Schalter), Abbruch prüfen, protokollieren")
    p.add_argument("--probe", action="store_true",
                   help="nur planen und protokollieren, nichts nach Home Assistant schreiben")
    p.add_argument("--runden", type=int, default=None, help="nach so vielen Runden enden")
    p = befehl("einmessen", _einmessen, "neuen Raum einmessen: einen Tag lang feste Pulse nach "
               "Tabelle, nur bei eingeschaltetem Schalter des Raums")
    p.add_argument("--raum", default="BD", choices=["BD"])
    p.add_argument("--tag", required=True, help="Einmess-Tag, JJJJ-MM-TT")
    p.add_argument("--von", default="04:00", help="frühester Puls (HH:MM)")
    p.add_argument("--bis", default="21:30", help="spätester Puls (HH:MM)")
    p.add_argument("--obergrenze", type=float, default=23.0, help="höchste Raumtemperatur in °C")
    p.add_argument("--probe", action="store_true",
                   help="einmal lesen und planen, nichts nach Home Assistant schreiben")
    p = befehl("regler-probe", _regler_probe, "Planer im geschlossenen Kreis auf den "
               "bisherigen Tagen (Strecke = aktives Modell), Bericht mit Vergleich")
    p.add_argument("--tage", type=int, default=3)
    p.add_argument("--kerne", type=int, default=4)
    p.add_argument("--ziel-unter-soll", type=float, default=None,
                   help="Vergleichsprobe mit anderem Ziel (K unter Soll; eigener Bericht)")
    p.add_argument("--gewicht-oeffnung", type=float, default=None,
                   help="Vergleichsprobe mit anderen Öffnungskosten (K²·min je Minute bei "
                        "100 %%; eigener Bericht)")
    p.add_argument("--folge-sperre", type=float, default=None,
                   help="Vergleichsprobe mit Folgepuls-Sperre: Minuten nach einem Puls ohne "
                        "neuen, solange der Fühler mindestens das Soll meldet")
    p.add_argument("--abstand", type=float, default=None,
                   help="Vergleichsprobe mit anderem Abstand der kleinsten Öffnung zum "
                        "Totbereich (Anteil, z. B. 0.2)")
    p = befehl("vorpruefung", _vorpruefung, "Vorprüfungen ohne Modell (Verzug, Hub je Öffnung, "
               "Nachbarräume, Verlauf nach dem Heizen); nur Labor")
    p.add_argument("--nur-bericht", action="store_true", help="nichts rechnen, Bericht neu")
    p = befehl("messen", _messen, "Referenzläufe (Laufzeit, Regressionstest) auf einem "
               "eingefrorenen Datenstand; nur Labor")
    p.add_argument("was", choices=("einfrieren", "training", "nachtraining", "walkforward",
                                   "modellbau", "profil", "bewerten", "vergleich"))
    p.add_argument("--datenstand", default="ref", help="Name des eingefrorenen Datenstands")
    p.add_argument("--kerne", type=int, default=None)
    p.add_argument("--punkte", type=int, default=20, help="Rasterpunkte der Profil-Likelihood")
    p.add_argument("--dateien", nargs="*", default=[], help="zwei Messungen für `vergleich`")
    p = befehl("diagnose", _diagnose, "Diagnose der aktiven Modelle: Residuen, Profil-"
               "Likelihood, Informationsgehalt (kein neues Modell)")
    p.add_argument("--raum", nargs="+", default=raeume)
    p.add_argument("--ohne-profil", action="store_true", help="nur Residuen und Informationsgehalt")
    p.add_argument("--nur-bericht", action="store_true", help="nichts rechnen, Bericht neu schreiben")
    p = befehl("modell-aktivieren", _aktivieren, "Versuch aktiv setzen, wenn die Bewertung "
               "nicht schlechter ist (vorher `bewerten --versuch`)")
    p.add_argument("--raum", nargs="+", default=raeume)
    p.add_argument("--erzwingen", action="store_true",
                   help="auch bei schlechterer Bewertung aktivieren (nur nach Freigabe)")
    befehl("aktualisieren", _aktualisieren, "export → aufbereiten → bewerten")
    befehl("db-migrieren", _db_migrieren, "Datenbankschema anlegen/aktualisieren (Alembic)")
    befehl("db-status", _db_status, "Schema-Version, Zeilen je Tabelle, letzte Läufe")
    befehl("db-import", _db_import, "Parquet-Archiv in die Datenbank (idempotent) + Prüfung")
    befehl("ui", _ui, "Oberfläche starten (UI_HOST:UI_PORT, Standard 127.0.0.1:8080)")
    p = befehl("passwort-zuruecksetzen", _passwort_zuruecksetzen,
               "Passwort der Oberfläche neu setzen (meldet alle Sitzungen ab)")
    p.add_argument("--loeschen", action="store_true",
                   help="Passwort löschen; die Oberfläche fragt beim nächsten Aufruf neu")
    return parser


def main(argv: list[str] | None = None) -> int:
    from .db import LaeuftSchon
    from .konfig import KonfigFehler

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Umlaute in der Windows-Konsole
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "kette":
        # mehrere Befehle nacheinander, getrennt durch „+“ (für lange Läufe im Labor):
        #   heizung-mpc kette nachtraining + diagnose
        teile, teil = [], []
        for a in argv[1:]:
            if a == "+":
                teile.append(teil)
                teil = []
            else:
                teil.append(a)
        for befehl in [*teile, teil]:
            print(f"=== {' '.join(befehl)}", flush=True)
            code = main(befehl)
            if code != 0:
                return code
        return 0
    args = _parser().parse_args(argv)
    try:
        return args.fn(args)
    except (KonfigFehler, LaeuftSchon) as e:
        print(f"Fehler: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

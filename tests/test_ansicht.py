"""Neue Oberfläche ohne Oberfläche: Wörter, „% am Soll“, Störungen, Zeitleiste und das Urteil
beim Durchrechnen (erfundene Räume)."""

import json
from pathlib import Path
from types import SimpleNamespace

import beispielraum as bsp
import numpy as np
import pandas as pd
import pytest

from heizung_mpc.ansicht import betrieb, stoerungen, worte
from heizung_mpc.ansicht import diagramm as dg
from heizung_mpc.ansicht import modell as mo
from heizung_mpc.ansicht import raum as ra
from heizung_mpc.ansicht import zeitleiste as zl
from heizung_mpc.bewertung import regelguete as rg
from heizung_mpc.konfig import TZ
from heizung_mpc.regler import planer
from heizung_mpc.regler.sperre import soll_hebt_auf, sperre_bis, wartegrund

ENDE = pd.Timestamp("2030-01-16 15:00", tz=TZ)
C = bsp.KALIBRIERUNG


@pytest.fixture(scope="module")
def wz():
    b = bsp.raum(ENDE, saat=3)
    return b, bsp.raumdaten("WZ", b.df)


def _letzter(b: bsp.Beispiel):
    return lambda t: next(({"ts": p["ts"], "steuert": True, "daten": p}
                           for p in reversed(b.pulse) if p["ts"] < t), None)


# ---------------------------------------------------------------- eine Definition


def test_am_soll_ist_ueberall_dieselbe_grenze() -> None:
    """Höchstens 0,1 K daneben „passt“ – auch bei halben Soll-Graden, wo der Rechner für
    19,6 − 19,5 etwas mehr als 0,1 herausbekommt."""
    for fuehler, soll, z, wort in (
            (20.0, 20.0, 0, "Passt"), (19.6, 19.5, 0, "Passt"), (19.4, 19.5, 0, "Passt"),
            (19.8, 20.0, -1, "0,2 K unter Soll"), (20.2, 20.0, 1, "0,2 K über Soll"),
            (20.6, 20.0, 1, "0,6 K über Soll")):
        assert float(rg.zustand(fuehler, soll)) == z
        assert worte.abstand(fuehler, soll).replace(worte.NBSP, " ") == wort
    assert np.isnan(rg.zustand(np.nan, 20.0)) and worte.abstand(None, 20.0) == "Kein Wert"


def test_regelguete_zaehlt_halbe_soll_grade_als_am_soll() -> None:
    idx = pd.date_range("2030-01-07 12:00", periods=120, freq="min", tz=TZ)
    df = pd.DataFrame({"fuehler": 19.6, "soll": 19.5, "ventil": 0.0,
                       "heizt": pd.array([False] * 120, dtype="boolean")}, index=idx)
    a = rg._anteile(rg.je_minute(df))
    assert a["am_soll"] == 1.0 and a["ueber"] == 0.0


def test_prozent_am_soll_stimmt_mit_der_regelguete_ueberein(wz) -> None:
    b, d = wz
    tag = pd.Timestamp("2030-01-15", tz=TZ)
    erg = ra.bilanz(ra.je_minute(d, tag + pd.Timedelta(days=1)), d.df, tag)
    soll = rg.je_tag(b.df[b.df.index >= tag - pd.Timedelta(days=1)]).loc[tag]
    for n in ("am_soll", "zu_kalt", "ueber", "halte_min"):
        assert erg["anteile"][n] == pytest.approx(soll[n])
    assert f"{100 * soll['am_soll']:.0f}{worte.NBSP}% am Soll" in erg["text"]
    assert "zu kalt" not in erg["text"] and "zu warm" not in erg["text"]


def test_tagesbilanz_in_worten() -> None:
    a = {"halte_min": 500.0, "am_soll": 0.84, "zu_kalt": 0.16, "ueber": 0.0}
    assert worte.tagesbilanz(a).replace(worte.NBSP, " ") == (
        "84 % am Soll, 16 % unter Soll, nie über Soll")
    assert "unter 1 % über Soll" in worte.tagesbilanz(a | {"ueber": 0.003}).replace(worte.NBSP, " ")
    assert "noch nicht erreicht" in worte.tagesbilanz(a | {"halte_min": 0.0})


def test_zu_warm_und_zu_kalt_gibt_es_nur_bei_einer_rueckgabe() -> None:
    assert stoerungen.warm_kalt("Überschwingen: 20,6 °C bei Soll 20,0 °C nach eigenem Heizen") == (
        "zu warm")
    assert stoerungen.warm_kalt("seit über 2 h mehr als 0,4 K unter Soll (16,4 °C …)") == "zu kalt"
    assert stoerungen.warm_kalt("Raumfühler seit 180 min ohne Lebenszeichen") == ""


def test_kopfsatz() -> None:
    r = lambda z, u="", f=False: {"zustand": z, "unterwegs": u, "fenster": f}
    satz = lambda **k: worte.kopfsatz(k, False, [])
    assert satz(WZ=r(0.0), SZ=r(0.0)) == "Alle Räume passen."
    assert satz(WZ=r(0.0), SZ=r(0.0), KU=r(-1.0, "heizt auf")) == (
        "Zwei Räume passen. Die Küche heizt auf.")
    assert satz(WZ=r(1.0, "kühlt ab"), AZ=r(1.0)) == (
        "Das Wohnzimmer kühlt ab. Das Arbeitszimmer liegt über Soll.")
    assert worte.kopfsatz({}, True, ["WZ"]) == "Der Regler entscheidet nicht mehr."
    assert worte.kopfsatz({"WZ": r(0.0)}, False, ["WZ"]) == (
        "Das Wohnzimmer hat der Blueprint übernommen.")


# ---------------------------------------------------------------- Störungen


def test_regler_gilt_nach_fuenf_minuten_ohne_entscheidung_als_gestoert() -> None:
    takt = {"zeit": (ENDE - pd.Timedelta(minutes=4, seconds=50)).isoformat(), "lebenszeichen": True,
            "raeume": {"WZ": {"art": "kein_puls"}}}
    assert stoerungen.vom_regler(takt, ENDE) == []
    spaeter = stoerungen.vom_regler(takt, ENDE + pd.Timedelta(seconds=11))
    assert [s.art for s in spaeter] == ["regler"] and "entscheidet nicht mehr" in spaeter[0].was
    assert stoerungen.vom_regler({}, ENDE)[0].art == "regler"
    frisch = takt | {"zeit": ENDE.isoformat(), "lebenszeichen": False,
                     "raeume": {"KU": {"art": "fehler", "grund": "ValueError"}}}
    assert [s.art for s in stoerungen.vom_regler(frisch, ENDE)] == ["lebenszeichen", "raum"]


def test_stummer_fuehler_verschwindet_mit_der_naechsten_meldung() -> None:
    zeile = {"ts": ENDE, "fuehler": 19.8, "lebenszeichen_alter_min": 180.0}
    s = stoerungen.stumme_fuehler({"AZ": zeile}, ENDE)
    assert len(s) == 1 and "stumm" in s[0].was and "12:00" in s[0].mehr
    assert not stoerungen.stumme_fuehler({"AZ": zeile | {"lebenszeichen_alter_min": 1.0}}, ENDE)
    assert not stoerungen.stumme_fuehler({"AZ": zeile | {"lebenszeichen_alter_min": None}}, ENDE)
    assert stoerungen.stumme_fuehler({"AZ": zeile | {"fuehler": np.nan}}, ENDE)


def test_stoerungen_aus_lauf_nachtraining_und_deploy() -> None:
    p = {"art": "bewerten", "start": ENDE, "meldung": "ValueError: x", "problem": "fehler"}
    assert stoerungen.aus_laeufen([p], ENDE)[0].was == "Bewertung fehlgeschlagen."
    # Hinweise des Nachtrainings kommen aus den Modellen, nicht noch einmal aus der Meldung
    assert stoerungen.aus_laeufen([p | {"problem": "hinweis"}], ENDE) == []
    r = {"raum": "KU", "name": "Küche", "aktiviert": True, "spruenge": [], "grund": ""}
    assert stoerungen.aus_nachtraining({"raeume": [r]}) == []
    assert "Sprung" in stoerungen.aus_nachtraining({"raeume": [r | {"spruenge": ["x"]}]})[0].was
    assert "nicht aktiviert" in stoerungen.aus_nachtraining(
        {"raeume": [r | {"aktiviert": False, "grund": "schlechter"}]})[0].was
    e = {"zeit": ENDE, "commit": "abc1234", "ergebnis": "ok", "meldung": ""}
    assert stoerungen.aus_deploy([e], ENDE) == [] and stoerungen.aus_deploy([], ENDE) == []
    assert stoerungen.aus_deploy([e | {"ergebnis": "nicht deployt"}, e], ENDE)


@pytest.mark.db
def test_rueckgabe_bleibt_bis_das_modell_wieder_steuert(test_engine) -> None:
    from heizung_mpc import abfragen
    from heizung_mpc.regler.dienst import protokolliere

    for raum in ("WZ", "KU"):
        protokolliere(test_engine, raum, "puls", True, {"oeffnung": 50, "dauer_s": 60})
        protokolliere(test_engine, raum, "zurueck", True, {"grund": "Überschwingen: 20,6 °C"})
        protokolliere(test_engine, raum, "plan", False, {"grund": "nur geplant"})
    assert list(abfragen.offene_rueckgaben(test_engine)) == ["WZ", "KU"]
    # wieder eingeschaltet: der letzte Takt weiß es sofort, das Protokoll beim nächsten Eintrag
    takt = {"raeume": {"WZ": {"steuert": True, "art": "kein_puls"}}}
    assert list(abfragen.offene_rueckgaben(test_engine, takt)) == ["KU"]
    protokolliere(test_engine, "KU", "plan", True, {"grund": "kein Puls"})
    assert list(abfragen.offene_rueckgaben(test_engine)) == ["WZ"]
    puls = abfragen.letzter_puls(test_engine, "WZ", pd.Timestamp.now(tz=TZ))
    assert puls["steuert"] and puls["daten"]["dauer_s"] == 60
    assert [x["art"] for x in abfragen.entscheidungen(test_engine, "KU", 2)] == ["plan", "plan"]
    with test_engine.begin() as c:
        from sqlalchemy import text

        c.execute(text("DELETE FROM regler_protokoll"))


# ---------------------------------------------------------------- Urteil = Planer


@pytest.mark.parametrize("stunde", [12, 13, 15])
def test_urteil_sendet_genau_den_puls_des_planers(wz, stunde) -> None:
    _, d = wz
    m = bsp.modell()
    bis = pd.Timestamp("2030-01-15", tz=TZ) + pd.Timedelta(hours=stunde)
    bekannt = d.ausschnitt(d.index[0], bis)
    gesendet = 0
    for soll in (20.0, 20.4, 21.0):
        e = planer.plane(bekannt, m, C, soll)
        if e.art != "puls":
            continue
        gesendet += 1
        u = planer.beurteile(bekannt, m, C, soll, e.oeffnung / 100, e.dauer_s)
        assert u.senden and u.regel == "passt"
        assert (u.spitze, u.spitze_min, u.oben) == (e.spitze, e.spitze_min, e.oben)
        assert u.temperatur == e.temperatur
        assert u.mit[:60].tolist() == pytest.approx(e.verlauf[:60], abs=1e-12)
        # ein anderer erlaubter Puls ist nie günstiger: Der Planer nähme weiter seinen
        anders = planer.beurteile(bekannt, m, C, soll, e.oeffnung / 100, e.dauer_s + 30)
        assert not anders.senden and anders.planer["dauer_s"] == e.dauer_s
    assert gesendet  # mindestens einer der drei Fälle ist ein Puls


def test_urteil_nennt_die_regel_des_planers(wz) -> None:
    _, d = wz
    m, bis = bsp.modell(), pd.Timestamp("2030-01-15 13:00", tz=TZ)
    bekannt = d.ausschnitt(d.index[0], bis)
    frage = lambda o, s, soll=21.0, **k: planer.beurteile(bekannt, m, C, soll, o, s, **k)
    v = planer.Vorgaben()
    gross = frage(1.0, 1800, soll=20.2)
    assert gross.regel == "grenze" and gross.oben > gross.grenze == 20.2 + v.grenze_ueber_soll
    assert frage(0.05, 120).regel == "oeffnung"
    assert frage(0.5, v.dauer_min_s - 1).regel == "dauer"
    assert frage(0.5, v.dauer_max_s + 1).regel == "dauer"
    assert frage(0.5, 120, warten="Puls läuft").regel == "gesperrt"
    ueber = frage(0.5, 120, soll=19.0)
    assert ueber.regel == "gesperrt" and ueber.grund == planer.plane(bekannt, m, C, 19.0).grund
    t = ra.urteil_text(gross, bis)
    assert t["satz"] == "Der Planer würde ihn nicht senden."
    assert "Soll + 0,3" in t["grund"] and "80" in t["grund"] and "Er nähme" in t["grund"]
    assert "über Soll" in t["zahlen"] and "zu warm" not in " ".join(t.values())


def test_warten_auf_die_spitze_wie_im_dienst() -> None:
    start = ENDE
    bis = sperre_bis(start, 20)
    assert bis == start + pd.Timedelta(minutes=20)
    assert sperre_bis(start, 0) == start + pd.Timedelta(minutes=1)
    mitte = start + pd.Timedelta(minutes=10)
    assert wartegrund(mitte, bis, True) == "Puls läuft"
    assert wartegrund(mitte, bis, False).startswith("wartet auf die vorhergesagte Spitze")
    assert wartegrund(bis, bis, False) == ""
    assert soll_hebt_auf(bis, mitte, False, 21.0, 20.0)  # höheres Soll: neuer Auftrag
    assert not soll_hebt_auf(bis, mitte, True, 21.0, 20.0)  # nicht, solange der Puls läuft
    assert not soll_hebt_auf(bis, mitte, False, 20.2, 20.0)  # kleiner Sprung
    assert not soll_hebt_auf(bis, mitte, False, 19.0, 20.0)


# ---------------------------------------------------------------- Zeitleiste


def test_lage_im_rueckblick_kennt_nur_die_vergangenheit(wz) -> None:
    b, d = wz
    m = bsp.modell()
    p = next(x for x in b.pulse if x["ts"] > pd.Timestamp("2030-01-15 12:00", tz=TZ))
    t = p["ts"].floor("min")
    la = ra.lage(d, "WZ", t, _letzter(b))
    assert la.schnitt == t and d.index[la.s] == t - pd.Timedelta(minutes=1) and not la.ist_jetzt
    vo = ra.vorhersage(la, m, C)
    assert vo.zeiten[0] == t and len(vo.mitte) == planer.Vorgaben().horizont_min
    # spätere Messungen ändern nichts, die gefahrenen Pulse schon
    kuenftig = b.df.copy()
    kuenftig.loc[kuenftig.index >= t, ["fuehler", "fuehler_korr"]] = 25.0
    vo2 = ra.vorhersage(ra.lage(bsp.raumdaten("WZ", kuenftig), "WZ", t, _letzter(b)), m, C)
    np.testing.assert_allclose(vo2.mitte, vo.mitte)
    ohne = ra.vorhersage(la, m, C, (0.0001, 1.0))
    assert vo.mitte[25] > ohne.ohne[25] + 0.02  # der echte Puls ist in der Vorhersage


def test_laufender_puls_zaehlt_bis_zu_seinem_ende(wz) -> None:
    _, d = wz
    m = bsp.modell()
    p = {"ts": ENDE - pd.Timedelta(minutes=2), "steuert": True,
         "daten": {"oeffnung": 60, "dauer_s": 900, "soll": 20.0, "spitze_min": 30}}
    la = ra.lage(d, "WZ", None, lambda _t: p)
    assert la.ist_jetzt and la.laeuft and la.warten == "Puls läuft"
    mit = ra.vorhersage(la, m, C).mitte
    ohne = ra.vorhersage(ra.lage(d, "WZ", None, None), m, C).mitte
    assert mit[30] > ohne[30] + 0.2
    assert float(ra.kommende_befehle(la, m, 0.12, planer.Vorgaben()).astype(bool).sum()) == 14


def test_fenster_haengt_am_zeitpunkt_nicht_am_jetzt() -> None:
    t = pd.Timestamp("2030-01-15 12:00", tz=TZ)
    von, bis = zl.fenster_um(t, False)
    assert bis - t == pd.Timedelta(hours=planer.Vorgaben().horizont_min / 60)  # nichts bleibt leer
    assert t - von == pd.Timedelta(hours=zl.VORHER_H)
    von, bis = zl.fenster_um(pd.Timestamp("2030-01-16 00:00", tz=TZ), True)
    assert von == pd.Timestamp("2030-01-15", tz=TZ) and bis == pd.Timestamp("2030-01-16", tz=TZ)


def test_spezifikation_ist_json_und_unterscheidet_kontakt_und_vermutung() -> None:
    b = bsp.raum(ENDE, fenster=(600, 620), kochen=(700, 730), saat=5)
    m, t = bsp.modell(), pd.Timestamp("2030-01-15 13:00", tz=TZ)
    for raum, name in (("SZ", "Fenster offen"), ("WZ", "Lüften vermutet")):
        d = bsp.raumdaten(raum, b.df)
        la = ra.lage(d, raum, t, _letzter(b))
        vo = ra.vorhersage(la, m, C, (50.0, 120.0))
        s = zl.spezifikation(la, vo, *zl.fenster_um(t, False), eigener=(50.0, 120.0),
                             weitere=("feuchte", "aussen", "gibtsnicht"))
        json.dumps(s, allow_nan=False)
        spannen = {e["name"]: e for e in s["felder"][0]["elemente"] if e["art"] == "spanne"}
        assert name in spannen and len(spannen) == 2 and "Kochen" in spannen
        assert spannen[name]["muster"] == ("" if raum == "SZ" else "schraffur")
        assert all(("y" in f) != ("streifen" in f) for f in s["felder"])  # eine Achse je Feld
        assert [f["name"] for f in s["felder"]] == [
            "Temperatur", "Ventil", "Steuert", "Luftfeuchte", "Außentemperatur"]
        soll = next(e for e in s["felder"][0]["elemente"] if e["name"] == "Soll")
        erwartet = next(e for e in s["felder"][0]["elemente"] if e["name"] == "erwartet")
        assert soll["strich"] and not erwartet.get("strich")
        assert erwartet["punkte"][0][0] == dg.ms(t) and erwartet["punkte"][-1][0] < s["x"][1]


def test_pulse_sind_auf_die_sekunde_breit() -> None:
    idx = pd.date_range("2030-01-15 12:00", periods=6, freq="min", tz=TZ)
    u = pd.Series([0, 35, 35, 0, 50, 0], index=idx, dtype=float)
    anteil = pd.Series([0, 0.8, 37 / 60, 0, 0.5, 0], index=idx)
    (a, b, o), (a2, b2, _) = dg.pulse(u, anteil)
    assert (b - a) / 1000 == pytest.approx(85) and o == 35 and (b2 - a2) / 1000 == 30
    assert a == dg.ms(idx[1]) + 12_000


def test_achse_hat_runde_striche() -> None:
    assert dg.achse([19.8, 20.2]) == (19.0, 21.0, [19, 20, 21])
    lo, hi, s = dg.achse([16.9, 21.3], schritt_max=4)
    assert (lo, hi) == (16.0, 22.0) and s == [16, 18, 20, 22]
    assert len(dg.achse([])[2]) >= 2


# ---------------------------------------------------------------- Modell und Betrieb


def test_kriterien_kommen_aus_der_bewertung() -> None:
    """Die Oberfläche rechnet kein Kriterium nach, sie zeigt ✔/✘ aus `kennzahlen`."""
    from heizung_mpc.bewertung.vorhersagetest import kennzahlen

    rng = np.random.default_rng(1)
    y = 20 + rng.normal(0, 0.5, 300)
    t = pd.DataFrame({"y60": y, "m60": y + rng.normal(0, 0.1, 300), "hw60": 0.2,
                      "pers": y + rng.normal(0, 0.3, 300), "bp60": y + rng.normal(0, 0.3, 300)})
    k = kennzahlen(t, 60)
    zeilen = [{"raum": r, "zeitraum": z, "situation": "Änderung", **k}
              for r in ("WZ", "KU") for z in ("2030-01-14", "2030-01-15", "alle Testtage")]
    b = mo.bewertung_aus(pd.DataFrame(zeilen), "Änderung", "alle Testtage")
    assert b["zeitraum"] == "alle Testtage" and len(b["verlauf"]["WZ"]) == 2
    assert b["raeume"][0]["ok"] == [x == "✔" for x in k["Kriterien"].split()]
    assert len(mo.KRITERIEN) == len(b["raeume"][0]["werte"]) == 4
    assert "bleibt wie jetzt" in mo.KRITERIEN[3][0] and "Blueprint" in mo.KRITERIEN[3][0]
    assert "80" in mo.KRITERIEN[3][1] and "10 Punkte" in mo.KRITERIEN[3][1]


def test_schrift_liegt_bei_und_beschriftungen_kommen_ohne_fremde_zeichen_aus() -> None:
    """Barlow hat weder ①–④ noch σ; am Handy sähen sie aus wie eine fremde Schrift."""
    from heizung_mpc.ui.neu.rahmen import SCHRIFT_ORDNER, schriften_css

    css = schriften_css()
    assert css.count("@font-face") == 7 and "http" not in css
    assert "SIL Open Font License" in (SCHRIFT_ORDNER / "OFL.txt").read_text(encoding="utf-8")
    assert not set("①②③④σ") & set("".join(a + b for a, b in mo.KRITERIEN))


def test_parameter_aenderungen_rand_und_verluste_getrennt() -> None:
    from heizung_mpc.modelltabelle import baue_tabelle

    w = bsp.modell().werte
    neu = {"WZ": {"struktur": "LHW", "werte": w | {"g_sonne": 0.0}, "sigma": {}, "zusatz": ["u0"]}}
    alt = {"WZ": {"struktur": "LHW", "werte": w | {"g_sonne": 0.0, "tau_lade": 2 * w["tau_lade"]}}}
    p = mo.parameter_aus({"raeume": ["WZ"], "gruppen": baue_tabelle(neu, alt),
                          "modell_ids": {"WZ": 7}, "strukturen": {"WZ": "LHW"},
                          "erstellt": {"WZ": ENDE}})
    assert p["geaendert"][0]["name"].startswith("Ladezeit") and "vorher" in p["geaendert"][0]["alt"]
    assert p["satz"].startswith("Am stärksten geändert: Ladezeit")
    assert any(a["name"].startswith("Sonne") and a["alt"] == "am unteren Rand"
               for a in p["auffaellig"])
    zeilen = {z["code"]: z for g in p["gruppen"] for z in g["zeilen"]}
    # „Verlust bei 17 °C“ sind vier Größen mit eigener Zeile
    assert {"verlust_brutto", "verlust_netto", "verlust_nacht", "abkuehlrate_1h"} <= set(zeilen)
    b = zeilen["tau_hk"]["werte"]["WZ"]["balken"]
    assert 0 <= b["von"] < b["bis"] <= 1 and 0 <= b["wert"] <= 1


def test_text_zur_sicherung_nennt_die_echte_schwelle() -> None:
    from heizung_mpc.aktive_modelle import MIN_STARTS, RAND_K

    t = betrieb.SICHERUNG_TEXT.replace(worte.NBSP, " ")
    assert f"höchstens {RAND_K:.2f} K schlechter".replace(".", ",") in t
    assert f"weniger als {MIN_STARTS} Startpunkten" in t and "Rezept" in t


def test_sprung_texte_nennen_die_groesse() -> None:
    t = betrieb.sprung_texte({"q_h": [0.042, 0.564], "gibtsnicht": [1.0, 3.0]})
    assert t[0].startswith("Rauschen Heizkörper von 0,042 auf 0,564") and t[1].startswith("gibts")


def test_anmeldung_hat_current_password_und_maskiert_fehler() -> None:
    pytest.importorskip("nicegui")
    from heizung_mpc.ui import app as ui_app
    from heizung_mpc.ui.neu.anmeldung import formular

    quelltext = Path(ui_app.__file__).read_text(encoding="utf-8")
    assert 'autocomplete="current-password"' in quelltext
    s = formular("Anmelden", "<input>", "<b>x</b>")
    assert "&lt;b&gt;x" in s and "var(--petrol)" in s and "prefers-color-scheme: dark" in s
    neu = ui_app._neu
    anfrage = lambda q: SimpleNamespace(query_params=q)
    assert neu(anfrage({"ziel": "neu"})) and not neu(anfrage({"ziel": "https://boese.example"}))

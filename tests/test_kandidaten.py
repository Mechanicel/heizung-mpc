"""Bausteine je Raum: „Lüften erkannt“, Kombinationen, Auswahl je Raum (synthetische Daten)."""

import numpy as np
import pandas as pd

from heizung_mpc import heizkoerperpruefung as hp
from heizung_mpc import kandidaten as kd
from heizung_mpc.modell import raummodell as rm
from heizung_mpc.modell.raumdaten import ERKANNT_MAX_MIN, RaumDaten, messungen
from heizung_mpc.modell.schaetzung import Modell

N = 400


def _daten(heizt_bei: int | None = None) -> RaumDaten:
    """Fühler steht bei 20,0; ab Minute 100 fällt er in 6 min um 0,6 K, erste steigende
    Meldung bei Minute 120. Ab Minute 250 fällt er langsam (0,2 K je 30 min)."""
    idx = pd.date_range("2030-01-07 06:00", periods=N, freq="min", tz="Europe/Berlin")
    f = np.full(N, 20.0)
    f[100:103], f[103:106], f[106:120] = 19.8, 19.6, 19.4
    f[120:250] = 19.6
    f[250:280], f[280:310], f[310:] = 19.4, 19.2, 19.0
    heizt = np.zeros(N, bool)
    if heizt_bei is not None:
        heizt[heizt_bei:heizt_bei + 3] = True
    vermutet = np.zeros(N, bool)
    vermutet[95:107] = True
    fit_ok = ~vermutet
    df = pd.DataFrame({
        "fuehler_korr": f, "fenster_offen": pd.array(np.zeros(N, bool), dtype="boolean"),
        "ausschluss": False, "lueften_vermutet": vermutet, "kochen": False,
        "fuehler_lebt": True, "modus": pd.array(["heat"] * N, dtype="string"), "ventil": 0.0,
        "heizt": pd.array(heizt, dtype="boolean")}, index=idx)
    y, sigma, richtung = messungen(df["fuehler_korr"], pd.Series(fit_ok, index=idx), True)
    return RaumDaten("WZ", idx, np.zeros(N), np.full(N, 5.0), np.zeros(N),
                     (360.0 + np.arange(N)) % 1440, y, sigma, fit_ok, f, df, richtung)


def test_lueften_erkannt_nur_aus_der_vergangenheit() -> None:
    d = _daten()
    erkannt, antrieb = d.lueften_erkannt()
    # ausgelöst, sobald 0,4 K Abfall gemeldet sind (Minute 103), nicht vorher
    assert not erkannt[:103].any() and erkannt[103]
    # endet mit der ersten steigenden Meldung (Minute 120)
    assert erkannt[103:120].all() and not erkannt[120:250].any()
    # Antrieb: höchster Wert der 10 min davor (20,0) minus außen (5,0)
    assert np.allclose(antrieb[103:120], 15.0) and (antrieb[~erkannt] == 0).all()
    # langsames Abkühlen löst nicht aus
    assert not erkannt[250:].any()
    # spätere Werte ändern nichts an früheren Minuten
    kurz = d.ausschnitt(d.index[0], d.index[110])
    assert np.array_equal(kurz.lueften_erkannt()[0], erkannt[:110])


def test_lueften_erkannt_nicht_beim_heizen_und_hoechstens_eine_halbe_stunde() -> None:
    # solange im Zeitfenster geheizt wurde (bis Minute 100 + 10), löst der Abfall nicht aus
    assert not _daten(heizt_bei=98).lueften_erkannt()[0][100:111].any()
    d = _daten()
    d.fuehler[106:] = 19.4  # keine steigende Meldung mehr
    d.speicher._zuletzt.clear()
    erkannt = d.lueften_erkannt()[0]
    assert erkannt[103:103 + ERKANNT_MAX_MIN].all() and not erkannt[103 + ERKANNT_MAX_MIN:].any()


def test_modell_mit_lueften_erkannt_nutzt_alle_minuten_und_den_eigenen_eingang() -> None:
    d = _daten()
    w = rm.startwerte() | {"k_fenster": 0.01}
    kontakt = Modell(rm.STRUKTUREN["LHW"], w)
    eigen = Modell(rm.STRUKTUREN["LHW"], w | {"lueften_erkannt": 1.0})
    # der Kontakt meldet nichts: kein zusätzlicher Verlust; der eigene Eingang senkt „außen“
    assert np.array_equal(kontakt.t_aussen(d), d.t_aussen)
    assert (eigen.t_aussen(d)[103:120] < d.t_aussen[103:120]).all()
    assert np.array_equal(eigen.t_aussen(d)[:103], d.t_aussen[:103])
    # Minuten mit „Lüften vermutet“ zählen nur im Modell mit eigenem Eingang als Messung
    assert np.isnan(kontakt.y(d)[95:107]).all() and np.isfinite(eigen.y(d)[95:107]).any()


def test_kombinationen_sind_als_bausteine_angemeldet() -> None:
    assert "E1+E3+H1+H0b" in kd.KOMBINATIONEN and "E1+H0bg" in kd.KOMBINATIONEN
    assert all(hp.BAUSTEINE[n].basis == "E1" for n in kd.KOMBINATIONEN if "H0bg" not in n)
    # die gemeinsame Zeitkonstante startet von der Lösung mit einer Zeitkonstante je Raum
    assert hp.BAUSTEINE["E1+E3+H1+H0bg"].basis == "E1+E3+H1+H0b"
    assert hp.BAUSTEINE["E1+H0bg"].basis == "E1+H0b"
    b = hp.BAUSTEINE["E1+E3r+H1+H0b"]
    assert b.wasser and b.fuehler and b.zusatz == ("k_fenster",)
    assert set(b.fest_raum) == set(kd.OHNE_KONTAKT) and b.gemeinsam == ()
    assert hp.BAUSTEINE["E1+E3+H0bg"].gemeinsam == ("tau_s",)
    assert kd.raumeigen("E1+E3r+H1") and not kd.raumeigen("E1+E3+H1")


def test_gestoert_zaehlt_auch_lueften_erkannt() -> None:
    t = pd.DataFrame({"kochen60": [False, False, True, False],
                      "fenster60": [False, True, False, False],
                      "erkannt60": [False, False, False, True]})
    assert hp.gestoert_maske(t).tolist() == [False, True, True, True]
    assert hp.gestoert_maske(t.drop(columns="erkannt60")).tolist() == [False, True, True, False]


def _wf(fehler: dict[str, float], gestoert_fehler: float = 0.0,
        wechsel: float = 0.0) -> pd.DataFrame:
    """Walk-Forward-Tabelle mit festen Fehlern je Raum; jeder vierte Start ist gestört. Mit
    `wechsel` ist der Fehler am ersten Tag um so viel größer und am zweiten kleiner."""
    start = pd.date_range("2030-01-07", periods=240, freq="10min", tz="Europe/Berlin")
    teile = []
    tag = np.where(start.day == 7, 1.0, -1.0)
    for raum, f in fehler.items():
        gest = np.arange(len(start)) % 4 == 0
        teile.append(pd.DataFrame({
            "raum": raum, "start": start, "y60": 20.0,
            "m60": 20.0 + np.where(gest, gestoert_fehler, f + wechsel * tag),
            "ruhig": False, "Änderung": True,
            "kochen60": False, "fenster60": gest, "lueften60": False, "erkannt60": False,
            "testtag": start.strftime("%Y-%m-%d")}))
    return pd.concat(teile, ignore_index=True)


def test_auswahl_je_raum_nach_der_hauptkennzahl(monkeypatch) -> None:
    raeume = ("WZ", "SZ", "KU", "AZ")
    tabellen = {
        "Basis": _wf(dict.fromkeys(raeume, 0.20), 0.20),
        # in den gestörten Starts viel besser, in den ungestörten schlechter als „E1“
        "E1+E3": _wf({"WZ": 0.15, "SZ": 0.15, "KU": 0.30, "AZ": 0.15}, 0.0),
        "E1": _wf({"WZ": 0.18, "SZ": 0.10, "KU": 0.12, "AZ": 0.25}, 0.20),
        "E1+E3r": _wf(dict.fromkeys(raeume, 0.05), 0.20),
    }
    monkeypatch.setattr(kd.wf, "lade", lambda name: tabellen[name])
    # nur Kombinationen mit denselben Testtagen wie „Basis“ zählen als gerechnet
    monkeypatch.setattr(kd.hp, "_lade", lambda art, name: {})
    monkeypatch.setattr(kd.hp, "_wf_vorhanden", lambda name: name in tabellen)
    tabellen["E1+H1"] = tabellen["E1"][tabellen["E1"]["testtag"] == "2030-01-07"]
    assert kd.gerechnet() == ["E1", "E1+E3", "E1+E3r"]
    del tabellen["E1+H1"]
    monkeypatch.setattr(kd, "gerechnet", lambda namen=None: [n for n in tabellen if n != "Basis"])
    monkeypatch.setattr(kd, "groessen", lambda name, raum: 10 + len(name.split("+")))
    wahl = kd.auswahl()
    # WZ und AZ: „Lüften erkannt“ zählt dort und hat die kleinste Hauptkennzahl
    assert wahl["WZ"]["gewaehlt"] == "E1+E3r" and wahl["AZ"]["gewaehlt"] == "E1+E3r"
    # SZ und KU: „E1+E3r“ zählt nicht; KU: „E1+E3“ ist gegen „Basis“ schlechter (Regel)
    assert wahl["SZ"]["gewaehlt"] == "E1" and wahl["KU"]["gewaehlt"] == "E1"
    assert "E1+E3" not in wahl["KU"]["rang"] and wahl["KU"]["rang"] == ["E1"]
    assert wahl["SZ"]["rang"] == ["E1", "E1+E3"]
    assert abs(wahl["WZ"]["haupt_basis"] - 0.20) < 1e-9
    assert abs(wahl["WZ"]["haupt"] - 0.05) < 1e-9
    # feste Abstände: Die Spitzengruppe besteht nur aus der besten Kombination
    assert [s["name"] for s in wahl["KU"]["spitze"]] == ["E1"] and wahl["KU"]["beste"] == "E1"


def test_einfachste_kombination_der_spitzengruppe_gewinnt(monkeypatch) -> None:
    raeume = ("WZ", "SZ", "KU", "AZ")
    tabellen = {
        "Basis": _wf(dict.fromkeys(raeume, 0.20), 0.20),
        # beste Hauptkennzahl, aber viele Größen
        "E1+E3+H1+H0b": _wf(dict.fromkeys(raeume, 0.100), 0.20),
        # kaum schlechter: obere Grenze der Differenz zur besten unter +0,02 K
        "E1+E3": _wf(dict.fromkeys(raeume, 0.102), 0.20, wechsel=0.005),
        "E1+E3+H1": _wf(dict.fromkeys(raeume, 0.101), 0.20, wechsel=0.005),
        # im Mittel gleich, aber so stark wechselnd, dass die obere Grenze über +0,02 K liegt
        "E1+H1": _wf(dict.fromkeys(raeume, 0.100), 0.20, wechsel=0.12),
        # klar schlechter: nicht in der Spitzengruppe, obwohl am einfachsten
        "E1": _wf(dict.fromkeys(raeume, 0.15), 0.20),
        "B2": _wf(dict.fromkeys(raeume, 0.19), 0.20),
    }
    monkeypatch.setattr(kd.wf, "lade", lambda name: tabellen[name])
    monkeypatch.setattr(kd, "gerechnet", lambda namen=None: [n for n in tabellen if n != "Basis"])
    monkeypatch.setattr(kd, "groessen", lambda name, raum: 10 + len(name.split("+")))
    monkeypatch.setattr(kd.db, "stand_zeile", lambda: "Stand: Test")
    w = kd.auswahl()["SZ"]
    assert w["beste"] == "E1+E3+H1+H0b" and w["gewaehlt"] == "E1+E3"
    assert [s["name"] for s in w["spitze"]] == ["E1+E3+H1+H0b", "E1+E3+H1", "E1+E3"]
    assert [s["groessen"] for s in w["spitze"]] == [14, 13, 12]
    assert 0 < w["spitze"][2]["bis"] <= kd.SPITZE_OBERGRENZE
    assert w["gegen_beste"]["E1+H1"][2] > kd.SPITZE_OBERGRENZE  # zu unsicher: nicht dabei
    assert "E1" in w["rang"] and w["gegen_beste"]["E1"][1] > 0  # ganzes Intervall über 0
    # der erste Testtag hat mehr Starts als der zweite: Mittel 0,102 + 0,005 · (0,6 − 0,4)
    assert abs(w["haupt"] - 0.103) < 1e-9 and abs(w["haupt_beste"] - 0.100) < 1e-9
    # Gleichstand bei der Zahl der Größen: die kleinere Hauptkennzahl
    monkeypatch.setattr(kd, "groessen", lambda name, raum: 12)
    assert kd.auswahl()["SZ"]["gewaehlt"] == "E1+E3+H1+H0b"
    # der Stand für die Seite trägt Größen, Spitzengruppe und die Differenz zur besten
    monkeypatch.setattr(kd, "groessen", lambda name, raum: 10 + len(name.split("+")))
    zeilen = {z["name"]: z for z in kd.stand()["zeilen"] if z["raum"] == "SZ"}
    assert zeilen["E1+E3"]["spitze"] and not zeilen["E1"]["spitze"]
    assert zeilen["E1+E3"]["groessen"] == 12 and "beste_diff" in zeilen["E1"]
    assert "beste_diff" not in zeilen["E1+E3+H1+H0b"]


def test_walkforward_wird_nur_um_fehlende_testtage_ergaenzt(monkeypatch, tmp_path) -> None:
    tage = [pd.Timestamp("2030-01-07", tz="Europe/Berlin"),
            pd.Timestamp("2030-01-08", tz="Europe/Berlin")]
    voll = _wf({"WZ": 0.1})
    gerechnet: list[list[str]] = []

    def walkforward(eng, raeume, rezepte, kerne=None, ausgabe=print, tage=None):
        namen = [t.strftime("%Y-%m-%d") for t in tage]
        gerechnet.append(namen)
        neu = voll[voll["testtag"].isin(namen)]
        neu.to_parquet(tmp_path / "e1.parquet")
        pd.DataFrame({"raum": "WZ", "testtag": namen, "u0": 0.1}).to_parquet(
            tmp_path / "e1_werte.parquet")
        return neu

    monkeypatch.setattr(kd.wf, "ordner", lambda: tmp_path)
    monkeypatch.setattr(kd.wf, "walkforward", walkforward)
    monkeypatch.setattr(kd.hp, "rezepte", lambda name: {"WZ": None})
    monkeypatch.setattr(kd.wf, "testtage", lambda eng: tage[:1])
    assert kd.walkforward_fortschreiben(None, "E1") == 1  # noch nichts da: alles rechnen
    monkeypatch.setattr(kd.wf, "testtage", lambda eng: tage)
    assert kd.walkforward_fortschreiben(None, "E1") == 1  # nur der neue Tag
    assert gerechnet == [["2030-01-07"], ["2030-01-08"]]
    assert kd.walkforward_fortschreiben(None, "E1") == 0 and len(gerechnet) == 2
    alle = pd.read_parquet(tmp_path / "e1.parquet")
    assert len(alle) == len(voll) and set(alle["testtag"]) == {"2030-01-07", "2030-01-08"}
    assert len(pd.read_parquet(tmp_path / "e1_werte.parquet")) == 2


def test_walkforward_rechnet_testtage_mit_geaenderten_eingangsdaten_einmal_neu(
        monkeypatch, tmp_path) -> None:
    """Eine Tabelle von vor dem Öffnungsanteil (ohne Kennung des Datenstands) behält die
    Testtage davor; die Testtage ab dem Stichtag werden einmal neu gerechnet."""
    tage = [pd.Timestamp(t, tz="Europe/Berlin") for t in ("2026-12-08", "2026-12-09",
                                                           "2026-12-10")]
    namen = [t.strftime("%Y-%m-%d") for t in tage]
    spalten = {"raum": "WZ", "start": 0, "m60": 1.0, "y60": 1.0, "erkannt60": False}
    pd.DataFrame([spalten | {"testtag": n} for n in namen]).to_parquet(tmp_path / "e1.parquet")
    pd.DataFrame({"raum": "WZ", "testtag": namen, "u0": 0.1}).to_parquet(
        tmp_path / "e1_werte.parquet")
    gerechnet: list[list[str]] = []

    def walkforward(eng, raeume, rezepte, kerne=None, ausgabe=print, tage=None):
        neu = [t.strftime("%Y-%m-%d") for t in tage]
        gerechnet.append(neu)
        tabelle = pd.DataFrame([spalten | {"testtag": n, "m60": 2.0} for n in neu])
        tabelle.to_parquet(tmp_path / "e1.parquet")
        pd.DataFrame({"raum": "WZ", "testtag": neu, "u0": 0.2}).to_parquet(
            tmp_path / "e1_werte.parquet")
        return tabelle

    monkeypatch.setattr(kd.wf, "ordner", lambda: tmp_path)
    monkeypatch.setattr(kd.wf, "walkforward", walkforward)
    monkeypatch.setattr(kd.hp, "rezepte", lambda name: {"WZ": None})
    monkeypatch.setattr(kd.wf, "testtage", lambda eng: tage)
    assert kd.walkforward_fortschreiben(None, "E1") == 2
    assert gerechnet == [["2026-12-09", "2026-12-10"]]
    alle = pd.read_parquet(tmp_path / "e1.parquet").set_index("testtag")["m60"]
    assert alle.to_dict() == {"2026-12-08": 1.0, "2026-12-09": 2.0, "2026-12-10": 2.0}
    werte = pd.read_parquet(tmp_path / "e1_werte.parquet").set_index("testtag")["u0"]
    assert werte.to_dict() == {"2026-12-08": 0.1, "2026-12-09": 0.2, "2026-12-10": 0.2}
    assert kd.walkforward_fortschreiben(None, "E1") == 0 and len(gerechnet) == 1  # nur einmal


def test_bericht_aus_einem_stand_ohne_weitere_ergebnisse(monkeypatch, tmp_path) -> None:
    """Der Bericht entsteht auch, wenn nur der Walk-Forward gerechnet ist."""
    from heizung_mpc import kandidatenbericht as kb

    raeume = ("WZ", "SZ", "KU", "AZ")
    tabellen = {"Basis": _wf(dict.fromkeys(raeume, 0.20), 0.20),
                "B2": _wf(dict.fromkeys(raeume, 0.19), 0.20),
                "E1": _wf({"WZ": 0.18, "SZ": 0.10, "KU": 0.12, "AZ": 0.25}, 0.20)}
    monkeypatch.setattr(kd.wf, "lade", lambda name: tabellen[name])
    monkeypatch.setattr(kd, "gerechnet", lambda namen=None: ["B2", "E1"])
    monkeypatch.setattr(kd, "groessen", lambda name, raum: 10 + len(name.split("+")))
    monkeypatch.setattr(kd, "ordner", lambda: tmp_path)
    monkeypatch.setattr(kd.db, "stand_zeile", lambda: "Stand: Test")
    monkeypatch.setattr(kb.hp, "_lade", lambda art, name: None)
    monkeypatch.setattr(kb.pa, "datei", lambda name: tmp_path / f"{name}.parquet")
    monkeypatch.setattr(kb.tn, "lade", lambda: None)
    monkeypatch.setattr(kb, "lade_raumdaten", lambda k: (_ for _ in ()).throw(RuntimeError()))
    # Obergrenze als Kurve: erfundene Zahlen je Rauschanteil
    import json

    kurve = {str(f): {"quote": q, "quote_von": q - 0.03, "quote_bis": min(q + 0.03, 1.0),
                      "abweichung": 0.05 + 0.25 * f, "n": 180}
             for f, q in zip(kd.RAUSCH_FAKTOREN, (0.58, 0.72, 0.86, 0.94, 0.99, 1.0, 1.0),
                             strict=True)}
    og = {"WZ": {"name": "E1", **kurve, "ist": {"stufe1": 0.84, "haupt": 0.173},
                 "anteil_quote": 0.53, "anteil_abweichung": 0.49, "anteil_97": 0.29}}
    kd._obergrenze_bild(og, tmp_path / "obergrenze.png")
    assert (tmp_path / "obergrenze.png").stat().st_size > 5000
    (tmp_path / "obergrenze.json").write_text(json.dumps(og), encoding="utf-8")
    text = kb.schreibe().read_text(encoding="utf-8")
    assert "| Raum | Kombination | Starts | Anteil 1 | Anteil 0,75 |" in text
    assert "| WZ | 84 % | 0,53 | 0,173 K | 0,49 | 0,29 | 55 % von heute |" in text
    assert "![Quote gegen Rauschanteil](obergrenze.png)" in text
    assert "## Auswahl je Raum (Regeln 1 und 5)" in text and "## KU (Küche): Kandidaten" in text
    assert "| SZ | E1 | 11 | 0,100 K | E1 | 0,100 K | 0,200 K | 0,190 K |" in text
    assert "| E1 (11) |" in text  # Spitzengruppe mit der Zahl der Größen
    assert "E1 **←**" in text and "Zählung nicht möglich" in text
    st = kd.stand()
    assert st["auswahl"]["AZ"]["gewaehlt"] == "B2" and len(st["testtage"]) == 2
    zeile = next(z for z in st["zeilen"] if z["name"] == "E1" and z["raum"] == "KU")
    assert zeile["erfuellt"] and abs(zeile["ungestoert_diff"] + 0.08) < 1e-9
    assert abs(zeile["b2_ungestoert_diff"] + 0.07) < 1e-9
    # Labor gegen Prod: eine Zeile je Raum, im Bericht und im Stand
    assert "## Labor gegen Prod" in text and text.count("\n- ") >= 4
    prod = kd.gegen_prod(st, {"WZ": "E1", "SZ": "E1+E3b", "KU": "B2", "AZ": "B2"})
    assert not prod["WZ"]["weicht_ab"] and "keine Abweichung" in prod["WZ"]["zeile"]
    assert prod["SZ"]["weicht_ab"] and prod["SZ"]["labor"] == "E1" and prod["SZ"]["prod"] == (
        "E1+E3b")
    assert "Labor wählt „E1“, Prod hat „E1+E3b“" in prod["SZ"]["zeile"]
    assert "0,100 gegen 0,200 K, Differenz -0,100 K [" in prod["SZ"]["zeile"]
    assert not prod["AZ"]["weicht_ab"] and prod["KU"]["weicht_ab"]
    # wählt das Labor „Basis“, ist das dasselbe wie das Rezept von Prod
    basis = kd.gegen_prod({"auswahl": {"WZ": st["auswahl"]["WZ"] | {"gewaehlt": "Basis"}},
                           "zeilen": []}, {"WZ": "E1+E3"})
    assert not basis["WZ"]["weicht_ab"] and basis["WZ"]["labor"] == "E1+E3"


def test_seite_zeigt_basis_zuerst_und_markiert_die_wahl(monkeypatch) -> None:
    import pytest

    pytest.importorskip("nicegui")
    from heizung_mpc.ui import kandidaten_seite as ks

    raeume = ("WZ", "SZ", "KU", "AZ")
    tabellen = {"Basis": _wf(dict.fromkeys(raeume, 0.20), 0.20),
                "B2": _wf(dict.fromkeys(raeume, 0.19), 0.20),
                "E1": _wf({"WZ": 0.18, "SZ": 0.10, "KU": 0.12, "AZ": 0.25}, 0.20)}
    monkeypatch.setattr(kd.wf, "lade", lambda name: tabellen[name])
    monkeypatch.setattr(kd, "gerechnet", lambda namen=None: ["B2", "E1"])
    monkeypatch.setattr(kd, "groessen", lambda name, raum: 10 + len(name.split("+")))
    monkeypatch.setattr(kd.db, "stand_zeile", lambda: "Stand: Test")
    zeilen = ks.raum_zeilen(kd.stand(), "KU")
    assert [z["name"] for z in zeilen] == ["Basis (aktiv)", "E1 ← gewählt", "B2"]
    assert zeilen[1]["haupt"] == "0,120" and zeilen[1]["regel"] == "erfüllt"
    assert zeilen[1]["gegen"].startswith("-0,080 [") and zeilen[0]["starts"] == "180"
    assert zeilen[1]["spitze"] == "ja (beste)" and zeilen[1]["groessen"] == "11"
    assert zeilen[2]["spitze"] == "–" and zeilen[2]["gegen_beste"].startswith("+0,070 [")
    assert ks.raum_zeilen(kd.stand(), "Bad") == []

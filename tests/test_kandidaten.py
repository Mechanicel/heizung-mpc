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


def _wf(fehler: dict[str, float], gestoert_fehler: float = 0.0) -> pd.DataFrame:
    """Walk-Forward-Tabelle mit festen Fehlern je Raum; jeder vierte Start ist gestört."""
    start = pd.date_range("2030-01-07", periods=240, freq="10min", tz="Europe/Berlin")
    teile = []
    for raum, f in fehler.items():
        gest = np.arange(len(start)) % 4 == 0
        teile.append(pd.DataFrame({
            "raum": raum, "start": start, "y60": 20.0,
            "m60": 20.0 + np.where(gest, gestoert_fehler, f), "ruhig": False, "Änderung": True,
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
    wahl = kd.auswahl()
    # WZ und AZ: „Lüften erkannt“ zählt dort und hat die kleinste Hauptkennzahl
    assert wahl["WZ"]["gewaehlt"] == "E1+E3r" and wahl["AZ"]["gewaehlt"] == "E1+E3r"
    # SZ und KU: „E1+E3r“ zählt nicht; KU: „E1+E3“ ist gegen „Basis“ schlechter (Regel)
    assert wahl["SZ"]["gewaehlt"] == "E1" and wahl["KU"]["gewaehlt"] == "E1"
    assert "E1+E3" not in wahl["KU"]["rang"] and wahl["KU"]["rang"] == ["E1"]
    assert wahl["SZ"]["rang"] == ["E1", "E1+E3"]
    assert abs(wahl["WZ"]["haupt_basis"] - 0.20) < 1e-9
    assert abs(wahl["WZ"]["haupt"] - 0.05) < 1e-9
    assert kd.kandidaten_liste(wahl)[0] == "B2"


def test_bericht_aus_einem_stand_ohne_weitere_ergebnisse(monkeypatch, tmp_path) -> None:
    """Der Bericht entsteht auch, wenn nur der Walk-Forward gerechnet ist."""
    from heizung_mpc import kandidatenbericht as kb

    raeume = ("WZ", "SZ", "KU", "AZ")
    tabellen = {"Basis": _wf(dict.fromkeys(raeume, 0.20), 0.20),
                "B2": _wf(dict.fromkeys(raeume, 0.19), 0.20),
                "E1": _wf({"WZ": 0.18, "SZ": 0.10, "KU": 0.12, "AZ": 0.25}, 0.20)}
    monkeypatch.setattr(kd.wf, "lade", lambda name: tabellen[name])
    monkeypatch.setattr(kd, "gerechnet", lambda namen=None: ["B2", "E1"])
    monkeypatch.setattr(kd, "ordner", lambda: tmp_path)
    monkeypatch.setattr(kd.db, "stand_zeile", lambda: "Stand: Test")
    monkeypatch.setattr(kb.hp, "_lade", lambda art, name: None)
    monkeypatch.setattr(kb.pa, "datei", lambda name: tmp_path / f"{name}.parquet")
    monkeypatch.setattr(kb.tn, "lade", lambda: None)
    monkeypatch.setattr(kb, "lade_raumdaten", lambda k: (_ for _ in ()).throw(RuntimeError()))
    text = kb.schreibe().read_text(encoding="utf-8")
    assert "## Auswahl je Raum (Regel 1)" in text and "## KU (Küche): Kandidaten" in text
    assert "| SZ | E1 | 0,100 K | 0,200 K | 0,190 K |" in text
    assert "E1 **←**" in text and "Zählung nicht möglich" in text
    st = kd.stand()
    assert st["auswahl"]["AZ"]["gewaehlt"] == "B2" and len(st["testtage"]) == 2
    zeile = next(z for z in st["zeilen"] if z["name"] == "E1" and z["raum"] == "KU")
    assert zeile["erfuellt"] and abs(zeile["ungestoert_diff"] + 0.08) < 1e-9
    assert abs(zeile["b2_ungestoert_diff"] + 0.07) < 1e-9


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
    monkeypatch.setattr(kd.db, "stand_zeile", lambda: "Stand: Test")
    zeilen = ks.raum_zeilen(kd.stand(), "KU")
    assert [z["name"] for z in zeilen] == ["Basis (aktiv)", "E1 ← gewählt", "B2"]
    assert zeilen[1]["haupt"] == "0,120" and zeilen[1]["regel"] == "erfüllt"
    assert zeilen[1]["gegen"].startswith("-0,080 [") and zeilen[0]["starts"] == "180"
    assert ks.raum_zeilen(kd.stand(), "Bad") == []

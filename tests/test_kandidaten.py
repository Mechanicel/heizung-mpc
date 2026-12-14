"""Bausteine je Raum: „Lüften erkannt“, Kombinationen, Auswahl je Raum (synthetische Daten)."""

import dataclasses

import numpy as np
import pandas as pd

from heizung_mpc import heizkoerperpruefung as hp
from heizung_mpc import kandidaten as kd
from heizung_mpc.modell import raumdaten as rd
from heizung_mpc.modell import raummodell as rm
from heizung_mpc.modell.raumdaten import ERKANNT_MAX_MIN, RaumDaten, messungen
from heizung_mpc.modell.schaetzung import Modell
from heizung_mpc.regler.planer import mit_regel_messungen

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


def test_fenster_bis_bezug_verlaengert_bis_der_bezugskontakt_zu_ist() -> None:
    n = 80
    gemeinsam, bezug = np.zeros(n, bool), np.zeros(n, bool)
    bezug[10:17], gemeinsam[12:15] = True, True  # Bezug länger offen als „alle Fenster“
    bezug[30:36] = True  # Bezug allein offen: kein gemeinsames Lüften
    gemeinsam[50:52] = True  # gemeinsamer Eingang ohne Bezug bleibt, wie er ist
    bezug[60:66], gemeinsam[64] = True, True  # Treffer erst spät in der Phase
    lang = rd.fenster_bis_bezug(gemeinsam, bezug)
    erwartet = np.zeros(n, bool)
    erwartet[12:17] = erwartet[50:52] = erwartet[64:66] = True
    assert np.array_equal(lang, erwartet)
    # jede Minute nutzt nur Werte bis zu dieser Minute
    for t in (13, 16, 40, 65):
        assert np.array_equal(rd.fenster_bis_bezug(gemeinsam[:t], bezug[:t]), lang[:t])
    # gegen die Rechnung Minute für Minute, mit zufälligen Verläufen
    rng = np.random.default_rng(7)
    for _ in range(20):
        g, b = rng.random(300) < 0.08, np.repeat(rng.random(30) < 0.4, 10)
        soll, aktiv = g.copy(), False
        for i in range(len(g)):
            aktiv = bool(b[i]) and (aktiv or bool(g[i]))
            soll[i] |= aktiv
        assert np.array_equal(rd.fenster_bis_bezug(g, b), soll)
    assert rd.fenster_bis_bezug(np.zeros(0, bool), np.zeros(0, bool)).shape == (0,)


def _daten_mit_fenster(lang: bool = True) -> RaumDaten:
    """Wie `_daten`; „alle Fenster offen“ in den Minuten 100 bis 102, der verlängerte
    Eingang (Spalte `fenster_lang`) bis Minute 104."""
    d = _daten()
    offen, laenger = np.zeros(N, bool), np.zeros(N, bool)
    offen[100:103], laenger[100:105] = True, True
    df = d.df.assign(fenster_offen=pd.array(offen, dtype="boolean"))
    if lang:
        df = df.assign(fenster_lang=pd.array(laenger, dtype="boolean"))
    return dataclasses.replace(d, df=df)


def test_modell_mit_verlaengertem_eingang_rechnet_bis_zum_schliessen_des_bezugs() -> None:
    w = rm.startwerte() | {"k_fenster": 0.01}
    s = rm.STRUKTUREN["LHW"]
    kontakt, lang = Modell(s, w), Modell(s, w | {"lueften_lang": 1.0})
    d = _daten_mit_fenster()
    gesenkt = lambda m, d=d: np.flatnonzero(m.t_aussen(d) < d.t_aussen).tolist()
    assert gesenkt(kontakt) == [100, 101, 102]
    assert gesenkt(lang) == [100, 101, 102, 103, 104]
    # gleicher Antrieb in allen Minuten: Raum beim Öffnen (20,0) minus außen (5,0)
    senkung = w["k_fenster"] * w["tau_la"] * 15.0
    assert np.allclose((d.t_aussen - lang.t_aussen(d))[100:105], senkung)
    assert np.flatnonzero(lang.fenster(d)).tolist() == [100, 101, 102, 103, 104]
    assert np.array_equal(kontakt.fenster(d), d.fenster_offen())
    # die Messungen bleiben dieselben
    assert np.array_equal(kontakt.y(d), lang.y(d), equal_nan=True)
    # Zwischenergebnisse folgen dem Eingang: derselbe Datensatz, erst kurz, dann lang, dann kurz
    frisch = _daten_mit_fenster()
    assert np.array_equal(lang.t_aussen(d), lang.t_aussen(frisch))
    assert np.array_equal(kontakt.t_aussen(d), kontakt.t_aussen(_daten_mit_fenster()))
    # ohne die Spalte (Raum mit eigenem Kontakt): der Kontakt selbst
    ohne = _daten_mit_fenster(lang=False)
    assert np.array_equal(lang.t_aussen(ohne), kontakt.t_aussen(ohne))
    assert np.array_equal(lang.fenster(ohne), ohne.fenster_offen())
    # und der Filter läuft damit (log L ändert sich gegenüber dem kurzen Eingang)
    maske = d.maske(d.index[0], d.index[-1])
    assert lang.log_likelihood(d, maske) != kontakt.log_likelihood(d, maske)


def test_unsicherer_luftverlust_laesst_die_wand_warm() -> None:
    """Das Fenster ist kurz offen, der Fühler fällt aber stärker und länger, als der
    Lüften-Baustein erklärt (träger Fühler, Durchzug). Ohne `q_fenster` senkt der Filter
    dafür die Wand; mit `q_fenster` geht die Überraschung auf die Luft, die Wand bleibt warm
    und das Modell erwartet danach mehr Erholung von selbst. Messungen wie im Regler (alle
    Meldungen zählen)."""
    d = mit_regel_messungen(_daten_mit_fenster(lang=False))
    s = rm.STRUKTUREN["LHW"]
    w = rm.startwerte() | {"k_fenster": 0.002}
    ia, iw = s.luft, s.zustaende.index("w")
    keine = np.zeros(N, bool)
    zustand = lambda m: m.lauf(d, keine, True)[0][2]
    ohne, mit = zustand(Modell(s, w)), zustand(Modell(s, w | {"q_fenster": 1.0}))
    # bis zum Öffnen des Fensters rechnen beide dasselbe
    assert np.array_equal(ohne[:101], mit[:101])
    fall = lambda xs: float(xs[99, iw] - xs[100:125, iw].min())
    # (das Modell hier hat keinen trägen Fühler: Was nach dem Schließen noch fällt, trifft
    # weiter die Wand – deshalb deutlich weniger, nicht nichts)
    assert fall(ohne) > 0.1 and fall(mit) < 0.7 * fall(ohne)
    # die Luft folgt in beiden Fällen dem Fühler (19,4 nach dem Lüften)
    assert abs(ohne[115, ia] - 19.4) < 0.3 and abs(mit[115, ia] - 19.4) < 0.3
    # Vorhersage 30 min nach dem Lüften ohne Heizen: mit warmer Wand höher
    start = np.array([115], dtype=np.int64)
    vor = lambda m: float(m.vorhersage(d, start, False, np.array([30], dtype=np.int64))[0][0, 0])
    assert vor(Modell(s, w | {"q_fenster": 1.0})) > vor(Modell(s, w)) + 0.02
    # ohne offenes Fenster ändert `q_fenster` nichts
    zu = mit_regel_messungen(_daten())
    np.testing.assert_array_equal(Modell(s, w).lauf(zu, keine, True)[0][2],
                                  Modell(s, w | {"q_fenster": 1.0}).lauf(zu, keine, True)[0][2])


def test_verlaengerter_eingang_nur_fuer_raeume_ohne_eigenen_kontakt(monkeypatch) -> None:
    d = _daten_mit_fenster(lang=False)
    bezug = np.zeros(N, bool)
    bezug[99:106] = True
    raster = {"SZ": pd.DataFrame({"fenster_offen": pd.array(bezug, dtype="boolean")},
                                 index=d.index)}
    monkeypatch.setattr(rd, "_minuten", lambda k, eng: raster.get(k))
    monkeypatch.setattr(rd, "raeume_mit_kontakt", lambda: ("SZ", "KU"))
    lang = rd._lang_aus_bezug("WZ", d.df, None)
    assert np.flatnonzero(lang).tolist() == [100, 101, 102, 103, 104, 105]
    assert rd._lang_aus_bezug("SZ", d.df, None) is None
    assert rd._lang_aus_bezug("KU", d.df, None) is None
    # eigener Kontakt aus der privaten Konfiguration: dann gilt der, nicht der Bezugsraum
    monkeypatch.setattr(rd, "raeume_mit_kontakt", lambda: ("WZ", "SZ", "KU"))
    assert rd._lang_aus_bezug("WZ", d.df, None) is None
    monkeypatch.setattr(rd, "raeume_mit_kontakt", lambda: ("SZ", "KU"))
    raster.clear()  # Bezugsraum ohne Daten
    assert rd._lang_aus_bezug("WZ", d.df, None) is None


def test_kombinationen_mit_unsicherem_luftverlust_und_verlaengertem_eingang() -> None:
    for name in ("E1+E3u", "E1+E3u+H0b", "E1+E3u+H0bg", "E1+E3s+H0bg", "E1+E3su+H1+H0bg"):
        assert name in kd.KOMBINATIONEN
    assert hp.BAUSTEINE["E1+E3u+H0bg"].basis == "E1+E3u+H0b"
    u, s, su = (hp.BAUSTEINE[f"E1+{n}+H0b"] for n in ("E3u", "E3s", "E3su"))
    for b in (u, s, su):
        assert b.zusatz == ("k_fenster",) and set(b.fest_raum) == set(kd.OHNE_KONTAKT)
    assert all(v == {"q_fenster": kd.Q_FENSTER} for v in u.fest_raum.values())
    assert all(v == {"lueften_lang": 1.0} for v in s.fest_raum.values())
    assert all(v == {"lueften_lang": 1.0, "q_fenster": kd.Q_FENSTER}
               for v in su.fest_raum.values())
    # zählt wie „Lüften erkannt“ nur in den Räumen ohne eigenen Kontakt
    assert kd.zaehlt("E1+E3u+H0bg", "WZ") and kd.zaehlt("E1+E3su", "AZ")
    assert not kd.zaehlt("E1+E3u+H0bg", "SZ") and not kd.zaehlt("E1+E3s", "KU")
    assert not kd.raumeigen("E1+E3u")
    # die bisherigen Kombinationen bleiben, wie sie waren
    assert "E1+E3r+H0bg" not in kd.KOMBINATIONEN and "E1+E3b+H0bg" not in kd.KOMBINATIONEN


def test_kombinationen_sind_als_bausteine_angemeldet() -> None:
    assert "E1+E3+H1+H0b" in kd.KOMBINATIONEN and "E1+H0bg" in kd.KOMBINATIONEN
    # (ebenso die gemeinsame Steigung der Heizkurve „A1“, siehe test_vorlauf)
    assert all(hp.BAUSTEINE[n].basis == "E1" for n in kd.KOMBINATIONEN
               if not {"H0bg", "A1", "M1", "M2"} & set(n.split("+")))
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


def test_baustein_heizkoerperexponent() -> None:
    """Fester Exponent der Wärmeabgabe: auf „E1“ und auf dem Rezept des WZ mit dem
    Lüften-Baustein des allgemeinen Kerns."""
    for name in ("E1+N13", "E1+E3+H0b+N13", "E1+E3+H0bg+N13", "E1+E3+H0b+N124",
                 "E1+E3+H0bg+N124"):
        assert name in kd.KOMBINATIONEN, name
    b = hp.BAUSTEINE["E1+E3+H0bg+N13"]
    assert b.fest == {"hk_exp": 1.3} and b.fuehler and b.basis == "E1+E3+H0b+N13"
    assert hp.BAUSTEINE["E1+E3+H0b+N13"].basis == "E1" and hp.BAUSTEINE["E1+N13"].basis == "E1"
    assert hp.BAUSTEINE["E1+E3+H0bg+N124"].fest == {"hk_exp": 1.24}
    assert "hk_exp" not in hp.BAUSTEINE["E1+N13"].zusatz  # fest, nicht geschätzt
    # nicht mit den Lüften-Formen, die nur der feste Kern rechnet
    assert not any({"N13", "N124"} & set(n.split("+")) and {"E3u", "E3b", "E3c"} & set(n.split("+"))
                   for n in kd.KOMBINATIONEN)

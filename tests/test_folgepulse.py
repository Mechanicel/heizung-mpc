"""Prüfung der Folgepulse: Varianten der Abkühlzeit, Messwege des Reglers, Zustand bei der
Entscheidung und Bericht (synthetische Daten, ohne Datenbank)."""

import dataclasses
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from heizung_mpc import folgepulspruefung as fo
from heizung_mpc.modell import prior
from heizung_mpc.modell import raummodell as rm
from heizung_mpc.modell.rezept import Rezept, prior_tau_hk
from heizung_mpc.modell.schaetzung import Modell
from heizung_mpc.regler import planer


@pytest.fixture(scope="module")
def kw():
    spec = importlib.util.spec_from_file_location(
        "kennwerte", Path(__file__).resolve().parent.parent / "scripts" / "kennwerte.py")
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


def _daten(kw):
    """Synthetischer Raum mit einem Minutenraster, wie das Lüften-Modell es liest."""
    d = kw.daten()
    return dataclasses.replace(d, df=d.df.assign(modus="heat", lueften_vermutet=False))


def _modell(kw, struktur: str = "LHW", **werte) -> Modell:
    return Modell(rm.STRUKTUREN[struktur], rm.startwerte() | kw.BASIS | werte)


def test_prior_der_abkuehlzeit_ist_waehlbar() -> None:
    tau = lambda **kw_: [p for p in prior.priors_raum("LHW", None, None, **kw_)
                         if p.groesse == "tau_hk"]
    (ueblich,) = tau()
    assert ueblich.mitte == pytest.approx(math.sqrt(20 * 60))
    (lang,) = tau(tau_hk_bereich=(60.0, 90.0))
    assert lang.mitte == pytest.approx(math.sqrt(60 * 90))
    assert lang.sd == pytest.approx(math.log(1.5) / 4)  # 60 und 90 min = ±2 Standardabw.
    assert lang.minus_log(60.0) == pytest.approx(2.0) == lang.minus_log(90.0)
    assert tau(tau_hk_frei=True) == []
    # aus den Startwerten eines Rezepts
    assert prior_tau_hk({}) == {"tau_hk_bereich": None, "tau_hk_frei": False}
    assert prior_tau_hk({"prior_tau_hk_von": 60.0, "prior_tau_hk_bis": 90.0})[
        "tau_hk_bereich"] == (60.0, 90.0)
    assert prior_tau_hk({"prior_tau_hk_frei": 1.0})["tau_hk_frei"]
    # Totbereich je Kalibrier-Abschnitt: engerer Prior straft dieselbe Abweichung stärker
    w = {"u0": 0.13, "u0_d0": 0.05, "u0_d1": -0.05}
    assert rm.prior_totbereich(w) == pytest.approx(1.0)
    assert rm.prior_totbereich(w, rm.PRIOR_SD_U0 / 2) == pytest.approx(4.0)


def test_rezepte_der_varianten(monkeypatch) -> None:
    basis = {"WZ": Rezept("aktiv", "LHWTs", ("fuehler_versatz",), {"gamma": 0.5, "tau_hk": 33.0},
                          ("fuehler_versatz",), 0, prior=True)}
    kopie = lambda: {k: dataclasses.replace(r) for k, r in basis.items()}
    monkeypatch.setattr(fo, "lade_rezepte", kopie)
    monkeypatch.setattr(fo.fw, "lade_rezepte", kopie)
    t1, t2 = fo.rezepte("Basis+T1")["WZ"], fo.rezepte("Basis+T2")["WZ"]
    assert t1.name == "Basis+T1" and t1.start["prior_tau_hk_frei"] == 1.0
    assert (t2.start["prior_tau_hk_von"], t2.start["prior_tau_hk_bis"]) == fo.T2_BEREICH
    assert t1.struktur == t2.struktur == "LHWTs" and t2.start["tau_hk"] == 33.0
    q1, q2 = fo.rezepte("Basis+Q1")["WZ"], fo.rezepte("Basis+Q2")["WZ"]
    assert q1.start["q_w"] == fo.fw.Q_W_FEST and "q_w" in q1.fest
    assert set(fo.RAUSCHEN) <= set(q2.nachtraining_fest) and "q_w" not in q2.fest
    assert "gamma" in fo.rezepte("Basis+G1")["WZ"].nachtraining_fest
    assert fo.rezepte("Basis+U1")["WZ"].start["prior_sd_u0_abschnitt"] == rm.PRIOR_SD_U0 / 2
    assert fo.rezepte("Basis+U2")["WZ"].start["prior_sd_u0_abschnitt"] == rm.PRIOR_SD_U0 / 4
    assert fo.rezepte(fo.V_ALT)["WZ"].name == fo.V_ALT
    # eine Kombination der Kandidaten kommt aus deren gemeinsamer Schätzung
    monkeypatch.setattr(fo.hp, "_lade", lambda art, name: {"x": 1} if name == "E1+H1" else None)
    monkeypatch.setattr(fo.hp, "rezepte", lambda name: {"WZ": dataclasses.replace(
        basis["WZ"], name=name, struktur="LHW")})
    assert fo.rezepte("E1+H1")["WZ"].name == "E1+H1"
    assert fo.rezepte(fo.V_BASIS)["WZ"].name == fo.V_BASIS
    assert "prior_tau_hk_frei" not in basis["WZ"].start  # die aktiven Rezepte bleiben
    with pytest.raises(ValueError):
        fo.rezepte("Basis+X")


def test_gehaltener_wert_kommt_bei_lueften_modell_nur_mit_fest_an(kw) -> None:
    """Befund vom 10.12.: Ein Modell mit Lüften-Baustein bildet seine Messungen aus dem
    Minutenraster; der gehaltene Wert des Reglers kommt nur mit `fest` im Filter an."""
    d = _daten(kw)
    d = d.ausschnitt(d.index[0], d.index[2000])
    f = d.fuehler.copy()
    f[-90:] = f[-91]  # seit 90 min keine neue Meldung
    d = dataclasses.replace(d, fuehler=f, df=d.df.assign(fuehler_korr=f))
    ohne_lueften, mit_lueften = _modell(kw), _modell(kw, k_fenster=0.02)
    letzte_stunde = lambda m, daten: int(np.isfinite(m._messung(daten)[0][-60:]).sum())
    heute = planer.mit_regel_messungen(d)
    fest = planer.mit_regel_messungen(d, fest=True)
    nur_meldungen = planer.mit_regel_messungen(d, gehalten=False, fest=True)
    mit_gehaltenem = letzte_stunde(ohne_lueften, heute)
    assert mit_gehaltenem >= 12  # alle 5 min, dazu die Stufen-Messung alle 30 min
    assert letzte_stunde(mit_lueften, heute) <= 2  # nur die Stufen-Messung alle 30 min
    assert letzte_stunde(mit_lueften, fest) == mit_gehaltenem
    assert letzte_stunde(mit_lueften, nur_meldungen) <= 2
    # die Einstellung übersteht Ausschnitt und Verlängerung
    assert fest.verlaengere(5).messung_fest and fest.ausschnitt(
        d.index[0], d.index[100]).messung_fest
    assert not heute.verlaengere(5).messung_fest
    # mit dem gehaltenen Wert ist der Filter sich über den Raum sicherer
    streuung = lambda daten: float(np.sqrt(mit_lueften.lauf(
        daten, np.zeros(len(daten.u), bool), True)[0][3][-1][0, 0]))
    assert streuung(fest) < streuung(heute)
    # der Planer nutzt ihn nur mit der Vorgabe
    assert not planer.Vorgaben().gehalten_immer


def _pulse(d, minuten: list[int]) -> pd.DataFrame:
    zeilen = []
    for i, s in enumerate(minuten):
        zeilen.append({
            "raum": d.kuerzel, "beginn": d.index[s] + pd.Timedelta(seconds=12), "oeffnung": 40,
            "dauer_s": 120, "soll": 20.0, "temperatur": 19.9, "spitze": 20.05,
            "spitze_min": 20 + i, "gewertet": i == 0, "spitze_gem": 20.2 if i == 0 else np.nan,
            "spitze_gem_min": 14.0 if i == 0 else np.nan, "lage": "am Soll", "folge": i > 0})
    t = pd.DataFrame(zeilen)
    return t.assign(art=fo.art(t))


def test_zustand_je_puls(kw) -> None:
    d = _daten(kw)
    m = _modell(kw, k_fenster=0.02, fuehler_versatz=0.05)
    s = int(np.flatnonzero((d.u == 0) & (np.arange(len(d.u)) > 2400))[0]) + 20
    u = d.u.copy()
    u[s:s + 200] = 0.0
    u[s:s + 2], u[s + 25:s + 27] = 0.4, 0.4  # zwei Pulse im Abstand von 25 min
    d = dataclasses.replace(d, u=u)
    alle = _pulse(d, [s, s + 25])
    assert alle["art"].tolist() == ["einzeln", "Folgepuls"]
    zeilen = fo.zustand_zeilen(d, m, alle)
    assert [z["art"] for z in zeilen] == ["einzeln", "Folgepuls"]
    erste, zweite = zeilen
    assert erste["anzeige"] == d.fuehler[s] and "vor_ende_min" not in erste
    assert erste["restwaerme"] == pytest.approx(
        m.werte["r_h"] * (erste["heizkoerper"] - erste["luft"]))
    # Lüften-Modell: „wie heute“ und „nur Meldungen“ sind derselbe Messweg
    for z in zeilen:
        assert z["heute_schaetzung"] == pytest.approx(z["meldungen_schaetzung"], abs=1e-9)
        assert z["gehalten_sd"] <= z["heute_sd"] + 1e-12
        assert np.isfinite(z["heute_spitze"]) and np.isfinite(z["gehalten_spitze"])
    # der Folgepuls kennt seinen Vorpuls: Ende 25 min minus Pulsdauer vorher
    assert zweite["vor_ende_min"] == pytest.approx(23.0)
    assert zweite["vor_spitze_erwartet"] == 20.05 and zweite["vor_spitze_erwartet_min"] == 20
    assert zweite["heizkoerper"] > erste["heizkoerper"]  # die Wärme des Vorpulses ist noch da
    # das Fenster des ersten Pulses endet am zweiten
    if "naechste_min" in erste:
        assert erste["naechste_min"] <= 25
        assert erste["naechste_modell"] == pytest.approx(
            erste["naechste"] - 0.05 * np.sign(erste["naechste"] - erste["anzeige"]))
    assert fo.zustand_zeilen(d, m, alle, tag="1999-01-01") == []
    innov = fo.innovationen(d, m, d.index[s - 600])
    assert {z["klasse"] for z in innov} <= {
        f"steigend, bis {fo.NACH_HEIZEN_MIN} min nach dem Heizen", "steigend, sonst", "fallend"}
    assert all(z["n"] > 0 and abs(z["mittel"]) < 1.0 for z in innov)


def test_bericht_aus_abgelegten_dateien(tmp_path, monkeypatch, kw) -> None:
    """Der Bericht entsteht aus den abgelegten Dateien, auch ohne Walk-Forward."""
    monkeypatch.setattr(fo, "ordner", lambda: tmp_path)
    monkeypatch.setattr(fo.wf, "ordner", lambda: tmp_path / "wf")
    d = kw.daten()
    m = _modell(kw)
    s = 2600
    zeilen = fo.zustand_zeilen(d, m, _pulse(d, [s, s + 25]))
    zweite = [z | {"variante": "Basis+Q1", "wand": z["wand"] + 1.0} for z in zeilen]
    (tmp_path / "zustand.json").write_text(json.dumps({
        "zeilen": fo._json(pd.DataFrame([*zeilen, *zweite])),
        "innovationen": {"WZ": [{"klasse": "fallend", "n": 3, "mittel": -0.05,
                                 "median": -0.04, "positiv": 0.0}]}}), encoding="utf-8")
    pulse = [{"raum": "WZ", "art": a, "fehler": f, "fehler_stufen": round(f / 0.2)}
             for a, f in (("einzeln", 0.02), ("Folgepuls", -0.2), ("Folgepuls", -0.3),
                          ("Folgepuls", -0.1))]
    (tmp_path / "pulse.json").write_text(json.dumps({"varianten": {
        fo.V_ALT: pulse, fo.V_BASIS: pulse, "Basis+T2": pulse[:2]}}), encoding="utf-8")
    (tmp_path / "werte.json").write_text(json.dumps({"varianten": {"Basis+T2": {"WZ": {
        "werte": {"tau_hk": 71.0, "r_h": 0.2}, "werte_ml": {"tau_hk": 68.0}, "c": {},
        "am_rand": []}}}}), encoding="utf-8")
    text = fo.bericht().read_text(encoding="utf-8")
    assert "## a) Nachlauf des Heizkörpers" in text and "68,00 → 71,00" in text
    assert "| Basis+T2 | WZ | Folgepuls | 1 | -0,20 K |" in text
    assert "| Basis | WZ | Folgepuls | 3 | -0,20 K |" in text
    assert "## b) Fühlerstufen" in text and "| WZ | fallend | 3 | -0,050 K |" in text
    assert "## Zustand je Puls" in text and "Folgepuls" in text
    assert "Kein Vergleich möglich" in text  # ohne Walk-Forward kein Raster-Vergleich
    # d) Wand: Abstand Luft − Wand je Variante und die Tabelle je Puls
    assert "## d) Wand nach dem Aufheizen" in text and "Q1/Q2 sind noch nicht gerechnet" in text
    alle_zt = fo._zahlen(pd.DataFrame(fo._json(pd.DataFrame([*zeilen, *zweite]))))
    abstand = fo.zeilen_luft_wand(alle_zt, [fo.V_BASIS, "Basis+Q1"])
    assert {z[0] for z in abstand} == {fo.V_BASIS, "Basis+Q1"}
    wand = fo.zeilen_wand(alle_zt, "WZ", [fo.V_BASIS, "Basis+Q1"])
    assert len(wand) == 2 and len(wand[0]) == 8
    assert float(wand[0][4].replace(",", ".")) == pytest.approx(
        float(wand[0][3].replace(",", ".")) + 1.0, abs=0.011)
    assert fo.zeilen_pulse({"x": pd.DataFrame(pulse)}, "KU") == []
    # nach Öffnungsbereich
    mit_klasse = pd.DataFrame(pulse).assign(
        oeffnung_klasse=["bis 40 %", "bis 40 %", "bis 40 %", "über 70 %"])
    nach = fo.zeilen_oeffnung({"x": mit_klasse}, "WZ")
    assert [z[2] for z in nach] == ["bis 40 %", "über 70 %"] and nach[0][3] == "3"
    assert "## f) Ventilkennlinie" in text
    # Zeit bis zur Spitze: Vorhersage minus Messung, wo beides vorliegt
    mit_zeit = pd.DataFrame(pulse).assign(spitze_nach_min=[30.0, 40.0, 20.0, np.nan],
                                         spitze_gem_min=[10.0, 20.0, np.nan, 5.0])
    zeilen_ = fo.zeilen_pulse({"x": mit_zeit}, "WZ")
    assert zeilen_[0][-1] == "+20 min (n = 1)" and zeilen_[1][-1] == "+20 min (n = 1)"


def test_zeiten_nach_einer_kalibrierung_zaehlen_nicht(kw) -> None:
    d = _daten(kw)  # eine Neukalibrierung nach 1,5 Tagen
    ohne = fo.nach_kalibrierung(d, pd.Timedelta(hours=6))
    k = int(d.kalibrier_minuten()[0])
    assert ohne[k] and ohne[k + 359] and not ohne[k + 360] and not ohne[k - 1]
    assert not ohne[:k].any()  # die Inbetriebnahme liegt weit vor diesen Daten
    r = Rezept("aktiv", "LHW", ("k_fenster",), {}, (), 0, prior=True)
    alle, teil = fo.mit_festen_messungen(d, r), fo.mit_festen_messungen(d, r, ohne)
    assert alle.messung_fest and teil.messung_fest
    # mit Lüften-Baustein zählen auch die Minuten bei offenem Fenster als Messung
    assert np.isfinite(alle.y).sum() > np.isfinite(d.y).sum()
    assert not np.isfinite(teil.y[ohne]).any() and not teil.fit_ok[ohne].any()
    assert np.array_equal(np.isfinite(teil.y[~ohne]), np.isfinite(alle.y[~ohne]))
    assert np.isfinite(d.y[ohne]).any()  # das Original bleibt
    m = _modell(kw, k_fenster=0.02)
    assert np.array_equal(m._messung(teil)[0], teil.y, equal_nan=True)
    zeilen = fo.zeilen_kalibrierung([{
        "k": "SZ", "fassung": fo.F_OHNE, "werte": {"tau_hk": 61.0}, "werte_ml": {"tau_hk": 58.0},
        "anteil": 0.6, "heizminuten": 120, "messungen": 900, "kalibrierungen": ["03.12. 18:36"]}])
    assert zeilen[0][:6] == ["SZ", fo.F_OHNE, "60 %", "120", "900", "58,00 → 61,00"]


def test_basis_ohne_abweichung_des_totbereichs(tmp_path, monkeypatch) -> None:
    """Die nachträgliche Variante nimmt das Modell von „Basis“ und setzt die Abweichungen des
    Totbereichs je Kalibrier-Abschnitt auf null."""
    monkeypatch.setattr(fo.wf, "ordner", lambda: tmp_path)
    monkeypatch.setattr(fo, "rezepte", lambda name: {"WZ": Rezept(name, "LHW", (), {}, (), 0)})
    pd.DataFrame([{"raum": "WZ", "testtag": "2030-01-08", "u0": 0.13, "u0_d0": -0.05,
                   "u0_d1": 0.08, "gamma": 0.8}]).to_parquet(
        tmp_path / f"{fo.wf._dateiname(fo.V_BASIS)}_werte.parquet")
    basis = fo.modell_des_tages(fo.V_BASIS, "WZ", "2030-01-08")
    ohne = fo.modell_des_tages(fo.V_U, "WZ", "2030-01-08")
    assert basis.werte["u0_d1"] == 0.08 and ohne.werte["u0_d1"] == 0.0 == ohne.werte["u0_d0"]
    assert ohne.werte["u0"] == 0.13 and ohne.werte["gamma"] == 0.8
    assert fo.modell_des_tages(fo.V_U, "WZ", "2030-01-09") is None
    assert fo.modell_des_tages(fo.V_BASIS, "SZ", "2030-01-08") is None


def test_tabelle_des_alten_rasters_wird_einmal_aufgehoben(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(fo.wf, "ordner", lambda: tmp_path)
    monkeypatch.setattr(fo.hp, "_basis_kennung", lambda: "neu")
    name = fo.wf._dateiname
    assert not fo.sichere_altes_raster()  # nichts da
    pd.DataFrame({"a": [1]}).to_parquet(tmp_path / f"{name(fo.V_BASIS)}.parquet")
    pd.DataFrame({"a": [2]}).to_parquet(tmp_path / f"{name(fo.V_BASIS)}_werte.parquet")
    (tmp_path / "basis_kennung.txt").write_text("alt", encoding="utf-8")
    assert fo.sichere_altes_raster()
    assert pd.read_parquet(tmp_path / f"{name(fo.V_ALT)}_werte.parquet")["a"].tolist() == [2]
    assert not fo.sichere_altes_raster()  # nur einmal
    (tmp_path / f"{name(fo.V_ALT)}.parquet").unlink()
    (tmp_path / "basis_kennung.txt").write_text("neu", encoding="utf-8")
    assert not fo.sichere_altes_raster()  # „Basis“ ist schon neu gerechnet

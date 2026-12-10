"""Ventilkennlinie mit Sättigung, gemeinsamer Prior für γ, Tagesprofil der Fremdwärme, stationäre
Bilanz und das Nachrechnen eigener Pulse (synthetische Daten, ohne Datenbank)."""

import dataclasses
import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from heizung_mpc import fremdwaermepruefung as fp
from heizung_mpc.modell import prior
from heizung_mpc.modell import raummodell as rm
from heizung_mpc.modell.kenngroessen import abgeleitet, abkuehlraten, verlust_bilanz
from heizung_mpc.modell.rezept import Rezept
from heizung_mpc.modell.schaetzung import Modell
from heizung_mpc.regler import planer


@pytest.fixture(scope="module")
def kw():
    spec = importlib.util.spec_from_file_location(
        "kennwerte", Path(__file__).resolve().parent.parent / "scripts" / "kennwerte.py")
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


def _modell(kw, struktur: str = "LHWT", **werte) -> Modell:
    return Modell(rm.STRUKTUREN[struktur], rm.startwerte() | kw.BASIS | werte)


def test_saettigung_flacht_ab_und_haelt_die_enden() -> None:
    x = np.array([0.0, 0.1, 0.5, 1.0])
    steil = rm.saettigung(x, 0.1)
    assert steil[0] == 0.0 and steil[-1] == pytest.approx(1.0)
    assert steil[1] == pytest.approx((1 - math.exp(-1)) / (1 - math.exp(-10)))
    assert steil[2] > 0.99  # schon die halbe Öffnung lässt fast alles durch
    assert rm.saettigung(x, 20.0) == pytest.approx(x, abs=0.01)  # großes u_s: nahezu linear
    assert np.all(np.diff(rm.saettigung(np.linspace(0, 1, 50), 0.3)) > 0)


def test_modell_formt_die_oeffnung_nur_mit_eigener_kennlinie(kw) -> None:
    d = kw.daten()
    ohne, mit = _modell(kw), _modell(kw, u_s=0.2, gamma=1.0)
    assert ohne.forme(d.u) is d.u  # ohne eigene Kennlinie unverändert (bitgleich)
    offen = d.u > 0
    assert offen.any() and np.all(mit.u_wirksam(d)[offen] > ohne.u_wirksam(d)[offen])
    x = np.array([0.0, 0.25, 1.0])
    assert ohne.durchfluss(x) == pytest.approx(x ** ohne.werte["gamma"])
    assert mit.durchfluss(x) == pytest.approx(rm.saettigung(x, 0.2))
    # die Sättigung ändert die Likelihood, der Schlüssel der Zwischenergebnisse kennt sie
    maske = np.ones(len(d.u), bool)
    assert _modell(kw, u_s=0.2).log_likelihood(d, maske) != _modell(kw, u_s=2.0).log_likelihood(
        d, maske)


def test_fremdwaerme_profil_und_wochenende() -> None:
    minute = np.array([0.0, 360.0, 720.0, 1080.0])
    w = {"f_c1": 0.002, "f_s1": 0.001, "f_c2": 0.0, "f_s2": 0.0}
    q = rm.fremdwaerme_verlauf(minute, np.zeros(4, bool), w)
    assert q == pytest.approx([0.002, 0.001, -0.002, -0.001])
    alle = rm.fremdwaerme_verlauf(np.arange(1440.0), np.zeros(1440, bool), w)
    assert alle.mean() == pytest.approx(0.0, abs=1e-12)  # der Mittelwert ist 0
    we = rm.fremdwaerme_verlauf(minute, np.array([False, True, False, True]),
                                w | {"f_c1e": 0.0, "f_s1e": 0.004, "f_c2e": 0.0, "f_s2e": 0.0})
    assert we == pytest.approx([0.002, 0.004, -0.002, -0.004])
    assert not rm.hat_fremdwaerme({}) and rm.hat_fremdwaerme(w)


def test_fremdwaerme_wirkt_wie_konstante_zusatzwaerme_auf_die_luft(kw) -> None:
    """Ein Profil nur aus dem Term cos(24 h) ist über wenige Minuten praktisch konstant: Die
    Vorhersage muss dann dieselbe sein wie mit `k_fest` in dieser Höhe."""
    d = kw.daten()
    starts = np.array([int(np.argmin(np.abs(d.minute_tag - 5.0)))])  # kurz nach Mitternacht
    hor = np.array([5, 10], dtype=np.int64)
    basis = _modell(kw)
    assert basis.t_aussen(d) is d.t_aussen and basis.fremdwaerme(d) is None
    q = 0.004
    mit_profil = _modell(kw, f_c1=q, f_s1=0.0, f_c2=0.0, f_s2=0.0)
    mit_fest = _modell(kw, k_fest=q)
    assert mit_profil.fremdwaerme(d)[starts[0]] == pytest.approx(q, rel=1e-3)
    # gleicher Zustand beim Start: nur der freie Lauf unterscheidet sich
    for m in (basis, mit_profil, mit_fest):
        m.werte["q_a"] = m.werte["q_h"] = m.werte["q_w"] = 1e-6
    v0 = basis.vorhersage(d, starts, False, hor)[0][0]
    vp = mit_profil.vorhersage(d, starts, False, hor)[0][0]
    vf = mit_fest.vorhersage(d, starts, False, hor)[0][0]
    assert np.all(vp > v0)
    assert vp - v0 == pytest.approx(vf - v0, rel=0.25)


def test_prior_fuer_gemeinsames_gamma_und_fremdwaerme() -> None:
    ohne = prior.priors_raum("LHWT", None, None)
    assert not [p for p in ohne if p.groesse == "gamma"]
    mit = prior.priors_raum("LHWT", None, None, zusatz=(*rm.FREMD, "k_fest", "u_s"),
                            gamma_gem=0.5)
    gamma = next(p for p in mit if p.groesse == "gamma")
    assert gamma.mitte == 0.5 and gamma.minus_log(0.5) == 0.0
    assert gamma.minus_log(0.5 * 1.3) == pytest.approx(0.5)  # eine Standardabweichung
    fremd = [p for p in mit if p.groesse in rm.FREMD]
    assert len(fremd) == 4 and all(p.um_null for p in fremd)
    assert fremd[0].minus_log(0.5 / 60) == pytest.approx(0.5)  # 0,5 K/h = eine Standardabw.
    assert [p for p in mit if p.groesse == "u_s"]


def test_stationaere_bilanz(kw) -> None:
    w = rm.startwerte() | kw.BASIS | {"k_steig": 0.004, "k_nw": 0.001, "k_fest": 0.002}
    b = verlust_bilanz("LHW", w)
    assert b["steigleitung"] == pytest.approx(0.24) and b["nachbarn"] == pytest.approx(0.06)
    assert b["fremd"] == pytest.approx(0.12)
    assert b["netto"] == pytest.approx(b["verlust"] - 0.42)
    # „netto“ ist die Abkühlrate bei laufender Hausheizung aus der Modelltabelle
    assert b["netto"] == pytest.approx(abgeleitet("LHW", w)["verlust_tag"])
    # bei 17 °C außen verliert der Raum nichts, die Zusatzwärme bleibt
    warm = verlust_bilanz("LHW", w, t_aussen=17.0)
    assert warm["verlust"] == pytest.approx(0.0, abs=1e-9) and warm["netto"] < 0
    profil = w | {n: 0.3 for n in rm.stoerprofil_schluessel("a")}
    assert verlust_bilanz("LHW", profil)["fremd"] == pytest.approx(0.12 + 0.3)
    # am Fühler: Die Wände kühlen mit ab und bremsen – erst langsamer als netto, später
    # noch langsamer; ohne Wände (nur Luft) ist die erste Stunde nahe am Netto-Wert
    kalt = w | {"tau_la": 600.0}  # deutlicher Verlust: 1,7 K/h bei 17 K Unterschied
    erste, spaeter = abkuehlraten("LHW", kalt)
    assert 0 < spaeter < erste < verlust_bilanz("LHW", kalt)["netto"]
    assert abgeleitet("LHW", kalt)["abkuehlrate_1h"] == pytest.approx(erste)
    nur_luft = rm.startwerte() | kw.BASIS
    assert abkuehlraten("L", nur_luft)[0] == pytest.approx(
        verlust_bilanz("L", nur_luft)["netto"], rel=0.05)
    assert abkuehlraten("LHW", w, t_aussen=17.0)[0] < 0  # nur Zusatzwärme: Raum wird wärmer


def test_puls_profil_nach_durchfluss() -> None:
    # γ = 0,5: der halbe Durchfluss braucht ein Viertel der wirksamen Öffnung
    fluss = lambda x: np.asarray(x) ** 0.5
    p = planer.puls_profil(0.5, 90, 0.1, fluss)
    wirksam = lambda u: (u - 0.1) / 0.9
    assert p[0] == 0.5 and fluss(wirksam(p[1])) == pytest.approx(0.5 * fluss(wirksam(0.5)),
                                                                 rel=1e-3)
    alt = planer.puls_profil(0.5, 90, 0.1)
    assert wirksam(alt[1]) == pytest.approx(0.5 * wirksam(0.5))
    assert p[1] < alt[1]  # bei γ < 1 rechnete der alte Weg zu viel Wärme für den Bruchteil
    # lineare Kennlinie: beide Wege gleich; unter dem Totbereich fließt nichts
    assert planer.puls_profil(0.5, 90, 0.1, lambda x: x) == pytest.approx(alt)
    assert planer.puls_profil(0.05, 30, 0.1, fluss).tolist() == [0.0]
    assert planer.puls_profil(0.4, 30, 0.0, lambda x: x).tolist() == pytest.approx([0.2])


def _rezept(struktur: str = "LHWT", gamma: float = 0.5) -> Rezept:
    return Rezept("aktiv", struktur, ("fuehler_versatz",), {"gamma": gamma, "q_w": 0.2},
                  ("fuehler_versatz",), 0, prior=True, fest=("g_sonne",))


def test_rezepte_der_varianten(monkeypatch) -> None:
    basis = {"WZ": _rezept("LHWTs", 0.4), "SZ": _rezept("LHW", 0.9)}
    monkeypatch.setattr(fp, "lade_rezepte", lambda: {k: dataclasses.replace(r)
                                                     for k, r in basis.items()})
    assert fp.gamma_gemeinsam(basis) == pytest.approx(0.6)
    assert {r.name for r in fp.rezepte(fp.V_BASIS).values()} == {fp.V_BASIS}
    k1 = fp.rezepte("Basis+K1")["WZ"]
    assert "u_s" in k1.zusatz and k1.start["gamma"] == 1.0 and "gamma" in k1.fest
    k2 = fp.rezepte("Basis+K2")
    assert k2["WZ"].start["prior_gamma_gem"] == pytest.approx(0.6) == k2["SZ"].start[
        "prior_gamma_gem"] and k2["WZ"].struktur == "LHWTs"
    w1, w1e = fp.rezepte("Basis+W1")["SZ"], fp.rezepte("Basis+W1e")["SZ"]
    assert set(w1.zusatz) >= {*rm.FREMD, "k_fest"} and "f_c1e" not in w1.zusatz
    assert set(w1e.zusatz) >= {*rm.FREMD, *rm.FREMD_WE}
    w2 = fp.rezepte("Basis+W2")
    assert w2["WZ"].struktur == "LHWTsdr" and w2["SZ"].struktur == "LHWdr"
    assert w2["WZ"].start["q_w"] == fp.Q_W_FEST and "q_w" in w2["WZ"].fest
    assert {"q_d", "tau_d"} <= set(w2["WZ"].nachtraining_fest)
    assert basis["WZ"].zusatz == ("fuehler_versatz",)  # die aktiven Rezepte bleiben unberührt
    with pytest.raises(ValueError):
        fp.rezepte("Basis+X")


def test_am_rand_erkennt_groessen_an_der_grenze() -> None:
    r = _rezept("LHW")
    w = rm.startwerte() | {"tau_lade": 0.2, "gamma": 0.5, "fuehler_versatz": 0.05}
    assert fp.am_rand(r, w) == ["tau_lade"]  # untere weite Grenze
    assert "tau_lade" not in fp.am_rand(dataclasses.replace(r, prior=False),
                                        w | {"tau_lade": 3.0})


def test_eigene_pulse_exakt_einsetzen_und_nachrechnen(kw) -> None:
    d = kw.daten()
    m = _modell(kw, u0=0.1)
    s = int(np.flatnonzero((d.u == 0) & (np.arange(len(d.u)) > 600))[0]) + 30
    u = d.u.copy()
    u[s:s + 60] = 0.0
    u[s + 1] = 0.5  # das Raster zeigt eine Minute, befohlen waren 150 s ab s
    d = dataclasses.replace(d, u=u)
    beginn = d.index[s] + pd.Timedelta(seconds=12)
    pulse = pd.DataFrame([{"beginn": beginn, "oeffnung": 50, "dauer_s": 150}])
    exakt = fp.mit_exakten_pulsen(d, m, pulse)
    assert exakt.u[s] == 0.5 and exakt.u[s + 1] == 0.5 and 0.1 < exakt.u[s + 2] < 0.5
    assert exakt.u[s + 3] == 0.0 and d.u[s] == 0.0  # das Original bleibt
    alle = pd.DataFrame([{"raum": d.kuerzel, "beginn": beginn, "gewertet": True,
                          "fenster_min": 40, "spitze_gem": 20.0, "t_start": 19.8, "dauer_s": 150,
                          "oeffnung_klasse": "über 40 bis 70 %", "lage": "am Soll",
                          "spitze": 19.9, "temperatur": 19.85}])
    genau = fp.rechne_nach(d, m, pulse, alle, exakt=True)
    grob = fp.rechne_nach(d, m, pulse, alle, exakt=False)
    # 150 s statt der einen Minute des Rasters: deutlich mehr Wirkung
    assert genau["wirkung"].iloc[0] > 1.5 * grob["wirkung"].iloc[0] > 0
    t = fp.mit_vorhersage(alle, genau)
    assert t["spitze_regler"].iloc[0] == 19.9 and t["spitze"].iloc[0] == genau["spitze"].iloc[0]
    assert t["fehler"].iloc[0] == pytest.approx(genau["spitze"].iloc[0] - 20.0)
    assert fp.rechne_nach(d, m, pulse, alle.assign(gewertet=False)).empty


def test_bericht_aus_abgelegten_werten_und_pulsen(tmp_path, monkeypatch) -> None:
    """Der Bericht entsteht aus den abgelegten Dateien, auch ohne Walk-Forward."""
    import json

    monkeypatch.setattr(fp, "ordner", lambda: tmp_path)
    monkeypatch.setattr(fp.hp, "_wf_vorhanden", lambda name: False)
    monkeypatch.setattr(fp.db, "stand_zeile", lambda: "Stand: Test")
    monkeypatch.setattr(fp.bp, "lade_verlust", lambda k: (0.3, 0.08) if k == "WZ" else (0.0, 0.0))
    w = rm.startwerte() | {"tau_hk": 90.0, "q_w": 0.38}
    eintrag = lambda **zus: {
        "struktur": "LHW", "werte": w | zus, "werte_ml": {"q_w": 0.1}, "am_rand": ["tau_lade"],
        "am_rand_ml": [], "c": {"ruhig": [0.3, 0.32], "Änderung": [0.5, 0.54]},
        "aussen_mittel": 4.2, "bilanz": verlust_bilanz("LHW", w | zus, t_aussen=4.2)}
    werte = {fp.V_BASIS: {"WZ": eintrag(), "SZ": eintrag(tau_hk=30.0)},
             "Basis+K1": {"WZ": eintrag(u_s=0.25, gamma=1.0)},
             "Basis+W1": {"WZ": eintrag(f_c1=0.004, f_s1=0.0, f_c2=-0.002, f_s2=0.0,
                                        k_fest=0.001)},
             "Basis+W2": {"WZ": eintrag(q_d=3e-4, tau_d=240.0, q_w=0.01)}}
    (tmp_path / "werte.json").write_text(json.dumps({"stand": "x", "varianten": werte}),
                                         encoding="utf-8")
    puls = lambda fehler, klasse, lage="am Soll": {
        "raum": "WZ", "fehler": fehler, "fehler_stufen": round(fehler / 0.2),
        "oeffnung_klasse": klasse, "lage": lage}
    pulse = {fp.V_BASIS: [puls(-0.2, "bis 40 %"), puls(-0.3, "bis 40 %"), puls(-0.25, "bis 40 %"),
                          puls(0.3, "über 70 %", "Aufheizen")],
             fp.V_RASTER: [puls(-0.4, "bis 40 %")], "Basis+K1": [puls(0.0, "bis 40 %")]}
    (tmp_path / "pulse.json").write_text(json.dumps({"stand": "x", "varianten": pulse}),
                                         encoding="utf-8")
    text = fp.bericht().read_text(encoding="utf-8")
    assert "| Basis | WZ | γ 0,50 | " in text and "| Basis+K1 | WZ | u_s 0,25 |" in text
    assert "90 min (außerhalb 20–45)" in text and "| 30 min |" in text
    assert "0,100 → 0,380" in text  # Rauschen der Wand: ML → Nachtraining
    assert "q_d 0,018 K/h je √min, τ_d 240 min" in text
    # Bilanz: gemessen nur im WZ; Tagesprofil in K/h
    assert "| 0,30 |" in text and "| Basis+W1 | WZ | +0,24 | +0,00 | -0,12 | +0,00 | +0,06 |" in text
    assert "Abkühlrate am Fühler, 1. Stunde" in text
    assert "| Basis | alle | bis 40 % | 3 | -0,25 K |" in text
    assert f"| {fp.V_RASTER} | WZ | bis 40 % | 1 | -0,40 K | – |" in text
    assert text.index(fp.V_RASTER + " | alle") < text.index("| Basis | alle")

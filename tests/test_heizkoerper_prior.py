"""Heizkörper-Priors nach Größe und die Stufe-1-Kennzahl (erfundene Zahlen, ohne Datenbank)."""

import math

import pandas as pd
import pytest

from heizung_mpc import heizkoerperpruefung as hp
from heizung_mpc.modell import prior

GEB = {"A": {"heizkoerper_relativ": 2.0, "volumen_m3": 40.0},
       "B": {"heizkoerper_relativ": 1.0, "volumen_m3": 20.0},
       "C": {"volumen_m3": 30.0}}  # ohne Größenangabe


def test_massstab_ist_das_geometrische_mittel() -> None:
    werte = {"A": {"r_h": 0.2}, "B": {"r_h": 0.8}, "C": {"r_h": 5.0}}
    # r_h / (Größe / Volumen): A 4, B 16 → geometrisches Mittel 8; C zählt nicht mit
    assert prior.skala_hk_aus_raeumen(werte, GEB) == pytest.approx(8.0)
    assert prior.skala_hk_aus_raeumen({"C": {"r_h": 1.0}}, GEB) is None
    assert prior.hk_gewicht(GEB["C"]) is None and prior.hk_gewicht(None) is None


def test_prior_nach_groesse_ersetzt_den_schwachen() -> None:
    ohne = {p.groesse: p for p in prior.priors_raum("LH", GEB["A"], None)}
    mit = {p.groesse: p for p in prior.priors_raum("LH", GEB["A"], None, skala_hk=8.0)}
    assert ohne["r_h"].sd == prior.SD_SCHWACH
    assert mit["r_h"].mitte == pytest.approx(8.0 * 2.0 / 40.0)
    assert mit["r_h"].sd == prior.SD_HK_GROESSE
    assert len(mit) == len(ohne)  # ersetzt, nicht zusätzlich
    # Raum ohne Größenangabe behält den schwachen Prior
    assert {p.groesse: p for p in prior.priors_raum("LH", GEB["C"], None, skala_hk=8.0)
            }["r_h"].sd == prior.SD_SCHWACH
    # eine Standardabweichung daneben kostet 0,5
    assert mit["r_h"].minus_log(0.4 * 1.5) == pytest.approx(0.5)


def test_gemeinsame_abkuehlzeit() -> None:
    m0, s0 = prior._tau_prior()
    assert math.exp(m0) == pytest.approx(math.sqrt(20 * 60))
    # liegen alle Räume beim Median des Priors, bleibt der gemeinsame Wert dort
    assert prior.tau_hk_gemeinsam({"A": {"tau_hk": math.exp(m0)}}) == pytest.approx(math.exp(m0))
    # viele Räume bei 60 min ziehen den gemeinsamen Wert fast dorthin, der Prior hält dagegen
    g = prior.tau_hk_gemeinsam({k: {"tau_hk": 60.0} for k in "ABCD"})
    assert 50.0 < g < 60.0
    assert prior.tau_hk_gemeinsam({}) is None and prior.strafe_tau_gemeinsam(None) == 0.0
    assert prior.strafe_tau_gemeinsam(math.exp(m0 + s0)) == pytest.approx(0.5)
    schmal = {p.groesse: p for p in prior.priors_raum("LH", None, None, tau_hk_gem=40.0)}
    assert schmal["tau_hk"].mitte == 40.0 and schmal["tau_hk"].sd == prior.SD_TAU_SCHMAL
    breit = {p.groesse: p for p in prior.priors_raum("LH", None, None)}
    assert breit["tau_hk"].sd == pytest.approx(math.log(3.0) / 4.0)


def test_groessen_im_verhaeltnis_zur_angabe() -> None:
    werte = {"A": {"r_h": 0.2, "tau_hk": 30.0}, "B": {"r_h": 0.8, "tau_hk": 40.0}}
    g = hp.groessen(werte, GEB)
    # A 4, B 16, Mittel 8 → A halb so groß wie nach der Angabe, B doppelt
    assert g["A"]["verhaeltnis"] == pytest.approx(0.5)
    assert g["B"]["verhaeltnis"] == pytest.approx(2.0)


def test_stufe1_zaehlt_ohne_gestoerte_starts() -> None:
    alle = pd.DataFrame({
        "raum": ["WZ"] * 5 + ["SZ"],
        "y60": [20.0, 20.0, 20.0, 20.0, 20.0, 18.0],
        "m60": [20.1, 20.5, 20.25, 21.0, 20.0, 18.0],
        "Änderung": [True, True, True, True, False, True],
        "kochen60": [False, False, False, True, False, False],
        "fenster60": [False, False, False, False, False, False],
        "lueften60": [False, False, True, False, False, False],
    })
    s = hp.stufe1(alle).set_index("Raum")
    # WZ mit Änderung: 4 Starts, 2 gestört (Lüften, Kochen); von den übrigen trifft einer
    assert s.loc["WZ", "n"] == 4 and s.loc["WZ", "gestört"] == pytest.approx(0.5)
    assert s.loc["WZ", "n ungestört"] == 2 and s.loc["WZ", "Quote"] == pytest.approx(0.5)
    assert s.loc["WZ", "Quote alle"] == pytest.approx(0.5)
    assert s.loc["SZ", "Quote"] == 1.0 and s.loc["alle", "n ungestört"] == 3

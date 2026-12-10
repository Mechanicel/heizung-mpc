"""Modelltabelle: abgeleitete Größen, Markierungen, Änderungen (synthetische Werte, ohne DB)."""

import math

import numpy as np
import pandas as pd
import pytest

from heizung_mpc import modelltabelle as mt
from heizung_mpc.modell import raummodell as rm


def _werte(**extra) -> dict:
    return rm.startwerte() | {"tau_la": 1000.0, "tau_lw": 60.0, "r_w": 32.0, "tau_hk": 30.0,
                              "k_steig": 0.0, "g_sonne": 0.01, "gamma": 0.8,
                              "fuehler_versatz": 0.05} | extra


def test_abgeleitete_groessen() -> None:
    a = mt.abgeleitet("LHW", _werte())
    assert a["verlust_luft"] == pytest.approx(60 * 17 / 1000)
    # ohne Wandverlust und Fremdwärme: stationärer Verlust = direkter Verlust (Wand im Gleichgewicht)
    assert a["verlust_tag"] == pytest.approx(a["verlust_luft"]) and \
        a["verlust_nacht"] == pytest.approx(a["verlust_luft"])
    # Einschwingzeit der Wand = Kopplungszeit × Massenverhältnis: 60 min × 32 = 32 h
    assert a["tau_wand"] == pytest.approx(60 * 32 / 60)
    # Steigleitung wirkt nur bei laufender Hausheizung: tags weniger Verlust als nachts
    b = mt.abgeleitet("LHW", _werte(k_steig=0.01))
    assert b["verlust_tag"] == pytest.approx(b["verlust_nacht"] - 0.6)


def test_sigma_abgeleitet_reproduzierbar() -> None:
    w = _werte()
    sigma = {"tau_la": 100.0, "tau_lw": 5.0}
    korr = pd.DataFrame(np.eye(2), index=["tau_la", "tau_lw"], columns=["tau_la", "tau_lw"])
    s1 = mt.sigma_abgeleitet("LHW", w, sigma, korr)
    s2 = mt.sigma_abgeleitet("LHW", w, sigma, korr)
    # 10 % Unsicherheit der Verlustzeit → 10 % von 60·17/1000 = 1,02 K/h ≈ 0,10 K/h
    assert s1 == s2 and 0.08 < s1["verlust_luft"] < 0.14
    assert mt.sigma_abgeleitet("LHW", w, {}, korr) == {}


def _modell(**werte) -> dict:
    return {"struktur": "LHW", "werte": _werte(**werte), "sigma": {"tau_hk": 3.0, "k_steig": math.inf},
            "korrelation": pd.DataFrame(), "zusatz": [], "c": {"ruhig": [1, 1.5],
                                                               "Änderung": [1, 2.5]},
            "sonnenstunden": 11.3}


def _zelle(tabelle, name, raum):
    for g in tabelle:
        for e in g["zeilen"]:
            if e["zeile"].name == name:
                return e["zellen"][raum]
    raise KeyError(name)


def test_markierungen_und_nur_raeume() -> None:
    modelle = {"WZ": _modell(tau_hk=120.0, k_steig=0.03, g_sonne=0.05),
               "SZ": _modell(tau_hk=30.0)}
    t = mt.baue_tabelle(modelle)
    hk = _zelle(t, "tau_hk", "WZ")
    assert hk.rand == "oben" and hk.ausserhalb and hk.sigma == pytest.approx(3.0)  # außerhalb 20–45
    assert not _zelle(t, "tau_hk", "SZ").ausserhalb and _zelle(t, "tau_hk", "SZ").rand is None
    # Sonne: 0,05 K/min = 3 K/h, am Rand und über der Erwartung (≤ 1 K/h)
    sonne = _zelle(t, "g_sonne", "WZ")
    assert sonne.wert == pytest.approx(3.0) and sonne.rand == "oben" and sonne.ausserhalb
    # Steigleitung nur im WZ (und AZ); SZ „–“, σ unbestimmbar (inf) bleibt erhalten
    assert _zelle(t, "k_steig", "SZ").wert is None
    assert math.isinf(_zelle(t, "k_steig", "WZ").sigma)
    assert _zelle(t, "sonnenstunden", "WZ").wert == 11.3
    assert _zelle(t, "c_aenderung", "WZ").wert == 2.5
    # Kennzahl: WZ hat tau_hk, k_steig und g_sonne am Rand, SZ keinen
    assert _zelle(t, "anzahl_rand", "WZ").wert >= 3 and _zelle(t, "anzahl_rand", "SZ").wert == 0
    assert mt.bereich_text(mt.ZEILEN[0]).startswith("0,5") and "100.000" in mt.bereich_text(
        next(z for z in mt.ZEILEN if z.name == "tau_la"))


def test_aenderung_zum_vorherigen_modell() -> None:
    neu = {"WZ": _modell(tau_hk=40.0)}
    alt = {"WZ": {"struktur": "LHW", "werte": _werte(tau_hk=30.0)}}
    t = mt.baue_tabelle(neu, alt)
    assert _zelle(t, "tau_hk", "WZ").aenderung == pytest.approx(10.0)
    assert _zelle(t, "tau_wand", "WZ").aenderung == pytest.approx(0.0)  # unverändert


def test_html_ist_maskiert_und_vollstaendig() -> None:
    pytest.importorskip("nicegui")
    from heizung_mpc.ui.app import _modell_html

    t = mt.baue_tabelle({"WZ": _modell(tau_hk=120.0), "SZ": _modell()})
    daten = {"raeume": ["WZ", "SZ"], "namen": {"WZ": "Wohn<zimmer>", "SZ": "Schlafzimmer"},
             "strukturen": {"WZ": "LHW", "SZ": "LHW"}, "gruppen": t}
    h = _modell_html(daten, vergleich=True)
    assert "Wohn&lt;zimmer&gt;" in h and "<zimmer>" not in h
    assert "Prozessrauschen" in h and "KEINE Zusatzwärme" in h  # q_* richtig erklärt
    assert "class='num rand aus'" in h and "Rand ↑" in h
    for gruppe in (mt.G_HK, mt.G_VERLUST, mt.G_WAND, mt.G_FREMD, mt.G_VENTIL, mt.G_FUEHLER):
        assert gruppe in h


def test_prozessrauschen_ist_stellgroesse_und_verlust_steht_brutto_und_netto() -> None:
    """Das Prozessrauschen ist eine Stellgröße des Filters: weit über dem Bereich, aber weder
    „am Rand“ noch „außerhalb“ gewertet. Der stationäre Verlust steht als Modellwert (ohne
    Zusatzwärme) und netto (mit Steigleitung und Fremdwärme)."""
    modelle = {"WZ": _modell(q_w=0.38, q_a=0.25, q_h=6.0, k_steig=0.01, k_fest=0.002)}
    t = mt.baue_tabelle(modelle)
    for name in ("q_h", "q_a", "q_w"):
        z = _zelle(t, name, "WZ")
        assert z.stellgroesse and z.rand is None and not z.ausserhalb
    assert not _zelle(t, "tau_hk", "WZ").stellgroesse
    assert _zelle(t, "anzahl_rand", "WZ").wert == 0  # die Stellgrößen zählen nicht mit
    brutto, netto = _zelle(t, "verlust_brutto", "WZ"), _zelle(t, "verlust_netto", "WZ")
    # Steigleitung 0,6 K/h und konstante Fremdwärme 0,12 K/h gehen vom Modellwert ab
    assert brutto.wert - netto.wert == pytest.approx(0.72)
    assert _zelle(t, "verlust_nacht", "WZ").wert == pytest.approx(brutto.wert - 0.12)
    assert not brutto.ausserhalb  # zum Modellwert gibt es keinen Messwert
    gruppe = next(g["gruppe"] for g in t if any(e["zeile"].name == "q_w" for e in g["zeilen"]))
    assert "Stellgrößen" in gruppe and "keine Physik" in gruppe

"""Pulsantwort: Heizereignisse finden und bewerten (synthetische Daten, ohne Datenbank)."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from heizung_mpc.bewertung import pulsantwort as pa
from heizung_mpc.modell import raummodell as rm
from heizung_mpc.modell.schaetzung import Modell


def test_ereignisse_fassen_takten_zusammen_und_begrenzen_das_fenster() -> None:
    u = np.zeros(600)
    u[100:103] = 0.3  # taktet: 3 min, 8 min Pause, 2 min → ein Ereignis
    u[111:113] = 0.3
    u[200:210] = 0.4  # nächstes Ereignis begrenzt das Fenster des ersten
    u[220:222] = 0.2  # 10 min Pause: gehört noch dazu
    u[500:505] = 0.5  # Fenster endet am Datenende
    assert pa.ereignisse(u, 0, 600) == [(100, 113, 200), (200, 222, 402), (500, 505, 598)]
    assert pa.ereignisse(u, 150, 450) == [(200, 222, 402)]  # nur, was im Bereich beginnt


def test_ereignis_mit_zu_kurzem_fenster_entfaellt() -> None:
    u = np.zeros(300)
    u[50:55] = 0.3
    u[70:75] = 0.3  # 15 min nach dem Ende des ersten: dessen Fenster ist zu kurz
    assert pa.ereignisse(u, 0, 300) == [(70, 75, 255)]
    assert pa.ereignisse(np.zeros(100), 0, 100) == []


@pytest.fixture(scope="module")
def kw():
    spec = importlib.util.spec_from_file_location(
        "kennwerte", Path(__file__).resolve().parent.parent / "scripts" / "kennwerte.py")
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


def test_ereignis_auf_synthetischen_daten(kw) -> None:
    d = kw.daten()
    m = Modell(rm.STRUKTUREN["LH"], rm.startwerte() | kw.BASIS)
    liste = pa.ereignisse(d.u, 0, len(d.u))
    assert len(liste) >= 3
    zeilen = [pa.werte_ereignis(d, m, *e, None) for e in liste]
    sauber = [z for z in zeilen if not z["gestoert"]]
    assert sauber
    z = sauber[0]
    assert z["puls_min"] >= z["offen_min"] >= 1 and z["staerke"] > 0
    assert np.isfinite(z["fehler_beginn"]) and np.isfinite(z["mae_beginn"])
    assert z["hub"] >= 0 and z["fehler_bleibt"] == pytest.approx(-z["hub"])
    assert "fehler_blueprint_ende" not in z  # ohne die Verläufe des heutigen Modells
    # auf dem Raster erreicht die Vorhersage ihre höchste Stufe nie später als stufenlos
    assert z["spitze_modell_raster_nach_min"] <= z["spitze_modell_nach_min"]


def test_kennzahlen_je_raum_und_klasse() -> None:
    beginn = pd.Timestamp("2030-01-07 08:00", tz="Europe/Berlin")
    alle = pd.DataFrame([
        {"raum": "WZ", "beginn": beginn, "offen_min": 2, "gestoert": False, "hub": 0.2,
         "fehler_beginn": 0.05, "fehler_bleibt": -0.2, "fehler_ende": 0.0,
         "fehler_bleibt_ende": -0.2, "spitze_nach_min": 10, "spitze_modell_nach_min": 25,
         "staerke": 60.0, "variante": "Test"},
        {"raum": "WZ", "beginn": beginn, "offen_min": 12, "gestoert": False, "hub": 1.2,
         "fehler_beginn": -0.5, "fehler_bleibt": -1.2, "fehler_ende": -0.2,
         "fehler_bleibt_ende": -0.6, "spitze_nach_min": 30, "spitze_modell_nach_min": 40,
         "staerke": 400.0, "variante": "Test"},
        {"raum": "WZ", "beginn": beginn, "offen_min": 9, "gestoert": True, "staerke": 300.0,
         "variante": "Test"},
    ])
    kz = pa.kennzahlen(alle).set_index("klasse")
    assert kz.loc["kurz", "ungestoert"] == 1 and kz.loc["kurz", "gleiche_stufe"] == 1.0
    assert kz.loc["lang", "n"] == 2 and kz.loc["lang", "ungestoert"] == 1
    assert kz.loc["lang", "gleiche_stufe"] == 0.0 and kz.loc["lang", "eine_stufe"] == 0.0
    assert kz.loc["alle", "fehler_mittel"] == pytest.approx(-0.225)
    assert kz.loc["alle", "fehler_betrag"] == pytest.approx(0.275)
    assert kz.loc["alle", "betrag_bleibt"] == pytest.approx(0.7)
    assert kz.loc["alle", "spitze_spaeter_min"] == pytest.approx(12.5)

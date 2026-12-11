"""Vergleich zweier Messungen (`messung.vergleich_daten`): das Abnahmewerkzeug der
Beschleunigung muss jede Abweichung über den Grenzen melden und Gleiches als gleich erkennen."""

from __future__ import annotations

import copy

import pytest

from heizung_mpc import messung as ms


def _kopf(lauf: str, ergebnis: dict) -> dict:
    return {"lauf": lauf, "commit": "abc1234", "datenstand": "test", "pruefsumme": "0" * 64,
            "wand_s": 100.0, "cpu": {"summe_s": 300.0}, "ram_mb": {"unit_spitze": 250.0},
            "ergebnis": ergebnis}


def _nachtraining() -> dict:
    raum = {"struktur": "LHWT", "werte": {"tau_la": 234.5, "g_sonne": 0.0, "u0": 0.0},
            "werte_ml": {"tau_la": 200.25, "r_w": 9.5, "q_a": None},
            "c": {"ruhig": [0.5, 0.63, 0.7], "Änderung": [1.5, 1.9, 2.2]}, "ll_ml": 420.77}
    return _kopf("nachtraining", {"WZ": copy.deepcopy(raum), "SZ": copy.deepcopy(raum)})


def _walkforward() -> dict:
    def zeile(raum: str, tag: str, abw: float) -> dict:
        return {"Raum": raum, "Situation": "ruhig", "Testtag": tag, "Trainingstage": "6 (kurz)",
                "n": 120, "±0,2 K": 0.9, "Abweichung": abw, "Intervall ±": None}

    return _kopf("walkforward", {
        "kennzahlen": {"60": [zeile("WZ", "2026-12-04", 0.1508), zeile("SZ", "2026-12-04", 0.0912)],
                       "120": [zeile("WZ", "2026-12-04", 0.2104)]},
        "werte": [{"raum": "WZ", "testtag": "2026-12-04", "tau_la": 230.0, "u0": 0.0}],
        "starts": 240, "spalten": ["m60", "y60"]})


def test_gleiche_messungen_ohne_befund() -> None:
    for a in (_nachtraining(), _walkforward()):
        v = ms.vergleich_daten(a, copy.deepcopy(a))
        assert v["befund"] == []
        assert v["max_rel"] == 0.0 and v["bitgleich"] == len(v["parameter"])
        assert v["kennzahlen"] == []


def test_fehlender_wert_auf_beiden_seiten_ist_gleich() -> None:
    """NaN steht im JSON als null; null gegen null ist keine Abweichung."""
    a = _nachtraining()
    v = ms.vergleich_daten(a, copy.deepcopy(a))
    q = [p for p in v["parameter"] if p["parameter"] == "q_a"]
    assert q and all(p["rel"] == 0.0 for p in q)


def test_parameter_ueber_der_grenze_wird_gemeldet() -> None:
    a, b = _nachtraining(), _nachtraining()
    b["ergebnis"]["WZ"]["werte"]["tau_la"] *= 1.002  # +0,2 %
    v = ms.vergleich_daten(a, b)
    assert [(p["wo"], p["parameter"]) for p in v["grob"]] == [("WZ Endwerte", "tau_la")]
    assert v["befund"] == ["1 Parameter über 0,1 %"]


def test_parameter_unter_der_grenze_bleibt_ohne_befund() -> None:
    a, b = _nachtraining(), _nachtraining()
    b["ergebnis"]["WZ"]["werte"]["tau_la"] *= 1.0005  # +0,05 %
    v = ms.vergleich_daten(a, b)
    assert v["befund"] == [] and 4e-4 < v["max_rel"] < 6e-4


def test_fehlender_wert_auf_einer_seite_wird_gemeldet() -> None:
    a, b = _nachtraining(), _nachtraining()
    del b["ergebnis"]["SZ"]["werte_ml"]["r_w"]  # Schlüssel fehlt
    b["ergebnis"]["WZ"]["c"]["ruhig"][1] = None  # NaN nur auf einer Seite
    b["ergebnis"]["WZ"]["werte"]["g_sonne"] = 1e-4  # null gegen nicht null
    v = ms.vergleich_daten(a, b)
    gemeldet = {(p["wo"], p["parameter"]) for p in v["grob"]}
    assert gemeldet == {("SZ ML-Werte", "r_w"), ("WZ Kalibrierung ruhig", 1),
                        ("WZ Endwerte", "g_sonne")}


def test_log_likelihood_wird_gemeldet() -> None:
    a, b = _nachtraining(), _nachtraining()
    b["ergebnis"]["SZ"]["ll_ml"] += 0.01
    b["ergebnis"]["WZ"]["ll_ml"] += 1e-5  # praktisch gleich
    v = ms.vergleich_daten(a, b)
    assert [z["wo"] for z in v["ll_grob"]] == ["SZ"]
    assert v["max_ll"] == pytest.approx(0.01)


def test_kennzahl_in_der_dritten_stelle_wird_gemeldet() -> None:
    a, b = _walkforward(), _walkforward()
    b["ergebnis"]["kennzahlen"]["60"][0]["Abweichung"] += 0.001
    b["ergebnis"]["kennzahlen"]["120"][0]["Intervall ±"] = 0.4  # fehlt nur auf einer Seite
    v = ms.vergleich_daten(a, b)
    assert {(k["h"], k["kennzahl"]) for k in v["kennzahlen"]} == {("60", "Abweichung"),
                                                                 ("120", "Intervall ±")}
    assert v["befund"] == ["2 Walk-Forward-Kennzahlen in der 3. Nachkommastelle"]


def test_kante_beim_runden_wird_gemeldet_und_ist_als_klein_erkennbar() -> None:
    """0,2615 gegen 0,26149999 runden verschieden: streng gemeldet, der Betrag steht dabei."""
    a, b = _walkforward(), _walkforward()
    a["ergebnis"]["kennzahlen"]["60"][0]["Abweichung"] = 0.2615
    b["ergebnis"]["kennzahlen"]["60"][0]["Abweichung"] = 0.26149999
    v = ms.vergleich_daten(a, b)
    assert len(v["kennzahlen"]) == 1 and v["kennzahlen"][0]["diff"] == pytest.approx(1e-8)


def test_fehlende_zeile_und_anderer_datenstand() -> None:
    a, b = _walkforward(), _walkforward()
    b["ergebnis"]["kennzahlen"]["60"].pop()  # Zeile fehlt
    b["pruefsumme"] = "1" * 64
    v = ms.vergleich_daten(a, b)
    assert "verschiedener Datenstand" in v["befund"]
    assert any(k["raum"] == "SZ" for k in v["kennzahlen"])


def test_verschiedene_laeufe_werden_abgelehnt() -> None:
    with pytest.raises(ValueError):
        ms.vergleich_daten(_nachtraining(), _walkforward())


def test_bewerten_tabellen_werden_ueber_zeilenzahl_und_pruefsumme_verglichen() -> None:
    def messung(pruefsumme: str, zeilen: int = 800) -> dict:
        return _kopf("bewerten", {
            "modelle": {"WZ": {"struktur": "LHWT", "werte": {"tau_la": 234.5}, "c": {}}},
            "vorhersagen": {"zeilen": zeilen, "pruefsumme": pruefsumme},
            "bewertungen": {"zeilen": 40, "pruefsumme": "b" * 64}})

    assert ms.vergleich_daten(messung("a" * 64), messung("a" * 64))["befund"] == []
    v = ms.vergleich_daten(messung("a" * 64), messung("c" * 64, 801))
    assert {(p["wo"], p["parameter"]) for p in v["grob"]} == {
        ("Tabelle vorhersagen", "zeilen"), ("Tabelle vorhersagen", "pruefsumme")}


def test_tabellen_pruefsumme_haengt_an_jedem_wert() -> None:
    import pandas as pd

    df = pd.DataFrame({"raum": ["WZ", "SZ"], "wert": [19.2, float("nan")], "puls": [True, False]})
    gleich = df.copy()
    anders = df.copy()
    anders.loc[0, "wert"] = 19.2000000001
    assert ms._tabelle_pruefsumme(df) == ms._tabelle_pruefsumme(gleich)
    assert ms._tabelle_pruefsumme(df) != ms._tabelle_pruefsumme(anders)


def test_training_wird_wie_nachtraining_verglichen() -> None:
    a = _nachtraining() | {"lauf": "training"}
    b = copy.deepcopy(a)
    assert ms.vergleich_daten(a, b)["befund"] == []
    b["ergebnis"]["WZ"]["werte_ml"]["tau_la"] *= 1.01
    assert ms.vergleich_daten(a, b)["befund"] == ["1 Parameter über 0,1 %"]


def test_kernzeit_zaehlt_aufrufe_und_stellt_den_kern_wieder_her() -> None:
    from heizung_mpc.modell import kern

    original = kern.kerne
    with ms.Kernzeit() as uhr:
        gemessen = kern.kerne(2)
        assert gemessen is kern.kerne(2) and len(gemessen) == len(original(2))
        with pytest.raises(TypeError):  # der Aufruf erreicht den Kern (und scheitert dort)
            gemessen[1]()
        assert uhr.aufrufe == 1 and uhr.sekunden >= 0.0
    assert kern.kerne is original

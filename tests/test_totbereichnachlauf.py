"""Totbereich nach einer Kalibrierung: Raster-Schätzung, „sicher“, Vorhersage aus den
Kalibrierwerten (synthetische Zahlen)."""

import numpy as np

from heizung_mpc import totbereichnachlauf as tn


def test_posterior_folgt_den_daten_und_ohne_daten_dem_startwert() -> None:
    flach = np.zeros(len(tn.RASTER))
    mitte, sd = tn.posterior(flach, 0.15)
    assert abs(mitte - 0.15) < 0.005 and abs(sd - tn.SD_PRIOR) < 0.01
    scharf = -0.5 * ((tn.RASTER - 0.22) / 0.01) ** 2
    mitte, sd = tn.posterior(scharf, 0.10)
    assert abs(mitte - 0.22) < 0.01 and sd < 0.015
    # unendlich schlechte Punkte (z. B. Filter ohne Lösung) zählen nicht
    mit_loch = scharf.copy()
    mit_loch[0] = -np.inf
    assert abs(tn.posterior(mit_loch, 0.10)[0] - mitte) < 1e-9


def test_sicher_ab_verlangt_dass_es_so_bleibt() -> None:
    mittel = np.array([0.10, 0.19, 0.12, 0.20, 0.21])
    sd = np.array([0.04, 0.015, 0.015, 0.015, 0.01])
    # die zweite Schätzung ist gut, die dritte liegt wieder daneben: sicher erst ab der vierten
    assert tn.sicher_ab(mittel, sd, 0.20) == 3
    assert tn.sicher_ab(mittel[:3], sd[:3], 0.20) is None
    assert tn.sicher_ab(np.array([0.2]), np.array([0.01]), 0.20) == 0
    assert tn.sicher_ab(np.array([]), np.array([]), 0.20) is None


def _zeilen(steigung: float, rauschen: float, seed: int = 1) -> list[dict]:
    rng = np.random.default_rng(seed)
    zeilen = []
    for raum, mitte in (("WZ", 0.15), ("KU", 0.10), ("AZ", 0.12)):
        for j in range(5):
            leerweg = 170.0 + rng.normal(0, 4)
            zeilen.append({
                "raum": raum, "abschnitt": j, "leerweg": leerweg,
                "schliessweg": 280.0 + rng.normal(0, 10), "spannung_mv": 2600 + rng.normal(0, 200),
                "geschaetzt": True,
                "totbereich": mitte + steigung * (leerweg - 170.0) + rng.normal(0, rauschen)})
    zeilen.append({"raum": "WZ", "abschnitt": 9, "leerweg": 170.0, "schliessweg": 280.0,
                   "spannung_mv": 2600.0, "geschaetzt": False, "totbereich": 0.5})
    return zeilen


def test_vorhersage_aus_kalibrierwerten_erkennt_einen_zusammenhang() -> None:
    v = tn.vorhersage_aus_kalibrierwerten(_zeilen(steigung=-0.01, rauschen=0.003))
    assert v["n"] == 15  # der nicht geschätzte Abschnitt zählt nicht
    assert v["vorhersagbar"] and v["beste_regression"] == "leerweg"
    assert v["fehler"]["leerweg"] < 0.5 * v["fehler"]["Raumwert"]
    assert v["korrelation"]["leerweg"] < -0.5
    assert len(v["je_abschnitt"]) == 15 and {"ist", "Raumwert", "leerweg"} <= set(
        v["je_abschnitt"][0])


def test_vorhersage_aus_kalibrierwerten_ohne_zusammenhang() -> None:
    v = tn.vorhersage_aus_kalibrierwerten(_zeilen(steigung=0.0, rauschen=0.03))
    assert not v["vorhersagbar"]
    assert tn.vorhersage_aus_kalibrierwerten(_zeilen(0.0, 0.03)[:3])["fehler"] == {}


def test_guete_tabelle_mittelt_ueber_die_starts() -> None:
    kal = [{"k": "WZ", "guete": {"Raumwert": {"fehler": [0.2, 0.4]},
                                 "häufig": {"fehler": [0.1, 0.3]}}},
           {"k": "KU", "guete": {"Raumwert": {"fehler": [0.6]}, "häufig": {"fehler": [0.2]}}},
           {"k": "AZ", "guete": {}}]
    g = tn.guete_tabelle(kal)
    assert abs(g["alle"]["Raumwert"]["abweichung"] - 0.4) < 1e-12
    assert g["alle"]["häufig"]["n"] == 3 and g["alle"]["häufig"]["kalibrierungen"] == 2
    assert abs(g["WZ"]["häufig"]["abweichung"] - 0.2) < 1e-12 and g["AZ"] == {}

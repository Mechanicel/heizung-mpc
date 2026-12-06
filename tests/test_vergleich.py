"""Tests für Totzeit, Tagesgang, Blueprint-Nachbildung und Situationen (synthetisch)."""

import numpy as np
import pytest

from heizung_mpc.modell import blueprint as bp
from heizung_mpc.modell import raummodell as rm


def test_totzeit_verschiebt_glatt() -> None:
    u = np.zeros(10)
    u[3] = 1.0
    assert np.allclose(rm.verzoegert(u, 0.0), u)
    v2 = rm.verzoegert(u, 2.0)
    assert v2[5] == 1.0 and v2[3] == 0.0
    v = rm.verzoegert(u, 2.5)
    assert np.isclose(v[5], 0.5) and np.isclose(v[6], 0.5) and np.isclose(v.sum(), 1.0)


def test_tagesgang_null_ist_neutral() -> None:
    m = np.arange(1440, dtype=float)
    a0 = rm.hausheizung_verlauf(m, 23.0, 4.0, 30.0, 60.0)
    a1 = rm.hausheizung_verlauf(m, 23.0, 4.0, 30.0, 60.0, 0.0, 0.0, 0.0, 0.0)
    assert np.allclose(a0, a1)
    a2 = rm.hausheizung_verlauf(m, 23.0, 4.0, 30.0, 60.0, 0.2, 0.0, 0.0, 0.0)
    # um Mitternacht cos = 1 → Faktor 1,2; um 12 Uhr cos = −1 → 0,8
    assert np.isclose(a2[720] / a0[720], 0.8)


def test_blueprint_te_und_vorhersage() -> None:
    n = 130
    fuehler = np.full(n, 17.0)
    fuehler[60:] = 17.2  # neue Meldung bei Minute 60
    rest = np.zeros(n)
    rest[10:20] = np.linspace(50, 0, 10)  # Restwärme wird freigesetzt
    faktor = np.full(n, 1.0)
    ventil = np.zeros(n)
    te = bp.te_verlauf(fuehler, rest, faktor, ventil, 0.3, 0.0)
    assert te[0] == 17.0
    assert te[25] > 17.0 and te[25] <= 17.19 + 1e-9  # Nachwärme, aber begrenzt
    assert te[60] == 17.2  # Neustart bei neuer Meldung
    # Vorhersage ohne Restwärme: nur Verlust 0,3 K/h
    pred = bp.vorhersage(te, np.zeros(n), faktor, 0.3, 0.0, np.array([60]),
                         np.array([30, 60]))
    assert np.allclose(pred[0], [17.2 - 0.15, 17.2 - 0.3])


def test_situationen() -> None:
    import pandas as pd

    from heizung_mpc.modell.mehrschritt import situationen
    from heizung_mpc.modell.raumdaten import RaumDaten

    idx = pd.date_range("2030-01-01 00:00", periods=24 * 60, freq="min", tz="Europe/Berlin")
    n = len(idx)
    u = np.zeros(n)
    u[600:605] = 0.3
    df = pd.DataFrame({"fenster_offen": False, "lueften_vermutet": False,
                       "thermostat_aus": False, "fuehler_korr": 17.0, "heizt": False},
                      index=idx)
    # rückblickende Markierung darf die Einteilung nicht beeinflussen
    df.iloc[1150:1210, 1] = True
    df.iloc[900:910, 0] = True
    d = RaumDaten("WZ", idx, u, np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n),
                  np.zeros(n), np.ones(n, bool), np.zeros(n), df)
    s = situationen(d, np.array([300, 580, 930, 1200]))
    assert list(s["morgens"]) == [True, False, False, False]  # 05:00
    assert list(s["Puls"]) == [False, True, False, False]
    assert list(s["nach Lüften"]) == [False, False, True, False]
    assert list(s["ruhig"]) == [False, False, False, True]


def test_situation_kausaler_abfall() -> None:
    """Ein Temperatursturz zählt erst ab dem Zeitpunkt, an dem er passiert ist."""
    import pandas as pd

    from heizung_mpc.modell.mehrschritt import situationen
    from heizung_mpc.modell.raumdaten import RaumDaten

    idx = pd.date_range("2030-01-01 12:00", periods=300, freq="min", tz="Europe/Berlin")
    n = len(idx)
    f = np.full(n, 17.0)
    f[100:] = 16.2  # Sturz um 0,8 K bei Minute 100
    df = pd.DataFrame({"fenster_offen": False, "lueften_vermutet": False,
                       "thermostat_aus": False, "fuehler_korr": f, "heizt": False}, index=idx)
    d = RaumDaten("WZ", idx, np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n),
                  np.zeros(n), np.ones(n, bool), f, df)
    s = situationen(d, np.array([95, 105, 200]))
    assert list(s["nach Lüften"]) == [False, True, False]


def test_speicher_neu_ab_stufe() -> None:
    from heizung_mpc.modell.modellbau import Speicher

    sp = Speicher(None, None, None, neu=False, ab="C2")
    assert [s for s in ("A", "B", "B2", "B3", "C", "C2", "D", "E") if sp._neu_rechnen(s)] \
        == ["C2", "D", "E"]
    assert not Speicher(None, None, None, neu=False)._neu_rechnen("E")
    assert Speicher(None, None, None, neu=True)._neu_rechnen("A")
    with pytest.raises(ValueError, match="Unbekannte Stufe"):
        Speicher(None, None, None, neu=False, ab="X")


def test_bericht_rand_und_verschiebung() -> None:
    from heizung_mpc.bewertung.bericht import _rand_und_verschiebung
    from heizung_mpc.modell.raummodell import startwerte

    w = startwerte() | {"tau_lade": 30.0, "tau_hk": 15.0, "tau_la": 3000.0}  # tau_lade oben
    ml = dict(w) | {"tau_hk": 100.0}  # Nachtraining hat tau_hk von 100 auf 15 min gezogen
    prot = {"final": {"WZ": {"struktur": "LHW", "zusatz": [], "werte": w, "werte_ml": ml}}}
    zeile = _rand_und_verschiebung(prot)[-1]
    assert "tau_lade (oben)" in zeile and "tau_hk 100 → 15" in zeile
    assert "p_heiz" not in zeile and "k_nb" not in zeile  # nicht benutzte Parameter ignorieren

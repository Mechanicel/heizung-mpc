"""Residuendiagnose und Profil-Klassifikation (synthetisch, ohne DB)."""

import numpy as np
import pandas as pd

from heizung_mpc import bericht_identifizierbarkeit as bi
from heizung_mpc.modell import diagnose as dg
from heizung_mpc.modell import profil as pf


def test_weisse_folge_besteht_gefaerbte_nicht() -> None:
    rng = np.random.default_rng(1)
    weiss = rng.normal(size=600)
    assert dg.ljung_box(weiss) > 0.05
    f, c, band = dg.kumuliertes_periodogramm(weiss)
    assert np.max(np.abs(c - f / 0.5)) < band
    gefaerbt = np.convolve(rng.normal(size=640), np.ones(8) / 8, mode="valid")[:600]
    assert dg.acf(gefaerbt)[0] > 0.7 and dg.ljung_box(gefaerbt) < 1e-6


def test_phasenbefunde_markiert_nicht_weisse_phase() -> None:
    rng = np.random.default_rng(2)
    n = 400
    z = np.concatenate([rng.normal(size=n), np.cumsum(rng.normal(size=n)) * 0.3])
    offen = np.r_[np.zeros(n, bool), np.ones(n, bool)]
    res = pd.DataFrame({"z": z, "Ventil offen": offen, "Ventil zu": ~offen,
                        "Sonne": np.zeros(2 * n, bool), "Nacht": np.zeros(2 * n, bool),
                        "Pause Hausheizung": np.zeros(2 * n, bool),
                        "Rampe Hausheizung": np.zeros(2 * n, bool)})
    b = {x.phase: x for x in dg.phasenbefunde(res)}
    assert b["Ventil zu"].weiss and not b["Ventil offen"].weiss
    assert b["Sonne"].n == 0 and not b["Sonne"].weiss  # zu wenig Messungen: nicht bewertet


def test_klassifikation_der_profile() -> None:
    w = [1, 2, 3, 4, 5]
    assert pf.klassifiziere(w, [9, 1, 0, 1, 9], 3)["klasse"] == "identifizierbar"
    assert "einseitig offen" in pf.klassifiziere(w, [9, 1, 0, 0.5, 1], 3)["klasse"]
    assert "strukturell" in pf.klassifiziere(w, [0.5, 0.1, 0, 0.1, 0.5], 3)["klasse"]


def test_gitter_enthaelt_schaetzwert_und_bleibt_in_grenzen() -> None:
    g = pf.gitter("tau_la", 1000.0)
    p = pf.PARAM_INFO["tau_la"]
    assert 1000.0 in g and min(g) >= p.lo and max(g) <= p.hi


def test_konfidenzbereich_interpoliert() -> None:
    p = {"gitter": [1.0, 2.0, 4.0, 8.0, 16.0], "delta": [10.0, 1.0, 0.0, 1.0, 10.0], "ml": 4.0}
    lo, hi = bi.konfidenzbereich(p)
    assert 1.0 < lo < 2.0 and 8.0 < hi < 16.0
    p["delta"] = [10.0, 1.0, 0.0, 1.0, 2.0]
    assert bi.konfidenzbereich(p)[1] is None  # rechts offen


def test_zwei_d_urteil_unterscheidet_tal_und_bestimmten_verlust() -> None:
    steig = [0.0, 0.0075, 0.015, 0.0225, 0.0298, 0.03]  # die letzten beiden fast gleich
    tau = [41.0, 82.0, 164.0, 328.0, 656.0]
    nur_zeile = [[70.0] * 6, [36.0] * 6, [6.7, 3.7, 1.6, 0.3, 0.0, 0.0], [13.0] * 6, [25.0] * 6]
    t = bi.zwei_d_urteil({"tau_la": tau, "k_steig": steig, "delta": nur_zeile})
    assert "Verlust ist bestimmt" in t and "nicht getrennt" not in t
    tal = [[70.0] * 6, [9.0, 3.0, 1.0, 5.0, 9.0, 9.0], [6.7, 3.7, 1.6, 0.3, 0.0, 0.0],
           [13.0, 9.0, 5.0, 2.0, 1.0, 1.0], [25.0] * 6]
    assert "nicht getrennt bestimmbar" in bi.zwei_d_urteil(
        {"tau_la": tau, "k_steig": steig, "delta": tal})

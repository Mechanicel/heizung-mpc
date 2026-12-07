"""Kennwerte des Rechenkerns gegen gespeicherte Sollwerte (synthetische Daten, ohne DB).

Die Kennwerte rechnet `scripts/kennwerte.py`. Dort steht auch der exakte Vergleich zweier
Stände auf demselben Rechner; hier gilt eine Toleranz, weil sich die letzten Stellen zwischen
Rechnern und Bibliotheken unterscheiden. Nach einer gewollten Änderung der Rechnung:
`python scripts/kennwerte.py sollwerte tests/kennwerte_soll.json`.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from heizung_mpc.modell import parallel
from heizung_mpc.modell import raummodell as rm
from heizung_mpc.modell.schaetzung import Modell, schaetze

ORDNER = Path(__file__).resolve().parent
REL_KERN = 1e-9  # Filter, log L, Vorhersagen
# Schätzungen: Grenze des Nutzers ist 0,1 %. Die Zielfunktion wird enger geprüft als die
# Parameter (flache Richtungen verschieben Parameter, ohne die Zielfunktion zu ändern).
REL_FIT_PARAMETER, ABS_FIT_LL, REL_FIT_ZIEL = 1e-3, 1e-3, 1e-5
REL_UNSICHERHEIT = 0.05  # σ und Korrelation aus der numerischen Hesse-Matrix
# Nachtraining und Rezepte (alles außer den reinen ML-Schätzungen): Zwischen Windows und Linux
# endet der Optimierer in flachen Richtungen an anderen Parametern (einzelne bis Faktor 2),
# der Endpunkt ist aber gleich gut. Gemessen am 07.12.2026 auf demselben Commit: Kern 6e-15,
# log L der ML-Stufe bis 0,01 verschieden, RMS der 30/60-min-Vorhersage bis 3e-4 relativ,
# Kalibrierfaktoren bis 3 %. Hier zählt deshalb die Güte des Endpunkts (ll_ml, rms) und die
# Kalibrierung; die Parameter prüft der exakte Vergleich auf einem Rechner
# (scripts/kennwerte.py vergleiche).
ABS_NACHTRAINING_LL, REL_NACHTRAINING_ZIEL, REL_NACHTRAINING_FAKTOREN = 0.05, 1e-3, 0.05
FITS = ("ML ", "Mehrschritt ", "Kalibrierung ", "Rezept")


def _lade_skript():
    spec = importlib.util.spec_from_file_location("kennwerte",
                                                  ORDNER.parent / "scripts" / "kennwerte.py")
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


kw = _lade_skript()


@pytest.fixture(scope="module")
def werte() -> dict[str, np.ndarray]:
    return kw.alle()


@pytest.fixture(scope="module")
def soll() -> dict[str, dict]:
    return json.loads((ORDNER / "kennwerte_soll.json").read_text(encoding="utf-8"))["werte"]


def _toleranz(schluessel: str) -> tuple[float, float] | None:
    """(relativ, absolut) je Kennwert; None = nicht geprüft."""
    if not schluessel.startswith(FITS):
        return REL_KERN, 0.0
    name = schluessel.split("/")[1]
    if name == "auswertungen":  # hängt an den letzten Stellen; nur im exakten Vergleich
        return None
    if not schluessel.startswith("ML "):
        if name in ("werte", "werte_ml"):
            return None
        if name == "ll_ml":
            return 0.0, ABS_NACHTRAINING_LL
        if name == "rms":
            return REL_NACHTRAINING_ZIEL, 0.0
        if name == "faktoren":
            return REL_NACHTRAINING_FAKTOREN, 0.0
    if name == "ll":
        return 0.0, ABS_FIT_LL
    if name == "rms":
        return REL_FIT_ZIEL, 0.0
    if name in ("sigma", "korrelation"):
        return REL_UNSICHERHEIT, 1e-3
    return REL_FIT_PARAMETER, 0.0


def _abweichung(schluessel: str, ist: dict, soll: dict) -> str | None:
    tol = _toleranz(schluessel)
    if tol is None:
        return None
    rel, absolut = tol
    if ist["form"] != soll["form"] or ist["nan"] != soll["nan"]:
        return f"{schluessel}: Form/NaN {ist['form']}/{ist['nan']} statt {soll['form']}/{soll['nan']}"
    # Summe gegen die Betragssumme messen: Vorzeichenwechsel heben sich in der Summe auf
    grenze = rel * soll["betragssumme"] + absolut * max(len(soll["proben"]), 1) + 1e-300
    if abs(ist["summe"] - soll["summe"]) > grenze:
        return f"{schluessel}: Summe {ist['summe']!r} statt {soll['summe']!r}"
    for a, b in zip(ist["proben"], soll["proben"], strict=True):
        if abs(a - b) > rel * max(abs(a), abs(b)) + absolut + 1e-300:
            return f"{schluessel}: {a!r} statt {b!r}"
    return None


def test_alle_kennwerte_haben_sollwerte(werte, soll) -> None:
    assert set(werte) == set(soll)


def test_kern_wie_sollwerte(werte, soll) -> None:
    ist = kw.verdichte({k: v for k, v in werte.items() if not k.startswith(FITS)})
    fehler = [f for k in ist if (f := _abweichung(k, ist[k], soll[k]))]
    assert not fehler, "\n".join(fehler[:20])


def test_schaetzungen_wie_sollwerte(werte, soll) -> None:
    ist = kw.verdichte({k: v for k, v in werte.items() if k.startswith(FITS)})
    assert len([k for k in ist if _toleranz(k) is not None]) >= 18
    fehler = [f for k in ist if (f := _abweichung(k, ist[k], soll[k]))]
    assert not fehler, "\n".join(fehler[:20])


def test_threads_aendern_kein_bit() -> None:
    """Parallele Auswertung (Vorhersage in Stücken, Ableitungen in Threads) liefert dieselben
    Zahlen wie die Rechnung in einem Thread."""
    d = kw.daten()
    struktur, w = kw.faelle()["LHWT Totbereich je Abschnitt"]
    start = rm.startwerte() | kw.BASIS | {"tau_la": 1800.0}
    fest = {n: kw.BASIS[n] for n in rm.HAUSHEIZUNG}

    def rechne() -> dict[str, np.ndarray]:
        f = schaetze(d, "LH", start=start, fest=fest, hesse=True, powell=False,
                     train=kw.training(d), ausgabe=lambda s: None)
        return kw.kern(d, Modell(rm.STRUKTUREN[struktur], w)) | {
            "fit": np.array([f.ll, *(f.werte[n] for n in f.frei), *f.sigma.values()])}

    vorher = parallel.THREADS
    try:
        parallel.setze_threads(1)
        einer = rechne()
        parallel.setze_threads(4)
        vier = rechne()
    finally:
        parallel.setze_threads(vorher)
    assert kw.abweichungen({k: np.asarray(v) for k, v in einer.items()},
                           {k: np.asarray(v) for k, v in vier.items()}) == []


def test_vergleich_meldet_abweichungen() -> None:
    a = {"x": np.array([1.0, np.nan, 3.0]), "n": np.asarray(5), "nur_a": np.asarray(1.0)}
    b = {"x": np.array([1.0, np.nan, 3.0 + 1e-12]), "n": np.asarray(5)}
    assert kw.abweichungen({"x": a["x"]}, {"x": a["x"].copy()}) == []
    zeilen = kw.abweichungen(a, b)
    assert len(zeilen) == 2 and "nur_a: fehlt in B" in zeilen[0]
    assert "1 von 3 Werten verschieden" in zeilen[1]

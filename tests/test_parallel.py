"""Rechenprozesse und geladene Daten über mehrere Aufrufe behalten (`parallel.rechenpool`,
`raumdaten.zwischenspeicher`)."""

from __future__ import annotations

import multiprocessing
import os

import pandas as pd
import pytest

from heizung_mpc.modell import parallel, raumdaten


def test_ohne_bereich_eigene_prozesse_je_aufruf() -> None:
    with parallel.prozesse(1, 3) as p1:
        z1 = next(iter(p1.map(parallel.arbeiter_zustand, [0])))
    with parallel.prozesse(1, 3) as p2:
        z2 = next(iter(p2.map(parallel.arbeiter_zustand, [0])))
    assert p1 is not p2 and z1["pid"] != z2["pid"] != os.getpid()
    # jeder Rechenprozess: Threads gesetzt, Daten werden behalten, ein BLAS-Thread
    assert z1["threads"] == 3 and z1["zwischenspeicher"] and z1["blas_threads"] == "1"
    with pytest.raises(RuntimeError):  # der Pool ist nach dem Block beendet
        p1.submit(parallel.arbeiter_zustand)


def test_im_bereich_bleiben_die_prozesse() -> None:
    assert raumdaten._ZWISCHEN is None
    with parallel.rechenpool():
        assert raumdaten._ZWISCHEN is not None  # auch der Hauptprozess behält geladene Daten
        with parallel.prozesse(1, 1) as p1:
            pid1 = next(iter(p1.map(parallel.arbeiter_zustand, [0])))["pid"]
        with parallel.prozesse(1, 1) as p2, parallel.rechenpool():  # verschachtelt: äußerer gilt
            pid2 = next(iter(p2.map(parallel.arbeiter_zustand, [0])))["pid"]
        assert p1 is p2 and pid1 == pid2
        with parallel.prozesse(2, 1) as p3:  # mehr Prozesse verlangt: der Pool wächst
            assert p3 is not p1 and len(list(p3.map(parallel.arbeiter_zustand, range(4)))) == 4
    assert raumdaten._ZWISCHEN is None
    with pytest.raises(RuntimeError):
        p3.submit(parallel.arbeiter_zustand)
    assert multiprocessing.active_children() == []  # kein Rechenprozess bleibt zurück


def test_fehler_im_bereich_beendet_den_pool_und_der_naechste_aufruf_beginnt_neu() -> None:
    with parallel.rechenpool():
        with pytest.raises(ZeroDivisionError), parallel.prozesse(1, 1) as p1:
            list(p1.map(divmod, [1], [0]))
        with parallel.prozesse(1, 1) as p2:
            assert p2 is not p1 and list(p2.map(divmod, [7], [2])) == [(3, 1)]
    assert multiprocessing.active_children() == []


def test_abbruch_im_bereich_hinterlaesst_keine_prozesse() -> None:
    """Bricht der Lauf mitten im Block ab (Ausnahme im Hauptprozess), werden die behaltenen
    Rechenprozesse beendet und der Zwischenspeicher geleert."""
    with pytest.raises(KeyboardInterrupt), parallel.rechenpool():
        with parallel.prozesse(2, 1) as pool:
            list(pool.map(parallel.arbeiter_zustand, range(2)))
        assert multiprocessing.active_children() != []  # zwischen den Aufrufen bleiben sie
        raise KeyboardInterrupt
    assert multiprocessing.active_children() == []
    assert raumdaten._ZWISCHEN is None


def test_zwischenspeicher_laedt_je_raum_nur_einmal(monkeypatch) -> None:
    geladen: list[str] = []

    def lade(kuerzel: str, eng) -> pd.DataFrame:
        geladen.append(kuerzel)
        return pd.DataFrame({"x": [1.0]})

    monkeypatch.setattr(raumdaten, "_lade_minuten", lade)
    raumdaten._minuten("WZ", None)
    raumdaten._minuten("WZ", None)
    assert geladen == ["WZ", "WZ"]  # ausgeschaltet: jedes Mal laden
    with raumdaten.zwischenspeicher():
        a = raumdaten._minuten("WZ", None)
        with raumdaten.zwischenspeicher():
            assert raumdaten._minuten("WZ", None) is a
        assert raumdaten._minuten("WZ", None) is a  # der innere Block schaltet nicht ab
        raumdaten._minuten("SZ", None)
    assert geladen == ["WZ", "WZ", "WZ", "SZ"]
    raumdaten._minuten("WZ", None)
    assert geladen[-1] == "WZ" and len(geladen) == 5  # nach dem Block wieder frisch

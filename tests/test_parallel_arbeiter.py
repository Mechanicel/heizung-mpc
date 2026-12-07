"""Arbeiter für `_parallel`: Der Modellbau hängt allen Arbeitern die Verluste aus den Nächten
an (Stufe N), sobald sie gesetzt sind. Jeder Arbeiter muss das vertragen."""

import pytest

from heizung_mpc.modell import diagnoselauf, modellbau


@pytest.mark.xfail(strict=True, raises=TypeError,
                   reason="Arbeiter der Diagnose kennen `verluste` nicht; wird mit dem Umbau "
                          "von `_parallel` behoben")
@pytest.mark.parametrize("arbeiter", [diagnoselauf._w_residuen, diagnoselauf._w_profil])
def test_diagnose_arbeiter_nach_stufe_n(arbeiter, monkeypatch) -> None:
    """Nach einem Modellbau mit Stufe N im selben Prozess bricht die Diagnose ab, noch bevor
    ein Arbeiter rechnet (deshalb braucht der Test keine Datenbank)."""
    monkeypatch.setattr(modellbau, "_VERLUSTE", {"WZ": {"tau_la": 2000.0}})
    monkeypatch.setattr(diagnoselauf.db, "engine", lambda: pytest.fail("Arbeiter gestartet"))
    modellbau._parallel(arbeiter, [("WZ",)], 1, lambda s: None)

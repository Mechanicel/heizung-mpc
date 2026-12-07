"""Aufträge verteilen: `parallel.verteile` gibt jedem Arbeiter genau seine Argumente. Nur der
Modellbau hängt seinen eigenen Arbeitern die Verluste aus den Nächten (Stufe N) an."""

import pytest

from heizung_mpc.modell import diagnoselauf, modellbau, parallel

VERLUSTE = {"WZ": {"tau_la": 2000.0}}


class _GestartetError(Exception):
    """Der Arbeiter wurde mit passenden Argumenten aufgerufen."""


def _arbeiter(k: str) -> dict:
    return {"k": k, "protokoll": [f"Zeile {k}"]}


def _mit_verlusten(k: str, verluste: dict | None = None) -> dict:
    return {"k": k, "verluste": verluste}


@pytest.fixture(autouse=True)
def _threads_zuruecksetzen(monkeypatch) -> None:
    monkeypatch.setattr(parallel, "THREADS", parallel.THREADS)  # `verteile` stellt sie um


def test_verteile_haelt_reihenfolge_und_gibt_das_protokoll_aus(monkeypatch) -> None:
    monkeypatch.setattr(modellbau, "_VERLUSTE", VERLUSTE)
    zeilen: list[str] = []
    erg = parallel.verteile(_arbeiter, [("WZ",), ("SZ",)], 1, zeilen.append)
    assert [r["k"] for r in erg] == ["WZ", "SZ"]
    assert zeilen == ["Zeile WZ", "Zeile SZ"]


def test_modellbau_gibt_die_verluste_an_seine_arbeiter(monkeypatch) -> None:
    monkeypatch.setattr(modellbau, "_VERLUSTE", VERLUSTE)
    assert modellbau._verteile(_mit_verlusten, [("WZ",)], 1, print)[0]["verluste"] == VERLUSTE
    monkeypatch.setattr(modellbau, "_VERLUSTE", {})
    assert modellbau._verteile(_mit_verlusten, [("WZ",)], 1, print)[0]["verluste"] is None


@pytest.mark.parametrize("arbeiter", [diagnoselauf._w_residuen, diagnoselauf._w_profil])
def test_diagnose_arbeiter_nach_stufe_n(arbeiter, monkeypatch) -> None:
    """Früher bekam jeder Arbeiter nach Stufe N ein Argument `verluste`; die Arbeiter der
    Diagnose kennen es nicht und brachen mit TypeError ab, bevor sie rechneten."""

    def start() -> None:
        raise _GestartetError

    monkeypatch.setattr(modellbau, "_VERLUSTE", VERLUSTE)
    monkeypatch.setattr(diagnoselauf.db, "engine", start)
    with pytest.raises(_GestartetError):
        parallel.verteile(arbeiter, [("WZ",)], 1, print)

"""Ein Raum, der später dazukommt (Badezimmer): eigener Beginn, Duschen, Training nach einem
Einmess-Tag, unveränderte Eingänge der übrigen Räume (synthetisch)."""

import contextlib
from types import SimpleNamespace

import numpy as np
import pandas as pd

from heizung_mpc import aktive_modelle as am
from heizung_mpc import entitaeten as en
from heizung_mpc.daten.aufbereitung import Regeln, duschen_erkennen
from heizung_mpc.modell import raumdaten as rd
from heizung_mpc.modell.rezept import BEGINN, beginn


def _gitter(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2030-01-07 06:00", periods=n, freq="min", tz="Europe/Berlin")


def test_neuer_raum_beginnt_spaeter_und_fehlt_in_den_auswertungen_ueber_alle_tage() -> None:
    assert beginn("WZ") == BEGINN and beginn("BD") == pd.Timestamp(en.RAUM_BEGINN["BD"])
    assert "BD" in en.RAEUME and list(en.RAEUME_MIT_VERLAUF) == ["WZ", "SZ", "KU", "AZ"]
    assert "BD" in am.lade_rezepte() and "BD" not in am.lade_rezepte_mit_verlauf()


def test_duschen_aus_dem_feuchtesprung_aber_nicht_die_erholung_nach_dem_lueften() -> None:
    idx = _gitter(400)
    feuchte = pd.Series(45.0, index=idx)
    zu = pd.Series(False, index=idx, dtype="boolean")
    feuchte.iloc[100:110] = np.linspace(47, 75, 10)  # Dusche
    feuchte.iloc[110:130] = np.linspace(74, 45, 20)
    m = duschen_erkennen(feuchte, zu, Regeln())
    assert not m.iloc[:100].any() and m.iloc[102:135].all() and not m.iloc[190:].any()
    # derselbe Anstieg gleich nach dem Lüften ist nur die Erholung der Feuchte
    offen = zu.copy()
    offen.iloc[85:95] = True
    assert not duschen_erkennen(feuchte, offen, Regeln()).any()
    # langsamer Anstieg über Stunden: kein Duschen
    assert not duschen_erkennen(pd.Series(np.linspace(45, 60, 400), idx), zu, Regeln()).any()


def test_neuer_raum_aendert_die_nachbartemperatur_der_anderen_nicht(monkeypatch) -> None:
    idx = _gitter(5)
    werte = {"WZ": 20.0, "SZ": 18.0, "KU": 19.0, "AZ": 17.0, "BD": 25.0}
    monkeypatch.setattr(rd, "_minuten",
                        lambda k, eng: pd.DataFrame({"fuehler_korr": werte[k]}, index=idx))
    eigene = pd.Series(0.0, index=idx)
    assert (rd.nachbar_temperatur("WZ", idx, eigene) == 18.0).all()
    assert (rd.nachbar_temperatur("BD", idx, eigene) == 18.5).all()


def test_nachtraining_nimmt_den_neuen_raum_nach_einem_tag(monkeypatch) -> None:
    """Das Bad wird ab seinem eigenen Beginn trainiert und braucht keine drei Tage; mit zu
    wenigen Stunden wird es übersprungen."""
    start, trainiert = pd.Timestamp(en.RAUM_BEGINN["BD"]), []

    @contextlib.contextmanager
    def lauf(eng, art, daten):
        yield SimpleNamespace(conn=None, id=1, melde=lambda t: None)

    monkeypatch.setattr(am.db, "lauf", lauf)
    monkeypatch.setattr(am, "lade_raumdaten", lambda k, eng=None: SimpleNamespace(
        index=pd.date_range(start, periods=24 * 60, freq="min")))
    monkeypatch.setattr(am.dbm, "lade_final", lambda eng, k: None)
    monkeypatch.setattr(am.dbm, "speichere_final", lambda *a, **k: 7)
    monkeypatch.setattr(am, "kalibrier_text", lambda k, c: "")

    def trainiere(d, r, train):
        trainiert.append(train)
        return dict(r.start), dict(r.start), {}

    monkeypatch.setattr(am, "trainiere_rezept", trainiere)
    still = lambda t: None
    assert am.nachtrainieren(None, ["BD"], still, ende=start + pd.Timedelta(hours=10)) == {}
    ende = start + pd.Timedelta(hours=22)
    assert am.nachtrainieren(None, ["BD"], still, ende=ende) == {"BD": 7}
    assert trainiert == [(start, ende)]

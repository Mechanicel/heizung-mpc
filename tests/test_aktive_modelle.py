"""Aktive Modelle als Datei und Prod-Modus (ohne DB)."""

import pytest

from heizung_mpc import aktive_modelle as am
from heizung_mpc import konfig
from heizung_mpc.bewertung.walkforward import Rezept
from heizung_mpc.modell import raummodell as rm


def test_rezepte_schreiben_und_lesen(tmp_path) -> None:
    r = Rezept("Basis", "LHWT", ("fuehler_versatz",), rm.startwerte() | {"tau_la": 1234.5678},
               ("fuehler_versatz", "k_nw"), 170, "")
    datei = am.schreibe_rezepte({"WZ": r}, tmp_path / "aktive_modelle.toml")
    gelesen = am.lade_rezepte(datei)["WZ"]
    assert gelesen.struktur == "LHWT" and gelesen.zusatz == ("fuehler_versatz",)
    assert gelesen.nachtraining_fest == ("fuehler_versatz", "k_nw")
    assert gelesen.start["tau_la"] == pytest.approx(1234.57)
    assert gelesen.modell_id == 170 and gelesen.totbereich == ""


def test_datei_im_repo_ist_lesbar_und_vollstaendig() -> None:
    rezepte = am.lade_rezepte()
    assert set(rezepte) == {"WZ", "SZ", "KU", "AZ"}
    for r in rezepte.values():
        assert r.struktur in rm.STRUKTUREN
        assert all(n in r.start for n in rm.HAUSHEIZUNG)  # gemeinsame Hausheizung steht drin


def test_app_mode() -> None:
    assert konfig.lade_konfig(umgebung={}).app_mode == "dev"
    assert konfig.lade_konfig(umgebung={"APP_MODE": "prod"}).app_mode == "prod"
    with pytest.raises(konfig.KonfigFehler):
        konfig.lade_konfig(umgebung={"APP_MODE": "test"})
    k = konfig.lade_konfig(umgebung={"UI_HINTER_PROXY": "true"})
    assert k.ui_hinter_proxy and k.deploy_protokoll is None

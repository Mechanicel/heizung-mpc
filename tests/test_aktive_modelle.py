"""Aktive Modelle als Datei und Prod-Modus (ohne DB)."""

import dataclasses

import pytest

from heizung_mpc import aktive_modelle as am
from heizung_mpc import konfig
from heizung_mpc.modell import raummodell as rm
from heizung_mpc.modell.rezept import Rezept


def test_rezepte_schreiben_und_lesen(tmp_path) -> None:
    r = Rezept("Basis", "LHWT", ("fuehler_versatz",), rm.startwerte() | {"tau_la": 1234.5678},
               ("fuehler_versatz", "k_nw"), 170, "")
    datei = am.schreibe_rezepte({"WZ": r}, tmp_path / "aktive_modelle.toml")
    gelesen = am.lade_rezepte(datei)["WZ"]
    assert gelesen.struktur == "LHWT" and gelesen.zusatz == ("fuehler_versatz",)
    assert gelesen.nachtraining_fest == ("fuehler_versatz", "k_nw")
    assert gelesen.start["tau_la"] == pytest.approx(1234.57)
    assert gelesen.modell_id == 170 and gelesen.totbereich == ""


def test_alle_felder_ueberstehen_schreiben_und_lesen(tmp_path) -> None:
    """Jedes Feld des Rezepts steht in der Datei: Was fehlt, ginge beim Aktivieren verloren
    (z. B. würde ein MAP-Rezept ohne `prior` als Maximum-Likelihood nachtrainiert)."""
    r = Rezept("MAP", "LHW", ("fuehler_versatz", "u0"),
               {"tau_la": 1234.5, "prior_skala_verlust": 0.75}, ("fuehler_versatz",), 7, "b",
               prior=True, fest=("g_sonne", "k_steig"), nachtraining=(30, 60, 120),
               grenzen={"q_h": [0.0001, 2.0], "q_a": [0.001, 0.5]}, stoerprofil="getrennt")
    einfach = Rezept("Basis", "L", (), {"tau_la": 500.0}, (), 0, nachtraining=())
    datei = am.schreibe_rezepte({"WZ": r, "SZ": einfach}, tmp_path / "aktive_modelle.toml")
    assert am.lade_rezepte(datei) == {"WZ": r, "SZ": einfach}
    assert {f.name for f in dataclasses.fields(Rezept)} == {
        "name", "struktur", "zusatz", "start", "nachtraining_fest", "modell_id", "totbereich",
        "prior", "fest", "nachtraining", "grenzen", "stoerprofil"}, (
            "neues Feld: auch in die Datei aufnehmen")


def test_datei_im_repo_bleibt_beim_schreiben_unveraendert(tmp_path) -> None:
    """Laden und wieder Schreiben ändert die aktive Datei nicht – sonst änderte ein Deploy
    still das Rezept von Prod."""
    neu = am.schreibe_rezepte(am.lade_rezepte(), tmp_path / "aktive_modelle.toml")
    assert neu.read_text(encoding="utf-8") == am.DATEI.read_text(encoding="utf-8")
    assert am.lade_rezepte(neu) == am.lade_rezepte()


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

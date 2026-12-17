"""Aktive Modelle als Datei und Prod-Modus (ohne DB)."""

import dataclasses

import pandas as pd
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
    assert set(rezepte) == {"WZ", "SZ", "KU", "AZ", "BD"}
    for r in rezepte.values():
        assert r.struktur in rm.STRUKTUREN
        assert all(n in r.start for n in rm.HAUSHEIZUNG)  # gemeinsame Hausheizung steht drin


@pytest.fixture(scope="module")
def kw():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "kennwerte", Path(__file__).resolve().parent.parent / "scripts" / "kennwerte.py")
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


def test_spruenge_melden_nur_aenderungen_ueber_faktor_zwei() -> None:
    alt = rm.startwerte() | {"q_a": 0.002, "tau_hk": 30.0, "gamma": 0.5, "u0": 0.001,
                             "u0_d0": 0.01, "k_fenster": 0.0}
    neu = alt | {"q_a": 0.1, "tau_hk": 55.0, "gamma": 0.24, "u0": 0.003, "u0_d0": 0.2}
    sp = am.spruenge("LHWT", ("u0", "u0_d0", "k_fenster"), alt, neu)
    assert set(sp) == {"q_a", "gamma"} and sp["q_a"] == (0.002, 0.1)
    # der Totbereich zählt erst ab 1 % seines Bereichs, die Abschnitts-Abweichungen nie
    assert "u0" in am.spruenge("LHWT", ("u0",), alt, neu | {"u0": 0.02})
    assert am.spruenge("LHWT", (), alt, alt) == {}


def test_vortag_vergleich_haelt_ein_schlechteres_modell_auf(kw) -> None:
    from heizung_mpc.modell.schaetzung import Modell

    d = kw.daten()
    ende = d.index[0] + pd.Timedelta(days=2)
    gut = Modell(rm.STRUKTUREN["LH"], rm.startwerte() | kw.BASIS)
    # Heizkörper viel zu schwach: Die Vorhersagen mit Heizen liegen klar daneben
    schlecht = Modell(rm.STRUKTUREN["LH"], rm.startwerte() | kw.BASIS | {"r_h": 0.005})
    ab = am.pruefe_vortag(d, gut, schlecht, ende)
    assert not ab["aktivieren"] and ab["neu"] > ab["alt"] + am.RAND_K
    assert ab["auswahl"] == "mit Änderung" and ab["starts"] >= am.MIN_STARTS
    assert "schlechter" in ab["grund"]
    an = am.pruefe_vortag(d, schlecht, gut, ende)
    assert an["aktivieren"] and an["neu"] < an["alt"] and "schlechter" not in an["grund"]
    assert am.pruefe_vortag(d, gut, gut, ende)["aktivieren"]  # gleich gut: aktivieren
    # ohne Daten am Vortag gibt es kein Urteil: Das neue Modell wird aktiv
    leer = am.pruefe_vortag(d, gut, schlecht, d.index[0])
    assert leer["aktivieren"] and leer["starts"] == 0 and "zu wenige" in leer["grund"]


@pytest.mark.db
def test_geaendertes_rezept_gilt_nicht_als_gleich() -> None:
    """Die Sicherung vergleicht nur Modelle desselben Rezepts. Ändert der Nutzer, was im
    Nachtraining fest bleibt, ist das ein neues Rezept: Sein Modell wird immer aktiv."""
    r = Rezept("E1", "LHW", ("fuehler_versatz",), {}, ("fuehler_versatz", "k_nw"), 0)
    alt = {"struktur": "LHW", "zusatz": {"variante": "E1"}}  # ohne Angabe: wie bisher trainiert
    assert am.rezept_gleich(alt, r)
    assert not am.rezept_gleich(None, r)
    mit_gamma = Rezept("E1", "LHW", ("fuehler_versatz",), {},
                       ("fuehler_versatz", "k_nw", "gamma"), 0)
    assert not am.rezept_gleich(alt, mit_gamma)
    neu = {"struktur": "LHW", "zusatz": {"variante": "E1", "nachtraining_fest": [
        "fuehler_versatz", "k_nw", "gamma"]}}
    assert am.rezept_gleich(neu, mit_gamma) and not am.rezept_gleich(neu, r)
    assert not am.rezept_gleich({"struktur": "LHWT", "zusatz": {"variante": "E1"}}, r)
    assert not am.rezept_gleich({"struktur": "LHW", "zusatz": {"variante": "E2"}}, r)
    # das Wohnzimmer hält γ seit dem 11.12.2026 im Nachtraining fest, die anderen Räume nicht
    rezepte = am.lade_rezepte()
    assert "gamma" in rezepte["WZ"].nachtraining_fest
    assert all("gamma" not in rezepte[k].nachtraining_fest for k in ("SZ", "KU", "AZ"))


def test_nachtraining_aktiviert_nur_was_den_vortag_nicht_schlechter_vorhersagt(
        kw, test_engine, monkeypatch) -> None:
    from heizung_mpc import abfragen
    from heizung_mpc.db import modelle as dbm

    d = kw.daten()
    ende = d.index[0] + pd.Timedelta(days=2)
    gut = rm.startwerte() | kw.BASIS
    schlecht = gut | {"r_h": 0.005}
    rezept = Rezept("Test", "LH", (), dict(gut), (), 0)
    folge = [gut, schlecht, gut, schlecht, gut, schlecht]
    monkeypatch.setattr(am, "lade_raumdaten", lambda k, eng=None: d)
    c = {"alle": [1.0, 1.0], "ruhig": [1.0, 1.0], "Änderung": [1.0, 1.0]}
    monkeypatch.setattr(am, "trainiere_rezept",
                        lambda d_, r, train: (dict(folge.pop(0)), {}, c))
    lauf = lambda r=rezept, **kw_: am.nachtrainieren(
        test_engine, ["WZ"], ausgabe=lambda s: None, rezepte={"WZ": r}, ende=ende, **kw_)["WZ"]

    erstes = lauf()  # noch kein Modell: wird aktiv
    assert dbm.lade_final(test_engine, "WZ")["id"] == erstes
    zweites = lauf()  # sagt den Vortag schlechter vorher: bleibt Versuch
    aktiv = dbm.lade_final(test_engine, "WZ")
    assert aktiv["id"] == erstes and zweites != erstes
    abgelehnt = dbm.lade_final(test_engine, "WZ", versuch=True)
    assert abgelehnt["id"] == zweites and "schlechter" in abgelehnt["zusatz"]["abgelehnt"]
    assert "r_h" in abgelehnt["zusatz"]["spruenge"]  # Faktor 16 gegenüber dem bisherigen
    meldung = abfragen.letzte_laeufe(test_engine)["meldung"].iloc[0]
    assert "0 Räume nachtrainiert" in meldung and "nicht aktiviert: WZ" in meldung
    assert "Sprünge über Faktor 2: WZ: r_h" in meldung
    assert any("nicht aktiviert" in p for p in abfragen.taeglicher_lauf(test_engine))
    drittes = lauf()  # gleich gut wie das aktive: wird aktiv
    assert dbm.lade_final(test_engine, "WZ")["id"] == drittes
    assert dbm.lade_final(test_engine, "WZ")["zusatz"]["sicherung"]["aktivieren"] is True
    # ein geändertes Rezept ist eine Entscheidung des Nutzers: immer aktiv
    viertes = lauf(dataclasses.replace(rezept, name="Neu"))
    assert dbm.lade_final(test_engine, "WZ")["id"] == viertes
    neu = dataclasses.replace(rezept, name="Neu")
    fuenftes = lauf(neu)  # besser als das aktive: wird aktiv
    assert dbm.lade_final(test_engine, "WZ")["id"] == fuenftes
    # ohne Sicherung (ausdrücklich verlangt) wird auch das schlechtere Modell aktiv
    letztes = lauf(neu, sicherung=False)
    assert dbm.lade_final(test_engine, "WZ")["id"] == letztes and not folge


def test_app_mode() -> None:
    assert konfig.lade_konfig(umgebung={}).app_mode == "dev"
    assert konfig.lade_konfig(umgebung={"APP_MODE": "prod"}).app_mode == "prod"
    with pytest.raises(konfig.KonfigFehler):
        konfig.lade_konfig(umgebung={"APP_MODE": "test"})
    k = konfig.lade_konfig(umgebung={"UI_HINTER_PROXY": "true"})
    assert k.ui_hinter_proxy and k.deploy_protokoll is None

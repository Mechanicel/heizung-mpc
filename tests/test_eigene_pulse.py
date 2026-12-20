"""Eigene Pulse: Vorhersage des Reglers gegen die Messung (synthetische Daten, ohne Datenbank)."""

import numpy as np
import pandas as pd
import pytest

from heizung_mpc.bewertung import eigene_pulse as ep

T0 = pd.Timestamp("2030-01-07 08:00", tz="Europe/Berlin")


def raster(minuten: int = 300, start: float = 17.0) -> pd.DataFrame:
    """Ruhiger Raum auf `start` Grad, nichts gestört, Ventil zu."""
    index = pd.date_range(T0, periods=minuten, freq="min")
    return pd.DataFrame({"fuehler_korr": start, "ventil": 0.0, "heizt": False,
                         "fenster_offen": False, "lueften_vermutet": False, "kochen": False,
                         "ausschluss": False}, index=index)


def puls(minute: int, **werte) -> dict:
    p = {"raum": "WZ", "beginn": T0 + pd.Timedelta(minutes=minute, seconds=12), "oeffnung": 50,
         "dauer_s": 120, "soll": 17.0, "temperatur": 16.95, "spitze": 17.05, "spitze_min": 20,
         "oben": 17.25, "ohne_puls": 16.95, "modell_id": 1, "grund": "kleinste Kosten",
         "verlauf": [16.95 + 0.005 * k for k in range(1, 21)] + [17.05] * 40}
    return p | werte


def test_spitze_anstieg_und_zeit() -> None:
    m = raster()
    m.iloc[42:70, m.columns.get_loc("fuehler_korr")] = 17.2  # eine Stufe hoch nach 12 min
    m.iloc[30:32, m.columns.get_loc("ventil")] = 50.0
    m.iloc[30:32, m.columns.get_loc("heizt")] = True
    z = ep.werte_puls(m, puls(30))
    assert z["gewertet"] and z["grund"] == ""
    assert z["t_start"] == 17.0 and z["spitze_gem"] == 17.2
    assert z["hub_gem"] == pytest.approx(0.2) and z["spitze_gem_min"] == 12
    assert z["fehler"] == pytest.approx(-0.15)  # wärmer als vorhergesagt
    assert z["fehler_stufen"] == -1  # 17,05 liegt auf der Stufe 17,0
    assert z["hub_vorh"] == pytest.approx(0.10) and z["fehler_hub"] == pytest.approx(-0.10)
    assert z["ueber_soll"] == pytest.approx(0.2)
    assert not z["ueber_oben"]  # 17,2 gemeldet heißt mindestens 17,1 – unter 17,25
    assert z["raster_min"] == 2 and z["fenster_min"] == ep.FENSTER_MAX_MIN
    # Vorhersage erreicht ihre höchste Stufe (17,0) in Minute 1, die Messung in Minute 12
    assert z["zeitfehler"] == pytest.approx(1 - 12)


def test_kein_anstieg_und_obere_grenze() -> None:
    m = raster()
    z = ep.werte_puls(m, puls(30, spitze=17.35, oben=17.5))
    assert z["gewertet"] and z["hub_gem"] == 0.0 and np.isnan(z["spitze_gem_min"])
    assert z["fehler"] == pytest.approx(0.35) and z["fehler_stufen"] == 2
    assert "zeitfehler" not in z and z["raster_min"] == 0  # im Raster unsichtbar
    m.iloc[40:60, m.columns.get_loc("fuehler_korr")] = 17.6
    assert ep.werte_puls(m, puls(30, oben=17.3))["ueber_oben"]


def test_fenster_endet_am_naechsten_puls() -> None:
    m = raster()
    m.iloc[80:120, m.columns.get_loc("fuehler_korr")] = 17.4  # gehört zum nächsten Puls
    naechster = T0 + pd.Timedelta(minutes=70, seconds=12)
    z = ep.werte_puls(m, puls(30), naechster)
    assert z["gewertet"] and z["fenster_min"] == 40 and z["spitze_gem"] == 17.0
    # der nächste Puls kommt vor der vorhergesagten Spitze: nicht gewertet
    z = ep.werte_puls(m, puls(30, spitze_min=50), naechster)
    assert not z["gewertet"] and "nächster Puls" in z["grund"]


def test_nicht_gewertet_laeuft_noch_und_stoerung() -> None:
    m = raster(minuten=45)
    z = ep.werte_puls(m, puls(30))  # nur 14 min Daten nach dem Beginn, Spitze nach 20
    assert not z["gewertet"] and z["grund"] == "läuft noch"
    m = raster()
    m.iloc[50:55, m.columns.get_loc("fenster_offen")] = True
    m.iloc[60:62, m.columns.get_loc("kochen")] = True
    z = ep.werte_puls(m, puls(30))
    assert not z["gewertet"] and z["grund"] == "Fenster offen, Kochen"
    assert ep.werte_puls(raster().iloc[:0], puls(30))["grund"] == "keine Daten"


def test_klassen_und_folgepuls() -> None:
    pulse = pd.DataFrame([
        puls(30, oeffnung=35, dauer_s=60, temperatur=16.95),  # am Soll
        puls(50, oeffnung=70, dauer_s=300, temperatur=16.7),  # 18 min nach dem Ende: Folgepuls
        puls(140, oeffnung=100, dauer_s=600, temperatur=16.0, spitze=16.9),  # Aufheizen
        puls(30, raum="XX"),  # Raum ohne Daten: entfällt
    ])
    alle = ep.werte_alle(pulse, {"WZ": raster()})
    assert list(alle["raum"]) == ["WZ"] * 3
    assert list(alle["oeffnung_klasse"]) == ["bis 40 %", "über 40 bis 70 %", "über 70 %"]
    assert list(alle["dauer_klasse"]) == ["bis 90 s", "über 90 bis 300 s", "über 300 s"]
    assert list(alle["lage"]) == list(ep.LAGEN)
    assert list(alle["folge"]) == [False, True, False]
    assert alle["gewertet"].all() and list(alle["fenster_min"]) == [20, 90, 120]


def test_intervall_und_tabelle() -> None:
    assert np.isnan(ep.mittel_mit_intervall(np.array([]))[0])
    mittel, unten, oben = ep.mittel_mit_intervall(np.array([0.1, 0.3]))
    assert mittel == pytest.approx(0.2) and np.isnan(unten) and np.isnan(oben)
    x = np.array([-0.3, -0.2, -0.2, -0.1, -0.25, -0.15])
    mittel, unten, oben = ep.mittel_mit_intervall(x)
    assert mittel == pytest.approx(-0.2) and unten < mittel < oben < 0  # ganz unter 0
    assert ep.mittel_mit_intervall(x) == (mittel, unten, oben)  # fester Startwert

    m = raster()
    m.iloc[42:70, m.columns.get_loc("fuehler_korr")] = 17.2
    pulse = pd.DataFrame([puls(30), puls(150, spitze=17.05), puls(280)])  # der letzte läuft noch
    alle = ep.werte_alle(pulse, {"WZ": m})
    t = ep.tabelle(alle, ["raum"]).iloc[0]
    assert t["n"] == 2 and t["fehler"] == pytest.approx((-0.15 + 0.05) / 2)
    assert t["waermer"] == 0.5 and t["gleich"] == 0.5 and t["kaelter"] == 0.0
    assert t["n_zeit"] == 1 and t["ueber_soll_stufe"] == 0.5
    assert ep.tabelle(alle.iloc[:0], ["raum"]).empty


def test_bericht_schreibt_datei(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(ep, "ordner", lambda: tmp_path)
    m = raster()
    m.iloc[42:70, m.columns.get_loc("fuehler_korr")] = 17.2
    alle = ep.werte_alle(pd.DataFrame([puls(30), puls(150, oeffnung=85), puls(280)]), {"WZ": m})
    text = ep.bericht(alle).read_text(encoding="utf-8")
    assert "3 Pulse" in text and "davon 2 gewertet" in text and "1× läuft noch" in text
    assert "| WZ | bis 40 % |" not in text and "| WZ | über 70 % | 1 |" in text
    assert "Pulse mit über 70 % Öffnung: 07.01. 1×" in text
    # Verlauf je Tag (einzeln gegen Folgepuls) und je Raum, Öffnung, einzeln/Folgepuls
    assert "## Verlauf je Tag: einzelner Haltepuls gegen Folgepuls" in text
    assert "| WZ | 07.01. | nein | 2 |" in text
    assert "### Je Raum, Öffnung und einzeln/Folgepuls" in text
    assert "| WZ | über 70 % | nein | 1 |" in text
    # vorher/nachher: erst wenn ein Puls mit einem Modell lief, das mit festem γ trainiert ist
    assert "Noch kein Puls mit einem so trainierten Modell." in text
    neu = ep.werte_alle(pd.DataFrame([puls(30), puls(150, oeffnung=85, modell_id=9),
                                      puls(280, modell_id=9)]), {"WZ": m}, {9})
    assert neu["rezept"].tolist() == [ep.REZEPTE[0], ep.REZEPTE[1], ep.REZEPTE[1]]
    text = ep.bericht(neu).read_text(encoding="utf-8")
    assert "## Vorher und nachher: γ im Nachtraining fest" in text
    assert f"| WZ | {ep.REZEPTE[0]} | über 40 bis 70 % | 1 |" in text
    assert f"| WZ | {ep.REZEPTE[1]} | über 70 % | 1 |" in text
    leer = ep.bericht(ep.werte_alle(pd.DataFrame(columns=["raum", "beginn", *ep.FELDER]), {}))
    assert "kein ausgelöster Puls" in leer.read_text(encoding="utf-8")


def test_versuch_steht_getrennt_nach_arm_im_bericht(tmp_path, monkeypatch) -> None:
    """Pulse des Versuchs „Folgepuls auf warmem Heizkörper“ stehen im Bericht je Arm; andere
    Angaben im Protokoll (auch alte Pulse ohne das Feld) zählen nicht zum Versuch."""
    monkeypatch.setattr(ep, "ordner", lambda: tmp_path)
    m = raster()
    m.iloc[42:70, m.columns.get_loc("fuehler_korr")] = 17.2
    ohne = ep.werte_alle(pd.DataFrame([puls(30), puls(150)]), {"WZ": m})
    assert list(ohne["versuch"]) == ["", ""]
    assert "Noch kein Puls im Versuch." in ep.bericht(ohne).read_text(encoding="utf-8")
    pulse = pd.DataFrame([puls(30, versuch="teil"), puls(150, versuch="voll", oeffnung=100),
                          puls(200, versuch="irgendwas"), puls(280)])
    alle = ep.werte_alle(pulse, {"WZ": m})
    assert list(alle["versuch"]) == ["teil", "voll", "", ""]
    text = ep.bericht(alle).read_text(encoding="utf-8")
    assert "## Versuch: Folgepuls auf warmem Heizkörper" in text
    assert "Noch kein Puls im Versuch." not in text
    # „voll“ steht vor „teil“; je Arm ein gewerteter Puls
    assert text.index("| WZ | voll | 1 |") < text.index("| WZ | teil | 1 |")
    assert "| WZ | 07.01. | voll | 1 |" in text


def test_im_puls_nachgestellte_pulse_werden_nicht_gewertet() -> None:
    m = raster()
    z = ep.werte_puls(m, puls(30, nachgestellt_s=45.0))
    assert not z["gewertet"] and z["grund"] == "im Puls nachgestellt (120 → 45 s)"
    assert z["nachgestellt_s"] == 45.0
    assert ep.werte_puls(m, puls(30, nachgestellt_s=float("nan")))["gewertet"]  # wie geplant
    # Zuordnung aus dem Protokoll: der letzte Eintrag je Puls, nur innerhalb von 31 min
    pulse = pd.DataFrame([puls(30), puls(90), puls(30, raum="KU")])
    zeit = lambda minute: T0 + pd.Timedelta(minutes=minute, seconds=40)
    erg = ep.nachgestellt(pulse, [("WZ", zeit(92), 300.0), ("WZ", zeit(95), 240.0),
                                  ("KU", zeit(70), 60.0), ("SZ", zeit(31), 50.0),
                                  ("WZ", zeit(33), None)])
    assert np.isnan(erg[0]) and erg[1] == 240.0 and np.isnan(erg[2])

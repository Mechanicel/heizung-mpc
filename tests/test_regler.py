"""Direkte Steuerung: Erlaubnisliste, Namen, Planer, Abbruch-Kriterien, Dienst (synthetisch,
mit neutralen Namen; kein Home Assistant, keine Datenbank)."""

import json

import httpx
import numpy as np
import pandas as pd
import pytest

from heizung_mpc.modell import raummodell as rm
from heizung_mpc.modell.raumdaten import RaumDaten, messungen
from heizung_mpc.modell.schaetzung import Modell
from heizung_mpc.regler import abbruch, dienst, namen, planer, probe
from heizung_mpc.regler.schreiben import NichtErlaubt, Schreiber

BEISPIEL = '''
puls_skript = "script.beispiel_puls"
lebenszeichen = "input_button.beispiel_lebenszeichen"
schalter = "input_boolean.beispiel_steuert_{raum}"
soll = "input_number.beispiel_soll_{raum}"
puls = "input_boolean.beispiel_puls_{raum}"
grund = "input_text.beispiel_rueckschaltung_{raum}"
'''
C = {"ruhig": [1.5, 1.5], "Änderung": [2.0, 2.0]}


def _namen(tmp_path) -> namen.Namen:
    datei = tmp_path / "regler.toml"
    datei.write_text(BEISPIEL, encoding="utf-8")
    return namen.lade(datei)


# ---------------------------------------------------------------- Namen und Erlaubnisliste


def test_namen_aus_der_datei(tmp_path) -> None:
    assert namen.lade(tmp_path / "fehlt.toml") is None
    n = _namen(tmp_path)
    assert n.schalter["WZ"] == "input_boolean.beispiel_steuert_wohnzimmer"
    assert n.soll["KU"] == "input_number.beispiel_soll_kuche" and len(n.lesend()) == 15
    datei = tmp_path / "regler.toml"
    datei.write_text(BEISPIEL.replace("script.beispiel_puls", "switch.irgendwas"),
                     encoding="utf-8")
    with pytest.raises(ValueError, match="puls_skript"):
        namen.lade(datei)
    datei.write_text(BEISPIEL.replace("steuert_{raum}", "steuert"), encoding="utf-8")
    with pytest.raises(ValueError, match="Platzhalter"):
        namen.lade(datei)


def test_schreiber_ruft_nur_was_auf_der_erlaubnisliste_steht(tmp_path) -> None:
    aufrufe = []

    def antworte(anfrage: httpx.Request) -> httpx.Response:
        aufrufe.append((anfrage.url.path, json.loads(anfrage.content)))
        return httpx.Response(200, json=[])

    s = Schreiber(_namen(tmp_path), httpx.Client(base_url="http://ha.invalid",
                                                 transport=httpx.MockTransport(antworte)))
    s.lebenszeichen()
    s.puls("WZ", 35, 65)
    s.zurueck("KU", "Test: " + "x" * 400)
    s.hinweis("KU", "Hinweis: " + "y" * 400)  # nur der Helfer, der Schalter bleibt
    assert aufrufe[0] == ("/api/services/input_button/press",
                          {"entity_id": "input_button.beispiel_lebenszeichen"})
    assert aufrufe[1] == ("/api/services/script/turn_on", {
        "entity_id": "script.beispiel_puls",
        "variables": {"raum": "wohnzimmer", "oeffnung": 35, "dauer": 65}})
    assert aufrufe[2][0] == "/api/services/input_text/set_value"
    assert aufrufe[2][1]["entity_id"] == "input_text.beispiel_rueckschaltung_kuche"
    assert len(aufrufe[2][1]["value"]) == 250
    assert aufrufe[3] == ("/api/services/input_boolean/turn_off",
                          {"entity_id": "input_boolean.beispiel_steuert_kuche"})
    # alles andere wird abgelehnt, bevor eine Anfrage entsteht
    for domaene, dienst_, entitaet in (
            ("input_boolean", "turn_on", "input_boolean.beispiel_steuert_kuche"),
            ("number", "set_value", "number.thermostat_kuche_valve_opening_degree"),
            ("climate", "set_temperature", "climate.thermostat_kuche"),
            ("input_boolean", "turn_off", "input_boolean.beispiel_puls_kuche"),
            ("script", "turn_on", "script.etwas_anderes"),
            ("automation", "turn_off", "automation.raumheizung")):
        with pytest.raises(NichtErlaubt):
            s._rufe(domaene, dienst_, entitaet)
    for oeffnung, dauer in ((5, 60), (101, 60), (30, 2), (30, 1801)):
        with pytest.raises(NichtErlaubt):
            s.puls("WZ", oeffnung, dauer)
    assert aufrufe[4][0] == "/api/services/input_text/set_value"
    assert aufrufe[4][1]["entity_id"] == "input_text.beispiel_rueckschaltung_kuche"
    assert aufrufe[4][1]["value"].startswith("Hinweis: ") and len(aufrufe[4][1]["value"]) == 250
    assert len(aufrufe) == 5
    assert {d for d, _ in s.erlaubt} == {"script", "input_button", "input_text",
                                         "input_boolean"}


# ---------------------------------------------------------------- Planer


def _daten(temperatur: float = 19.0, n: int = 900, fenster_ab: int | None = None) -> RaumDaten:
    """Ein Raum, der seit Stunden bei `temperatur` steht (tagsüber, Hausheizung läuft)."""
    idx = pd.date_range("2030-01-07 06:00", periods=n, freq="min", tz="Europe/Berlin")
    fuehler = np.full(n, temperatur)
    offen = np.zeros(n, bool)
    if fenster_ab is not None:
        offen[fenster_ab:] = True
    df = pd.DataFrame({
        "fuehler_korr": fuehler, "fenster_offen": pd.array(offen, dtype="boolean"),
        "ausschluss": False, "lueften_vermutet": False, "kochen": False, "fuehler_lebt": True,
        "modus": pd.array(["heat"] * n, dtype="string"), "ventil": 0.0,
        "heizt": pd.array([False] * n, dtype="boolean"), "soll": 20.0,
        "thermostat_aus": pd.array([False] * n, dtype="boolean"),
        "lebenszeichen_alter_min": 1.0}, index=idx)
    ok = pd.Series(~offen, index=idx)
    y, sigma, richtung = messungen(df["fuehler_korr"], ok, True)
    return RaumDaten("WZ", idx, np.zeros(n), np.full(n, 5.0), np.zeros(n),
                     ((idx.hour * 60 + idx.minute).to_numpy()).astype(float), y, sigma,
                     ok.to_numpy(), fuehler, df, richtung, None, np.zeros(n, dtype=np.int64))


def _modell(**werte) -> Modell:
    return Modell(rm.STRUKTUREN["LHW"], rm.startwerte() | {"u0": 0.12} | werte)


def test_puls_minuten_legt_den_puls_sekundengenau_auf_die_minuten() -> None:
    ohne = planer.Vorgaben(verzug_auf_s=0.0, verzug_zu_s=0.0)
    # mit der nächsten vollen Minute ausgelöst: erste Minute leer, dann 60 + 60 s
    assert planer.puls_minuten(ohne, 60.0, 0, 120).tolist() == pytest.approx([0.0, 1.0, 1.0])
    # 12 s nach der vollen Minute, 65 s lang: 48 s in der ersten, 17 s in der zweiten Minute
    assert planer.puls_minuten(ohne, 12.0, 0, 65).tolist() == pytest.approx([48 / 60, 17 / 60])
    # ein später geplanter Puls beginnt entsprechend viele Minuten danach
    spaet = planer.puls_minuten(ohne, 12.0, 5, 40)
    assert spaet[:5].tolist() == [0.0] * 5 and spaet[5] == pytest.approx(40 / 60)
    # Funklaufzeit: Heizen wird später gemeldet, geschlossen wird kurz nach der Dauer
    v = planer.Vorgaben()
    p = planer.puls_minuten(v, 12.0, 0, 40)
    assert len(p) == 1 and 60 * p[0] == pytest.approx(40 + v.verzug_zu_s - v.verzug_auf_s)
    assert 60 * planer.puls_minuten(v, 12.0, 0, 230).sum() == pytest.approx(
        230 + v.verzug_zu_s - v.verzug_auf_s)
    assert len(planer.dauern(planer.Vorgaben())) == 353  # 40 s bis 30 min in 5-s-Schritten


def test_untergrenze_haelt_abstand_zum_totbereich() -> None:
    d, v = _daten(), planer.Vorgaben()
    u_min, u0 = planer.untergrenze(d, _modell(), v)
    assert u0 == pytest.approx(0.12) and u_min == pytest.approx(0.20)  # 0,12 + 0,05 → 20 %
    weit = planer.Vorgaben(abstand=0.10, abstand_frisch=0.20)
    assert planer.untergrenze(d, _modell(), weit)[0] == pytest.approx(0.25)
    assert planer.untergrenze(d, _modell(u0=0.0), v)[0] == pytest.approx(0.10)
    # frisch kalibriert: mehr Abstand
    import dataclasses

    abschnitt = (np.arange(len(d.u)) >= len(d.u) - 100).astype(np.int64)
    frisch = dataclasses.replace(d, abschnitt=abschnitt)
    assert planer.untergrenze(frisch, _modell(), weit)[0] == pytest.approx(0.35)
    assert planer.untergrenze(frisch, _modell(), v)[0] == pytest.approx(0.20)


def test_planer_waehlt_einen_puls_mit_den_kleinsten_kosten() -> None:
    d, m = _daten(19.0), _modell()
    e = planer.plane(d, m, C, soll=20.0)
    assert e.art == "puls" and e.start_min == 0
    assert 20 <= e.oeffnung <= 100 and 40 <= e.dauer_s <= 1800 and e.dauer_s % 5 == 0
    assert e.oben <= 20.3 + 1e-9 and e.spitze > e.ohne_puls + 0.05
    eng = planer.plane(d, m, C, soll=20.0, v=planer.Vorgaben(grenze_ueber_soll=0.1))
    assert eng.oben <= 20.1 + 1e-9 and eng.spitze <= e.spitze  # engere Grenze, kleinerer Puls
    assert e.kosten < e.kosten_nichts and e.spitze_min >= 1 and len(e.verlauf) >= 60
    assert e.kandidaten[0]["oeffnung"] == e.oeffnung and e.kandidaten[0]["dauer_s"] == e.dauer_s
    assert e.plaene > 500 and e.rechenzeit_ms > 0
    assert json.dumps(e.als_dict())
    # ein niedrigeres Soll verlangt einen kleineren Puls
    kurz = planer.plane(d, m, C, soll=19.6)
    assert kurz.art == "puls" and kurz.spitze < e.spitze
    # die Strafe je Puls macht Pulse seltener: Mit sehr hoher Strafe lohnt sich jetzt keiner
    teuer = planer.plane(_daten(19.8), m, C, 20.0, planer.Vorgaben(strafe_puls=50.0))
    assert teuer.art == "warten"


def test_zyklus_kosten_vergleicht_je_minute_und_haelt_die_obere_grenze() -> None:
    v = planer.Vorgaben(strafe_puls=0.02)
    h = 60
    minute = np.arange(h)
    ziel, grenze = 19.9, 20.1
    nichts = np.full(h, 19.7)  # bleibt 0,2 K unter dem Ziel
    klein = 19.7 + 0.25 * np.exp(-((minute - 15) / 8.0) ** 2)  # Spitze knapp über dem Ziel
    gross = 19.7 + 0.60 * np.exp(-((minute - 20) / 10.0) ** 2)  # Spitze 0,4 K über dem Ziel
    mu = np.vstack([nichts, klein, gross])
    oben = mu + 0.1
    kosten, zyklus, k_spitze, spitze, hoechste = planer.zyklus_kosten(
        mu, oben, np.array([1, 1, 1]), ziel, grenze, v)
    assert spitze[1] == pytest.approx(19.95, abs=0.01) and k_spitze[1] == 16
    assert zyklus[1] > k_spitze[1]  # der Zyklus endet, wenn die Vorhersage wieder am Ziel ist
    assert kosten[1] < kosten[0]  # der kleine Puls ist besser als 0,2 K zu kalt zu bleiben
    assert np.isinf(kosten[2]) and hoechste[2] > grenze  # obere Grenze überschritten
    # über dem Ziel zählt doppelt
    drueber, drunter = np.full((1, h), ziel + 0.1), np.full((1, h), ziel - 0.1)
    k_o = planer.zyklus_kosten(drueber, drueber, np.array([1]), ziel, 99.0, v)[0][0]
    k_u = planer.zyklus_kosten(drunter, drunter, np.array([1]), ziel, 99.0, v)[0][0]
    assert k_o > k_u
    # ein Puls ohne Wirkung ist nie besser als „nichts tun“ im selben Zeitraum
    fallend = 19.8 - 0.002 * minute
    wirkungslos = planer.zyklus_kosten(fallend[None, :], fallend[None, :] + 0.1, np.array([1]),
                                       ziel, grenze, v, fallend)[0][0]
    assert np.isinf(wirkungslos)
    hilft = planer.zyklus_kosten(klein[None, :], klein[None, :] + 0.1, np.array([1]), ziel,
                                 grenze, v, nichts)[0][0]
    assert np.isfinite(hilft)


def test_oeffnungskosten_frei_bis_zur_haelfte_dann_quadratisch_mal_dauer() -> None:
    v = planer.Vorgaben(oeffnung_frei=0.5, gewicht_oeffnung=0.4)
    k = planer.oeffnungskosten(np.array([0.2, 0.5, 0.75, 1.0, 1.0]),
                               np.array([600, 600, 60, 60, 120]), v)
    assert k[0] == 0.0 and k[1] == 0.0  # bis zur freien Öffnung kostet auch ein langer Puls nichts
    assert k[2] == pytest.approx(0.1) and k[3] == pytest.approx(0.4)  # quadratisch bis 100 %
    assert k[4] == pytest.approx(2 * k[3])  # je Minute, die das Ventil offen ist
    assert not planer.oeffnungskosten(np.array([1.0]), np.array([600]), planer.Vorgaben(
        gewicht_oeffnung=0.0)).any()
    # die Kosten zählen einmal je Puls, wie die Strafe für die Ventilbewegungen
    minute = np.arange(60)
    klein = 19.7 + 0.25 * np.exp(-((minute - 15) / 8.0) ** 2)
    ohne, mit = (planer.zyklus_kosten(klein[None, :], klein[None, :] + 0.1, np.array([1]), 19.9,
                                      20.1, v, None, z)[0][0] for z in (0.0, np.array([0.4])))
    zyklus = planer.zyklus_kosten(klein[None, :], klein[None, :] + 0.1, np.array([1]), 19.9,
                                  20.1, v)[1][0]
    assert mit - ohne == pytest.approx(0.4 / zyklus)


def test_planer_nimmt_grosse_oeffnungen_nur_wenn_es_sich_lohnt() -> None:
    m = _modell()
    # Halten (0,3 K unter Soll): Mit Öffnungskosten bleibt der Puls in der freien Zone
    frei = planer.plane(_daten(19.7), m, C, 20.0, planer.Vorgaben(gewicht_oeffnung=0.0))
    teuer = planer.plane(_daten(19.7), m, C, 20.0, planer.Vorgaben(gewicht_oeffnung=5.0))
    assert frei.art == "puls" and teuer.art == "puls"
    assert teuer.oeffnung <= 50 and teuer.oeffnung <= frei.oeffnung
    assert teuer.spitze == pytest.approx(frei.spitze, abs=0.1)  # dieselbe Wärme, nur sanfter
    # eine höhere freie Öffnung lässt größere Öffnungen wieder zu
    weit = planer.plane(_daten(19.7), m, C, 20.0, planer.Vorgaben(gewicht_oeffnung=5.0,
                                                                  oeffnung_frei=0.8))
    assert teuer.oeffnung <= weit.oeffnung <= 80


def test_planer_wartet_mit_begruendung() -> None:
    m = _modell()
    warm = planer.plane(_daten(20.4), m, C, 20.0)
    assert warm.art == "warten" and warm.grund == "Fühler meldet über Soll"
    knapp = planer.plane(_daten(20.0), m, C, 20.0, planer.Vorgaben(strafe_puls=50.0))
    assert knapp.art == "warten" and knapp.grund.startswith("kein Puls schneidet besser ab als Nichtstun")
    assert planer.plane(_daten(19.0, fenster_ab=880), m, C, 20.0).grund.startswith("Fenster")
    assert planer.plane(_daten(19.0), m, C, float("nan")).grund.startswith("kein Soll")
    # nachts (Pause der Hausheizung laut Modell) wird nicht geheizt …
    nachts = _daten(19.0, n=1320)  # endet um 03:59
    assert nachts.index[-1].hour == 3
    e = planer.plane(nachts, m, C, 20.0)
    assert e.art == "warten" and "Nachtpause" in e.grund
    # … außer der Raum ist 1,5 K oder mehr unter Soll (Auskühlschutz): dann wird geplant
    kalt = planer.plane(_daten(18.2, n=1320), m, C, 20.0)
    assert "Nachtpause" not in kalt.grund


def test_planer_wartet_auch_beim_verlaengerten_gemeinsamen_eingang() -> None:
    """Modell mit `lueften_lang`: Das Fenster gilt, bis der Bezugskontakt zu ist (Spalte
    `fenster_lang`). Ein Modell mit unsicherem Luftverlust (`q_fenster`) plant wie sonst."""
    import dataclasses

    d = _daten(19.0)

    def mit(lang: np.ndarray) -> RaumDaten:
        return dataclasses.replace(
            d, df=d.df.assign(fenster_lang=pd.array(lang, dtype="boolean")))

    offen = np.zeros(len(d.u), dtype=bool)
    offen[-4:] = True  # der Bezugskontakt ist noch offen, „alle Fenster offen“ schon vorbei
    lang = _modell(k_fenster=0.01, lueften_lang=1.0)
    assert not planer.plane(mit(offen), _modell(k_fenster=0.01), C, 20.0).grund.startswith(
        "Fenster")
    assert planer.plane(mit(offen), lang, C, 20.0).grund.startswith("Fenster")
    zu = np.zeros(len(d.u), dtype=bool)
    zu[-6:-2] = True  # seit zwei Minuten zu
    assert not planer.plane(mit(zu), lang, C, 20.0).grund.startswith("Fenster")
    # unsicherer Luftverlust: Der Planer rechnet damit; ohne Lüften derselbe Puls wie sonst
    e, e_u = planer.plane(d, _modell(), C, 20.0), planer.plane(d, _modell(q_fenster=1.0), C, 20.0)
    assert e.art == e_u.art == "puls"
    assert (e.oeffnung, e.dauer_s, e.spitze) == (e_u.oeffnung, e_u.dauer_s, e_u.spitze)
    kurz = _daten(19.0, fenster_ab=870)
    assert planer.plane(kurz, _modell(q_fenster=1.0), C, 20.0).grund.startswith("Fenster")


def test_folgepuls_sperre_nur_solange_der_fuehler_am_soll_meldet() -> None:
    m = _modell()
    aus = planer.Vorgaben()
    assert aus.folge_sperre_min == 0.0  # Standard: abgeschaltet (Entscheidung des Nutzers)
    an = planer.Vorgaben(folge_sperre_min=30.0)
    am_soll = _daten(20.0)
    # ausgeschaltet: Die Zeit seit dem letzten Puls spielt keine Rolle
    assert planer.plane(am_soll, m, C, 20.0, aus, seit_puls_min=5.0).grund == planer.plane(
        am_soll, m, C, 20.0, aus).grund
    gesperrt = planer.plane(am_soll, m, C, 20.0, an, seit_puls_min=10.0)
    assert gesperrt.art == "warten" and gesperrt.grund.startswith("Folgepuls gesperrt")
    # nach Ablauf der Sperre und ohne vorigen Puls wird wieder normal geplant
    assert not planer.plane(am_soll, m, C, 20.0, an, seit_puls_min=31.0).grund.startswith(
        "Folgepuls")
    assert not planer.plane(am_soll, m, C, 20.0, an).grund.startswith("Folgepuls")
    # meldet der Fühler unter dem Soll, gilt die Sperre nicht
    darunter = planer.plane(_daten(19.6), m, C, 20.0, an, seit_puls_min=10.0)
    assert darunter.art == "puls"
    # ohne Angabe zählt das Minutenraster: Ventil war vor 10 min offen
    import dataclasses

    u = np.zeros(len(am_soll.u))
    u[-12:-10] = 0.4
    assert planer.plane(dataclasses.replace(am_soll, u=u), m, C, 20.0, an).grund.startswith(
        "Folgepuls gesperrt")


def test_planer_und_raster_rechnen_denselben_puls_gleich() -> None:
    """Was der Planer als Wirkung seines Pulses rechnet (Vorhersage mit Puls minus ohne),
    rechnet das Modell auch, wenn derselbe Puls danach mit Öffnungsanteil im Raster steht."""
    import dataclasses

    d = _daten(19.0)
    v = planer.Vorgaben()
    nie = dataclasses.replace(v, strafe_puls=50.0)  # so teuer, dass kein Puls lohnt
    hor = np.arange(1, 61, dtype=np.int64)
    for versatz, werte in ((12.0, {"gamma": 0.4}), (60.0, {"gamma": 0.4}),
                           (12.0, {"gamma": 0.7, "totzeit": 2.5})):
        m = _modell(**werte) if "totzeit" not in werte else Modell(
            rm.STRUKTUREN["LHWT"], rm.startwerte() | {"u0": 0.12} | werte)
        e = planer.plane(d, m, C, 20.0, v, versatz_s=versatz)
        ohne = planer.plane(d, m, C, 20.0, nie, versatz_s=versatz)
        assert e.art == "puls" and ohne.art == "warten"
        wirkung_planer = np.array(e.verlauf[:60]) - np.array(ohne.verlauf[:60])
        # derselbe Puls, wie ihn das Raster zeigen würde: Öffnung und Anteil je Minute
        teil = planer.puls_minuten(v, versatz, 0, e.dauer_s)
        n = len(d.u)
        lang = d.verlaengere(len(teil) + 130)
        u, anteil = lang.u.copy(), np.zeros(len(lang.u))
        u[n - 1:n - 1 + len(teil)] = np.where(teil > 0, e.oeffnung / 100.0, 0.0)
        anteil[n - 1:n - 1 + len(teil)] = teil
        mit_puls = dataclasses.replace(lang, u=u, anteil=anteil)
        leer = dataclasses.replace(lang, anteil=np.zeros(len(lang.u)))
        start = np.array([n - 1])
        wirkung_raster = (m.vorhersage(mit_puls, start, False, hor)[0][0]
                          - m.vorhersage(leer, start, False, hor)[0][0])
        assert wirkung_planer.max() > 0.2  # der Puls wirkt deutlich
        assert np.allclose(wirkung_planer, wirkung_raster, atol=0.005)


# ---------------------------------------------------------------- Abbruch-Kriterien


def _lage(n: int = 300, **felder) -> abbruch.Lage:
    grund = {"fuehler": np.full(n, 20.0), "soll": np.full(n, 20.0),
             "lueften": np.zeros(n, bool), "pause": np.zeros(n, bool),
             "modell_puls": np.zeros(n, bool), "gesteuert": np.ones(n, bool),
             "fuehler_alter_min": 1.0}
    return abbruch.Lage(**(grund | felder))


def test_abbruch_bei_ueberschwingen_nur_nach_eigenem_heizen() -> None:
    warm = np.full(300, 20.0)
    warm[-10:] = 20.5
    assert abbruch.pruefe(_lage(fuehler=warm)) is None  # kein eigener Puls: Sonne, Kochen …
    puls = np.zeros(300, bool)
    puls[-40:-35] = True
    assert "Überschwingen" in abbruch.pruefe(_lage(fuehler=warm, modell_puls=puls))
    alt = np.zeros(300, bool)
    alt[50:55] = True  # Puls vor über 90 min
    assert abbruch.pruefe(_lage(fuehler=warm, modell_puls=alt)) is None
    # das Soll wurde nach dem Puls gesenkt: kein Überschwingen des Reglers
    soll = np.full(300, 20.6)
    soll[-20:] = 20.0
    assert abbruch.pruefe(_lage(fuehler=warm, modell_puls=puls, soll=soll)) is None
    # Soll-Sprung löst einen langen Puls aus, danach wird das Soll wieder gesenkt: Im
    # Minutenraster steht in der Startminute des Pulses noch das alte Soll. Der Raum ist
    # wärmer als das neue Soll, aber nicht über dem Soll, für das geheizt wurde.
    soll = np.full(300, 17.0)
    soll[-71:-40] = 19.0  # eine Minute nach dem Start des Pulses gilt 19, später wieder 17
    lang = np.zeros(300, bool)
    lang[-72:-42] = True
    hoch = np.full(300, 17.0)
    hoch[-50:] = 18.4
    assert abbruch.pruefe(_lage(fuehler=hoch, modell_puls=lang, soll=soll)) is None
    # dasselbe, wenn nur noch das Ende des langen Pulses in die letzten 90 min reicht und das
    # Soll schon vor diesem Rest gesenkt wurde: Maßstab bleibt das Soll seit dem Pulsbeginn
    soll_frueh = np.full(300, 17.0)
    soll_frueh[-116:-92] = 19.0  # gesenkt, bevor das 90-min-Fenster beginnt
    rest = np.zeros(300, bool)
    rest[-117:-87] = True  # Puls von Minute −117 bis −88: drei Minuten liegen im Fenster
    assert abbruch.pruefe(_lage(fuehler=hoch, modell_puls=rest, soll=soll_frueh)) is None
    zu_hoch = hoch.copy()
    zu_hoch[-10:] = 19.6  # über dem höchsten Soll seit dem Puls: das ist Überschwingen
    grund = abbruch.pruefe(_lage(fuehler=zu_hoch, modell_puls=lang, soll=soll))
    assert "Überschwingen" in grund and "Soll 19.0" in grund
    genau = np.full(300, 20.4)  # genau 0,4 K darüber zählt noch nicht
    assert abbruch.pruefe(_lage(fuehler=genau, modell_puls=puls)) is None


def test_ueberschwingen_zaehlt_nicht_wenn_seit_dem_puls_gekocht_wurde() -> None:
    """Küche: Nach einem kleinen Haltepuls wird gekocht, der Raum steigt über Soll + 0,4 K.
    Das ist kein Überschwingen des Reglers – die Wärme kommt vom Herd."""
    n = 300
    soll = np.full(n, 17.0)
    warm = np.full(n, 17.0)
    warm[-12:], warm[-5:] = 17.4, 17.6
    puls = np.zeros(n, bool)
    puls[-16:-14] = True  # Haltepuls, zwei Minuten
    kochen = np.zeros(n, bool)
    kochen[-12:] = True  # erkannt kurz nach dem Puls
    ohne = _lage(fuehler=warm, soll=soll, modell_puls=puls)
    assert "Überschwingen" in abbruch.pruefe(ohne) and abbruch.ausnahme(ohne) is None
    mit = _lage(fuehler=warm, soll=soll, modell_puls=puls, kochen=kochen)
    assert abbruch.pruefe(mit) is None
    assert abbruch.ausnahme(mit) == ("Überschwingen nicht gewertet, seit dem Puls wurde "
                                     "gekocht: 17,6 °C bei Soll 17,0 °C")
    # das Kochen beginnt, während der Puls noch läuft, oder lief schon bei seinem Beginn
    im_puls = np.zeros(n, bool)
    im_puls[-15:-8] = True
    assert abbruch.pruefe(_lage(fuehler=warm, soll=soll, modell_puls=puls, kochen=im_puls)) is None
    schon = np.zeros(n, bool)
    schon[-60:-15] = True  # die Markierung reicht bis in die erste Minute des Pulses
    assert abbruch.pruefe(_lage(fuehler=warm, soll=soll, modell_puls=puls, kochen=schon)) is None
    # gekocht wurde nur vor dem Puls (Markierung beim Puls schon aus): Das zählt weiter
    frueher = np.zeros(n, bool)
    frueher[-120:-60] = True
    davor = _lage(fuehler=warm, soll=soll, modell_puls=puls, kochen=frueher)
    assert "Überschwingen" in abbruch.pruefe(davor) and abbruch.ausnahme(davor) is None
    # zwei Pulse in den letzten 90 min: Maßgeblich ist der letzte. Zwischen den Pulsen gekocht
    # und vor dem zweiten vorbei – was danach steigt, kommt vom Heizkörper.
    zwei = puls.copy()
    zwei[-80:-78] = True
    zwischen = np.zeros(n, bool)
    zwischen[-70:-40] = True
    lage = _lage(fuehler=warm, soll=soll, modell_puls=zwei, kochen=zwischen)
    assert "Überschwingen" in abbruch.pruefe(lage) and abbruch.ausnahme(lage) is None
    # nicht über der Schwelle: weder Rückschaltung noch Ausnahme
    knapp = _lage(fuehler=np.full(n, 17.4), soll=soll, modell_puls=puls, kochen=kochen)
    assert abbruch.pruefe(knapp) is None and abbruch.ausnahme(knapp) is None
    # die anderen Kriterien gelten auch beim Kochen
    immer = np.ones(n, bool)
    assert "unter Soll" in abbruch.pruefe(_lage(fuehler=np.full(n, 16.0), soll=soll, kochen=immer))
    assert "Lebenszeichen" in abbruch.pruefe(_lage(fuehler=warm, soll=soll, modell_puls=puls,
                                                   kochen=kochen, fuehler_alter_min=185.0))
    assert abbruch.ausnahme(_lage(n=0)) is None


def test_dienst_gibt_die_kueche_beim_kochen_nicht_zurueck(monkeypatch, tmp_path) -> None:
    """Der Dienst lässt den Schalter an, wenn der Raum nach einem Puls nur durch das Kochen
    über Soll + 0,4 K steigt, und hält das einmal im Protokoll fest."""
    import dataclasses

    d = _daten(20.0)
    f = d.fuehler.copy()
    f[-12:], f[-5:] = 20.4, 20.6
    kochen = np.zeros(len(f), bool)
    kochen[-12:] = True
    puls = [(d.index[-16], 80)]
    jetzt = d.index[-1] + pd.Timedelta(seconds=10)
    # ohne die Markierung „Kochen“: Überschwingen nach eigenem Heizen, der Raum geht zurück
    ohne = dataclasses.replace(d, fuehler=f, df=d.df.assign(fuehler_korr=f))
    n, ha, s, protokoll = _dienst(monkeypatch, tmp_path, ohne, "on")
    zustand = {"WZ": dienst.RaumZustand(steuert_seit=d.index[0], pulse=list(puls))}
    dienst.runde(None, ha, s, n, zustand, jetzt, lambda t: None, daten_holen=False)
    assert s.aufrufe[0][:2] == ("zurueck", "WZ") and "Überschwingen" in s.aufrufe[0][2]
    # mit der Markierung: keine Rückschaltung, ein Eintrag „ausnahme“ – auch nach mehreren Runden
    mit = dataclasses.replace(d, fuehler=f, df=d.df.assign(fuehler_korr=f, kochen=kochen))
    n, ha, s, protokoll = _dienst(monkeypatch, tmp_path, mit, "on")
    zustand = {"WZ": dienst.RaumZustand(steuert_seit=d.index[0], pulse=list(puls))}
    for i in range(3):
        dienst.runde(None, ha, s, n, zustand, jetzt + pd.Timedelta(minutes=i), lambda t: None,
                     daten_holen=False)
    assert not [a for a in s.aufrufe if a[0] in ("zurueck", "hinweis", "puls")]
    eintraege = [p for p in protokoll if p[1] == "ausnahme"]
    assert len(eintraege) == 1 and eintraege[0][2] is True
    assert eintraege[0][3]["grund"].startswith("Überschwingen nicht gewertet")
    assert zustand["WZ"].ausnahme is True
    # der Schalter geht aus und später wieder an: Ein neuer Vorfall wird wieder notiert
    ha.zustaende[n.schalter["WZ"]]["state"] = "off"
    dienst.runde(None, ha, s, n, zustand, jetzt + pd.Timedelta(minutes=3), lambda t: None,
                 daten_holen=False)
    assert zustand["WZ"].ausnahme is False
    ha.zustaende[n.schalter["WZ"]]["state"] = "on"
    dienst.runde(None, ha, s, n, zustand, jetzt + pd.Timedelta(minutes=3, seconds=30),
                 lambda t: None, daten_holen=False)
    assert len([p for p in protokoll if p[1] == "ausnahme"]) == 2
    assert not [a for a in s.aufrufe if a[0] == "zurueck"]


def test_hinweis_steigt_ohne_puls_ventil_pruefen() -> None:
    """Ohne eigenen Puls über Soll + 0,6 K gestiegen: Hinweis „Ventil prüfen“ (z. B. undicht
    nach einer Kalibrierung) – kein Grund für eine Rückschaltung. Fremdwärme, Lüften, Kochen
    und ein gesenktes Soll lösen nicht aus."""
    n = 300
    zu = np.zeros(n, bool)
    steigt = np.full(n, 20.0)
    steigt[-60:], steigt[-30:] = 20.4, 20.8  # in 60 min um 0,8 K, ohne Heizen
    text_ = abbruch.hinweis(_lage(fuehler=steigt, heizt=zu))
    assert text_.startswith(abbruch.STEIGT) and "20,8 °C bei Soll 20,0 °C" in text_
    assert "+0,8 K in 90 min" in text_
    assert abbruch.pruefe(_lage(fuehler=steigt, heizt=zu)) is None  # das Modell steuert weiter
    assert abbruch.hinweis(_lage(fuehler=steigt)) is None  # ohne Angabe zum Heizen: nichts
    # nur 0,6 K über dem Soll (Fremdwärme im Arbeitszimmer): noch nicht
    wenig = np.full(n, 20.0)
    wenig[-60:], wenig[-30:] = 20.4, 20.6
    assert abbruch.hinweis(_lage(fuehler=wenig, heizt=zu)) is None
    # warm, aber nicht gestiegen (z. B. Soll in der Nacht gesenkt, Raum kühlt langsam ab)
    soll = np.full(n, 20.0)
    soll[-200:] = 17.0
    assert abbruch.hinweis(_lage(fuehler=np.full(n, 19.8), soll=soll, heizt=zu)) is None
    # Soll erst vor 30 min gesenkt: Maßstab ist das höchste Soll der letzten 90 min
    soll_spaet = np.full(n, 21.0)
    soll_spaet[-30:] = 17.0
    assert abbruch.hinweis(_lage(fuehler=steigt, soll=soll_spaet, heizt=zu)) is None
    # gelüftet (Erholung danach) oder gekocht in den letzten zwei Stunden
    marke = zu.copy()
    marke[-110:-100] = True
    assert abbruch.hinweis(_lage(fuehler=steigt, heizt=zu, lueften=marke)) is None
    assert abbruch.hinweis(_lage(fuehler=steigt, heizt=zu, kochen=marke)) is None
    # in den letzten 90 min war das Ventil offen oder lief ein eigener Puls
    offen = zu.copy()
    offen[-80:-78] = True
    assert abbruch.hinweis(_lage(fuehler=steigt, heizt=offen)) is None
    assert abbruch.hinweis(_lage(fuehler=steigt, heizt=zu, modell_puls=offen)) is None
    assert "Überschwingen" in abbruch.pruefe(_lage(fuehler=steigt, heizt=offen,
                                                   modell_puls=offen))
    # das Modell steuert erst seit einer Stunde: davor kann der Blueprint geheizt haben
    seit = np.ones(n, bool)
    seit[:-60] = False
    assert abbruch.hinweis(_lage(fuehler=steigt, heizt=zu, gesteuert=seit)) is None
    assert abbruch.hinweis(_lage(n=0)) is None


def test_dienst_schreibt_den_hinweis_ohne_rueckschaltung(monkeypatch, tmp_path) -> None:
    """Steigt der Raum ohne eigenes Heizen, schreibt der Dienst den Hinweis in den Helfer,
    lässt den Schalter an und meldet sich frühestens nach sechs Stunden wieder."""
    import dataclasses

    d = _daten(20.0)
    f = d.fuehler.copy()
    f[-60:], f[-30:] = 20.4, 20.8
    d = dataclasses.replace(d, fuehler=f, df=d.df.assign(fuehler_korr=f))
    n, ha, s, protokoll = _dienst(monkeypatch, tmp_path, d, "on")
    jetzt = d.index[-1] + pd.Timedelta(seconds=10)
    zustand = {"WZ": dienst.RaumZustand(steuert_seit=d.index[0])}
    dienst.runde(None, ha, s, n, zustand, jetzt, lambda t: None, daten_holen=False)
    hinweise = [a for a in s.aufrufe if a[0] == "hinweis"]
    assert len(hinweise) == 1 and not [a for a in s.aufrufe if a[0] == "zurueck"]
    # Home Assistant erkennt den Hinweis am Anfang des Textes und schickt nur dann den Push
    assert hinweise[0][2].startswith("Steigt ohne Puls – Ventil prüfen: 20,8 °C")
    assert hinweise[0][2].endswith(f"– Modell steuert weiter ({jetzt:%d.%m. %H:%M})")
    assert len(hinweise[0][2]) <= dienst.HINWEIS_LAENGE
    assert "Motorspannung" in hinweise[0][2] and "Kalibrierung" in hinweise[0][2]
    assert [p[1] for p in protokoll if p[1] in ("hinweis", "zurueck")] == ["hinweis"]
    # in den nächsten sechs Stunden kein zweiter Hinweis, danach wieder einer
    dienst.runde(None, ha, s, n, zustand, jetzt + pd.Timedelta(minutes=1), lambda t: None,
                 daten_holen=False)
    assert len([a for a in s.aufrufe if a[0] == "hinweis"]) == 1
    zustand["WZ"].hinweis_zeit = jetzt - pd.Timedelta(minutes=abbruch.HINWEIS_ABSTAND_MIN)
    dienst.runde(None, ha, s, n, zustand, jetzt + pd.Timedelta(minutes=2), lambda t: None,
                 daten_holen=False)
    assert len([a for a in s.aufrufe if a[0] == "hinweis"]) == 2


def test_hinweis_text_beginnt_mit_steigt_ohne_puls() -> None:
    """Vertrag mit Home Assistant: Der Text im Helfer beginnt mit „Steigt ohne Puls“ – nur
    dann kommt der Push ohne Rückschaltung. Eine Rückschaltung beginnt nie so."""
    assert abbruch.HINWEIS_ANFANG == "Steigt ohne Puls"
    assert abbruch.STEIGT.startswith(abbruch.HINWEIS_ANFANG)
    jetzt = pd.Timestamp("2030-01-07 18:40", tz="Europe/Berlin")
    kurz = dienst.hinweis_text(abbruch.STEIGT + ": 17,8 °C bei Soll 17,0 °C", jetzt)
    assert kurz == ("Steigt ohne Puls – Ventil prüfen: 17,8 °C bei Soll 17,0 °C – Modell "
                    "steuert weiter (07.01. 18:40)")
    lang = dienst.hinweis_text(abbruch.STEIGT + ": " + "x" * 400, jetzt)
    assert len(lang) == dienst.HINWEIS_LAENGE and lang.startswith(abbruch.HINWEIS_ANFANG)
    assert lang.endswith("(07.01. 18:40)")  # die Uhrzeit bleibt: Der Helfer ändert sich immer
    spaeter = dienst.hinweis_text(abbruch.STEIGT + ": " + "x" * 400,
                                  jetzt + pd.Timedelta(hours=6))
    assert spaeter != lang


def test_ventil_hinweis_nennt_motorspannung_und_letzte_kalibrierung() -> None:
    import dataclasses

    d = _daten()
    abschnitt = np.zeros(len(d.u), dtype=np.int64)
    abschnitt[700:] = 1  # eine Kalibrierung um 17:40
    d = dataclasses.replace(d, abschnitt=abschnitt)
    text_ = dienst.ventil_hinweis(
        {"motor_mv": 1432.0, "motor_gemeldet": "2030-01-07T16:41:10+00:00"}, d)
    assert text_ == ("Motorspannung zuletzt 1432 mV (gemeldet 07.01. 17:41), "
                     "letzte Kalibrierung 07.01. 17:40")
    ohne = dienst.ventil_hinweis({"motor_mv": float("nan"), "motor_gemeldet": None}, _daten())
    assert ohne == "Motorspannung unbekannt, keine Kalibrierung im Datenbestand"


def test_abbruch_bei_zwei_stunden_zu_kalt_mit_ausnahmen() -> None:
    kalt = np.full(300, 20.0)
    kalt[-125:] = 19.5
    assert "unter Soll" in abbruch.pruefe(_lage(fuehler=kalt))
    kurz = np.full(300, 20.0)
    kurz[-110:] = 19.5
    assert abbruch.pruefe(_lage(fuehler=kurz)) is None
    # die Zeit vor der Übernahme zählt nicht
    seit = np.zeros(300, bool)
    seit[-100:] = True
    assert abbruch.pruefe(_lage(fuehler=kalt, gesteuert=seit)) is None
    # Lüften (und 30 min danach) sowie die Nachtpause zählen nicht mit
    lueften = np.zeros(300, bool)
    lueften[-125:-100] = True
    assert abbruch.pruefe(_lage(fuehler=kalt, lueften=lueften)) is None
    pause = np.zeros(300, bool)
    pause[-60:] = True
    assert abbruch.pruefe(_lage(fuehler=kalt, pause=pause)) is None
    # Aufheizphase nach einem Soll-Sprung: bis zum ersten Erreichen, höchstens 90 min
    soll = np.full(300, 18.0)
    soll[-125:] = 20.0
    sprung = np.full(300, 18.0)
    assert abbruch.pruefe(_lage(fuehler=sprung, soll=soll)) is None  # 125 − 90 = 35 min
    soll[-215:] = 20.0
    assert "unter Soll" in abbruch.pruefe(_lage(fuehler=sprung, soll=soll))  # 215 − 90 = 125


def test_abbruch_bei_stummem_fuehler() -> None:
    assert "Lebenszeichen" in abbruch.pruefe(_lage(fuehler_alter_min=185.0))
    # eine Stunde ohne Meldung ist bei ruhiger Temperatur normal (Fühler meldet bei Änderung)
    assert abbruch.pruefe(_lage(fuehler_alter_min=75.0)) is None
    assert abbruch.pruefe(_lage(fuehler_alter_min=170.0)) is None
    assert abbruch.pruefe(_lage(n=0)) is None


# ---------------------------------------------------------------- Dienst


class _Ha:
    def __init__(self, zustaende: dict) -> None:
        self.zustaende = zustaende

    def get(self, pfad: str):
        assert pfad == "/api/states"
        return [{"entity_id": e, **z} for e, z in self.zustaende.items()]


class _Schreiber:
    def __init__(self) -> None:
        self.aufrufe: list[tuple] = []

    def lebenszeichen(self) -> None:
        self.aufrufe.append(("lebenszeichen",))

    def puls(self, k, oeffnung, dauer_s) -> None:
        self.aufrufe.append(("puls", k, oeffnung, dauer_s))

    def zurueck(self, k, grund) -> None:
        self.aufrufe.append(("zurueck", k, grund))

    def hinweis(self, k, text_) -> None:
        self.aufrufe.append(("hinweis", k, text_))


def _dienst(monkeypatch, tmp_path, d: RaumDaten, schalter: str):
    n = _namen(tmp_path)
    protokoll: list[tuple] = []
    monkeypatch.setattr(dienst, "lade_raumdaten", lambda k, eng=None: d)
    monkeypatch.setattr(dienst, "aktives_modell", lambda eng, k: (_modell(), C, 7))
    monkeypatch.setattr(dienst, "protokolliere",
                        lambda eng, raum, art, steuert, daten: protokoll.append(
                            (raum, art, steuert, daten)))
    monkeypatch.setattr(dienst, "RAEUME", {"WZ": "wohnzimmer"})
    monkeypatch.setattr(dienst, "takt_datei", lambda: tmp_path / "letzter_takt.json")
    zustaende = {n.schalter["WZ"]: {"state": schalter}, n.puls["WZ"]: {"state": "off"},
                 n.soll["WZ"]: {"state": "20.0"}}
    return n, _Ha(zustaende), _Schreiber(), protokoll


def test_dienst_loest_den_puls_nur_bei_eingeschaltetem_schalter_aus(monkeypatch, tmp_path) -> None:
    d = _daten(19.0)
    jetzt = d.index[-1] + pd.Timedelta(seconds=10)
    # Schalter aus: planen und protokollieren, aber kein Skript
    n, ha, s, protokoll = _dienst(monkeypatch, tmp_path, d, "off")
    zustand: dict = {}
    erg = dienst.runde(None, ha, s, n, zustand, jetzt, lambda t: None, daten_holen=False)
    assert erg["WZ"].art == "puls" and s.aufrufe == [("lebenszeichen",)]  # am Ende der Runde
    assert protokoll[-1][1:3] == ("puls", False) and protokoll[-1][3]["modell_id"] == 7
    # Schalter an: genau ein Aufruf des Puls-Skripts, danach Sperre bis zur Spitze
    n, ha, s, protokoll = _dienst(monkeypatch, tmp_path, d, "on")
    zustand = {}
    erg = dienst.runde(None, ha, s, n, zustand, jetzt, lambda t: None, daten_holen=False)
    e = erg["WZ"]
    assert s.aufrufe == [("puls", "WZ", e.oeffnung, e.dauer_s), ("lebenszeichen",)]
    assert zustand["WZ"].gesperrt_bis == jetzt + pd.Timedelta(minutes=e.spitze_min)
    assert zustand["WZ"].pulse == [(jetzt, e.dauer_s)]
    erg = dienst.runde(None, ha, s, n, zustand, jetzt + pd.Timedelta(minutes=1),
                       lambda t: None, daten_holen=False)
    assert erg["WZ"] is None and len([a for a in s.aufrufe if a[0] == "puls"]) == 1
    assert any(p[1] == "kontrolle" for p in protokoll)  # der Puls wird nachverfolgt


def test_dienst_gibt_den_raum_bei_abbruch_zurueck(monkeypatch, tmp_path) -> None:
    import dataclasses

    d = _daten(19.0)
    df = d.df.assign(lebenszeichen_alter_min=200.0)
    d = dataclasses.replace(d, df=df)
    n, ha, s, protokoll = _dienst(monkeypatch, tmp_path, d, "on")
    jetzt = d.index[-1] + pd.Timedelta(seconds=10)
    erg = dienst.runde(None, ha, s, n, {}, jetzt, lambda t: None, daten_holen=False)
    assert erg["WZ"] is None and s.aufrufe[0][:2] == ("zurueck", "WZ")
    assert "Lebenszeichen" in s.aufrufe[0][2] and protokoll[-1][1] == "zurueck"
    # veraltete Daten: nicht planen; nach 20 min ohne frische Daten zurückgeben
    n, ha, s, protokoll = _dienst(monkeypatch, tmp_path, _daten(19.0), "on")
    spaet = jetzt + pd.Timedelta(minutes=30)
    erg = dienst.runde(None, ha, s, n, {}, spaet, lambda t: None, daten_holen=False)
    assert erg["WZ"] is None and s.aufrufe[0][:2] == ("zurueck", "WZ")
    assert "keine frischen Daten" in s.aufrufe[0][2]


def test_dienst_ohne_namen_schreibt_nichts(monkeypatch, tmp_path) -> None:
    d = _daten(19.0)
    _n, ha, _s, protokoll = _dienst(monkeypatch, tmp_path, d, "on")
    ha.zustaende["climate.thermostat_wohnzimmer"] = {
        "state": "heat", "attributes": {"temperature": 20.0, "hvac_action": "idle"}}
    erg = dienst.runde(None, ha, None, None, {}, d.index[-1] + pd.Timedelta(seconds=10),
                       lambda t: None, daten_holen=False)
    assert erg["WZ"].art == "puls" and protokoll[-1][2] is False
    assert dienst.soll_wert(ha.zustaende, "WZ", None) == 20.0
    ha.zustaende["climate.thermostat_wohnzimmer"]["state"] = "off"
    assert np.isnan(dienst.soll_wert(ha.zustaende, "WZ", None))


# ---------------------------------------------------------------- Probe im geschlossenen Kreis


def test_probe_haelt_den_raum_unter_der_oberen_grenze() -> None:
    d = _daten(19.0, n=1500)
    von = d.index[0] + pd.Timedelta(hours=24)
    erg = probe.probe_raum(d, _modell(), C, von, d.index[-1])
    assert erg["pulse"], "der Planer heizt, wenn der Raum unter dem Ziel liegt"
    assert all(20 <= p["oeffnung"] <= 100 and p["dauer_s"] >= 40 for p in erg["pulse"])
    k = erg["modell"]
    assert k["heizphasen"] == len(erg["pulse"]) and k["ueber_max"] <= 0.2 + 1e-9
    assert erg["heute"]["heizphasen"] == 0 and 0 < erg["tage"] < 1


def test_seite_regler_beschreibt_den_stand() -> None:
    pytest.importorskip("nicegui")
    from heizung_mpc.ui.regler_seite import raum_text

    ts = pd.Timestamp("2030-01-07 08:15", tz="Europe/Berlin")
    stand = {"letzter": {"ts": ts, "art": "plan", "steuert": True, "daten": {"grund": "am Ziel"}},
             "puls": {"ts": ts, "steuert": True, "daten": {
                 "oeffnung": 35, "dauer_s": 65, "temperatur": 19.62, "soll": 20.0,
                 "spitze": 19.88, "spitze_min": 14, "oben": 20.07}},
             "gemessen_max": 19.8,
             "zurueck": {"ts": ts, "daten": {"grund": "Test"}},
             "heute": {"pulse": 3, "probe": 0, "fehler": 0}}
    zeilen = raum_text(stand)
    assert zeilen[0].startswith("Es steuert: Modell.") and "am Ziel" in zeilen[0]
    assert "35 % für 65 s" in zeilen[1] and "Spitze 19,88 °C nach 14 min" in zeilen[1]
    assert "gemessen seither höchstens 19,8 °C" in zeilen[1]
    assert zeilen[2].endswith("Test") and zeilen[3].startswith("Heute: 3 Pulse gesendet")
    assert raum_text({"letzter": {"ts": ts, "art": "puls", "steuert": False, "daten": {}}})[
        0].startswith("Es steuert: Blueprint")


def test_motor_rueckmeldung_aus_dem_zustand() -> None:
    start = pd.Timestamp("2030-01-07 08:15:12", tz="Europe/Berlin")
    zustaende = {"sensor.thermostat_kuche_valve_motor_running_voltage": {
        "state": "1462", "last_updated": "2030-01-07T07:15:14+00:00"}}
    m = dienst._motor(zustaende, "kuche")
    assert m["motor_mv"] == 1462.0 and dienst.motor_bewegt(m["motor_gemeldet"], start) is True
    spaeter = start + pd.Timedelta(seconds=65)
    assert dienst.motor_bewegt(m["motor_gemeldet"], spaeter) is False  # seit dem Schließen nichts
    assert dienst.motor_bewegt(None, start) is None
    assert dienst._motor({}, "kuche")["motor_gemeldet"] is None


def test_planer_nutzt_alle_meldungen_auch_aus_ausgenommenen_zeiten() -> None:
    import dataclasses

    d = _daten(19.0)
    # die letzten Stunden sind für das Training ausgenommen (z. B. Kochen), der Fühler steigt
    f = d.fuehler.copy()
    f[-120:] = 20.4
    ok = d.fit_ok.copy()
    ok[-200:] = False
    y, sigma, richtung = messungen(pd.Series(f, index=d.index), pd.Series(ok, index=d.index), True)
    blind = dataclasses.replace(d, fuehler=f, y=y, sigma=sigma, richtung=richtung, fit_ok=ok,
                                df=d.df.assign(fuehler_korr=f, kochen=~ok))
    e = planer.plane(blind, _modell(), C, 20.0)
    # er sieht den warmen Raum und heizt nicht
    assert e.art == "warten" and e.grund == "Fühler meldet über Soll" and e.temperatur > 19.9


def test_protokoll_kennt_keine_nicht_zahlen() -> None:
    daten = {"kosten": float("nan"), "oben": float("inf"), "n": np.int64(3), "ok": np.bool_(True),
             "liste": [1.5, float("nan"), {"x": np.float64(2.0)}], "text": "ä"}
    fest = dienst.json_fest(daten)
    assert fest == {"kosten": None, "oben": None, "n": 3, "ok": True,
                    "liste": [1.5, None, {"x": 2.0}], "text": "ä"}
    assert "NaN" not in json.dumps(fest, allow_nan=False)


def test_abbruch_test_mit_testwert(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(dienst, "daten_ordner", lambda: tmp_path)
    assert dienst.testwert("KU") is None
    (tmp_path / dienst.TESTDATEI).write_text('{"raum": "WZ", "fuehler_alter_min": 200}',
                                             encoding="utf-8")
    assert dienst.testwert("KU") is None and (tmp_path / dienst.TESTDATEI).exists()
    d = _daten(20.0)
    n, ha, s, _protokoll = _dienst(monkeypatch, tmp_path, d, "on")
    jetzt = d.index[-1] + pd.Timedelta(seconds=10)
    dienst.runde(None, ha, s, n, {}, jetzt, lambda t: None, daten_holen=False)
    assert s.aufrufe[0][:2] == ("zurueck", "WZ") and "Testwert" in s.aufrufe[0][2]
    assert not (tmp_path / dienst.TESTDATEI).exists()  # gilt genau einmal


def test_schalter_an_aber_raum_nicht_steuerbar_geht_zurueck(monkeypatch, tmp_path) -> None:
    d = _daten(19.0)
    n, ha, s, protokoll = _dienst(monkeypatch, tmp_path, d, "on")

    def kaputt(eng, k):
        raise RuntimeError("kein Modell")

    monkeypatch.setattr(dienst, "aktives_modell", kaputt)
    zustand: dict = {}
    jetzt = d.index[-1] + pd.Timedelta(seconds=10)
    for minute in range(5):  # fünf Minuten lang nur Fehler: noch keine Rückschaltung
        dienst.runde(None, ha, s, n, zustand, jetzt + pd.Timedelta(minutes=minute),
                     lambda t: None, daten_holen=False)
    assert not [a for a in s.aufrufe if a[0] == "zurueck"]
    assert [a[0] for a in s.aufrufe] == ["lebenszeichen"] * 5  # der Dienst lebt
    dienst.runde(None, ha, s, n, zustand, jetzt + pd.Timedelta(minutes=6), lambda t: None,
                 daten_holen=False)
    zurueck = [a for a in s.aufrufe if a[0] == "zurueck"]
    assert len(zurueck) == 1 and "nicht steuern" in zurueck[0][2]
    assert protokoll[-1][1] == "zurueck"


def test_schalter_nicht_lesbar_geht_nach_fuenf_minuten_zurueck(monkeypatch, tmp_path) -> None:
    d = _daten(19.0)
    n, ha, s, _protokoll = _dienst(monkeypatch, tmp_path, d, "unavailable")
    zustand: dict = {}
    jetzt = d.index[-1] + pd.Timedelta(seconds=10)
    erg = dienst.runde(None, ha, s, n, zustand, jetzt, lambda t: None, daten_holen=False)
    assert erg["WZ"] is None and not [a for a in s.aufrufe if a[0] != "lebenszeichen"]
    dienst.runde(None, ha, s, n, zustand, jetzt + pd.Timedelta(minutes=6), lambda t: None,
                 daten_holen=False)
    zurueck = [a for a in s.aufrufe if a[0] == "zurueck"]
    assert len(zurueck) == 1 and "nicht lesbar" in zurueck[0][2]


def test_kein_lebenszeichen_wenn_die_runde_scheitert(monkeypatch, tmp_path) -> None:
    d = _daten(19.0)
    n, ha, s, _protokoll = _dienst(monkeypatch, tmp_path, d, "on")

    def kein_abruf(*args, **kwargs):
        raise RuntimeError("Home Assistant antwortet nicht")

    monkeypatch.setattr(dienst, "exportiere_db", kein_abruf)
    with pytest.raises(RuntimeError):
        dienst.runde(None, ha, s, n, {}, d.index[-1] + pd.Timedelta(seconds=10),
                     lambda t: None, daten_holen=True)
    assert s.aufrufe == []  # ohne Daten kein Lebenszeichen: Der Wächter übernimmt


def test_letzter_takt_wird_jede_runde_ueberschrieben(monkeypatch, tmp_path) -> None:
    d = _daten(20.4)  # Fühler über Soll: Der Grund bleibt gleich, das Protokoll schweigt
    n, ha, s, protokoll = _dienst(monkeypatch, tmp_path, d, "on")
    ha.zustaende[n.schalter["WZ"]]["last_changed"] = "2030-01-07T19:40:00+00:00"
    zustand: dict = {}
    jetzt = d.index[-1] + pd.Timedelta(seconds=10)
    for minute in range(3):
        dienst.runde(None, ha, s, n, zustand, jetzt + pd.Timedelta(minutes=minute),
                     lambda t: None, daten_holen=False)
    assert [p[1] for p in protokoll] == ["modell", "plan"]  # nur die Änderung
    stand = json.loads((tmp_path / "letzter_takt.json").read_text(encoding="utf-8"))
    takt = stand["raeume"]["WZ"]
    assert pd.Timestamp(stand["zeit"]) == jetzt + pd.Timedelta(minutes=2)  # jede Runde neu
    assert stand["lebenszeichen"] is True and takt["steuert"] is True and takt["schalter"] == "on"
    assert takt["art"] == "kein_puls" and takt["grund"] == "Fühler meldet über Soll"
    assert takt["soll"] == 20.0 and takt["schalter_seit"].startswith("2030-01-07T19:40")
    assert takt["hoechster"] >= takt["tiefster"] and takt["puls_laeuft"] is False
    assert takt["zaehler"] == {"kein_puls: Fühler meldet über Soll": 3}
    assert takt["zaehler_tag"] == "2030-01-07"
    # Schalter aus: in der nächsten Runde steht es im Takt, ohne Eintrag im Protokoll
    ha.zustaende[n.schalter["WZ"]]["state"] = "off"
    dienst.runde(None, ha, s, n, zustand, jetzt + pd.Timedelta(minutes=3), lambda t: None,
                 daten_holen=False)
    takt = json.loads((tmp_path / "letzter_takt.json").read_text(encoding="utf-8"))["raeume"]["WZ"]
    assert takt["steuert"] is False and takt["schalter"] == "off"
    # nach einem Neustart zählt der Dienst am selben Tag weiter, am nächsten Tag von vorn
    neu = {"WZ": dienst.RaumZustand()}
    dienst.lade_zaehler(neu, jetzt)
    assert neu["WZ"].zaehler == {"kein_puls: Fühler meldet über Soll": 4}
    morgen = {"WZ": dienst.RaumZustand()}
    dienst.lade_zaehler(morgen, jetzt + pd.Timedelta(days=1))
    assert morgen["WZ"].zaehler == {}


def test_takt_nach_puls_nennt_die_sperre_und_zaehlt_getrennt(monkeypatch, tmp_path) -> None:
    d = _daten(19.0)
    n, ha, s, _protokoll = _dienst(monkeypatch, tmp_path, d, "on")
    zustand: dict = {}
    jetzt = d.index[-1] + pd.Timedelta(seconds=10)
    e = dienst.runde(None, ha, s, n, zustand, jetzt, lambda t: None, daten_holen=False)["WZ"]
    dienst.runde(None, ha, s, n, zustand, jetzt + pd.Timedelta(minutes=1), lambda t: None,
                 daten_holen=False)
    takt = json.loads((tmp_path / "letzter_takt.json").read_text(encoding="utf-8"))["raeume"]["WZ"]
    assert takt["art"] == "warten" and takt["grund"].startswith("wartet auf die vorhergesagte")
    assert pd.Timestamp(takt["naechster_puls_ab"]) == jetzt + pd.Timedelta(minutes=e.spitze_min)
    assert pd.Timestamp(takt["letzter_puls"]) == jetzt
    assert takt["zaehler"] == {"puls": 1, "warten: wartet auf die Spitze": 1}
    assert dienst.grund_kurz("Puls in 10 min geplant (35 % für 60 s)") == "Puls geplant"


def test_seite_regler_zeigt_den_letzten_takt() -> None:
    pytest.importorskip("nicegui")
    from heizung_mpc.ui.regler_seite import raum_text, takt_text, zaehler_text

    jetzt = pd.Timestamp("2030-01-07 21:50:40", tz="Europe/Berlin")
    takt = {"zeit": "2030-01-07T21:50:10+01:00", "schalter": "on", "steuert": True,
            "schalter_seit": "2030-01-07T20:39:53+00:00", "puls_laeuft": False,
            "art": "kein_puls", "grund": "Fühler meldet über Soll", "soll": 17.0,
            "fuehler": 17.4, "temperatur": 17.36, "hoechster": 17.36, "tiefster": 16.9,
            "ventil": 0.0, "hvac_action": "idle",
            "naechster_puls_ab": "2030-01-07T21:50:10+01:00",
            "zaehler": {"kein_puls: Fühler meldet über Soll": 12, "warten: Puls läuft": 2,
                        "puls": 1},
            "zaehler_tag": "2030-01-07"}
    zeilen = takt_text(takt, {"lebenszeichen": True}, jetzt)
    assert zeilen[0] == ("Es steuert: Modell. Schalter in Home Assistant: an seit 07.01. 21:39, "
                         "vom Dienst gelesen um 21:50:10.")
    assert zeilen[1] == "Letzte Entscheidung 21:50:10: kein Puls – Fühler meldet über Soll."
    assert "Fühler 17,4 °C, Soll 17,0 °C" in zeilen[2] and "mindestens 16,90 °C" in zeilen[2]
    assert "kein Puls läuft; ein Puls ist ab sofort möglich" in zeilen[3]
    # der alte Protokoll-Eintrag bestimmt nicht mehr, wer steuert
    alt = {"ts": jetzt, "art": "plan", "steuert": False, "daten": {}}
    assert raum_text({"letzter": alt, "takt": takt}, jetzt)[0].startswith("Es steuert: Modell.")
    # ein alter Takt wird als Warnung gezeigt
    spaet = takt_text(takt, None, jetzt + pd.Timedelta(minutes=10))
    assert spaet[0].startswith("ACHTUNG") and "seit 10 min" in spaet[0]
    gesperrt = takt | {"naechster_puls_ab": "2030-01-07T22:10:10+01:00", "puls_laeuft": True}
    assert "Puls läuft gerade; nächster Puls frühestens 22:10:10" in takt_text(
        gesperrt, {"lebenszeichen": False}, jetzt)[3]
    assert takt_text(gesperrt, {"lebenszeichen": False}, jetzt)[-1].startswith("ACHTUNG")
    text = zaehler_text({"pulse": 1, "probe": 0, "fehler": 0, "zurueck": 2}, takt, jetzt)
    assert text.startswith("Heute: 1 Pulse gesendet, 0 Probe-Pulse (Blueprint steuert), "
                           "0 Fehler, 2 Rückschaltungen.")
    assert "12× Fühler meldet über Soll; 2× Puls läuft" in text
    assert "Takte ohne Puls" not in zaehler_text({}, takt, jetzt + pd.Timedelta(days=1))


def test_belegte_sperre_haelt_den_regler_nicht_auf(monkeypatch, tmp_path) -> None:
    from heizung_mpc import db

    d = _daten(19.0)
    n, ha, s, _protokoll = _dienst(monkeypatch, tmp_path, d, "on")
    wartezeiten = []

    def belegt(*args, warten=False, **kwargs):
        wartezeiten.append(warten)
        raise db.LaeuftSchon("Ein anderer Datenlauf läuft schon (Lauf 7, nachtraining).")

    monkeypatch.setattr(dienst, "exportiere_db", belegt)
    monkeypatch.setattr(dienst, "SPERRE_WARTEN_S", 3.0)
    meldungen: list[str] = []
    jetzt = d.index[-1] + pd.Timedelta(seconds=10)
    erg = dienst.runde(None, ha, s, n, {}, jetzt, meldungen.append, daten_holen=True)
    # geplant wird mit den vorhandenen Daten (1 min alt), das Lebenszeichen kommt
    assert erg["WZ"].art == "puls" and s.aufrufe[-1] == ("lebenszeichen",)
    assert 0 < wartezeiten[0] <= 3.0 and any("vorhandenen Daten" in m for m in meldungen)
    stand = json.loads((tmp_path / "letzter_takt.json").read_text(encoding="utf-8"))
    assert stand["daten_frisch"] is False and stand["lebenszeichen"] is True
    # bleibt die Sperre belegt, bis die Daten zu alt sind: nicht mehr planen, Raum zurückgeben
    zustand: dict = {}
    spaet = jetzt + pd.Timedelta(minutes=5)
    erg = dienst.runde(None, ha, s, n, zustand, spaet, meldungen.append, daten_holen=True)
    assert erg["WZ"] is None and zustand["WZ"].takt["grund"].startswith("Daten 5 min alt")
    assert not [a for a in s.aufrufe if a[0] == "zurueck"] and s.aufrufe[-1] == ("lebenszeichen",)
    dienst.runde(None, ha, s, n, zustand, jetzt + pd.Timedelta(minutes=7), meldungen.append,
                 daten_holen=True)
    zurueck = [a for a in s.aufrufe if a[0] == "zurueck"]
    assert len(zurueck) == 1 and "keine frischen Daten" in zurueck[0][2]


def test_modellwechsel_steht_im_protokoll(monkeypatch, tmp_path) -> None:
    d = _daten(20.4)
    n, ha, s, protokoll = _dienst(monkeypatch, tmp_path, d, "on")
    zustand: dict = {}
    jetzt = d.index[-1] + pd.Timedelta(seconds=10)
    meldungen: list[str] = []
    dienst.runde(None, ha, s, n, zustand, jetzt, meldungen.append, daten_holen=False)
    assert protokoll[0][1] == "modell" and protokoll[0][3] == {"alt": None, "neu": 7}
    monkeypatch.setattr(dienst, "aktives_modell", lambda eng, k: (_modell(), C, 9))
    dienst.runde(None, ha, s, n, zustand, jetzt + pd.Timedelta(minutes=1), meldungen.append,
                 daten_holen=False)
    wechsel = [p for p in protokoll if p[1] == "modell"]
    assert len(wechsel) == 2 and wechsel[1][2] is True and wechsel[1][3] == {"alt": 7, "neu": 9}
    assert any("#7 → #9" in m for m in meldungen)
    dienst.runde(None, ha, s, n, zustand, jetzt + pd.Timedelta(minutes=2), meldungen.append,
                 daten_holen=False)
    assert len([p for p in protokoll if p[1] == "modell"]) == 2  # kein Eintrag ohne Wechsel


@pytest.mark.db
def test_regler_mit_gehaltener_sperre_in_der_datenbank(monkeypatch, tmp_path, test_engine) -> None:
    """Hält ein anderer Lauf die Sperre „datenlauf“, wartet die Runde kurz, plant dann mit den
    vorhandenen Daten und drückt das Lebenszeichen; ein Nachtraining (eigene Sperre) hält den
    Abruf gar nicht auf."""
    from heizung_mpc import db

    d = _daten(19.0)
    n, ha, s, _protokoll = _dienst(monkeypatch, tmp_path, d, "on")
    geholt: list[str] = []

    def abruf(ha_, eng, warten=False, **kwargs):
        with db.lauf(eng, "export", warten=warten):
            geholt.append("export")

    def aufbereitung(eng, warten=False, **kwargs):
        with db.lauf(eng, "aufbereiten", warten=warten):
            geholt.append("aufbereiten")

    monkeypatch.setattr(dienst, "exportiere_db", abruf)
    monkeypatch.setattr(dienst, "bereite_auf", aufbereitung)
    monkeypatch.setattr(dienst, "SPERRE_WARTEN_S", 1.0)
    jetzt = d.index[-1] + pd.Timedelta(seconds=10)
    with db.lauf(test_engine, "nachtraining"):  # eigene Sperre: Der Abruf läuft
        erg = dienst.runde(test_engine, ha, s, n, {}, jetzt, lambda t: None)
        assert geholt == ["export", "aufbereiten"] and erg["WZ"].art == "puls"
    geholt.clear()
    s.aufrufe.clear()
    with db.lauf(test_engine, "import"):  # hält „datenlauf“
        erg = dienst.runde(test_engine, ha, s, n, {}, jetzt, lambda t: None)
    assert geholt == [] and erg["WZ"].art == "puls" and s.aufrufe[-1] == ("lebenszeichen",)
    stand = json.loads((tmp_path / "letzter_takt.json").read_text(encoding="utf-8"))
    assert stand["daten_frisch"] is False


@pytest.mark.db
def test_sperre_nach_einem_puls_uebersteht_den_neustart(monkeypatch, tmp_path, test_engine) -> None:
    """Der Dienst merkt sich die Sperre bis zur vorhergesagten Spitze nur im Speicher; nach
    einem Neustart liest er sie aus dem Protokoll – sonst käme sofort der nächste Puls."""
    jetzt = pd.Timestamp.now(tz="Europe/Berlin")
    with test_engine.begin() as c:
        c.execute(dienst.text("DELETE FROM regler_protokoll"))
    dienst.protokolliere(test_engine, "WZ", "puls", True,
                         {"dauer_s": 60, "spitze_min": 33, "soll": 17.0})
    dienst.protokolliere(test_engine, "SZ", "puls", False, {"dauer_s": 60, "spitze_min": 40})
    dienst.protokolliere(test_engine, "KU", "puls", True, {"dauer_s": 60, "spitze_min": 0})
    sperren = dienst.lade_sperren(test_engine, jetzt - pd.Timedelta(hours=6))
    assert set(sperren) == {"WZ", "KU"}  # der nur geplante Puls (Probe) sperrt nicht
    assert pd.Timedelta(minutes=32) < sperren["WZ"][0] - jetzt < pd.Timedelta(minutes=34)
    assert pd.Timedelta(0) < sperren["KU"][0] - jetzt < pd.Timedelta(minutes=2)
    assert sperren["WZ"][1] == 17.0 and sperren["KU"][1] is None
    assert dienst.lade_sperren(test_engine, jetzt + pd.Timedelta(hours=1)) == {}
    # der Dienst startet neu: Der Raum bleibt gesperrt, es kommt kein zweiter Puls
    d = _daten(19.0)
    n, ha, s, _protokoll = _dienst(monkeypatch, tmp_path, d, "on")
    meldungen: list[str] = []
    gesehen: dict = {}

    def eine_runde(eng, ha_, schreiber, namen, zustand, zeit, ausgabe, **kw):
        gesehen.update({k: z.gesperrt_bis for k, z in zustand.items()})
        return {}

    monkeypatch.setattr(dienst, "runde", eine_runde)
    dienst.lauf(test_engine, ha, s, n, meldungen.append, runden=1)
    assert gesehen["WZ"] is not None and gesehen["WZ"] > jetzt + pd.Timedelta(minutes=30)
    assert any("gesperrt bis" in m for m in meldungen)


def test_hoeheres_soll_hebt_die_sperre_nach_einem_puls_auf(monkeypatch, tmp_path) -> None:
    d = _daten(19.0)
    n, ha, s, _protokoll = _dienst(monkeypatch, tmp_path, d, "on")
    zustand: dict = {}
    jetzt = d.index[-1] + pd.Timedelta(seconds=10)
    pulse = lambda: [a for a in s.aufrufe if a[0] == "puls"]
    meldungen: list[str] = []
    runde = lambda minute: dienst.runde(None, ha, s, n, zustand,
                                        jetzt + pd.Timedelta(minutes=minute), meldungen.append,
                                        daten_holen=False)
    runde(0)
    assert len(pulse()) == 1 and zustand["WZ"].soll_bei_puls == 20.0
    runde(1)
    assert len(pulse()) == 1  # gesperrt bis zur vorhergesagten Spitze
    # ein niedrigeres oder kaum höheres Soll hebt die Sperre nicht auf
    ha.zustaende[n.soll["WZ"]]["state"] = "20.2"
    runde(2)
    assert len(pulse()) == 1 and zustand["WZ"].gesperrt_bis is not None
    # ein höheres Soll ist ein neuer Auftrag: sofort neu planen
    ha.zustaende[n.soll["WZ"]]["state"] = "21.0"
    runde(3)
    assert len(pulse()) == 2 and zustand["WZ"].soll_bei_puls == 21.0
    assert any("Sperre" in m and "aufgehoben" in m for m in meldungen)
    # läuft gerade ein Puls, wird trotzdem nicht nachgestellt
    ha.zustaende[n.soll["WZ"]]["state"] = "22.0"
    ha.zustaende[n.puls["WZ"]]["state"] = "on"
    runde(4)
    assert len(pulse()) == 2


def _warmer_heizkoerper(tage: int = 0) -> tuple[RaumDaten, Modell]:
    """Raum nach einem langen Aufheizen, das 12 min vor dem Ende der Daten endete: Der
    Heizkörper des Modells ist noch warm. Die Fühlerwerte stammen vom Modell selbst. `tage`:
    Daten um so viele Tage verschoben (der Arm des Versuchs hängt am Tag des Jahres)."""
    import dataclasses

    from heizung_mpc.modell import diagnose as dg

    d = _daten(18.0)
    u = np.zeros(len(d.u))
    u[860:888] = 0.8
    df = d.df.assign(ventil=100.0 * u, heizt=pd.array(u > 0, dtype="boolean"))
    d = dataclasses.replace(d, u=u, df=df)
    m = _modell()
    ruhig = Modell(m.struktur, m.werte | {"q_h": 0.0, "q_a": 0.0, "q_w": 0.0})
    d = dg.simulierte_daten(d, ruhig, 0)
    if tage:
        idx = d.index + pd.Timedelta(days=tage)
        d = dataclasses.replace(d, index=idx, df=d.df.set_axis(idx))
    return d, m


def test_versuch_auf_warmem_heizkoerper_plant_an_geraden_tagen_mit_voller_oeffnung() -> None:
    """Versuch (PLAN.md): Ist der Heizkörper im Modell noch warm, plant der Regler an geraden
    Tagen des Jahres nur mit 100 %, an ungeraden wie sonst. Ausgeschaltet ändert sich nichts."""
    import dataclasses

    an = planer.Vorgaben(versuch_warm_k=5.0, versuch_bis="2030-01-31")
    ungerade, m = _warmer_heizkoerper()  # 07.01.: Tag 7
    gerade, _ = _warmer_heizkoerper(1)  # 08.01.: Tag 8
    soll = float(ungerade.fuehler[-1]) + 0.3
    zustand = m.lauf(ungerade, np.zeros(len(ungerade.u), bool), True)[0][2][-1]
    assert zustand[m.struktur.zustaende.index("h")] - zustand[m.struktur.luft] > 5.0
    jetzt = ungerade.index[-1]
    assert planer.versuchsarm("WZ", m, zustand, jetzt, an) == "teil"
    assert planer.versuchsarm("WZ", m, zustand, gerade.index[-1], an) == "voll"
    # kein Versuch: ausgeschaltet, anderer Raum, Heizkörper nicht warm, abgelaufen
    aus = dataclasses.replace(an, versuch_warm_k=0.0)
    assert planer.versuchsarm("WZ", m, zustand, jetzt, aus) == ""
    # Standard: eingeschaltet mit 8 K im Wohnzimmer, bis zum 21.12.2026 – danach wie sonst
    standard = planer.Vorgaben()
    assert standard.versuch_warm_k == 8.0 and standard.versuch_raeume == ("WZ",)
    assert standard.versuch_bis == "2026-12-21"
    assert planer.versuchsarm("WZ", m, zustand, jetzt, standard) == ""  # 2030: abgelaufen
    im_versuch = pd.Timestamp("2026-12-14 14:00", tz="Europe/Berlin")  # Tag 348, gerade
    assert planer.versuchsarm("WZ", m, zustand, im_versuch, standard) == "voll"
    assert planer.versuchsarm("WZ", m, zustand, im_versuch + pd.Timedelta(days=7), standard) == "teil"
    assert planer.versuchsarm("WZ", m, zustand, im_versuch + pd.Timedelta(days=8), standard) == ""
    assert planer.versuchsarm("SZ", m, zustand, jetzt, an) == ""
    assert planer.versuchsarm("WZ", m, zustand, jetzt, dataclasses.replace(an, versuch_warm_k=40.0)) == ""
    assert planer.versuchsarm("WZ", m, zustand, jetzt, dataclasses.replace(an, versuch_bis="2030-01-06")) == ""
    assert planer.versuchsarm("WZ", m, zustand, jetzt, dataclasses.replace(an, versuch_bis="2030-01-07")) == "teil"

    aus_u, aus_g = planer.plane(ungerade, m, C, soll, aus), planer.plane(gerade, m, C, soll, aus)
    teil, voll = planer.plane(ungerade, m, C, soll, an), planer.plane(gerade, m, C, soll, an)
    assert aus_u.art == aus_g.art == teil.art == voll.art == "puls"
    assert aus_u.versuch == aus_g.versuch == "" and teil.versuch == "teil" and voll.versuch == "voll"
    # ausgeschaltet hängt nichts am Tag; der Arm „teil“ plant genau wie ohne Versuch
    assert (aus_u.oeffnung, aus_u.dauer_s) == (aus_g.oeffnung, aus_g.dauer_s)
    assert (teil.oeffnung, teil.dauer_s, teil.spitze) == (aus_u.oeffnung, aus_u.dauer_s, aus_u.spitze)
    # der Arm „voll“: 100 %, kürzer, mit derselben vorhergesagten Spitze – trotz Öffnungskosten
    assert aus_u.oeffnung < 100 and voll.oeffnung == 100 and voll.dauer_s < teil.dauer_s
    assert voll.spitze == pytest.approx(teil.spitze, abs=0.1)
    assert all(k["oeffnung"] == 100 for k in voll.kandidaten)
    assert voll.als_dict()["versuch"] == "voll"
    # in einem anderen Raum bleibt es an beiden Tagen beim üblichen Plan
    sz = planer.plane(dataclasses.replace(gerade, kuerzel="SZ"), m, C, soll, an)
    assert sz.versuch == "" and (sz.oeffnung, sz.dauer_s) == (aus_g.oeffnung, aus_g.dauer_s)


# ---------------------------------------------------------------- Puls simulieren (Oberfläche)


def test_mit_puls_ersetzt_das_ventil_ab_dem_zeitpunkt() -> None:
    import dataclasses

    d, v, s = _daten(19.0), planer.Vorgaben(), 700
    u = d.u.copy()
    u[s - 5:s], u[s + 10:s + 20] = 0.8, 1.0  # ein Puls davor, einer danach (tatsächlich)
    echt = dataclasses.replace(d, u=u)
    dp = planer.mit_puls(echt, s, 0.5, 300, v)
    assert echt.u[s + 10] == 1.0 and echt.anteil is None  # das Original bleibt
    assert (dp.u[s - 5:s] == 0.8).all() and (dp.anteil[s - 5:s] == 1.0).all()
    # 300 s ab dem Minutenbeginn, mit Funklaufzeit: sechs Minuten berührt, 297,7 s offen
    assert (dp.u[s:s + 6] == 0.5).all() and dp.u[s + 6:].sum() == 0
    assert 60 * dp.anteil[s:].sum() == pytest.approx(300 + v.verzug_zu_s - v.verzug_auf_s)
    assert dp.anteil[s:s + 6].tolist() == pytest.approx(
        planer.puls_minuten(v, 0.0, 0, 300).tolist())
    # ohne Öffnung oder Dauer: ab dem Zeitpunkt kein Heizen; am Datenende wird abgeschnitten
    assert planer.mit_puls(echt, s, 0.0, 300, v).u[s:].sum() == 0
    assert planer.mit_puls(echt, s, 0.5, 0, v).u[s:].sum() == 0
    kurz = planer.mit_puls(echt, len(u) - 2, 0.5, 300, v)
    assert len(kurz.u) == len(u) and (kurz.u[-2:] == 0.5).all()


def test_puls_vorhersage_rechnet_wie_der_planer() -> None:
    from heizung_mpc import abfragen

    d, m, s = _daten(19.0), _modell(), 700
    h = np.arange(1, 61, dtype=np.int64)
    ohne = m.vorhersage(d, np.array([s], dtype=np.int64), True, h)[0][0]
    sim = abfragen.puls_vorhersage(d, m, C, s, 60, 50.0, 300.0)
    kurve = sim["verlauf"]["puls"].to_numpy()
    assert sim["verlauf"].index[0] == d.index[s + 1] and len(kurve) == 60
    assert kurve.max() > ohne.max() + 0.1  # der Puls wärmt den Raum
    assert sim["spitze"] == pytest.approx(kurve.max())
    assert sim["spitze_min"] == int(kurve.argmax()) + 1
    assert (sim["verlauf"]["puls_oben"] > sim["verlauf"]["puls"]).all()
    assert sim["ventil"].iloc[0] == 50.0 and int((sim["ventil"] > 0).sum()) == 6
    assert sim["totbereich"] == pytest.approx(12.0) and not sim["im_totbereich"]
    assert d.u.sum() == 0  # die Daten der Seite bleiben unverändert
    # mehr Öffnung oder mehr Dauer bringen mehr; im Totbereich fließt kein Wasser
    assert abfragen.puls_vorhersage(d, m, C, s, 60, 80.0, 300.0)["spitze"] > sim["spitze"]
    assert abfragen.puls_vorhersage(d, m, C, s, 60, 50.0, 600.0)["spitze"] > sim["spitze"]
    tot = abfragen.puls_vorhersage(d, m, C, s, 60, 10.0, 300.0)
    assert tot["im_totbereich"]
    assert tot["verlauf"]["puls"].to_numpy() == pytest.approx(ohne, abs=1e-9)
    # Der Puls, den der Planer zum Beginn dieser Minute auslösen würde: Mit den Messungen des
    # Reglers (alle Meldungen, gehaltener Wert) ist es Minute für Minute dieselbe Kurve.
    import dataclasses

    bisher = d.ausschnitt(d.index[0], d.index[s] + pd.Timedelta(minutes=1))
    e = planer.plane(bisher, m, C, soll=20.0, versatz_s=0.0)
    assert e.art == "puls"
    r = planer.mit_regel_messungen(bisher)
    wie_regler = dataclasses.replace(
        d, y=np.r_[r.y, d.y[s + 1:]], sigma=np.r_[r.sigma, d.sigma[s + 1:]],
        richtung=np.r_[r.richtung, d.richtung[s + 1:]], fit_ok=np.ones(len(d.u), dtype=bool))
    gleich = abfragen.puls_vorhersage(wie_regler, m, C, s, 60, float(e.oeffnung),
                                      float(e.dauer_s))
    assert gleich["verlauf"]["puls"].to_numpy() == pytest.approx(np.array(e.verlauf[:60]),
                                                                 abs=1e-9)
    # Die Seite schätzt den Zustand mit den Messungen des Modells: fast dieselbe Kurve
    seite = abfragen.puls_vorhersage(d, m, C, s, 60, float(e.oeffnung), float(e.dauer_s))
    assert seite["spitze"] == pytest.approx(e.spitze, abs=0.05)
    # über das Datenende hinaus (Blick in die Zukunft)
    ende = len(d.u) - 1
    zukunft = abfragen.puls_vorhersage(d.verlaengere(62), m, C, ende, 60, 50.0, 300.0)
    assert np.isfinite(zukunft["verlauf"]["puls"]).all() and zukunft["spitze"] > 19.1
    # Nachtpause der Hausheizung laut Modell: tagsüber (17:40) nicht, um 02:00 schon
    nacht = _daten(19.0, 1300)
    assert not sim["nachtpause"]
    assert abfragen.puls_vorhersage(nacht, m, C, 1200, 60, 50.0, 300.0)["nachtpause"]


def test_vorhersage_verlauf_mit_simuliertem_puls(monkeypatch) -> None:
    """Die Abfrage der Seite „Vorhersage“ (hier ohne Datenbank: Daten und Modell eingesetzt)."""
    from heizung_mpc import abfragen
    from heizung_mpc.bewertung import bewerten

    d, m = _daten(19.0), _modell()
    d.df["restwaerme"], d.df["nachheiz_faktor"] = 0.0, 0.5
    monkeypatch.setattr(abfragen, "_raumdaten", lambda eng, raum: d)
    monkeypatch.setattr(bewerten, "aktives_modell", lambda eng, k: (m, C, 1))
    ohne = abfragen.vorhersage_verlauf(None, "WZ", d.index[700])
    assert ohne["simulation"] is None and "puls" not in ohne["verlauf"].columns
    assert "puls" not in ohne["werte"][30]
    mit = abfragen.vorhersage_verlauf(None, "WZ", d.index[700], puls=(50.0, 300.0))
    sim, v = mit["simulation"], mit["verlauf"]
    assert sim["oeffnung"] == 50.0 and sim["dauer_s"] == 300.0 and "verlauf" not in sim
    # die Kurve ohne Simulation bleibt dieselbe, die mit Puls liegt darüber
    assert v["modell"].to_numpy() == pytest.approx(ohne["verlauf"]["modell"].to_numpy())
    assert v["puls"].max() > v["modell"].max() + 0.1 and len(v) == 60
    assert mit["werte"][30]["puls"] == pytest.approx(v["puls"].iloc[29])
    assert mit["werte"][60]["puls_intervall"] == pytest.approx(
        v["puls_oben"].iloc[59] - v["puls"].iloc[59])
    # am Datenende: Blick in die Zukunft, der Puls beginnt in der letzten Minute der Daten
    ende = abfragen.vorhersage_verlauf(None, "WZ", d.index[-1], puls=(50.0, 300.0))
    assert ende["verlauf"].index[-1] > ende["daten_ende"]
    assert np.isfinite(ende["verlauf"]["puls"]).all()
    assert ende["simulation"]["spitze"] > ende["verlauf"]["modell"].max() + 0.1
    assert len(d.u) == 900 and d.u.sum() == 0  # die zwischengespeicherten Daten bleiben


def test_vorhersage_figur_zeigt_den_simulierten_puls() -> None:
    pytest.importorskip("plotly")
    from heizung_mpc import abfragen
    from heizung_mpc.ui.abbildungen import vorhersage_figur

    d, m, s = _daten(19.0), _modell(), 700
    sim = abfragen.puls_vorhersage(d, m, C, s, 60, 50.0, 300.0)
    zeiten = sim["verlauf"].index
    verlauf = pd.DataFrame({"modell": 19.0, "unten": 18.8, "oben": 19.2, "blueprint": 19.0,
                            "bleibt": 19.0}, index=zeiten).join(sim.pop("verlauf"))
    erg = {"start": d.index[s], "daten_ende": d.index[-1], "verlauf": verlauf,
           "fenster": d.df.iloc[s - 120:s + 61], "simulation": sim}
    fig = vorhersage_figur(erg, "WZ")
    namen_mit = [t.name for t in fig.data]
    assert "Modell mit simuliertem Puls (50 % für 300 s)" in namen_mit
    assert "Ventil % (simuliert)" in namen_mit and "95-%-Intervall mit Puls" in namen_mit
    assert fig.layout.yaxis.range[1] >= verlauf["puls_oben"].max()
    ohne = vorhersage_figur(erg | {"simulation": None}, "WZ")
    assert not [t.name for t in ohne.data if "simul" in t.name or "mit Puls" in t.name]

    pytest.importorskip("nicegui")
    from heizung_mpc.ui.app import simulation_text

    zeilen = simulation_text(sim, d.index[s])
    assert len(zeilen) == 1 and zeilen[0].startswith("Simulierter Puls ab 17:40: 50 % für 300 s.")
    assert f"nach {sim['spitze_min']} min" in zeilen[0] and "°C" in zeilen[0]
    hinweise = simulation_text(sim | {"im_totbereich": True, "nachtpause": True,
                                      "steigt_am_ende": True}, d.index[s])
    assert len(hinweise) == 3 and "Totbereich des Ventils (laut Modell bis 12 %)" in hinweise[1]
    assert "Nachtpause" in hinweise[2] and "steigt dort noch" in hinweise[0]


# ---------------------------------------------------------------- Der Regler führt den Puls

MIT_ENDE = BEISPIEL + 'puls_ende = "input_datetime.beispiel_puls_ende_{raum}"\n'


def _namen_mit_ende(tmp_path) -> namen.Namen:
    datei = tmp_path / "regler_ende.toml"
    datei.write_text(MIT_ENDE, encoding="utf-8")
    return namen.lade(datei)


def _laufend(minuten: int, anstieg: float = 0.0, oeffnung: float = 0.6) -> RaumDaten:
    """Wie `_daten`, aber das Ventil ist seit `minuten` Minuten offen; mit `anstieg` hat der
    Fühler in der letzten Minute einen höheren Wert gemeldet."""
    import dataclasses

    d = _daten(19.0)
    d = planer.mit_puls(d, len(d.u) - minuten, oeffnung, 1800.0)
    if anstieg:
        fuehler = d.fuehler.copy()
        fuehler[-1] += anstieg
        df = d.df.assign(fuehler_korr=fuehler)
        y, sigma, richtung = messungen(df["fuehler_korr"], pd.Series(d.fit_ok, index=d.index),
                                       True)
        d = dataclasses.replace(d, fuehler=fuehler, df=df, y=y, sigma=sigma, richtung=richtung)
    return d


def test_namen_und_erlaubnis_fuer_das_pulsende(tmp_path) -> None:
    assert _namen(tmp_path).puls_ende is None  # der Helfer darf fehlen
    n = _namen_mit_ende(tmp_path)
    assert n.puls_ende["KU"] == "input_datetime.beispiel_puls_ende_kuche"
    assert len(n.lesend()) == 15  # sein Verlauf wird nicht mit abgerufen
    datei = tmp_path / "falsch.toml"
    datei.write_text(BEISPIEL + 'puls_ende = "input_number.ende_{raum}"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="puls_ende"):
        namen.lade(datei)
    datei.write_text(BEISPIEL + 'puls_ende = "input_datetime.ende"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Platzhalter"):
        namen.lade(datei)
    aufrufe = []

    def antworte(anfrage: httpx.Request) -> httpx.Response:
        aufrufe.append((anfrage.url.path, json.loads(anfrage.content)))
        return httpx.Response(200, json=[])

    klient = lambda: httpx.Client(base_url="http://ha.invalid",
                                  transport=httpx.MockTransport(antworte))
    s = Schreiber(n, klient())
    s.puls_ende("KU", 1_900_000_000.0, 480)
    assert aufrufe == [("/api/services/input_datetime/set_datetime", {
        "entity_id": "input_datetime.beispiel_puls_ende_kuche", "timestamp": 1_900_000_480.0})]
    for dauer in (2, 1801):  # nur 5 s bis 30 min nach dem Beginn
        with pytest.raises(NichtErlaubt):
            s.puls_ende("KU", 1_900_000_000.0, dauer)
    with pytest.raises(NichtErlaubt):  # ein anderer Helfer derselben Art
        s._rufe("input_datetime", "set_datetime", "input_datetime.etwas_anderes")
    ohne = Schreiber(_namen(tmp_path), klient())
    with pytest.raises(NichtErlaubt):  # ohne den Helfer in der Konfiguration gar nicht
        ohne.puls_ende("KU", 1_900_000_000.0, 480)
    assert len(aufrufe) == 1


def test_offen_ab_jetzt_legt_den_rest_des_pulses_auf_die_minuten() -> None:
    ohne = planer.Vorgaben(verzug_auf_s=0.0, verzug_zu_s=0.0)
    # vor 100 s geöffnet, jetzt 15 s in der letzten Datenminute, noch 60 s offen: die Minute
    # ist von Beginn an offen, die nächste noch 15 s
    assert planer.offen_ab_jetzt(ohne, 15.0, 100.0, 60.0).tolist() == pytest.approx([1.0, 0.25])
    # vor 5 s geöffnet und sofort schließen: nur diese 5 s
    assert planer.offen_ab_jetzt(ohne, 15.0, 5.0, 0.0).tolist() == pytest.approx([5 / 60])
    # das Schließen kommt etwas später an als befohlen
    v = planer.Vorgaben()
    assert 60 * planer.offen_ab_jetzt(v, 15.0, 100.0, 0.0).sum() == pytest.approx(
        15 + v.verzug_zu_s)


def test_fuehre_waehlt_die_restdauer_nach_dem_was_der_fuehler_zeigt() -> None:
    m = _modell()
    ruhig = planer.fuehre(_laufend(3), m, C, 20.0, 0.6, 130.0, versatz_s=10.0)
    assert 0 < ruhig.rest_s <= 1800 - 130 and ruhig.rest_s % 15 == 0
    assert ruhig.oben <= 20.3 + 1e-9 and ruhig.spitze > ruhig.spitze_sofort
    assert ruhig.spitze_min >= 1 and np.isfinite(ruhig.kosten)
    # der Fühler ist während des Pulses schon deutlich gestiegen: weniger Rest
    warm = planer.fuehre(_laufend(3, anstieg=0.6), m, C, 20.0, 0.6, 130.0, versatz_s=10.0)
    assert warm.rest_s < ruhig.rest_s and warm.temperatur > ruhig.temperatur
    # Soll schon erreicht: jetzt schließen
    assert planer.fuehre(_laufend(3), m, C, 19.0, 0.6, 130.0, versatz_s=10.0).rest_s == 0
    # die Obergrenze der Restdauer gilt
    kurz = planer.fuehre(_laufend(3), m, C, 23.0, 0.6, 130.0, versatz_s=10.0, max_rest_s=60.0)
    assert kurz.rest_s == 60
    # ohne Angabe: höchstens bis 30 min nach dem Öffnen
    lang = planer.fuehre(_laufend(3), m, C, 26.0, 0.6, 130.0, versatz_s=10.0)
    assert lang.rest_s <= 1800 - 130


class _SchreiberEnde(_Schreiber):
    def puls_ende(self, k, start_ts, dauer_s) -> None:
        self.aufrufe.append(("puls_ende", k, start_ts, dauer_s))


def _lauf(tmp_path, monkeypatch, dauer: float, d: RaumDaten, verlauf: list | None = None,
          uhr: float = 0.4):
    """Ein Puls mit 60 %, vor 130 s ausgelöst und für `dauer` Sekunden geplant."""
    n = _namen_mit_ende(tmp_path)
    protokoll: list[tuple] = []
    monkeypatch.setattr(dienst, "protokolliere",
                        lambda eng, raum, art, steuert, daten: protokoll.append(
                            (raum, art, daten)))
    jetzt = d.index[-1] + pd.Timedelta(seconds=10)
    start = jetzt - pd.Timedelta(seconds=130)
    z = dienst.RaumZustand(pulse=[(start, int(dauer))])
    z.kontrolle = {"start": start, "dauer_s": dauer, "plan_s": dauer, "oeffnung": 60,
                   "temperatur": 19.0, "verlauf": verlauf or [19.0] * 60, "start_ha": None}
    zustaende = {n.puls_ende["WZ"]: {"state": "x", "attributes": {
        "timestamp": start.timestamp() + uhr + dauer}}}
    return n, z, zustaende, _SchreiberEnde(), protokoll, jetzt, start


def test_dienst_kuerzt_den_laufenden_puls(monkeypatch, tmp_path) -> None:
    d, m = _laufend(3), _modell()
    n, z, zustaende, s, protokoll, jetzt, start = _lauf(tmp_path, monkeypatch, 1700.0, d)
    dienst._fuehre(None, "WZ", z, d, m, C, 20.0, zustaende, s, n, jetzt, lambda t: None)
    assert len(s.aufrufe) == 1 and s.aufrufe[0][:2] == ("puls_ende", "WZ")
    # gezählt wird ab dem Beginn nach der Uhr von Home Assistant (Ende im Helfer − Dauer)
    assert s.aufrufe[0][2] == pytest.approx(start.timestamp() + 0.4)
    neu = s.aufrufe[0][3]
    assert 130 < neu < 1700 - 30 and z.kontrolle["dauer_s"] == neu
    assert z.pulse == [(start, round(neu))] and z.gesperrt_bis > jetzt
    assert protokoll[-1][1] == "fuehren" and protokoll[-1][2]["art"] == "kuerzen"
    assert protokoll[-1][2]["alt_s"] == 1700.0 and protokoll[-1][2]["plan_s"] == 1700.0
    # nächste Runde, gleiche Lage: das Ende steht schon richtig, kein Hin und Her
    zustaende[n.puls_ende["WZ"]]["attributes"]["timestamp"] = start.timestamp() + 0.4 + neu
    dienst._fuehre(None, "WZ", z, d, m, C, 20.0, zustaende, s, n, jetzt, lambda t: None)
    assert len(s.aufrufe) == 1


def test_dienst_verlaengert_nur_nach_einer_steigenden_meldung(monkeypatch, tmp_path) -> None:
    m = _modell()
    d = _laufend(3)
    n, z, zustaende, s, protokoll, jetzt, _start = _lauf(tmp_path, monkeypatch, 150.0, d)
    dienst._fuehre(None, "WZ", z, d, m, C, 22.0, zustaende, s, n, jetzt, lambda t: None)
    assert s.aufrufe == [] and z.kontrolle["dauer_s"] == 150.0  # Fühler noch nicht gestiegen
    assert z.takt["fuehren"]["rest_s"] > 60  # gerechnet wurde, gesendet nicht
    d = _laufend(3, anstieg=0.2)
    n, z, zustaende, s, protokoll, jetzt, _start = _lauf(tmp_path, monkeypatch, 150.0, d)
    dienst._fuehre(None, "WZ", z, d, m, C, 22.0, zustaende, s, n, jetzt, lambda t: None)
    assert len(s.aufrufe) == 1 and s.aufrufe[0][3] > 150 + 30
    assert protokoll[-1][2]["art"] == "verlaengern" and protokoll[-1][2]["gestiegen"]
    assert dienst.gestiegen_seit(d, jetzt - pd.Timedelta(seconds=130))
    assert not dienst.gestiegen_seit(_laufend(3), jetzt - pd.Timedelta(seconds=130))


def test_dienst_schliesst_einen_puls_ohne_wirkung(monkeypatch, tmp_path) -> None:
    d, m = _laufend(3), _modell()
    erwartet = [19.0, 19.2, 19.5, 19.8] + [20.0] * 56  # die Vorhersage vom Pulsbeginn
    n, z, zustaende, s, protokoll, jetzt, start = _lauf(tmp_path, monkeypatch, 900.0, d, erwartet)
    meldungen = []
    dienst._fuehre(None, "WZ", z, d, m, C, 20.0, zustaende, s, n, jetzt, meldungen.append)
    assert s.aufrufe == [("puls_ende", "WZ", pytest.approx(start.timestamp() + 0.4),
                          pytest.approx(133.0))]
    assert protokoll[-1][2]["art"] == "ohne_wirkung" and "ohne Wirkung" in meldungen[0]
    assert z.gesperrt_bis == jetzt + pd.Timedelta(minutes=10)  # bald neu planen
    # ist der Fühler gestiegen, gilt das nicht
    d = _laufend(3, anstieg=0.2)
    n, z, zustaende, s, protokoll, jetzt, start = _lauf(tmp_path, monkeypatch, 900.0, d, erwartet)
    dienst._fuehre(None, "WZ", z, d, m, C, 20.0, zustaende, s, n, jetzt, lambda t: None)
    assert not protokoll or protokoll[-1][2]["art"] != "ohne_wirkung"


def test_dienst_stellt_nur_nach_was_er_sicher_kennt(monkeypatch, tmp_path) -> None:
    d, m = _laufend(3), _modell()
    still = lambda t: None
    # das Ende im Helfer passt nicht zu diesem Puls (z. B. Skript ohne den Helfer)
    n, z, zustaende, s, _p, jetzt, _start = _lauf(tmp_path, monkeypatch, 1700.0, d, uhr=400.0)
    dienst._fuehre(None, "WZ", z, d, m, C, 20.0, zustaende, s, n, jetzt, still)
    assert s.aufrufe == [] and z.kontrolle["start_ha"] is None
    # Helfer nicht lesbar
    n, z, zustaende, s, _p, jetzt, _start = _lauf(tmp_path, monkeypatch, 1700.0, d)
    dienst._fuehre(None, "WZ", z, d, m, C, 20.0, {}, s, n, jetzt, still)
    assert s.aufrufe == []
    # ohne den Helfer in der Konfiguration, ohne Soll, abgeschaltet
    dienst._fuehre(None, "WZ", z, d, m, C, 20.0, zustaende, s, _namen(tmp_path), jetzt, still)
    dienst._fuehre(None, "WZ", z, d, m, C, float("nan"), zustaende, s, n, jetzt, still)
    dienst._fuehre(None, "WZ", z, d, m, C, 20.0, zustaende, s, n, jetzt, still,
                   planer.Vorgaben(fuehren=False))
    assert s.aufrufe == []
    # gerade erst ausgelöst oder gleich zu Ende: nichts mehr ändern
    dienst._fuehre(None, "WZ", z, d, m, C, 20.0, zustaende, s, n,
                   jetzt - pd.Timedelta(seconds=100), still)
    n, z, zustaende, s, _p, jetzt, _start = _lauf(tmp_path, monkeypatch, 133.0, d)
    dienst._fuehre(None, "WZ", z, d, m, C, 20.0, zustaende, s, n, jetzt, still)
    assert s.aufrufe == []


def test_runde_ruft_das_nachstellen_nur_bei_laufendem_puls(monkeypatch, tmp_path) -> None:
    d = _daten(19.0)
    n, ha, _s, _protokoll = _dienst(monkeypatch, tmp_path, d, "on")
    n = _namen_mit_ende(tmp_path)
    s = _SchreiberEnde()
    jetzt = d.index[-1] + pd.Timedelta(seconds=10)
    zustand: dict = {}
    erg = dienst.runde(None, ha, s, n, zustand, jetzt, lambda t: None, daten_holen=False)
    e = erg["WZ"]
    lauf = zustand["WZ"].kontrolle
    assert lauf["oeffnung"] == e.oeffnung and lauf["plan_s"] == e.dauer_s
    assert lauf["verlauf"] == e.verlauf and lauf["start_ha"] is None
    gerufen = []
    monkeypatch.setattr(dienst, "_fuehre", lambda *a, **kw: gerufen.append(a[1]))
    spaeter = jetzt + pd.Timedelta(minutes=1)
    dienst.runde(None, ha, s, n, zustand, spaeter, lambda t: None, daten_holen=False)
    assert gerufen == []  # „Puls läuft“ ist aus: der Puls ist schon zu Ende
    ha.zustaende[n.puls["WZ"]] = {"state": "on"}
    dienst.runde(None, ha, s, n, zustand, spaeter, lambda t: None, daten_holen=False)
    assert gerufen == ["WZ"] and zustand["WZ"].takt["grund"] == "Puls läuft"

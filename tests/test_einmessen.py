"""Einmessen: Pulstabelle, Wartezeiten, Grenzen und Ablauf (synthetisch, neutrale Namen)."""

import json

import httpx
import pandas as pd
import pytest
from test_regler import BEISPIEL

from heizung_mpc.konfig import TZ
from heizung_mpc.regler import einmessen as em
from heizung_mpc.regler import namen
from heizung_mpc.regler.schreiben import Schreiber

TAG = pd.Timestamp("2030-01-08", tz=TZ)


def _t(uhr: str) -> pd.Timestamp:
    return TAG + pd.Timedelta(hours=int(uhr[:2]), minutes=int(uhr[3:]))


def _reihe(*punkte) -> pd.Series:
    return pd.Series([float(w) for _, w in punkte],
                     index=pd.DatetimeIndex([_t(u) for u, _ in punkte]), dtype=float)


def _lage(uhr: str, fuehler=(("00:00", 19.0),), feuchte=(("00:00", 45.0),),
          fenster=(("00:00", 0.0),), **anders) -> em.Lage:
    werte = {"schalter_an": True, "puls_laeuft": False, "modus": "heat", "gemeldet": _t(uhr)}
    return em.Lage(jetzt=_t(uhr), fuehler=_reihe(*fuehler), feuchte=_reihe(*feuchte),
                   fenster=_reihe(*fenster), **(werte | anders))


def _puls(nr: int, uhr: str, dauer: int = 240, **mehr) -> dict:
    s = em.TABELLE[nr]
    return {"nr": nr, "oeffnung": s.oeffnung, "dauer_s": dauer, "start": _t(uhr).isoformat(),
            "vorher": 19.0} | mehr


def _plane(pulse, lage, obergrenze=23.0) -> em.Plan:
    return em.plane(pulse, lage, TAG, "04:00", "21:30", obergrenze)


# Vorpuls und Maßpuls mit 0,8 K Hub: D = 240 s
ANFANG = [_puls(0, "04:00", spitze=19.4, hub=0.4), _puls(1, "05:10", spitze=19.8, hub=0.8)]


def test_beginnt_um_von_mit_dem_vorpuls_und_dann_dem_masspuls() -> None:
    assert _plane([], _lage("03:59")).art == "warten"
    p = _plane([], _lage("04:00"))
    assert (p.art, p.schritt.nr, p.schritt.oeffnung, p.dauer_s) == ("puls", 0, 100, 240)
    p = _plane([ANFANG[0]], _lage("05:10"))
    assert (p.art, p.schritt.nr, p.dauer_s) == ("puls", 1, 240)


def test_bezugsdauer_aus_dem_masspuls() -> None:
    assert em.bezugsdauer([ANFANG[0]]) is None  # der Vorpuls legt nichts fest
    assert em.bezugsdauer(ANFANG) == 240
    assert em.bezugsdauer([_puls(1, "05:10", hub=0.4)]) == 480
    assert em.bezugsdauer([_puls(1, "05:10", hub=4.0)]) == 90  # Grenzen
    assert em.bezugsdauer([_puls(1, "05:10", hub=0.2)]) == 600
    # ohne Wirkung: mit doppelter Dauer wiederholen, nach drei Versuchen mit der längsten weiter
    ohne = [_puls(0, "04:00"), _puls(1, "05:10", hub=0.0)]
    p = _plane(ohne, _lage("06:30"))
    assert (p.schritt.nr, p.dauer_s) == (1, 480)
    assert em.bezugsdauer([_puls(1, "05:10", hub=0.0)] * 3) == 600


def test_wartet_auf_das_abklingen_fruehestens_60_spaetestens_120_min() -> None:
    warm = (("00:00", 19.0), ("05:20", 19.8))
    kalt = (*warm, ("06:05", 19.6))
    assert "60 min" in _plane(ANFANG, _lage("06:10", kalt)).grund
    assert _plane(ANFANG, _lage("06:20", kalt)).art == "puls"
    assert "Stufe" in _plane(ANFANG, _lage("06:20", warm)).grund
    assert _plane(ANFANG, _lage("07:15", warm)).art == "puls"


def test_hindernisse_halten_den_puls_zurueck() -> None:
    frei = _lage("06:30")
    assert _plane(ANFANG, frei).schritt.nr == 2
    for anders, grund in (({"schalter_an": False}, "Schalter"), ({"puls_laeuft": True}, "läuft"),
                          ({"modus": "off"}, "heat"), ({"gemeldet": None}, "Raumfühler"),
                          ({"gemeldet": _t("03:00")}, "Raumfühler")):
        p = _plane(ANFANG, _lage("06:30", **anders))
        assert p.art == "warten" and grund in p.grund
    offen = (("00:00", 0.0), ("05:40", 1.0), ("05:50", 0.0))
    assert "Fenster" in _plane(ANFANG, _lage("06:19", fenster=offen)).grund
    assert _plane(ANFANG, _lage("06:30", fenster=offen)).art == "puls"
    luecke = (("00:00", 0.0), ("06:10", float("nan")))
    assert "Fensterkontakt" in _plane(ANFANG, _lage("06:30", fenster=luecke)).grund


def test_duschen_wird_an_der_feuchte_erkannt() -> None:
    feuchte = (("00:00", 45.0), ("06:10", 47.0), ("06:15", 58.0), ("06:40", 50.0))
    assert "Duschen" in _plane(ANFANG, _lage("06:30", feuchte=feuchte)).grund
    assert _plane(ANFANG, _lage("06:50", feuchte=feuchte)).art == "puls"
    langsam = tuple((f"0{h}:00", 45.0 + 2 * h) for h in range(7))
    assert not em.geduscht(_lage("06:30", feuchte=langsam))
    # ein verfälschter Maßpuls zählt nicht und wird wiederholt, andere werden nur markiert
    frueh = (("00:00", 45.0), ("05:30", 60.0))
    pulse = [dict(p) for p in ANFANG]
    em.werte_aus(pulse, _lage("05:40", feuchte=frueh))
    assert pulse[-1]["ungueltig"] == "geduscht" and em.bezugsdauer(pulse) is None
    pulse = [*ANFANG, _puls(2, "05:20")]
    em.werte_aus(pulse, _lage("05:40", feuchte=frueh))
    assert pulse[-1]["gestoert"] == "geduscht" and not pulse[-1].get("ungueltig")


def test_obergrenze_zieht_passende_pulse_vor_und_beendet_notfalls_den_puls() -> None:
    bis7 = [*ANFANG, *(_puls(n, "07:00") for n in (2, 3, 4, 5, 6))]
    # 22,2 °C: Nr. 7 (0,8 K) passt, Nr. 8 (2,0 K) nicht
    warm = (("00:00", 22.2),)
    assert _plane(bis7, _lage("10:00", warm)).schritt.nr == 7
    bis8 = [*bis7, _puls(7, "08:30")]
    p = _plane(bis8, _lage("11:00", warm))
    assert p.art == "warten" and "zu warm" in p.grund
    assert _plane(bis8, _lage("11:00", (("00:00", 21.0),))).dauer_s == 600  # 2,5 · D
    # Vor dem Maßpuls gilt die vorsichtige Annahme
    assert _plane([], _lage("04:00", (("00:00", 21.6),))).art == "warten"
    im_puls = _lage("06:21", (("00:00", 22.8), ("06:20", 23.0)), puls_laeuft=True)
    assert _plane(ANFANG, im_puls).art == "zurueck"
    assert _plane(ANFANG, _lage("06:21", (("00:00", 22.8),), puls_laeuft=True)).art == "warten"


def test_pruefpulse_zuletzt_ab_18_uhr_zuerst_und_folgepuls_nach_15_min() -> None:
    alle = [*ANFANG, *(_puls(n, "07:00") for n in range(2, 9))]
    assert _plane(alle, _lage("12:00")).schritt.nr == 9
    assert _plane(ANFANG, _lage("17:59")).schritt.nr == 2
    assert _plane(ANFANG, _lage("18:00")).schritt.nr == 9
    zehn = [*alle, _puls(9, "12:00"), _puls(10, "14:00")]
    assert "Folgepuls" in _plane(zehn, _lage("14:10")).grund
    p = _plane(zehn, _lage("14:19"))
    assert (p.art, p.schritt.nr, p.dauer_s) == ("puls", 11, 240)
    # zu spät (z. B. nach dem Lüften): Der Folgepuls entfällt
    assert _plane(zehn, _lage("16:30")).art == "fertig"
    elf = [*zehn, _puls(11, "14:19")]
    assert _plane(elf, _lage("14:40")).art == "warten"  # die Spitze noch mitschreiben
    assert _plane(elf, _lage("15:30")).art == "fertig"
    assert _plane(ANFANG, _lage("21:31")).art == "fertig"


def test_offenes_fenster_im_puls_macht_ihn_ungueltig_und_er_kommt_noch_einmal() -> None:
    pulse = [*ANFANG, _puls(2, "06:30")]
    fenster = (("00:00", 0.0), ("06:32", 1.0), ("06:40", 0.0))
    em.werte_aus(pulse, _lage("06:45", fenster=fenster))
    assert pulse[-1]["ungueltig"] == "Fenster offen"
    assert _plane(pulse, _lage("08:00")).schritt.nr == 2
    # nach dem zweiten Abbruch geht es mit dem nächsten weiter
    assert _plane([*pulse, pulse[-1]], _lage("08:00")).schritt.nr == 3


class Wohnung:
    """Home Assistant im Kleinen: ein Raum, der sich je Ventilminute erwärmt und abkühlt."""

    def __init__(self, startet: bool = True) -> None:
        self.jetzt = _t("03:55")
        self.raum, self.heizt_bis, self.startet = 19.0, None, startet
        self.gemeldet = [(self.jetzt - pd.Timedelta(hours=5), 19.0)]
        self.pulse, self.hoechste = [], 19.0

    def schlafe(self, sekunden: float) -> None:
        for _ in range(int(sekunden // 10)):
            self.jetzt += pd.Timedelta(seconds=10)
            self.raum -= (self.raum - 18.0) * 0.0012
            if self.heizt_bis is not None and self.jetzt <= self.heizt_bis:
                self.raum += 0.035 * self.pulse[-1][1] / 100
            self.hoechste = max(self.hoechste, self.raum)
            stufe = round(round(self.raum / 0.2) * 0.2, 1)
            if stufe != self.gemeldet[-1][1]:
                self.gemeldet.append((self.jetzt, stufe))

    def get(self, pfad: str, params: dict | None = None):
        iso = lambda t: t.tz_convert("UTC").isoformat()
        fuehler = "sensor.temperatursensor_badezimmer_temperature"
        feuchte = "sensor.temperatursensor_badezimmer_humidity"
        kontakt = "binary_sensor.fenstersensor_badezimmer_contact"
        anfang = self.jetzt - pd.Timedelta(hours=5)
        if pfad.startswith("/api/history"):
            assert set(params["filter_entity_id"].split(",")) == {fuehler, feuchte, kontakt}
            zeile = lambda e, t, w: {"entity_id": e, "state": str(w), "last_changed": iso(t)}
            return [[zeile(fuehler, t, w) for t, w in self.gemeldet],
                    [zeile(feuchte, anfang, 45)], [zeile(kontakt, anfang, "off")]]
        laeuft = self.heizt_bis is not None and self.jetzt <= self.heizt_bis
        zustand = {fuehler: self.gemeldet[-1][1], feuchte: 45,
                   "climate.thermostat_badezimmer": "heat",
                   "input_boolean.beispiel_steuert_badezimmer": "on",
                   "input_boolean.beispiel_puls_badezimmer": "on" if laeuft else "off"}
        return [{"entity_id": e, "state": str(w), "last_updated": iso(self.jetzt)}
                for e, w in zustand.items()]

    def antworte(self, anfrage: httpx.Request) -> httpx.Response:
        assert anfrage.url.path == "/api/services/script/turn_on"
        v = json.loads(anfrage.content)["variables"]
        assert v["raum"] == "badezimmer"
        self.pulse.append((self.jetzt, v["oeffnung"], v["dauer"]))
        if self.startet:
            self.heizt_bis = self.jetzt + pd.Timedelta(seconds=v["dauer"])
        return httpx.Response(200, json=[])


def _fahre(w: Wohnung, tmp_path, monkeypatch) -> list[dict]:
    datei = tmp_path / "regler.toml"
    datei.write_text(BEISPIEL, encoding="utf-8")
    n = namen.lade(datei, em.RAEUME_NEU)
    monkeypatch.setattr(em, "daten_ordner", lambda: tmp_path)
    s = Schreiber(n, httpx.Client(base_url="http://ha.invalid",
                                  transport=httpx.MockTransport(w.antworte)), em.RAEUME_NEU)
    return em.lauf(w, s, n, "BD", TAG, ausgabe=lambda t: None, uhr=lambda: w.jetzt,
                   schlafe=w.schlafe)


def test_ganzer_tag_faehrt_jede_zeile_der_tabelle_einmal(tmp_path, monkeypatch) -> None:
    w = Wohnung()
    pulse = _fahre(w, tmp_path, monkeypatch)
    assert sorted(p["nr"] for p in pulse) == [s.nr for s in em.TABELLE]
    assert [p["nr"] for p in pulse][:2] == [0, 1] and [p["nr"] for p in pulse][-3:] == [9, 10, 11]
    assert len(w.pulse) == len(pulse) and w.hoechste < 23.0
    assert w.pulse[0][0] >= _t("04:00") and w.pulse[-1][0] <= _t("21:30")
    stand = em.lade_stand(em.stand_datei("BD", TAG))
    assert [p["nr"] for p in stand] == [p["nr"] for p in pulse]
    assert all(p["hub"] >= 0 for p in stand)
    # Neustart mit fertigem Stand: kein Puls doppelt
    _fahre(w, tmp_path, monkeypatch)
    assert len(w.pulse) == len(pulse)


def test_skript_laeuft_nicht_an_beendet_nach_drei_versuchen(tmp_path, monkeypatch) -> None:
    w = Wohnung(startet=False)
    with pytest.raises(RuntimeError, match="läuft nicht an"):
        _fahre(w, tmp_path, monkeypatch)
    assert len(w.pulse) == em.MAX_FEHLSTARTS
    assert em.lade_stand(em.stand_datei("BD", TAG)) == []

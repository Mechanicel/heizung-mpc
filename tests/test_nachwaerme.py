"""Nachwärme-Prüffälle: Puls finden, Tag aus dem Training nehmen (synthetisch, ohne DB)."""

import numpy as np
import pandas as pd

from heizung_mpc.bewertung import nachwaerme as nw
from heizung_mpc.modell.raumdaten import RaumDaten


def _daten() -> RaumDaten:
    idx = pd.date_range("2030-01-01", periods=2 * 1440, freq="min", tz="Europe/Berlin")
    n = len(idx)
    u = np.zeros(n)
    u[1000:1012] = 0.5
    u[1018:1030] = 0.5  # 6 min Pause: gehört zum selben Puls
    u[900:905] = 0.3  # früherer, eigener Puls
    f = np.full(n, 18.0)
    return RaumDaten("AZ", idx, u, np.full(n, 2.0), np.zeros(n),
                     (idx.hour * 60 + idx.minute).to_numpy(float), f.copy(), np.full(n, 0.07),
                     np.ones(n, bool), f, pd.DataFrame(index=idx))


def test_puls_vor_fasst_taktung_zusammen() -> None:
    d = _daten()
    assert nw.puls_vor(d, d.index[1100]) == (1000, 1030)
    assert nw.puls_vor(d, d.index[950]) == (900, 905)
    assert nw.puls_vor(d, d.index[100]) is None
    # die Fallzeit liegt oft in der letzten Pulsminute: der Puls zählt trotzdem ganz
    assert nw.puls_vor(d, d.index[1028]) == (1000, 1030)


def test_ohne_tag_nimmt_messungen_und_startpunkte() -> None:
    d = _daten()
    e = nw.ohne_tag(d, d.index[1500])  # zweiter Tag
    assert np.isnan(e.y[1440:]).all() and not e.fit_ok[1440:].any()
    assert e.fit_ok[:1440].all() and not np.isnan(e.y[:1440]).any()
    assert d.fit_ok.all()  # Original unverändert


def test_faelle_aus_datei(tmp_path) -> None:
    datei = tmp_path / "f.toml"
    datei.write_text('[[fall]]\nraum = "AZ"\nzeit = "2030-01-01 21:30"\n', encoding="utf-8")
    faelle = nw.lade_faelle(datei)
    assert faelle[0][0] == "AZ" and faelle[0][1].hour == 21 and faelle[0][1].tzinfo is not None
    assert nw.lade_faelle(tmp_path / "fehlt.toml") == []

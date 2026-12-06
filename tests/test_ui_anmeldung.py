"""Anmeldung der Oberfläche: Hash, Cookie, Generation, Sperre (ohne Browser)."""

import pytest

from heizung_mpc.ui import anmeldung as anm


def test_hash_und_pruefung() -> None:
    h = anm.hash_passwort("richtig-lang-genug")
    assert h.startswith("scrypt$") and "richtig" not in h
    assert anm.pruefe_passwort("richtig-lang-genug", h)
    assert not anm.pruefe_passwort("falsch-falsch-falsch", h)
    assert not anm.pruefe_passwort("x", "kaputt")


def test_cookie() -> None:
    c = anm.erzeuge_cookie("geheim", 3, jetzt=1000.0)
    assert anm.cookie_gueltig("geheim", 3, c, jetzt=1001.0)
    assert not anm.cookie_gueltig("anderes", 3, c, jetzt=1001.0)  # falscher Schlüssel
    assert not anm.cookie_gueltig("geheim", 4, c, jetzt=1001.0)  # nach Zurücksetzen
    assert not anm.cookie_gueltig("geheim", 3, c, jetzt=1000.0 + anm.SITZUNG_S + 1)  # abgelaufen
    ablauf, gen, sig = c.split(".")
    assert not anm.cookie_gueltig("geheim", 3, f"{int(ablauf) + 999}.{gen}.{sig}", jetzt=1001.0)
    assert not anm.cookie_gueltig("geheim", 3, None) and not anm.cookie_gueltig("", 3, c)


def test_sperre_nach_fehlversuchen() -> None:
    f = anm.Fehlversuche()
    for _ in range(anm.MAX_FEHL):
        assert not f.gesperrt("1.2.3.4", jetzt=100.0)
        f.fehlgeschlagen("1.2.3.4", jetzt=100.0)
    assert f.gesperrt("1.2.3.4", jetzt=101.0)
    assert not f.gesperrt("5.6.7.8", jetzt=101.0)
    assert not f.gesperrt("1.2.3.4", jetzt=100.0 + anm.SPERRE_S + 1)
    f.erfolgreich("1.2.3.4")
    assert not f.gesperrt("1.2.3.4", jetzt=101.0)


@pytest.mark.db
def test_passwort_in_der_datenbank(test_engine) -> None:
    assert not anm.ist_eingerichtet(test_engine)
    with pytest.raises(ValueError, match="mindestens"):
        anm.setze_passwort(test_engine, "kurz")
    anm.setze_passwort(test_engine, "ein-langes-passwort")
    g1 = anm.generation(test_engine)
    assert anm.ist_eingerichtet(test_engine) and g1 == 1
    assert anm.passwort_richtig(test_engine, "ein-langes-passwort")
    assert not anm.passwort_richtig(test_engine, "falsch-falsch-falsch")
    anm.setze_passwort(test_engine, "noch-ein-passwort")  # Zurücksetzen
    assert anm.generation(test_engine) == g1 + 1
    anm.loesche_passwort(test_engine)
    assert not anm.ist_eingerichtet(test_engine) and anm.generation(test_engine) == g1 + 2

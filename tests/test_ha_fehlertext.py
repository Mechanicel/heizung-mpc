"""Meldungen bei Fehlern des Abrufs aus Home Assistant (ohne Netz)."""

import httpx
import pytest

from heizung_mpc.daten.ha import fehlertext

ADRESSE = "http://ha.invalid/api/states"


def _status(code: int) -> httpx.HTTPStatusError:
    anfrage = httpx.Request("GET", ADRESSE)
    return httpx.HTTPStatusError("abgelehnt", request=anfrage,
                                 response=httpx.Response(code, request=anfrage))


@pytest.mark.parametrize(("code", "stichwort"), [(401, "HA_TOKEN"), (403, "ip_bans.yaml")])
def test_abgelehnter_zugriff_haelt_den_abruf_an(code: int, stichwort: str) -> None:
    text, abgelehnt = fehlertext(_status(code))
    assert abgelehnt and stichwort in text and f"HTTP {code}" in text
    assert "ha.invalid" not in text  # keine Adresse in der Meldung


def test_andere_fehler_halten_den_abruf_nicht_an() -> None:
    assert fehlertext(_status(502)) == ("Home Assistant antwortet mit HTTP 502.", False)
    text, abgelehnt = fehlertext(httpx.ConnectError("keine Verbindung"))
    assert not abgelehnt and "ConnectError" in text
    assert fehlertext(ValueError("kaputt")) == ("ValueError: kaputt", False)

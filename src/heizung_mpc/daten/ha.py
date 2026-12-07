"""Nur-Lese-Zugriff auf die REST-API von Home Assistant.

Bewusst nur GET: Dieses Modul ruft keine Dienste auf und ändert nichts in HA
(siehe CLAUDE.md, Regel 2). URL und Token kommen aus `.env` (`HA_URL`, `HA_TOKEN`).
"""

from __future__ import annotations

from typing import Self

import httpx

from ..konfig import HA, Konfig, lade_konfig


def fehlertext(fehler: Exception) -> tuple[str, bool]:
    """(Meldung für die Oberfläche, Zugriff abgelehnt?) zu einem Fehler beim Abruf.

    Lehnt Home Assistant den Zugriff ab (HTTP 401: Token ungültig, 403: Adresse gesperrt),
    darf nicht von selbst weiter angefragt werden: Home Assistant sperrt eine Adresse nach
    wiederholten Fehlversuchen, und die Sperre trifft dann jede Instanz auf demselben
    Rechner. Die Meldung nennt weder Adresse noch Token."""
    if isinstance(fehler, httpx.HTTPStatusError):
        code = fehler.response.status_code
        if code == 401:
            return ("Home Assistant lehnt den Token ab (HTTP 401). Bitte HA_TOKEN in der .env "
                    "dieser Instanz prüfen: Er muss vollständig und in Home Assistant noch "
                    "gültig sein."), True
        if code == 403:
            return ("Home Assistant weist diese Adresse ab (HTTP 403), vermutlich gesperrt nach "
                    "zu vielen Fehlversuchen. In Home Assistant den Eintrag in ip_bans.yaml "
                    "entfernen und Home Assistant neu starten."), True
        return f"Home Assistant antwortet mit HTTP {code}.", False
    if isinstance(fehler, httpx.HTTPError):
        return f"Keine Verbindung zu Home Assistant ({type(fehler).__name__}).", False
    return f"{type(fehler).__name__}: {fehler}", False


class HaClient:
    def __init__(self, konfig: Konfig | None = None, timeout: float = 30.0) -> None:
        konfig = konfig or lade_konfig(HA)
        self._client = httpx.Client(
            base_url=konfig.ha_url,
            headers={"Authorization": f"Bearer {konfig.ha_token}"},
            timeout=timeout,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def get(self, pfad: str, params: dict | None = None) -> object:
        antwort = self._client.get(pfad, params=params)
        antwort.raise_for_status()
        return antwort.json()

    def api_status(self) -> str:
        """`GET /api/` – liefert bei Erfolg 'API running.'."""
        return str(self.get("/api/").get("message", ""))

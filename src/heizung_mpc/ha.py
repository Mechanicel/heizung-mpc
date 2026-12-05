"""Nur-Lese-Zugriff auf die REST-API von Home Assistant.

Bewusst nur GET: Dieses Modul ruft keine Dienste auf und ändert nichts in HA
(siehe CLAUDE.md, Regel 2).
"""

from __future__ import annotations

from typing import Self

import httpx

from .settings import HaSettings


class HaClient:
    def __init__(self, settings: HaSettings, timeout: float = 30.0) -> None:
        self._client = httpx.Client(
            base_url=settings.url,
            headers={"Authorization": f"Bearer {settings.token}"},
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

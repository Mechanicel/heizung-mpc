"""Anmeldung der Oberfläche (Muster wie in der Shorts-Pipeline), ohne UI-Abhängigkeit.

- Beim ersten Start wird ein Passwort festgelegt; gespeichert wird nur ein scrypt-Hash in der
  Tabelle `einstellungen` (Schlüssel `ui_passwort`, zusammen mit einer Generationsnummer).
- Sitzungs-Cookie `ablauf.generation.signatur`, signiert mit HMAC-SHA256 und
  `UI_SESSION_SECRET` aus .env. Zurücksetzen erhöht die Generation → alle alten Sitzungen
  werden ungültig.
- Sperre: nach MAX_FEHL Fehlversuchen je IP für SPERRE_S Sekunden.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import time
from dataclasses import dataclass, field

from sqlalchemy import Engine

from .. import db

COOKIE = "heizung_session"
SITZUNG_S = 14 * 24 * 3600
MIN_LAENGE = 10
MAX_FEHL, SPERRE_S = 5, 300
SCHLUESSEL = "ui_passwort"


def hash_passwort(passwort: str) -> str:
    salz = os.urandom(16)
    dk = hashlib.scrypt(passwort.encode(), salt=salz, n=2**14, r=8, p=1, dklen=32)
    return f"scrypt${salz.hex()}${dk.hex()}"


def pruefe_passwort(passwort: str, gespeichert: str) -> bool:
    try:
        algo, salz_hex, dk_hex = gespeichert.split("$")
    except ValueError:
        return False
    if algo != "scrypt":
        return False
    dk = hashlib.scrypt(passwort.encode(), salt=bytes.fromhex(salz_hex), n=2**14, r=8, p=1,
                        dklen=32)
    return hmac.compare_digest(dk.hex(), dk_hex)


def _eintrag(eng: Engine) -> dict | None:
    with eng.connect() as c:
        wert = db.einstellung(c, SCHLUESSEL)
    return wert if isinstance(wert, dict) else None


def ist_eingerichtet(eng: Engine) -> bool:
    e = _eintrag(eng)
    return bool(e and e.get("hash"))


def generation(eng: Engine) -> int:
    e = _eintrag(eng)
    return int(e.get("generation", 0)) if e else 0


def setze_passwort(eng: Engine, passwort: str) -> None:
    """Neues Passwort; alle bestehenden Sitzungen werden ungültig."""
    if len(passwort) < MIN_LAENGE:
        raise ValueError(f"Das Passwort braucht mindestens {MIN_LAENGE} Zeichen.")
    neu = {"hash": hash_passwort(passwort), "generation": generation(eng) + 1}
    with eng.begin() as c:
        db.setze_einstellung(c, SCHLUESSEL, neu)


def loesche_passwort(eng: Engine) -> None:
    """Passwort entfernen (nächster Aufruf zeigt „Passwort festlegen“); Sitzungen ungültig."""
    with eng.begin() as c:
        db.setze_einstellung(c, SCHLUESSEL, {"hash": "", "generation": generation(eng) + 1})


def passwort_richtig(eng: Engine, passwort: str) -> bool:
    e = _eintrag(eng)
    return bool(e and e.get("hash")) and pruefe_passwort(passwort, e["hash"])


def _signatur(geheim: str, nutzlast: str) -> str:
    return hmac.new(geheim.encode(), nutzlast.encode(), hashlib.sha256).hexdigest()


def erzeuge_cookie(geheim: str, gen: int, jetzt: float | None = None) -> str:
    ablauf = int((jetzt or time.time()) + SITZUNG_S)
    nutzlast = f"{ablauf}.{gen}"
    return f"{nutzlast}.{_signatur(geheim, nutzlast)}"


def cookie_gueltig(geheim: str, gen: int, wert: str | None, jetzt: float | None = None) -> bool:
    if not wert or not geheim or wert.count(".") != 2:
        return False
    ablauf, g, sig = wert.split(".")
    if not (ablauf.isdigit() and g.isdigit()):
        return False
    if int(ablauf) < (jetzt or time.time()) or int(g) != gen:
        return False
    return hmac.compare_digest(sig, _signatur(geheim, f"{ablauf}.{g}"))


@dataclass
class Fehlversuche:
    """Sperrt eine IP nach MAX_FEHL Fehlversuchen für SPERRE_S Sekunden."""

    fehl: dict[str, tuple[int, float]] = field(default_factory=dict)

    def gesperrt(self, ip: str, jetzt: float | None = None) -> bool:
        anzahl, bis = self.fehl.get(ip, (0, 0.0))
        return anzahl >= MAX_FEHL and (jetzt or time.time()) < bis

    def fehlgeschlagen(self, ip: str, jetzt: float | None = None) -> None:
        jetzt = jetzt or time.time()
        anzahl, bis = self.fehl.get(ip, (0, 0.0))
        if anzahl >= MAX_FEHL and jetzt >= bis:
            anzahl = 0
        self.fehl[ip] = (anzahl + 1, jetzt + SPERRE_S)

    def erfolgreich(self, ip: str) -> None:
        self.fehl.pop(ip, None)

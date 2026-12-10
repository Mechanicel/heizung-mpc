"""Abbruch-Kriterien der direkten Steuerung (PLAN.md „Direkte Steuerung mit dem Modell“).

Ein Raum geht an den Blueprint zurück, wenn
- der Fühler nach eigenem Heizen (ein Modell-Puls in den letzten 90 min) mehr als 0,4 K
  über dem höchsten Soll liegt, das seit diesem Puls galt – wird das Soll nach dem Puls
  gesenkt, ist der Raum zu Recht wärmer als das neue Soll –, oder
- der Fühler unter der Steuerung des Modells mehr als 2 h mehr als 0,4 K unter Soll liegt
  (die Zeit vor der Übernahme zählt nicht). Nicht mitgezählt werden Minuten
  mit Lüften (Fenster offen, Lüften erkannt, 30 min danach), in der Nachtpause der
  Hausheizung laut Modell und in der Aufheizphase nach einem Soll-Sprung (bis zum ersten
  Erreichen von Soll − 0,4 K, höchstens 90 min), oder
- der Raumfühler 180 min kein Lebenszeichen gibt (er meldet nur bei Änderung: Bei ruhiger
  Temperatur sind Lücken bis knapp drei Stunden normal).

Rein rechnerisch auf den letzten Minuten; der Dienst führt die Rückschaltung aus.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

UEBER = 0.4  # K über Soll
UNTER = 0.4  # K unter Soll
UNTER_MINUTEN = 120
EIGENES_HEIZEN_MIN = 90  # so lange nach einem Modell-Puls zählt Überschwingen als eigenes
AUFHEIZEN_MAX_MIN = 90
NACH_LUEFTEN_MIN = 30
# Entscheidung des Nutzers vom 10.12.: 180 statt 60 min – bei 60 min ging ein Raum zurück, nur
# weil die Temperatur eine Stunde lang gleich blieb
FUEHLER_STUMM_MIN = 180


@dataclass(frozen=True)
class Lage:
    """Die letzten Minuten eines Raums (gleich lange Felder, letzte Minute = jetzt)."""

    fuehler: np.ndarray  # letzter gemeldeter Wert je Minute (NaN, wenn keiner)
    soll: np.ndarray
    lueften: np.ndarray  # Fenster offen oder Lüften erkannt
    pause: np.ndarray  # Nachtpause der Hausheizung laut Modell
    modell_puls: np.ndarray  # Minuten, in denen ein Modell-Puls lief
    gesteuert: np.ndarray  # Minuten, in denen das Modell den Raum gesteuert hat
    fuehler_alter_min: float  # Minuten seit dem letzten Lebenszeichen des Fühlers


def _aufheizen(soll: np.ndarray, fuehler: np.ndarray) -> np.ndarray:
    """Minuten der Aufheizphase: ab einem Soll-Sprung nach oben bis zum ersten Erreichen von
    Soll − 0,4 K, höchstens 90 min."""
    n = len(soll)
    phase = np.zeros(n, dtype=bool)
    sprung = np.flatnonzero(np.diff(soll) > 0.05) + 1
    for i in sprung:
        for j in range(i, min(i + AUFHEIZEN_MAX_MIN, n)):
            if np.isfinite(fuehler[j]) and fuehler[j] >= soll[j] - UNTER:
                break
            phase[j] = True
    return phase


def _nachlauf(marke: np.ndarray, minuten: int) -> np.ndarray:
    """Marke und die `minuten` danach."""
    erg = marke.astype(bool).copy()
    for i in np.flatnonzero(marke):
        erg[i:i + minuten + 1] = True
    return erg


def pruefe(lage: Lage) -> str | None:
    """Grund für die Rückschaltung oder None."""
    f, soll = lage.fuehler, lage.soll
    if lage.fuehler_alter_min >= FUEHLER_STUMM_MIN:
        return f"Raumfühler seit {lage.fuehler_alter_min:.0f} min ohne Lebenszeichen"
    if not len(f) or not np.isfinite(f[-1]) or not np.isfinite(soll[-1]):
        return None
    if f[-1] > soll[-1] + UEBER:
        pulse = np.flatnonzero(lage.modell_puls)
        pulse = pulse[pulse >= len(f) - EIGENES_HEIZEN_MIN]
        if len(pulse):
            # Maßstab ist das höchste Soll seit dem Puls: Für dieses Soll wurde geheizt. Wird
            # es danach gesenkt, liegt der Raum zu Recht über dem neuen Soll. (Nicht das Soll
            # in der Startminute nehmen: Im Minutenraster kommt ein Soll-Sprung, der den Puls
            # auslöst, oft erst eine Minute später an.)
            # „Seit dem Puls“ heißt ab seinem Beginn – auch wenn der vor den letzten 90 min
            # liegt und nur sein Ende noch ins Fenster reicht.
            seit = int(pulse[0])
            while seit > 0 and lage.modell_puls[seit - 1]:
                seit -= 1
            hoechstes = float(np.nanmax(soll[seit:]))
            if f[-1] > hoechstes + UEBER:
                return (f"Überschwingen: {f[-1]:.1f} °C bei Soll {hoechstes:.1f} °C nach "
                        "eigenem Heizen")
    ausgenommen = (_nachlauf(lage.lueften, NACH_LUEFTEN_MIN) | lage.pause.astype(bool)
                   | _aufheizen(soll, f))
    zu_kalt = 0
    for i in range(len(f) - 1, -1, -1):
        if not lage.gesteuert[i]:
            break  # davor hat der Blueprint gesteuert
        if ausgenommen[i] or not np.isfinite(f[i]) or not np.isfinite(soll[i]):
            continue
        if f[i] >= soll[i] - UNTER:
            break
        zu_kalt += 1
    if zu_kalt > UNTER_MINUTEN:
        return (f"seit über {UNTER_MINUTEN // 60} h mehr als {UNTER:.1f} K unter Soll "
                f"({f[-1]:.1f} °C bei Soll {soll[-1]:.1f} °C)".replace(".", ","))
    return None

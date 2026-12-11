"""Abbruch-Kriterien der direkten Steuerung (PLAN.md „Direkte Steuerung mit dem Modell“).

Ein Raum geht an den Blueprint zurück, wenn
- der Fühler nach eigenem Heizen (ein Modell-Puls in den letzten 90 min) mehr als 0,4 K
  über dem höchsten Soll liegt, das seit diesem Puls galt – wird das Soll nach dem Puls
  gesenkt, ist der Raum zu Recht wärmer als das neue Soll. Nicht gewertet wird das, wenn
  seit dem Beginn des letzten Modell-Pulses gekocht wurde (Markierung „Kochen“ im
  Minutenraster, nur Küche): Dann kommt die Wärme vom Herd. War das Kochen schon vor diesem
  Puls vorbei, zählt das Überschwingen weiter. Der Dienst hält die Ausnahme einmal je Vorfall
  im Protokoll fest (`ausnahme`); oder
- der Fühler unter der Steuerung des Modells mehr als 2 h mehr als 0,4 K unter Soll liegt
  (die Zeit vor der Übernahme zählt nicht). Nicht mitgezählt werden Minuten
  mit Lüften (Fenster offen, Lüften erkannt, 30 min danach), in der Nachtpause der
  Hausheizung laut Modell und in der Aufheizphase nach einem Soll-Sprung (bis zum ersten
  Erreichen von Soll − 0,4 K, höchstens 90 min), oder
- der Raumfühler 180 min kein Lebenszeichen gibt (er meldet nur bei Änderung: Bei ruhiger
  Temperatur sind Lücken bis knapp drei Stunden normal).

Kein Abbruch, nur ein Hinweis (`hinweis`, Entscheidung des Nutzers vom 11.12.): Der Raum steigt
ohne eigenes Heizen, z. B. durch ein undichtes Ventil nach einer Kalibrierung. In den letzten
90 min kein Puls und keine offene Ventilminute, der Fühler liegt mehr als `STEIGT_UEBER` über
dem höchsten Soll dieser Zeit und ist in ihr um mindestens `STEIGT_ANSTIEG` gestiegen; in den
letzten 2 h wurde weder gelüftet noch gekocht. Der Dienst schreibt „Steigt ohne Puls – Ventil
prüfen“ mit der Spannung des Ventilmotors und der letzten Kalibrierung in den Helfer des
Raums, höchstens einmal in `HINWEIS_ABSTAND_MIN` Minuten. Das Modell steuert weiter.

Rein rechnerisch auf den letzten Minuten; der Dienst führt die Rückschaltung aus.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

UEBER = 0.4  # K über Soll
UNTER = 0.4  # K unter Soll
UNTER_MINUTEN = 120
EIGENES_HEIZEN_MIN = 90  # so lange nach einem Modell-Puls zählt Überschwingen als eigenes
# „Steigt ohne Puls“, Schwelle 0,6 K (Entscheidung des Nutzers vom 11.12.). Mit 0,4 K hätte
# der Hinweis an der Historie (28.11. bis 10.12., alle Räume) 16-mal ausgelöst, davon etwa
# 9-mal ohne Ventilstörung (AZ 5 bis 6, SZ 3 bis 4: Fremdwärme hebt den Raum um 0,4 bis
# 0,6 K über das Soll); mit 0,6 K 7-mal, davon 6 bis 12 h nach einer Kalibrierung oder in
# bekannten Ventilstörungen.
# Der Hinweis im Helfer des Raums MUSS mit „Steigt ohne Puls“ beginnen: Daran erkennt die
# Automation in Home Assistant ihn und schickt den Push, ohne dass der Raum zurückgeht.
HINWEIS_ANFANG = "Steigt ohne Puls"
STEIGT = f"{HINWEIS_ANFANG} – Ventil prüfen"
STEIGT_UEBER = 0.6  # K über dem höchsten Soll der letzten 90 min
STEIGT_ANSTIEG = 0.4  # K Anstieg in diesen 90 min
STEIGT_RUHE_MIN = 120  # so lange nach Lüften oder Kochen zählt ein Anstieg nicht
HINWEIS_ABSTAND_MIN = 360  # höchstens ein Hinweis je Raum in sechs Stunden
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
    # Minuten, in denen laut Minutenraster geheizt wurde (Ventil offen): nur für den Hinweis
    # „steigt ohne Puls“, ohne Angabe gibt es ihn nicht
    heizt: np.ndarray | None = None
    # Minuten mit „Kochen“: für den Hinweis und für „Überschwingen“ (seit dem Puls gekocht:
    # nicht gewertet); ohne Angabe gilt „nicht gekocht“
    kochen: np.ndarray | None = None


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


def _steigt_ohne_puls(lage: Lage) -> str | None:
    """Grund „steigt ohne Puls“ oder None (siehe Moduldoku)."""
    f, soll = lage.fuehler, lage.soll
    n = len(f)
    if lage.heizt is None or n < EIGENES_HEIZEN_MIN:
        return None
    a, r = n - EIGENES_HEIZEN_MIN, max(n - STEIGT_RUHE_MIN, 0)
    # die ganze Zeit unter der Steuerung des Modells, ohne Puls und ohne offene Ventilminute
    if not lage.gesteuert[a:].all() or lage.modell_puls[a:].any() or lage.heizt[a:].any():
        return None
    if lage.lueften[r:].any() or (lage.kochen is not None and lage.kochen[r:].any()):
        return None
    if not np.isfinite(soll[a:]).any() or not np.isfinite(f[a:]).any():
        return None
    hoechstes, tiefster = float(np.nanmax(soll[a:])), float(np.nanmin(f[a:]))
    anstieg = float(f[-1]) - tiefster
    if f[-1] > hoechstes + STEIGT_UEBER + 1e-9 and anstieg >= STEIGT_ANSTIEG - 1e-9:
        return (f"{STEIGT}: {f[-1]:.1f} °C bei Soll {hoechstes:.1f} °C, +{anstieg:.1f} K in "
                f"{EIGENES_HEIZEN_MIN} min ohne eigenes Heizen").replace(".", ",")
    return None


def hinweis(lage: Lage) -> str | None:
    """Hinweis „Steigt ohne Puls – Ventil prüfen“ oder None. Kein Grund für eine
    Rückschaltung: Das Modell steuert weiter (siehe Moduldoku)."""
    f, soll = lage.fuehler, lage.soll
    if not len(f) or not np.isfinite(f[-1]) or not np.isfinite(soll[-1]):
        return None
    return _steigt_ohne_puls(lage)


def _ueber_nach_puls(lage: Lage) -> tuple[float, bool] | None:
    """Liegt der Fühler nach eigenem Heizen mehr als `UEBER` über dem höchsten Soll seit dem
    Puls? Dann (dieses Soll, ob seit dem Beginn des letzten Pulses gekocht wurde), sonst
    None."""
    f, soll = lage.fuehler, lage.soll
    if not f[-1] > soll[-1] + UEBER:
        return None
    pulse = np.flatnonzero(lage.modell_puls)
    pulse = pulse[pulse >= len(f) - EIGENES_HEIZEN_MIN]
    if not len(pulse):
        return None
    # Maßstab ist das höchste Soll seit dem Puls: Für dieses Soll wurde geheizt. Wird es
    # danach gesenkt, liegt der Raum zu Recht über dem neuen Soll. (Nicht das Soll in der
    # Startminute nehmen: Im Minutenraster kommt ein Soll-Sprung, der den Puls auslöst, oft
    # erst eine Minute später an.)
    # „Seit dem Puls“ heißt ab seinem Beginn – auch wenn der vor den letzten 90 min liegt und
    # nur sein Ende noch ins Fenster reicht.
    seit = int(pulse[0])
    while seit > 0 and lage.modell_puls[seit - 1]:
        seit -= 1
    hoechstes = float(np.nanmax(soll[seit:]))
    if not f[-1] > hoechstes + UEBER:
        return None
    # Gekocht seit dem Beginn des letzten Pulses: Die Wärme kommt vom Herd. Maßgeblich ist der
    # letzte Puls, nicht der früheste – war das Kochen vor ihm vorbei (Markierung samt
    # Nachlauf aus), lag der Raum bei diesem Puls nicht über dem Soll (sonst hätte der Planer
    # nicht geheizt); was danach steigt, kommt vom Heizkörper.
    letzter = int(pulse[-1])
    while letzter > 0 and lage.modell_puls[letzter - 1]:
        letzter -= 1
    gekocht = lage.kochen is not None and bool(np.asarray(lage.kochen)[letzter:].any())
    return hoechstes, gekocht


def ausnahme(lage: Lage) -> str | None:
    """Text fürs Protokoll, wenn „Überschwingen“ nur deshalb nicht greift, weil seit dem
    letzten Puls gekocht wurde (siehe Moduldoku); sonst None. Kein Grund für eine
    Rückschaltung."""
    f, soll = lage.fuehler, lage.soll
    if not len(f) or not np.isfinite(f[-1]) or not np.isfinite(soll[-1]):
        return None
    ueber = _ueber_nach_puls(lage)
    if ueber is None or not ueber[1]:
        return None
    return (f"Überschwingen nicht gewertet, seit dem Puls wurde gekocht: {f[-1]:.1f} °C bei "
            f"Soll {ueber[0]:.1f} °C").replace(".", ",")


def pruefe(lage: Lage) -> str | None:
    """Grund für die Rückschaltung oder None."""
    f, soll = lage.fuehler, lage.soll
    if lage.fuehler_alter_min >= FUEHLER_STUMM_MIN:
        return f"Raumfühler seit {lage.fuehler_alter_min:.0f} min ohne Lebenszeichen"
    if not len(f) or not np.isfinite(f[-1]) or not np.isfinite(soll[-1]):
        return None
    ueber = _ueber_nach_puls(lage)
    # seit dem letzten Puls gekocht: kein Überschwingen durch eigenes Heizen (Befund vom
    # 11.12. in der Küche); der Dienst hält das über `ausnahme` fest
    if ueber is not None and not ueber[1]:
        return f"Überschwingen: {f[-1]:.1f} °C bei Soll {ueber[0]:.1f} °C nach eigenem Heizen"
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

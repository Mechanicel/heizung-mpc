"""Vorwissen (Priors) für die Schätzung mit Maximum-a-posteriori (MAP).

Statt harter Grenzen bekommt jede Größe eine Verteilung: log L + log Prior wird maximiert.
Grenzen bleiben nur für physikalisch Unmögliches (`raummodell.GRENZEN_WEIT`).

Priors aus den Gebäudedaten (private Konfiguration `gebaeude.toml`):
- Verlust: gemeinsamer Maßstab × Zahl der Außenwände (ohne Innenverschalung mit Zuschlag),
  breit log-normal. Der Maßstab wird aus allen Räumen gemeinsam bestimmt.
- Sonne: EIN Faktor für alle Räume × relative Fensterfläche (`f_fenster` je Raum, fest).
- Steigleitung: ein Wert für alle Räume mit Steigleitung, sonst 0.
- Abkühlzeit des Heizkörpers 20–60 min.
Alle übrigen Zeitkonstanten, Kapazitätsverhältnisse und Rauschgrößen bekommen einen schwachen
Prior (eine Größenordnung um den Startwert), damit sie ohne enge Grenzen nicht davonlaufen.

ANNAHMEN (nicht aus Daten, im Bericht gekennzeichnet): Zuschlag der Küche, Breite der
Priors, gleiches Raumvolumen (solange keine Volumina vorliegen).
"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..konfig import KONFIG_ORDNER
from . import raummodell as rm

ZUSCHLAG_OHNE_VERSCHALUNG = 1.5  # Annahme: blanke Außenwand verliert das 1,5-Fache
SD_VERLUST = math.log(2.0)  # „breit“: Faktor 2 = eine Standardabweichung
SD_SCHWACH = math.log(10.0)  # eine Größenordnung = eine Standardabweichung
HK_ABKUEHL = (20.0, 60.0)  # min: ±2 Standardabweichungen
SCHWACH = ("tau_lade", "r_h", "tau_la", "tau_lw", "r_w", "tau_wa", "q_h", "q_a", "q_w")
# Größen, die null sein können: Prior um null (Normalverteilung), Standardabweichung in
# K/min. ANNAHME zur Größenordnung: Sonne bis etwa 0,5 K/h je Fenstereinheit, Steigleitung
# bis etwa 1 K/h, konstante Zusatzwärme bis etwa 0,5 K/h. Ohne Information aus den Daten
# bleibt die Größe damit bei null.
SD_UM_NULL = {"g_sonne": 0.5 / 60, "k_steig": 1.0 / 60, "k_fest": 0.5 / 60, "k_nw": 0.5 / 60}


@dataclass(frozen=True)
class Prior:
    groesse: str  # Parametername oder "k_verlust" (abgeleitet)
    mitte: float  # Median
    sd: float  # Standardabweichung des natürlichen Logarithmus (bzw. absolut bei „um null“)
    quelle: str
    um_null: bool = False  # Normalverteilung um 0 statt log-normal um `mitte`

    def minus_log(self, wert: float) -> float:
        if self.um_null:
            return 0.5 * (wert / self.sd) ** 2
        if wert <= 0 or self.mitte <= 0:
            return 1e6
        return 0.5 * ((math.log(wert) - math.log(self.mitte)) / self.sd) ** 2


def gebaeude(datei: Path | None = None) -> dict[str, dict]:
    datei = datei or KONFIG_ORDNER / "gebaeude.toml"
    return tomllib.loads(datei.read_text(encoding="utf-8")) if datei.exists() else {}


def wandgewicht(g: dict) -> float:
    """Zahl der Außenwände, ohne Innenverschalung mit Zuschlag."""
    return float(g.get("aussenwaende", 1.0)) * (
        1.0 if g.get("innenverschalung", True) else ZUSCHLAG_OHNE_VERSCHALUNG)


def k_verlust(struktur: str, w: dict[str, float]) -> float:
    """Gesamtverlust der Luft nach außen im Gleichgewicht, je Kelvin Unterschied (1/min):
    direkt (1/τ_la) plus über die Wände, wenn diese nach außen verlieren."""
    s = rm.STRUKTUREN[struktur]
    k = 1.0 / w["tau_la"] if "tau_la" in s.parameter else 0.0
    if "w" in s.zustaende and ("tau_wa" in s.parameter or w.get("wandverlust", 0.0) > 0.5):
        k_lw, k_wa = 1.0 / w["tau_lw"], 1.0 / w["tau_wa"]
        k_wl = k_lw / w["r_w"]
        k += k_lw * k_wa / (k_wl + k_wa)
    return k


def priors_raum(struktur: str, g: dict | None, skala_verlust: float | None,
                zusatz: tuple[str, ...] = ()) -> list[Prior]:
    """Priors eines Raums. `skala_verlust` = gemeinsamer Maßstab (1/min je Außenwand);
    ohne Gebäudedaten oder Maßstab entfällt der Verlust-Prior."""
    s = rm.STRUKTUREN[struktur]
    namen = (*s.parameter, *zusatz)
    start = {p.name: p.start for p in rm.PARAMETER}
    pr = [Prior(n, start[n], SD_SCHWACH, "schwach (Größenordnung um den Startwert)")
          for n in SCHWACH if n in namen]
    if "tau_hk" in namen:
        lo, hi = HK_ABKUEHL
        pr.append(Prior("tau_hk", math.sqrt(lo * hi), math.log(hi / lo) / 4.0,
                        "Abkühlzeit Heizkörper 20–60 min"))
    pr += [Prior(n, 0.0, sd, "schwach um null (Annahme zur Größenordnung)", um_null=True)
           for n, sd in SD_UM_NULL.items() if n in namen]
    if g and skala_verlust:
        pr.append(Prior("k_verlust", skala_verlust * wandgewicht(g), SD_VERLUST,
                        f"gemeinsamer Maßstab × {wandgewicht(g):g} Außenwände"))
    return pr


def strafe(struktur: str, priors: list[Prior]) -> Callable[[dict[str, float]], float]:
    """−log Prior (ohne Konstanten) als Zusatz zur −log L."""

    def f(w: dict[str, float]) -> float:
        tot = 0.0
        for p in priors:
            wert = k_verlust(struktur, w) if p.groesse == "k_verlust" else w[p.groesse]
            tot += p.minus_log(wert)
        return tot

    return f


def strafe_gemeinsam(gem: dict[str, float]) -> float:
    """−log Prior der gemeinsamen Größen (einmal für alle Räume, nicht je Raum)."""
    return sum(0.5 * (v / SD_UM_NULL[n]) ** 2 for n, v in gem.items() if n in SD_UM_NULL)


def skala_aus_raeumen(strukturen: dict[str, str], werte: dict[str, dict[str, float]],
                      geb: dict[str, dict]) -> float:
    """Gemeinsamer Maßstab des Verlusts: geometrisches Mittel von k_verlust / Wandgewicht."""
    logs = [math.log(k_verlust(strukturen[k], werte[k]) / wandgewicht(geb[k]))
            for k in werte if k in geb]
    return math.exp(sum(logs) / len(logs))


def raum_fest_aus_gebaeude(g: dict | None) -> dict[str, float]:
    """Feste Größen je Raum aus den Gebäudedaten: relative Fensterfläche (Faktor am
    gemeinsamen Sonnenwert)."""
    return {"f_fenster": float(g["fenster_relativ"])} if g and "fenster_relativ" in g else {}

"""Vorwissen (Priors) für die Schätzung mit Maximum-a-posteriori (MAP).

Statt harter Grenzen bekommt jede Größe eine Verteilung: log L + log Prior wird maximiert.
Grenzen bleiben nur für physikalisch Unmögliches (`raummodell.GRENZEN_WEIT`).

Priors aus den Gebäudedaten (private Konfiguration `gebaeude.toml`):
- Verlust: gemeinsamer Maßstab × Zahl der Außenwände (ohne Innenverschalung mit Zuschlag),
  breit log-normal. Der Maßstab wird aus allen Räumen gemeinsam bestimmt.
- Sonne: EIN Faktor für alle Räume × relative Fensterfläche (`f_fenster` je Raum, fest).
- Steigleitung: ein Wert für alle Räume mit Steigleitung, sonst 0.
- Abkühlzeit des Heizkörpers 20–60 min.
- Heizkörper nach Größe (wahlweise, PLAN.md „Heizkörper-Priors“): Kapazitätsverhältnis `r_h`
  log-normal um c × relative Größe / Raumvolumen; der Maßstab c ist gemeinsam und wird aus
  den Räumen bestimmt. Dazu wahlweise eine gemeinsame Abkühlzeit für alle Räume mit schmaler
  Abweichung je Raum (gleiche Bauart).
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

import numpy as np

from ..konfig import KONFIG_ORDNER
from . import raummodell as rm

ZUSCHLAG_OHNE_VERSCHALUNG = 1.5  # Annahme: blanke Außenwand verliert das 1,5-Fache
SD_VERLUST = math.log(2.0)  # „breit“: Faktor 2 = eine Standardabweichung
SD_SCHWACH = math.log(10.0)  # eine Größenordnung = eine Standardabweichung
HK_ABKUEHL = (20.0, 60.0)  # min: ±2 Standardabweichungen
# Heizkörper nach Größe. ANNAHME zur Breite: drei etwa gleich große Unsicherheiten
# (Größenangabe rund ±25 %, Bauart rund ±30 %, wirksame Luftkapazität mit Möbeln rund ±25 %)
# ergeben zusammen etwa Faktor 1,5 je Standardabweichung.
SD_HK_GROESSE = math.log(1.5)
# gemeinsame Abkühlzeit (gleiche Bauart): je Raum nur wenig Abweichung durch den Einbau
SD_TAU_SCHMAL = math.log(1.15)
SCHWACH = ("tau_lade", "r_h", "tau_la", "tau_lw", "r_w", "tau_wa", "q_h", "q_a", "q_w",
           "q_d", "tau_d", "tau_wk", "r_x", "s_n", "s_m", "tau_s", "u_s", "q_vor", "tau_vor",
           "tau_schub")
# gemeinsame Ventilkennlinie (gleiche Thermostate): je Raum log-normal um den gemeinsamen
# Exponenten. ANNAHME zur Breite: Ventileinsätze und Heizkörper sind verschieden alt, die
# Kennlinien der Räume dürfen sich um etwa Faktor 1,3 je Standardabweichung unterscheiden.
SD_GAMMA = math.log(1.3)
# Größen, die null sein können: Prior um null (Normalverteilung), Standardabweichung in
# K/min. ANNAHME zur Größenordnung: Sonne bis etwa 0,5 K/h je Fenstereinheit, Steigleitung
# bis etwa 1 K/h, konstante Zusatzwärme bis etwa 0,5 K/h. Ohne Information aus den Daten
# bleibt die Größe damit bei null.
SD_UM_NULL = {"g_sonne": 0.5 / 60, "k_steig": 1.0 / 60, "k_fest": 0.5 / 60, "k_nw": 0.5 / 60,
              # Lüften: bei 15 K Unterschied etwa 0,1 K/min Abfall → um 0,007 je Minute
              "k_fenster": 0.01,
              # Heizkurve: übliche Heizkurven heben den Vorlauf um 1 bis 2 K je Kelvin
              # kälter; ohne Information aus den Daten bleibt es bei 0 (fester Vorlauf)
              "s_vor": 2.0,
              # Morgen-Schub: bis etwa das Doppelte direkt nach der Nachtpause; ohne
              # Information aus den Daten bleibt es bei 0 (kein Schub)
              "a_schub": 1.0,
              # Morgen-Form: je Stützstelle wie der Schub (bis etwa das Doppelte); ohne
              # Information aus den Daten bleibt sie bei 0
              **{n: 1.0 for n in rm.MORGEN},
              # Strang-Kopplung: Die Steigleitung bringt im Mittel rund 1 K/h bei gut 30 K
              # über dem Raum, also um 0,0005 je Minute und Kelvin; ohne Information 0
              "k_sv": 0.001,
              # Tagesprofil der Fremdwärme: je Fourier-Term bis etwa 0,5 K/h
              **{n: 0.5 / 60 for n in (*rm.FREMD, *rm.FREMD_WE)}}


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


def hk_gewicht(g: dict | None) -> float | None:
    """Relative Heizkörpergröße je Kubikmeter Raum aus den Gebäudedaten (`heizkoerper_relativ`
    / `volumen_m3`) oder None, wenn eine Angabe fehlt."""
    if not g or "heizkoerper_relativ" not in g or "volumen_m3" not in g:
        return None
    return float(g["heizkoerper_relativ"]) / float(g["volumen_m3"])


def skala_hk_aus_raeumen(werte: dict[str, dict[str, float]], geb: dict[str, dict]
                         ) -> float | None:
    """Gemeinsamer Maßstab c des Heizkörper-Priors: geometrisches Mittel von r_h / (Größe /
    Volumen) über die Räume mit Angaben (das ist der beste Wert von c bei gegebenen r_h)."""
    logs = [math.log(w["r_h"] / hk_gewicht(geb.get(k))) for k, w in werte.items()
            if "r_h" in w and hk_gewicht(geb.get(k))]
    return math.exp(sum(logs) / len(logs)) if logs else None


def _tau_prior() -> tuple[float, float]:
    """(log Median, Standardabweichung des log) des Priors 20–60 min."""
    lo, hi = HK_ABKUEHL
    return math.log(math.sqrt(lo * hi)), math.log(hi / lo) / 4.0


def tau_hk_gemeinsam(werte: dict[str, dict[str, float]]) -> float | None:
    """Gemeinsame Abkühlzeit bei gegebenen Raumwerten: wo die schmalen Abweichungen der Räume
    und der Prior 20–60 min zusammen am wahrscheinlichsten sind (gewichtetes Mittel der
    Logarithmen)."""
    logs = [math.log(w["tau_hk"]) for w in werte.values() if "tau_hk" in w]
    if not logs:
        return None
    m0, s0 = _tau_prior()
    return math.exp((sum(logs) / SD_TAU_SCHMAL**2 + m0 / s0**2)
                    / (len(logs) / SD_TAU_SCHMAL**2 + 1.0 / s0**2))


def strafe_tau_gemeinsam(tau_gem: float | None) -> float:
    """−log Prior der gemeinsamen Abkühlzeit (einmal für alle Räume)."""
    if not tau_gem:
        return 0.0
    m0, s0 = _tau_prior()
    return 0.5 * ((math.log(tau_gem) - m0) / s0) ** 2


def priors_raum(struktur: str, g: dict | None, skala_verlust: float | None,
                zusatz: tuple[str, ...] = (), skala_hk: float | None = None,
                tau_hk_gem: float | None = None, gamma_gem: float | None = None,
                tau_hk_bereich: tuple[float, float] | None = None,
                tau_hk_frei: bool = False) -> list[Prior]:
    """Priors eines Raums. `skala_verlust` = gemeinsamer Maßstab (1/min je Außenwand);
    ohne Gebäudedaten oder Maßstab entfällt der Verlust-Prior. Mit `skala_hk` (Maßstab c)
    und Größenangabe ersetzt der Prior nach Größe den schwachen Prior von `r_h`; mit
    `tau_hk_gem` gilt für die Abkühlzeit die schmale Abweichung vom gemeinsamen Wert, mit
    `gamma_gem` für den Exponenten der Ventilkennlinie ein Prior um den gemeinsamen Wert
    (ohne Angabe bleibt γ wie bisher ohne Prior). Versuche zur Abkühlzeit des Heizkörpers:
    `tau_hk_bereich` = (von, bis) in Minuten als ±2 Standardabweichungen statt 20–60 min,
    `tau_hk_frei` = ganz ohne Prior (es gelten nur die weiten Grenzen)."""
    s = rm.STRUKTUREN[struktur]
    namen = (*s.parameter, *zusatz)
    start = {p.name: p.start for p in rm.PARAMETER}
    nach_groesse = "r_h" in namen and bool(skala_hk) and hk_gewicht(g) is not None
    pr = [Prior(n, start[n], SD_SCHWACH, "schwach (Größenordnung um den Startwert)")
          for n in SCHWACH if n in namen and not (n == "r_h" and nach_groesse)]
    if nach_groesse:
        pr.append(Prior("r_h", skala_hk * hk_gewicht(g), SD_HK_GROESSE,
                        "gemeinsamer Maßstab × Heizkörpergröße / Raumvolumen"))
    if "tau_hk" in namen and tau_hk_frei:
        pass
    elif "tau_hk" in namen and tau_hk_bereich:
        lo, hi = tau_hk_bereich
        pr.append(Prior("tau_hk", math.sqrt(lo * hi), math.log(hi / lo) / 4.0,
                        f"Abkühlzeit Heizkörper {lo:g}–{hi:g} min (Versuch)"))
    elif "tau_hk" in namen and tau_hk_gem:
        pr.append(Prior("tau_hk", tau_hk_gem, SD_TAU_SCHMAL,
                        "gemeinsame Abkühlzeit, schmale Abweichung je Raum"))
    elif "tau_hk" in namen:
        lo, hi = HK_ABKUEHL
        pr.append(Prior("tau_hk", math.sqrt(lo * hi), math.log(hi / lo) / 4.0,
                        "Abkühlzeit Heizkörper 20–60 min"))
    if "gamma" in namen and gamma_gem:
        pr.append(Prior("gamma", gamma_gem, SD_GAMMA,
                        "gemeinsame Ventilkennlinie, Abweichung je Raum"))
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


def totbereich_abschnitte(d, train) -> list[str]:
    """Namen der Abweichungen `u0_d…` für die Kalibrier-Abschnitte, in denen das Ventil im
    Training offen war (nur diese lassen sich schätzen)."""
    if d.abschnitt is None:
        return []
    offen = d.maske(*train) & (d.u > 0) & d.fit_ok
    return [f"u0_d{int(j)}" for j in np.unique(d.abschnitt[offen]) if j < rm.MAX_ABSCHNITTE]


def totbereich_zusatz(art: str, d, train, start: dict[str, float], zusatz: tuple[str, ...],
                      sd_abschnitt: float | None = None
                      ) -> tuple[dict[str, float], tuple[str, ...], list[str],
                                 Callable[[dict[str, float]], float] | None]:
    """Totbereich im MAP-Weg: (Startwerte, freie Zusatzgrößen, Namen der Abschnitts-
    Abweichungen, −log Prior).
    - "b": Raumwert + Abweichung je Kalibrier-Abschnitt mit Normal-Prior (Teil-Pooling),
    - "0": ein Raumwert mit Normal-Prior um 0 (Räume ohne erkennbaren Totbereich),
    - "": unverändert.
    `sd_abschnitt`: Breite des Priors der Abweichung je Abschnitt (Versuche im Labor; ohne
    Angabe `rm.PRIOR_SD_U0`)."""
    if art == "b":
        neu = totbereich_abschnitte(d, train)
        start = start | {n: start.get(n, 0.0) for n in neu} | {
            "u0": max(start.get("u0", 0.0), 0.05)}
        st = (rm.prior_totbereich if not sd_abschnitt
              else lambda w: rm.prior_totbereich(w, sd_abschnitt))
        return start, tuple(dict.fromkeys((*zusatz, "u0", *neu))), neu, st
    if art == "0":
        return (start | {"u0": start.get("u0", 0.0)}, tuple(dict.fromkeys((*zusatz, "u0"))), [],
                lambda w: 0.5 * (w.get("u0", 0.0) / rm.PRIOR_SD_U0) ** 2)
    return start, zusatz, [], None


def raum_fest_aus_gebaeude(g: dict | None) -> dict[str, float]:
    """Feste Größen je Raum aus den Gebäudedaten: relative Fensterfläche (Faktor am
    gemeinsamen Sonnenwert)."""
    return {"f_fenster": float(g["fenster_relativ"])} if g and "fenster_relativ" in g else {}

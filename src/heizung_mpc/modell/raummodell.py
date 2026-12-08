"""Graue Raummodelle mit 1–3 Wärmespeichern, schrittweise aufgebaut
(Vorgehen nach Bacher & Madsen 2011: einfachstes Modell zuerst, ein Speicher bzw.
Pfad kommt nur dazu, wenn der Likelihood-Quotienten-Test es rechtfertigt).

Zeit in Minuten, Raten in 1/min, Temperaturen in °C.

Allgemeine Form (linear im Zustand, weil u und a(t) bekannte Eingänge sind):
    x' = A(v) x + B w(t),   A(v) = A₀ + v·A₁,   w = [T_außen, Sonne, a(t), 1, v]
    v  = u^γ · a(t)  (u = Ventil/100 solange das Thermostat heizt, sonst 0)
    y  = T_Luft (Raumfühler)

Strukturen:
    L      T_a' = p_heiz·v − k_la·(T_a − T_außen) + g·Sonne + k_steig·a
    LH     + Heizkörper: T_h' = k_lade·v·(T_vor − T_h) − k_hl·(T_h − T_a),
             Luft erhält k_lh·(T_h − T_a) statt p_heiz·v
    LHW    + Wände als Speicher: T_w' = k_wl·(T_a − T_w), Luft −k_lw·(T_a − T_w)
    LHW+   + Verlust der Wände nach außen: T_w' … − k_wa·(T_w − T_außen)
    LHWr   Wände in Reihe (nur Verlust über die Wände, kein direkter) – nicht
           geschachtelt mit LHW, nur zum Vergleich (AIC)
    …d     + Störgrößen-Zustand d (unbekannte Zusatzwärme auf die Luft, K/min, ohne
           Eingangsdaten): T_a' += d, d' = 0 (Random Walk über sein Rauschen q_d)
    …dr    wie …d, aber d kehrt zu 0 zurück: d' = −d/τ_d

Für einen späteren EKF (z. B. Heizkörperleistung ~ ΔT^1,3) wird nur die Vorhersage
in `kalman_lauf` ersetzt (siehe kalman.py).

Diskretisierung exakt je Minute: F = e^A, G = ∫₀¹ e^(A s) ds an 2001 Stützstellen
v ∈ [0, 1] (Matrix-Exponential, bei Bedarf berechnet und gecacht), dazwischen linear
interpoliert (Fehler < 1e-7, glatt in den Parametern).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
from numba import njit

from .kalman import (
    aktualisiere_in,
    diskretisiere,
    log_likelihood_beitrag,
    mv,
    vorhersage_in,
)

T_VOR = 50.0  # °C, fest: legt nur den Maßstab von T_h fest
MAX_ABSCHNITTE = 12  # Kalibrier-Abschnitte je Raum mit eigenem Totbereich
# Annahme (nicht geschätzt): Die Totbereiche der Abschnitte streuen um den Raumwert mit dieser
# Standardabweichung (5 Prozentpunkte). Nach einer neuen Kalibrierung gilt der Raumwert.
PRIOR_SD_U0 = 0.05


@dataclass(frozen=True)
class Param:
    name: str
    lo: float
    hi: float
    log: bool
    start: float
    einheit: str
    text: str


PARAMETER: tuple[Param, ...] = (
    Param("p_heiz", 1e-3, 1.0, True, 0.05, "K/min", "Heizwirkung auf die Luft bei v = 1 (nur L)"),
    Param("tau_lade", 0.5, 30.0, True, 3.0, "min", "Ladezeit Heizkörper bei Ventil 100 %"),
    Param("tau_hk", 2.0, 120.0, True, 15.0, "min", "Abkühlzeit Heizkörper (Ventil zu)"),
    Param("r_h", 0.005, 20.0, True, 0.05, "–", "Wärmekapazität Heizkörper / Luft"),
    Param("tau_la", 30.0, 1e5, True, 3000.0, "min", "Verlust Luft → außen (direkt)"),
    Param("tau_lw", 1.0, 600.0, True, 30.0, "min", "Kopplung Luft → Wände (Luftseite)"),
    Param("r_w", 0.5, 500.0, True, 10.0, "–", "Wärmekapazität Wände / Luft"),
    Param("tau_wa", 300.0, 1e6, True, 20000.0, "min", "Verlust Wände → außen (Wandseite)"),
    Param("g_sonne", 0.0, 0.05, False, 0.002, "K/min", "Sonnengewinn bei voller Sonne"),
    Param("k_steig", 0.0, 0.03, False, 0.001, "K/min", "Steigleitung bei laufender Hausheizung"),
    Param("gamma", 0.2, 1.0, False, 0.5, "–", "Ventilkennlinie u^γ"),
    # Hausheizung
    Param("p_start", 21.5, 24.5, False, 23.0, "h", "Beginn Nachtpause"),
    Param("p_ende", 2.0, 5.5, False, 4.0, "h", "Ende Nachtpause"),
    Param("tau_ab", 5.0, 300.0, True, 30.0, "min", "Abklingen nach Pausenbeginn"),
    Param("tau_an", 5.0, 300.0, True, 60.0, "min", "Anlauf nach Pausenende"),
    # Tagesgang der Hausheizung: a(t) · max(0, 1 + c1·cos + s1·sin + c2·cos2 + s2·sin2)
    Param("a_c1", -0.6, 0.6, False, 0.0, "–", "Tagesgang Hausheizung cos(24 h)"),
    Param("a_s1", -0.6, 0.6, False, 0.0, "–", "Tagesgang Hausheizung sin(24 h)"),
    Param("a_c2", -0.6, 0.6, False, 0.0, "–", "Tagesgang Hausheizung cos(12 h)"),
    Param("a_s2", -0.6, 0.6, False, 0.0, "–", "Tagesgang Hausheizung sin(12 h)"),
    Param("totzeit", 0.0, 20.0, False, 3.0, "min", "Totzeit Ventilbefehl → Heizkörper"),
    # Totbereich des Ventils: unterhalb von u0 fließt nichts (TRVZB: Leerweg des Stifts),
    # wirksam = max(0, u − u0) / (1 − u0); 0 = kein Totbereich
    Param("u0", 0.0, 0.4, False, 0.1, "–", "Totbereich des Ventils (Anteil der Öffnung)"),
    # Totbereich je Kalibrier-Abschnitt: Abweichung vom Raumwert (mit Normal-Prior, siehe
    # PRIOR_SD_U0)
    *(Param(f"u0_d{j}", -0.25, 0.25, False, 0.0, "–", f"Totbereich: Abweichung Abschnitt {j}")
      for j in range(MAX_ABSCHNITTE)),
    # Steigleitung je Raum: eigener Anlauf/Verzögerung bei gemeinsamer Pause (optional)
    Param("steig_verz", -90.0, 120.0, False, 0.0, "min", "Verzögerung Steigleitung ggü. Pause"),
    Param("tau_steig", 3.0, 300.0, True, 30.0, "min", "Anlauf/Abklingen Steigleitung"),
    # Fühler meldet beim Überschreiten einer Stufengrenze: echte Temperatur liegt dann
    # um diesen Betrag in Gegenrichtung der Änderung (steigend: darunter)
    Param("fuehler_versatz", 0.0, 0.15, False, 0.05, "K", "Lage der Meldung zur Stufengrenze"),
    Param("k_nb", 0.0, 0.05, False, 0.002, "1/min", "Austausch mit den Nachbarräumen"),
    # Wärme aus den Nachbarwohnungen über die Hausheizung (∝ a(t), alle Räume, gemeinsam
    # geschätzt); getrennt von der Steigleitung k_steig (nur WZ und AZ)
    Param("k_nw", 0.0, 0.03, False, 0.002, "K/min", "Nachbarwohnungen über die Hausheizung"),
    # konstante Zusatzwärme (Geräte, Personen im Mittel, Nachbarn unabhängig von der Pause)
    Param("k_fest", 0.0, 0.0085, False, 0.0, "K/min", "konstante Zusatzwärme (bis 0,5 K/h)"),
    # Prozessrauschen (Standardabweichung je Minute)
    Param("q_h", 1e-3, 2.0, True, 0.05, "K/√min", "Rauschen Heizkörper"),
    Param("q_a", 1e-3, 0.3, True, 0.01, "K/√min", "Rauschen Luft"),
    Param("q_w", 1e-5, 0.05, True, 0.001, "K/√min", "Rauschen Wände"),
    # Störgrößen-Zustand (nur in den Strukturen …d und …dr): Rauschen je Minute und
    # Zeitkonstante der Rückkehr zu 0. Zur Größenordnung: 3e-4 K/min je √min lässt d in einer
    # Stunde um etwa 0,14 K/h wandern.
    # Bekannte Ereignisse (PLAN.md „Unerklärte Wärme erklären“), nur wenn ausdrücklich
    # geschätzt: Kalibrier-Stoß (Ventil fährt ganz auf, ohne dass HA es zeigt) und Lüften
    Param("kal_dauer", 0.0, 30.0, False, 3.0, "min", "Dauer des Kalibrier-Stoßes bei 100 %"),
    Param("k_fenster", 0.0, 0.05, False, 0.005, "1/min", "Zusatzverlust bei offenem Fenster"),
    Param("q_d", 1e-6, 0.01, True, 3e-4, "K/min/√min", "Rauschen Störgröße"),
    Param("tau_d", 10.0, 1e4, True, 240.0, "min", "Rückkehr der Störgröße zu 0"),
)
NAMEN = tuple(p.name for p in PARAMETER)
HAUSHEIZUNG = ("p_start", "p_ende", "tau_ab", "tau_an")
TAGESGANG = ("a_c1", "a_s1", "a_c2", "a_s2")
_GEMEINSAM = ("g_sonne", "k_steig", "gamma", *HAUSHEIZUNG)


@dataclass(frozen=True)
class Struktur:
    name: str
    text: str
    zustaende: tuple[str, ...]  # "h", "a", "w", "d"
    parameter: tuple[str, ...]
    vorgaenger: str | None  # geschachteltes kleineres Modell (für den LR-Test)

    @property
    def luft(self) -> int:
        return self.zustaende.index("a")


STRUKTUREN: dict[str, Struktur] = {
    s.name: s
    for s in (
        Struktur("L", "nur Luft", ("a",),
                 ("p_heiz", "tau_la", *_GEMEINSAM, "q_a"), None),
        Struktur("LH", "Luft + Heizkörper", ("h", "a"),
                 ("tau_lade", "tau_hk", "r_h", "tau_la", *_GEMEINSAM, "q_h", "q_a"), "L"),
        Struktur("LHT", "wie LH, mit Totzeit Ventil → Heizkörper", ("h", "a"),
                 ("tau_lade", "tau_hk", "r_h", "tau_la", *_GEMEINSAM, "q_h", "q_a", "totzeit"),
                 "LH"),
        Struktur("LHW", "Luft + Heizkörper + Wände (Speicher)", ("h", "a", "w"),
                 ("tau_lade", "tau_hk", "r_h", "tau_la", "tau_lw", "r_w", *_GEMEINSAM,
                  "q_h", "q_a", "q_w"), "LH"),
        Struktur("LHW+", "wie LHW, Wände verlieren zusätzlich nach außen", ("h", "a", "w"),
                 ("tau_lade", "tau_hk", "r_h", "tau_la", "tau_lw", "r_w", "tau_wa",
                  *_GEMEINSAM, "q_h", "q_a", "q_w"), "LHW"),
        Struktur("LHWT", "wie LHW, mit Totzeit Ventil → Heizkörper", ("h", "a", "w"),
                 ("tau_lade", "tau_hk", "r_h", "tau_la", "tau_lw", "r_w", *_GEMEINSAM,
                  "q_h", "q_a", "q_w", "totzeit"), "LHW"),
        Struktur("LHWT+", "wie LHWT, Wände verlieren zusätzlich nach außen", ("h", "a", "w"),
                 ("tau_lade", "tau_hk", "r_h", "tau_la", "tau_lw", "r_w", "tau_wa",
                  *_GEMEINSAM, "q_h", "q_a", "q_w", "totzeit"), "LHWT"),
        Struktur("LHWr", "Wände in Reihe: Verlust nur über die Wände", ("h", "a", "w"),
                 ("tau_lade", "tau_hk", "r_h", "tau_lw", "r_w", "tau_wa", *_GEMEINSAM,
                  "q_h", "q_a", "q_w"), None),
    )
}
# Störgrößen-Zustand als vierter Zustand, auf den Strukturen der aktiven Rezepte:
# …d = Random Walk, …dr = mit Rückkehr zu 0 (PLAN.md „Störgrößen-Zustand“, C1 und C2)
for _basis in ("LHW", "LHWT"):
    _b = STRUKTUREN[_basis]
    STRUKTUREN[_basis + "d"] = Struktur(
        _basis + "d", f"wie {_basis}, mit Störgrößen-Zustand (Random Walk)",
        (*_b.zustaende, "d"), (*_b.parameter, "q_d"), _basis)
    STRUKTUREN[_basis + "dr"] = Struktur(
        _basis + "dr", f"wie {_basis}, mit Störgrößen-Zustand, der zu 0 zurückkehrt",
        (*_b.zustaende, "d"), (*_b.parameter, "q_d", "tau_d"), _basis + "d")
# Hinweis: L ist der Grenzfall von LH mit unendlich schnellem Heizkörper (Randlage);
# der χ²-Test ist dort nur näherungsweise gültig. Gleiches gilt für Parameter am Rand.


# Weite Grenzen für die Schätzung mit Priors (MAP): nur was physikalisch unmöglich ist, bleibt
# ausgeschlossen. Was dort an eine Grenze läuft, ist eine Warnung, kein Ergebnis.
GRENZEN_WEIT: dict[str, tuple[float, float]] = {
    "p_heiz": (1e-4, 5.0), "tau_lade": (0.2, 240.0), "tau_hk": (1.0, 1000.0),
    "r_h": (1e-3, 200.0), "tau_la": (10.0, 1e6), "tau_lw": (0.3, 1e4), "r_w": (0.1, 1e4),
    "tau_wa": (60.0, 1e7), "g_sonne": (0.0, 0.3), "k_steig": (0.0, 0.2), "gamma": (0.05, 3.0),
    "totzeit": (0.0, 30.0), "u0": (0.0, 0.6), "fuehler_versatz": (0.0, 0.2),
    "k_nb": (0.0, 0.3), "k_nw": (0.0, 0.2), "k_fest": (0.0, 0.05),
    "q_h": (1e-4, 10.0), "q_a": (1e-4, 1.0), "q_w": (1e-6, 1.0),
    "q_d": (1e-7, 0.05), "tau_d": (5.0, 1e5), "k_fenster": (0.0, 0.2),
}
_weit = False


def setze_weite_grenzen(an: bool) -> bool:
    """Grenzen der Optimierung umschalten (je Prozess; Rechenprozesse setzen es selbst).
    Rückgabe: der vorherige Zustand (zum Zurückstellen)."""
    global _weit
    alt = _weit
    _weit = an
    return alt


class eigene_grenzen:
    """Für die Dauer des Blocks einzelne weite Grenzen ersetzen (z. B. Rauschgrenzen)."""

    def __init__(self, grenzen: dict | None) -> None:
        self.neu = {n: (float(v[0]), float(v[1])) for n, v in (grenzen or {}).items()}

    def __enter__(self) -> None:
        self.alt = {n: GRENZEN_WEIT[n] for n in self.neu}
        GRENZEN_WEIT.update(self.neu)

    def __exit__(self, *args) -> None:
        GRENZEN_WEIT.update(self.alt)


@contextmanager
def weite_grenzen(eigene: dict | None = None) -> Iterator[None]:
    """Für die Dauer des Blocks mit den weiten Grenzen rechnen, auf Wunsch mit einzelnen
    eigenen (Name → [lo, hi]). Danach gilt wieder der Zustand von vorher."""
    vorher = setze_weite_grenzen(True)
    try:
        with eigene_grenzen(eigene):
            yield
    finally:
        setze_weite_grenzen(vorher)


def grenzen(name: str) -> tuple[float, float]:
    p = PARAMETER[NAMEN.index(name)]
    if _weit and name in GRENZEN_WEIT:
        return GRENZEN_WEIT[name]
    return p.lo, p.hi


def z_aus_wert(name: str, wert: float) -> float:
    """Natürlicher Wert → normierter Optimierungswert in [0, 1]."""
    p = PARAMETER[NAMEN.index(name)]
    lo, hi = grenzen(name)
    if p.log:
        return (np.log(wert) - np.log(lo)) / (np.log(hi) - np.log(lo))
    return (wert - lo) / (hi - lo)


def wert_aus_z(name: str, z: float) -> float:
    p = PARAMETER[NAMEN.index(name)]
    lo, hi = grenzen(name)
    if p.log:
        return float(np.exp(np.log(lo) + z * (np.log(hi) - np.log(lo))))
    return float(lo + z * (hi - lo))


def ableitung_wert_nach_z(name: str, wert: float) -> float:
    p = PARAMETER[NAMEN.index(name)]
    lo, hi = grenzen(name)
    return wert * (np.log(hi) - np.log(lo)) if p.log else hi - lo


# nur vorhanden, wenn ausdrücklich geschätzt
OPTIONAL = ("steig_verz", "tau_steig", *(f"u0_d{j}" for j in range(MAX_ABSCHNITTE)),
            "q_d", "tau_d", "kal_dauer", "k_fenster")


def startwerte() -> dict[str, float]:
    w = {p.name: p.start for p in PARAMETER if p.name not in OPTIONAL}
    w["fuehler_versatz"] = 0.0  # neutral, solange nicht geschätzt
    w["k_nb"] = 0.0
    w["k_nw"] = 0.0
    w["k_fest"] = 0.0
    w["u0"] = 0.0
    return w


def matrizen(s: Struktur, w: dict[str, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A₀, A₁, B (Eingänge w = [T_außen, Sonne, a, 1, v, T_Nachbarn]) für Struktur s."""
    n = len(s.zustaende)
    a0 = np.zeros((n, n))
    a1 = np.zeros((n, n))
    b = np.zeros((n, 6))
    ia = s.luft
    k_la = 1.0 / w["tau_la"] if "tau_la" in s.parameter else 0.0
    a0[ia, ia] -= k_la
    b[ia, 0] += k_la
    # Sonne: Faktor × relative Fensterfläche des Raums (f_fenster, fest aus den Gebäudedaten;
    # ohne Angabe 1). So kann ein gemeinsamer Sonnenfaktor für alle Räume geschätzt werden.
    b[ia, 1] = w["g_sonne"] * w.get("f_fenster", 1.0)
    b[ia, 2] = w["k_steig"] + w.get("k_nw", 0.0)  # beide ∝ a(t), siehe Param k_nw
    b[ia, 3] = w.get("k_fest", 0.0)  # konstante Zusatzwärme (Eingang 3 ist konstant 1)
    k_nb = w.get("k_nb", 0.0)  # Austausch mit den Nachbarräumen (Türen, Innenwände)
    a0[ia, ia] -= k_nb
    b[ia, 5] = k_nb
    if "h" in s.zustaende:
        ih = s.zustaende.index("h")
        k_lade, k_hl = 1.0 / w["tau_lade"], 1.0 / w["tau_hk"]
        k_lh = k_hl * w["r_h"]
        a0[ih, ih] = -k_hl
        a0[ih, ia] = k_hl
        a1[ih, ih] = -k_lade
        b[ih, 4] = k_lade * T_VOR
        a0[ia, ih] = k_lh
        a0[ia, ia] -= k_lh
    else:
        b[ia, 4] = w["p_heiz"]
    if "w" in s.zustaende:
        iw = s.zustaende.index("w")
        k_lw = 1.0 / w["tau_lw"]
        k_wl = k_lw / w["r_w"]
        # Wandverlust: Teil der Struktur (LHW+) oder per Schalter `wandverlust` (aus den
        # Nächten festgelegt, siehe modell/nacht.py) bei LHW/LHWT
        k_wa = 1.0 / w["tau_wa"] if ("tau_wa" in s.parameter
                                     or w.get("wandverlust", 0.0) > 0.5) else 0.0
        a0[ia, ia] -= k_lw
        a0[ia, iw] = k_lw
        a0[iw, ia] = k_wl
        a0[iw, iw] = -(k_wl + k_wa)
        b[iw, 0] = k_wa
    if "d" in s.zustaende:  # Störgröße: Zusatzwärme auf die Luft in K/min
        i_d = s.zustaende.index("d")
        a0[ia, i_d] = 1.0
        if "tau_d" in s.parameter:
            a0[i_d, i_d] = -1.0 / w["tau_d"]
    return a0, a1, b


def rauschen(s: Struktur, w: dict[str, float]) -> np.ndarray:
    return np.array([w[{"h": "q_h", "a": "q_a", "w": "q_w", "d": "q_d"}[z]]
                     for z in s.zustaende])


# Anfangsunsicherheit der Störgröße: 0,5 K/h (als K/min, quadriert)
VAR_D0 = (0.5 / 60.0) ** 2


def anfangs_kovarianz(s: Struktur) -> np.ndarray:
    return np.diag([{"h": 25.0, "a": 0.25, "w": 4.0, "d": VAR_D0}[z] for z in s.zustaende])


def anfangszustand(s: Struktur, t0: float) -> np.ndarray:
    """Startwert des Filters: alle Speicher auf der ersten Raumtemperatur, die Störgröße 0."""
    return np.array([0.0 if z == "d" else t0 for z in s.zustaende])


# ---------------------------------------------------------------- numba-Kern


def totbereich(u: np.ndarray, u0: float | np.ndarray) -> np.ndarray:
    """Wirksame Öffnung mit Totbereich: max(0, u − u0) / (1 − u0); u0 = 0 lässt u unverändert.
    u0 darf je Minute verschieden sein (Kalibrier-Abschnitte)."""
    if np.ndim(u0) == 0:
        if u0 <= 0:
            return u
        return np.clip(u - u0, 0.0, None) / (1.0 - u0)
    u0 = np.clip(u0, 0.0, 0.6)
    return np.clip(u - u0, 0.0, None) / (1.0 - u0)


def totbereich_verlauf(w: dict[str, float], abschnitt: np.ndarray | None) -> float | np.ndarray:
    """Totbereich je Minute: Raumwert + Abweichung des Kalibrier-Abschnitts. Ohne Abschnitts-
    Parameter der einfache Raumwert (Zahl). Eine Abhängigkeit vom Leerweg des Thermostats
    (Variante c) wurde im Walk-Forward geprüft und brachte nichts Belegbares – gestrichen."""
    u0 = w.get("u0", 0.0)
    deltas = {int(n[4:]): v for n, v in w.items() if n.startswith("u0_d")}
    if abschnitt is None or not deltas:
        return u0
    verlauf = np.full(len(abschnitt), u0)
    for j, v in deltas.items():
        verlauf[abschnitt == j] += v
    return verlauf


def prior_totbereich(w: dict[str, float]) -> float:
    """−log-Prior der Abschnitts-Abweichungen: Σ δ² / (2·PRIOR_SD_U0²)."""
    return sum(v * v for n, v in w.items() if n.startswith("u0_d")) / (2 * PRIOR_SD_U0**2)


def kalibrier_stoss(u: np.ndarray, minuten: np.ndarray, dauer: float) -> np.ndarray:
    """Wirksame Öffnung mit Kalibrier-Stoß: In den `dauer` Minuten vor jedem Kalibrierzeitpunkt
    (Positionen `minuten`) steht das Ventil ganz offen; der angebrochene Teil einer Minute
    zählt anteilig. Der Zeitpunkt ist der, an dem die neuen Kalibrierwerte gemeldet werden –
    das Öffnen liegt davor."""
    if dauer <= 0 or len(minuten) == 0:
        return u
    u = u.copy()
    ganz = int(np.floor(dauer))
    rest = dauer - ganz
    for i in minuten:
        a = max(int(i) - ganz, 0)
        u[a:int(i)] = 1.0
        if rest > 0 and a - 1 >= 0:
            u[a - 1] = max(u[a - 1], rest)
    return u


def verzoegert(u: np.ndarray, totzeit: float) -> np.ndarray:
    """Ventilbefehl um `totzeit` Minuten verzögert (linear zwischen ganzen Minuten)."""
    if totzeit <= 0:
        return u
    k = int(np.floor(totzeit))
    f = totzeit - k
    u1 = np.concatenate([np.zeros(k), u[: len(u) - k]]) if k else u
    u2 = np.concatenate([np.zeros(k + 1), u[: len(u) - k - 1]])
    return (1 - f) * u1 + f * u2


def _tagesgang(w: dict[str, float]) -> tuple[float, ...]:
    return tuple(w.get(n, 0.0) for n in TAGESGANG)


def hausheizung(minute_tag: np.ndarray, w: dict[str, float]) -> np.ndarray:
    return hausheizung_verlauf(minute_tag, w["p_start"], w["p_ende"], w["tau_ab"], w["tau_an"],
                               *_tagesgang(w))


def steigleitung(minute_tag: np.ndarray, w: dict[str, float], a_arr: np.ndarray) -> np.ndarray:
    """Verlauf für die Steigleitung: gleiche Pause wie die Hausheizung, aber eigene
    Verzögerung und eigener Anlauf (falls geschätzt), sonst = a(t)."""
    if "tau_steig" not in w:
        return a_arr
    m = np.mod(minute_tag - w["steig_verz"], 1440.0)
    return hausheizung_verlauf(m, w["p_start"], w["p_ende"], w["tau_steig"], w["tau_steig"],
                               *_tagesgang(w))


@njit(cache=True, nogil=True)
def hausheizung_verlauf(
    minute_tag: np.ndarray, p_start: float, p_ende: float, tau_ab: float, tau_an: float,
    c1: float = 0.0, s1: float = 0.0, c2: float = 0.0, s2: float = 0.0,
) -> np.ndarray:
    """a(t) je Minute. Anteil φ der Minute in der Pause (glatt in p_start/p_ende):
    a ← a·e^(−φ/τ_ab), danach a ← 1 − (1 − a)·e^(−(1−φ)/τ_an).
    Danach Tagesgang: a · max(0, 1 + c1·cos ω + s1·sin ω + c2·cos 2ω + s2·sin 2ω), ω = 2π·h/24."""
    n = minute_tag.shape[0]
    a_arr = np.empty(n)
    s = p_start * 60.0
    e = p_ende * 60.0 + 1440.0  # Pause geht über Mitternacht
    a = 1.0
    for i in range(n):
        m0 = minute_tag[i]
        phi = 0.0
        for verschiebung in (-1440.0, 0.0, 1440.0):
            lo = max(m0 + verschiebung, s)
            hi = min(m0 + verschiebung + 1.0, e)
            if hi > lo:
                phi += hi - lo
        phi = min(phi, 1.0)
        om = 2.0 * np.pi * m0 / 1440.0
        fak = 1.0 + c1 * np.cos(om) + s1 * np.sin(om) + c2 * np.cos(2 * om) + s2 * np.sin(2 * om)
        a_arr[i] = a * max(fak, 0.0)  # Wert zu Beginn der Minute
        a = a * np.exp(-phi / tau_ab)
        a = 1.0 - (1.0 - a) * np.exp(-(1.0 - phi) / tau_an)
    return a_arr


@njit(cache=True, nogil=True)
def stellgroesse(gamma: float, u: np.ndarray, a_arr: np.ndarray) -> np.ndarray:
    v = np.empty(u.shape[0])
    for i in range(u.shape[0]):
        v[i] = (u[i] ** gamma) * a_arr[i] if u[i] > 0 else 0.0
    return v


STUETZ = 2000  # Stützstellen-Intervalle für v ∈ [0, 1]


@njit(cache=True, nogil=True)
def _neuer_cache(nz):
    """Leerer Cache für F, G an den Stützstellen (wird bei Bedarf gefüllt)."""
    return (np.zeros((STUETZ + 1, nz, nz)), np.zeros((STUETZ + 1, nz, nz)),
            np.zeros(STUETZ + 1, dtype=np.bool_))


@njit(cache=True, nogil=True)
def _fg(a0, a1, v, cache):
    """F, G für v: lineare Interpolation zwischen exakt berechneten Stützstellen."""
    nz = a0.shape[0]
    f = np.empty((nz, nz))
    g = np.empty((nz, nz))
    _fg_in(a0, a1, v, cache, f, g)
    return f, g


@njit(cache=True, nogil=True)
def _fg_in(a0, a1, v, cache, f, g):
    """Wie `_fg`, schreibt aber in vorhandene Felder f, g (keine neuen Arrays je Minute)."""
    f_cache, g_cache, ok = cache
    pos = min(max(v, 0.0), 1.0) * STUETZ
    i0 = min(int(pos), STUETZ - 1)
    w = pos - i0
    for i in (i0, i0 + 1):
        if not ok[i]:
            fi, gi = diskretisiere(a0 + (i / STUETZ) * a1)
            f_cache[i] = fi
            g_cache[i] = gi
            ok[i] = True
    nz = f.shape[0]
    for r in range(nz):
        for c in range(nz):
            f[r, c] = (1.0 - w) * f_cache[i0, r, c] + w * f_cache[i0 + 1, r, c]
            g[r, c] = (1.0 - w) * g_cache[i0, r, c] + w * g_cache[i0 + 1, r, c]


# Nichtlineare Wärmeabgabe des Heizkörpers (Knudsen et al. 2024): Q ∝ ΔT^n mit ΔT = T_h − T_a.
# Die Kopplung Heizkörper ↔ Luft wird je Minute mit m = (ΔT/DT_REF)^(n−1) skaliert (ΔT am
# Minutenbeginn, nach unten auf DT_MIN begrenzt). Bei ΔT = DT_REF gilt die lineare Kopplung
# (τ_hk, r_h). n = 1 (Standard) ist das lineare Modell und rechnet wie bisher über die
# Stützstellen. Die Kovarianz wird mit derselben Matrix fortgeschrieben (nicht mit der
# vollen Ableitung): eine Näherung wie beim erweiterten Kalman-Filter, nur gröber.
DT_REF = 30.0
DT_MIN = 2.0
M_STUFEN = 200.0  # m wird auf 1/200 gerundet; nur bei Änderung wird neu diskretisiert


@njit(cache=True, nogil=True)
def _kopplung(x, ia, hk_exp):
    """Gerundeter Skalierungsfaktor m der Kopplung Heizkörper (Zustand 0) ↔ Luft."""
    dt = max(abs(x[0] - x[ia]), DT_MIN)
    return np.round((dt / DT_REF) ** (hk_exp - 1.0) * M_STUFEN) / M_STUFEN


@njit(cache=True, nogil=True)
def _fg_nl(a0, a1, v, m, ia, a_eff, f, g):
    """F, G für A₀ + v·A₁ mit um m skalierter Kopplung Heizkörper ↔ Luft (ohne Stützstellen)."""
    nz = a0.shape[0]
    for r in range(nz):
        for c in range(nz):
            a_eff[r, c] = a0[r, c] + v * a1[r, c]
    k_hl = a0[0, ia]  # Heizkörper kühlt zur Luft ab
    k_lh = a0[ia, 0]  # Luft wird vom Heizkörper erwärmt
    a_eff[0, 0] -= (m - 1.0) * k_hl
    a_eff[0, ia] += (m - 1.0) * k_hl
    a_eff[ia, 0] += (m - 1.0) * k_lh
    a_eff[ia, ia] -= (m - 1.0) * k_lh
    fi, gi = diskretisiere(a_eff)
    for r in range(nz):
        for c in range(nz):
            f[r, c] = fi[r, c]
            g[r, c] = gi[r, c]


@njit(cache=True, nogil=True)
def _eingang(b, t_aussen, sonne, a, v, t_nb):
    return mv(b, np.array([t_aussen, sonne, a, 1.0, v, t_nb]))


@njit(cache=True, nogil=True)
def kalman_lauf(a0, a1, b, ia, gamma, u, a_arr, a_st, t_aussen, sonne, t_nb, y, sigma, ll_maske,
                x0, p0, qdiag, speichern, hk_exp=1.0):
    """Kalman-Filter über alle Minuten. Index i = Zeitpunkt t_i (Minutenbeginn).

    Vorhersage von t_{i-1} nach t_i mit den Eingängen der Minute i-1, dann Messupdate
    mit y[i] (NaN = keine Messung) auf Zustand `ia` (Luft).
    Rückgabe: (log L, Anzahl Messungen, Zustände, volle Kovarianzen, Innovationen,
    Innovationsvarianzen); die Verläufe nur mit `speichern`, sonst Länge 1.

    Alle Schritte rechnen an Ort und Stelle (keine Arrays je Minute); F, G werden nur neu
    interpoliert, wenn sich v ändert. Die Zahlen sind identisch zur einfachen Fassung.
    """
    n = u.shape[0]
    nz = a0.shape[0]
    v = stellgroesse(gamma, u, a_arr)
    cache = _neuer_cache(nz)
    q = np.diag(qdiag * qdiag)
    h = np.zeros(nz)
    h[ia] = 1.0
    m = n if speichern else 1
    xs = np.full((m, nz), np.nan)
    ps = np.full((m, nz, nz), np.nan)
    innov = np.full(m, np.nan)
    svar = np.full(m, np.nan)
    x = x0.copy()
    p = p0.copy()
    f = np.empty((nz, nz))
    g = np.empty((nz, nz))
    ein = np.empty(6)
    ein[3] = 1.0
    d = np.empty(nz)
    xt = np.empty(nz)
    ph = np.empty(nz)
    kv = np.empty(nz)
    t1 = np.empty((nz, nz))
    t2 = np.empty((nz, nz))
    ikh = np.empty((nz, nz))
    v_alt = np.nan
    nl = hk_exp != 1.0 and ia > 0  # nichtlinearer Heizkörper (nur mit Zustand „h“)
    m_alt = np.nan
    a_eff = np.empty((nz, nz))
    ll = 0.0
    n_mess = 0
    for i in range(n):
        if i > 0:
            if nl:
                m_k = _kopplung(x, ia, hk_exp)
                if v[i - 1] != v_alt or m_k != m_alt:
                    _fg_nl(a0, a1, v[i - 1], m_k, ia, a_eff, f, g)
                    v_alt = v[i - 1]
                    m_alt = m_k
            elif v[i - 1] != v_alt:
                _fg_in(a0, a1, v[i - 1], cache, f, g)
                v_alt = v[i - 1]
            ein[0] = t_aussen[i - 1]
            ein[1] = sonne[i - 1]
            ein[2] = a_st[i - 1]
            ein[4] = v[i - 1]
            ein[5] = t_nb[i - 1]
            vorhersage_in(x, p, f, g, b, ein, q, d, xt, t1, True)
        if not np.isnan(y[i]):
            e, s = aktualisiere_in(x, p, h, y[i], sigma[i], ph, kv, ikh, t1, t2)
            if ll_maske[i]:
                ll += log_likelihood_beitrag(e, s)
                n_mess += 1
            if speichern:
                innov[i] = e
                svar[i] = s
        if speichern:
            xs[i] = x
            ps[i] = p
    return ll, n_mess, xs, ps, innov, svar


@njit(cache=True, nogil=True)
def simuliere(a0, a1, b, gamma, u, a_arr, a_st, t_aussen, sonne, t_nb, start, x0, schritte):
    """Freier Lauf (ohne Messungen) ab Index `start` mit Zustand x0.
    Ergebnis[k] = Zustand bei start + k."""
    n = u.shape[0]
    nz = a0.shape[0]
    v = stellgroesse(gamma, u, a_arr)
    cache = _neuer_cache(nz)
    out = np.full((schritte + 1, nz), np.nan)
    x = x0.copy()
    out[0] = x
    for k in range(schritte):
        i = start + k
        if i >= n - 1:
            break
        f, g = _fg(a0, a1, v[i], cache)
        x = mv(f, x) + mv(g, _eingang(b, t_aussen[i], sonne[i], a_st[i], v[i], t_nb[i]))
        out[k + 1] = x
    return out


@njit(cache=True, nogil=True)
def vorhersagen_mehrere(a0, a1, b, ia, gamma, u, a_arr, a_st, t_aussen, sonne, t_nb, starts, xs,
                        ps, qdiag, horizonte, mit_varianz, v_eigen, hk_exp=1.0):
    """Vorhersage der Luft für mehrere Horizonte (aufsteigend) ab jedem Start, freier Lauf
    ab dem gefilterten Zustand xs[start]. Mit Varianz (P ← F P Fᵀ + Q, ab ps[start]), wenn
    gewünscht. Die Nachbartemperatur bleibt auf ihrem Wert beim Start (Zukunft unbekannt).
    `v_eigen` (Starts × längster Horizont): eigene Stellgröße je Start und Minute statt der
    tatsächlichen (z. B. „Ventil bleibt wie jetzt“); leer (0 Zeilen) = die tatsächliche."""
    n = u.shape[0]
    nz = a0.shape[0]
    nh = horizonte.shape[0]
    hmax = horizonte[nh - 1]
    v = stellgroesse(gamma, u, a_arr)
    cache = _neuer_cache(nz)
    q = np.diag(qdiag * qdiag)
    mittel = np.full((starts.shape[0], nh), np.nan)
    varianz = np.full((starts.shape[0], nh), np.nan)
    f = np.empty((nz, nz))
    g = np.empty((nz, nz))
    ein = np.empty(6)
    ein[3] = 1.0
    d = np.empty(nz)
    xt = np.empty(nz)
    t1 = np.empty((nz, nz))
    x = np.empty(nz)
    p = np.zeros((nz, nz))
    v_alt = np.nan
    eigen = v_eigen.shape[0] > 0
    nl = hk_exp != 1.0 and ia > 0
    m_alt = np.nan
    a_eff = np.empty((nz, nz))
    for j in range(starts.shape[0]):
        s0 = starts[j]
        for r in range(nz):
            x[r] = xs[s0, r]
            for c in range(nz):
                p[r, c] = ps[s0, r, c] if mit_varianz else 0.0
        hi = 0
        for k in range(1, hmax + 1):
            i = s0 + k - 1
            if i >= n - 1:
                break
            vi = v_eigen[j, k - 1] if eigen else v[i]
            if nl:
                m_k = _kopplung(x, ia, hk_exp)
                if vi != v_alt or m_k != m_alt:
                    _fg_nl(a0, a1, vi, m_k, ia, a_eff, f, g)
                    v_alt = vi
                    m_alt = m_k
            elif vi != v_alt:
                _fg_in(a0, a1, vi, cache, f, g)
                v_alt = vi
            ein[0] = t_aussen[i]
            ein[1] = sonne[i]
            ein[2] = a_st[i]
            ein[4] = vi
            ein[5] = t_nb[s0]
            vorhersage_in(x, p, f, g, b, ein, q, d, xt, t1, mit_varianz)
            if k == horizonte[hi]:
                mittel[j, hi] = x[ia]
                varianz[j, hi] = p[ia, ia]
                hi += 1
                if hi >= nh:
                    break
    return mittel, varianz


@njit(cache=True, nogil=True)
def simuliere_rauschen(a0, a1, b, ia, gamma, u, a_arr, a_st, t_aussen, sonne, t_nb, x0, qdiag,
                       rausch, hk_exp=1.0):
    """Luft-Temperatur eines Laufs, in dem das Modell exakt stimmt: freier Lauf mit den
    gegebenen Eingängen plus Prozessrauschen (`rausch`: Standardnormal, Form (n, Zustände)).
    Für die Referenz der Residuendiagnose."""
    n = u.shape[0]
    nz = a0.shape[0]
    v = stellgroesse(gamma, u, a_arr)
    cache = _neuer_cache(nz)
    q = np.zeros((nz, nz))
    f = np.empty((nz, nz))
    g = np.empty((nz, nz))
    ein = np.empty(6)
    ein[3] = 1.0
    d = np.empty(nz)
    xt = np.empty(nz)
    t1 = np.empty((nz, nz))
    p = np.zeros((nz, nz))
    x = x0.copy()
    luft = np.empty(n)
    nl = hk_exp != 1.0 and ia > 0
    a_eff = np.empty((nz, nz))
    for i in range(n):
        luft[i] = x[ia]
        if nl:
            _fg_nl(a0, a1, v[i], _kopplung(x, ia, hk_exp), ia, a_eff, f, g)
        else:
            _fg_in(a0, a1, v[i], cache, f, g)
        ein[0] = t_aussen[i]
        ein[1] = sonne[i]
        ein[2] = a_st[i]
        ein[4] = v[i]
        ein[5] = t_nb[i]
        vorhersage_in(x, p, f, g, b, ein, q, d, xt, t1, False)
        for r in range(nz):
            x[r] += qdiag[r] * rausch[i, r]
    return luft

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

Für einen späteren EKF (z. B. Heizkörperleistung ~ ΔT^1,3) wird nur die Vorhersage
in `kalman_lauf` ersetzt (siehe kalman.py).

Diskretisierung exakt je Minute: F = e^A, G = ∫₀¹ e^(A s) ds an 2001 Stützstellen
v ∈ [0, 1] (Matrix-Exponential, bei Bedarf berechnet und gecacht), dazwischen linear
interpoliert (Fehler < 1e-7, glatt in den Parametern).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from .kalman import aktualisiere, diskretisiere, log_likelihood_beitrag, mv, vorhersage_linear

T_VOR = 50.0  # °C, fest: legt nur den Maßstab von T_h fest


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
    # Steigleitung je Raum: eigener Anlauf/Verzögerung bei gemeinsamer Pause (optional)
    Param("steig_verz", -90.0, 120.0, False, 0.0, "min", "Verzögerung Steigleitung ggü. Pause"),
    Param("tau_steig", 3.0, 300.0, True, 30.0, "min", "Anlauf/Abklingen Steigleitung"),
    # Fühler meldet beim Überschreiten einer Stufengrenze: echte Temperatur liegt dann
    # um diesen Betrag in Gegenrichtung der Änderung (steigend: darunter)
    Param("fuehler_versatz", 0.0, 0.15, False, 0.05, "K", "Lage der Meldung zur Stufengrenze"),
    Param("k_nb", 0.0, 0.05, False, 0.002, "1/min", "Austausch mit den Nachbarräumen"),
    # Prozessrauschen (Standardabweichung je Minute)
    Param("q_h", 1e-3, 2.0, True, 0.05, "K/√min", "Rauschen Heizkörper"),
    Param("q_a", 1e-3, 0.3, True, 0.01, "K/√min", "Rauschen Luft"),
    Param("q_w", 1e-5, 0.05, True, 0.001, "K/√min", "Rauschen Wände"),
)
NAMEN = tuple(p.name for p in PARAMETER)
HAUSHEIZUNG = ("p_start", "p_ende", "tau_ab", "tau_an")
TAGESGANG = ("a_c1", "a_s1", "a_c2", "a_s2")
_GEMEINSAM = ("g_sonne", "k_steig", "gamma", *HAUSHEIZUNG)


@dataclass(frozen=True)
class Struktur:
    name: str
    text: str
    zustaende: tuple[str, ...]  # "h", "a", "w"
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
        Struktur("LHW", "Luft + Heizkörper + Wände (Speicher)", ("h", "a", "w"),
                 ("tau_lade", "tau_hk", "r_h", "tau_la", "tau_lw", "r_w", *_GEMEINSAM,
                  "q_h", "q_a", "q_w"), "LH"),
        Struktur("LHW+", "wie LHW, Wände verlieren zusätzlich nach außen", ("h", "a", "w"),
                 ("tau_lade", "tau_hk", "r_h", "tau_la", "tau_lw", "r_w", "tau_wa",
                  *_GEMEINSAM, "q_h", "q_a", "q_w"), "LHW"),
        Struktur("LHWT", "wie LHW, mit Totzeit Ventil → Heizkörper", ("h", "a", "w"),
                 ("tau_lade", "tau_hk", "r_h", "tau_la", "tau_lw", "r_w", *_GEMEINSAM,
                  "q_h", "q_a", "q_w", "totzeit"), "LHW"),
        Struktur("LHWr", "Wände in Reihe: Verlust nur über die Wände", ("h", "a", "w"),
                 ("tau_lade", "tau_hk", "r_h", "tau_lw", "r_w", "tau_wa", *_GEMEINSAM,
                  "q_h", "q_a", "q_w"), None),
    )
}
# Hinweis: L ist der Grenzfall von LH mit unendlich schnellem Heizkörper (Randlage);
# der χ²-Test ist dort nur näherungsweise gültig. Gleiches gilt für Parameter am Rand.


def z_aus_wert(name: str, wert: float) -> float:
    """Natürlicher Wert → normierter Optimierungswert in [0, 1]."""
    p = PARAMETER[NAMEN.index(name)]
    if p.log:
        return (np.log(wert) - np.log(p.lo)) / (np.log(p.hi) - np.log(p.lo))
    return (wert - p.lo) / (p.hi - p.lo)


def wert_aus_z(name: str, z: float) -> float:
    p = PARAMETER[NAMEN.index(name)]
    if p.log:
        return float(np.exp(np.log(p.lo) + z * (np.log(p.hi) - np.log(p.lo))))
    return float(p.lo + z * (p.hi - p.lo))


def ableitung_wert_nach_z(name: str, wert: float) -> float:
    p = PARAMETER[NAMEN.index(name)]
    return wert * (np.log(p.hi) - np.log(p.lo)) if p.log else p.hi - p.lo


OPTIONAL = ("steig_verz", "tau_steig")  # nur vorhanden, wenn ausdrücklich geschätzt


def startwerte() -> dict[str, float]:
    w = {p.name: p.start for p in PARAMETER if p.name not in OPTIONAL}
    w["fuehler_versatz"] = 0.0  # neutral, solange nicht geschätzt
    w["k_nb"] = 0.0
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
    b[ia, 1] = w["g_sonne"]
    b[ia, 2] = w["k_steig"]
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
        k_wa = 1.0 / w["tau_wa"] if "tau_wa" in s.parameter else 0.0
        a0[ia, ia] -= k_lw
        a0[ia, iw] = k_lw
        a0[iw, ia] = k_wl
        a0[iw, iw] = -(k_wl + k_wa)
        b[iw, 0] = k_wa
    return a0, a1, b


def rauschen(s: Struktur, w: dict[str, float]) -> np.ndarray:
    return np.array([w[{"h": "q_h", "a": "q_a", "w": "q_w"}[z]] for z in s.zustaende])


def anfangs_kovarianz(s: Struktur) -> np.ndarray:
    return np.diag([{"h": 25.0, "a": 0.25, "w": 4.0}[z] for z in s.zustaende])


# ---------------------------------------------------------------- numba-Kern


def verzoegert(u: np.ndarray, totzeit: float) -> np.ndarray:
    """Ventilbefehl um `totzeit` Minuten verzögert (linear zwischen ganzen Minuten)."""
    if totzeit <= 0:
        return u
    k = int(np.floor(totzeit))
    f = totzeit - k
    u1 = np.concatenate([np.zeros(k), u[: len(u) - k]]) if k else u
    u2 = np.concatenate([np.zeros(k + 1), u[: len(u) - k - 1]])
    return (1 - f) * u1 + f * u2


def hausheizung(minute_tag: np.ndarray, w: dict[str, float]) -> np.ndarray:
    return hausheizung_verlauf(minute_tag, w["p_start"], w["p_ende"], w["tau_ab"], w["tau_an"],
                               w.get("a_c1", 0.0), w.get("a_s1", 0.0), w.get("a_c2", 0.0),
                               w.get("a_s2", 0.0))


def steigleitung(minute_tag: np.ndarray, w: dict[str, float], a_arr: np.ndarray) -> np.ndarray:
    """Verlauf für die Steigleitung: gleiche Pause wie die Hausheizung, aber eigene
    Verzögerung und eigener Anlauf (falls geschätzt), sonst = a(t)."""
    if "tau_steig" not in w:
        return a_arr
    m = np.mod(minute_tag - w["steig_verz"], 1440.0)
    return hausheizung_verlauf(m, w["p_start"], w["p_ende"], w["tau_steig"], w["tau_steig"],
                               w.get("a_c1", 0.0), w.get("a_s1", 0.0), w.get("a_c2", 0.0),
                               w.get("a_s2", 0.0))


@njit(cache=True)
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


@njit(cache=True)
def stellgroesse(gamma: float, u: np.ndarray, a_arr: np.ndarray) -> np.ndarray:
    v = np.empty(u.shape[0])
    for i in range(u.shape[0]):
        v[i] = (u[i] ** gamma) * a_arr[i] if u[i] > 0 else 0.0
    return v


@njit(cache=True)
def _fg(a0, a1, v, f_cache, g_cache, ok):
    """F, G für v: lineare Interpolation zwischen exakt berechneten Stützstellen."""
    pos = min(max(v, 0.0), 1.0) * 2000.0
    i0 = min(int(pos), 1999)
    w = pos - i0
    for i in (i0, i0 + 1):
        if not ok[i]:
            f, g = diskretisiere(a0 + (i / 2000.0) * a1)
            f_cache[i] = f
            g_cache[i] = g
            ok[i] = True
    f = (1.0 - w) * f_cache[i0] + w * f_cache[i0 + 1]
    g = (1.0 - w) * g_cache[i0] + w * g_cache[i0 + 1]
    return f, g


@njit(cache=True)
def _eingang(b, t_aussen, sonne, a, v, t_nb):
    return mv(b, np.array([t_aussen, sonne, a, 1.0, v, t_nb]))


@njit(cache=True)
def kalman_lauf(a0, a1, b, ia, gamma, u, a_arr, a_st, t_aussen, sonne, t_nb, y, sigma, ll_maske,
                x0, p0, qdiag, speichern):
    """Kalman-Filter über alle Minuten. Index i = Zeitpunkt t_i (Minutenbeginn).

    Vorhersage von t_{i-1} nach t_i mit den Eingängen der Minute i-1, dann Messupdate
    mit y[i] (NaN = keine Messung) auf Zustand `ia` (Luft).
    """
    n = u.shape[0]
    nz = a0.shape[0]
    v = stellgroesse(gamma, u, a_arr)
    f_cache = np.zeros((2001, nz, nz))
    g_cache = np.zeros((2001, nz, nz))
    ok = np.zeros(2001, dtype=np.bool_)
    q = np.diag(qdiag * qdiag)
    h = np.zeros(nz)
    h[ia] = 1.0
    m = n if speichern else 1
    xs = np.full((m, nz), np.nan)
    ps = np.full((m, nz), np.nan)
    innov = np.full(m, np.nan)
    svar = np.full(m, np.nan)
    x = x0.copy()
    p = p0.copy()
    ll = 0.0
    n_mess = 0
    for i in range(n):
        if i > 0:
            f, g = _fg(a0, a1, v[i - 1], f_cache, g_cache, ok)
            d = mv(g, _eingang(b, t_aussen[i - 1], sonne[i - 1], a_st[i - 1], v[i - 1], t_nb[i - 1]))
            x, p = vorhersage_linear(x, p, f, d, q)
        if not np.isnan(y[i]):
            x, p, e, s = aktualisiere(x, p, h, y[i], sigma[i])
            if ll_maske[i]:
                ll += log_likelihood_beitrag(e, s)
                n_mess += 1
            if speichern:
                innov[i] = e
                svar[i] = s
        if speichern:
            xs[i] = x
            for j in range(nz):
                ps[i, j] = p[j, j]
    return ll, n_mess, xs, ps, innov, svar


@njit(cache=True)
def simuliere(a0, a1, b, gamma, u, a_arr, a_st, t_aussen, sonne, t_nb, start, x0, schritte):
    """Freier Lauf (ohne Messungen) ab Index `start` mit Zustand x0.
    Ergebnis[k] = Zustand bei start + k."""
    n = u.shape[0]
    nz = a0.shape[0]
    v = stellgroesse(gamma, u, a_arr)
    f_cache = np.zeros((2001, nz, nz))
    g_cache = np.zeros((2001, nz, nz))
    ok = np.zeros(2001, dtype=np.bool_)
    out = np.full((schritte + 1, nz), np.nan)
    x = x0.copy()
    out[0] = x
    for k in range(schritte):
        i = start + k
        if i >= n - 1:
            break
        f, g = _fg(a0, a1, v[i], f_cache, g_cache, ok)
        x = mv(f, x) + mv(g, _eingang(b, t_aussen[i], sonne[i], a_st[i], v[i], t_nb[i]))
        out[k + 1] = x
    return out


@njit(cache=True)
def vorhersagen_horizont(a0, a1, b, gamma, u, a_arr, a_st, t_aussen, sonne, t_nb, starts, xs, horizont):
    """Zustand nach `horizont` Minuten freiem Lauf ab xs[start], für jeden Start."""
    nz = a0.shape[0]
    erg = np.full((starts.shape[0], nz), np.nan)
    for j in range(starts.shape[0]):
        traj = simuliere(a0, a1, b, gamma, u, a_arr, a_st, t_aussen, sonne, t_nb, starts[j],
                         xs[starts[j]], horizont)
        erg[j] = traj[horizont]
    return erg


@njit(cache=True)
def vorhersagen_mit_varianz(a0, a1, b, ia, gamma, u, a_arr, a_st, t_aussen, sonne, t_nb, starts, xs, ps_voll,
                            qdiag, horizont):
    """Wie `vorhersagen_horizont`, zusätzlich die Varianz der Luft nach `horizont` Minuten
    (P ← F P Fᵀ + Q ohne Messungen). ps_voll[i] = volle Kovarianz nach dem Update bei i."""
    n = u.shape[0]
    nz = a0.shape[0]
    v = stellgroesse(gamma, u, a_arr)
    f_cache = np.zeros((2001, nz, nz))
    g_cache = np.zeros((2001, nz, nz))
    ok = np.zeros(2001, dtype=np.bool_)
    q = np.diag(qdiag * qdiag)
    mittel = np.full(starts.shape[0], np.nan)
    varianz = np.full(starts.shape[0], np.nan)
    for j in range(starts.shape[0]):
        s0 = starts[j]
        x = xs[s0].copy()
        p = ps_voll[s0].copy()
        for k in range(horizont):
            i = s0 + k
            if i >= n - 1:
                break
            f, g = _fg(a0, a1, v[i], f_cache, g_cache, ok)
            d = mv(g, _eingang(b, t_aussen[i], sonne[i], a_st[i], v[i], t_nb[i]))
            x, p = vorhersage_linear(x, p, f, d, q)
        mittel[j] = x[ia]
        varianz[j] = p[ia, ia]
    return mittel, varianz


@njit(cache=True)
def kalman_kovarianzen(a0, a1, b, ia, gamma, u, a_arr, a_st, t_aussen, sonne, t_nb, y, sigma, x0, p0, qdiag):
    """Volle Kovarianzmatrizen nach jedem Schritt (für Vorhersageintervalle)."""
    n = u.shape[0]
    nz = a0.shape[0]
    v = stellgroesse(gamma, u, a_arr)
    f_cache = np.zeros((2001, nz, nz))
    g_cache = np.zeros((2001, nz, nz))
    ok = np.zeros(2001, dtype=np.bool_)
    q = np.diag(qdiag * qdiag)
    h = np.zeros(nz)
    h[ia] = 1.0
    ps = np.zeros((n, nz, nz))
    x = x0.copy()
    p = p0.copy()
    for i in range(n):
        if i > 0:
            f, g = _fg(a0, a1, v[i - 1], f_cache, g_cache, ok)
            d = mv(g, _eingang(b, t_aussen[i - 1], sonne[i - 1], a_st[i - 1], v[i - 1], t_nb[i - 1]))
            x, p = vorhersage_linear(x, p, f, d, q)
        if not np.isnan(y[i]):
            x, p, _e, _s = aktualisiere(x, p, h, y[i], sigma[i])
        ps[i] = p
    return ps


@njit(cache=True)
def freilauf_mit_varianz(a0, a1, b, ia, gamma, u, a_arr, a_st, t_aussen, sonne, t_nb, start, x0, p0, qdiag,
                         schritte):
    """Freier Lauf ab `start` (ohne Messungen): Mittel und Varianz der Luft je Minute."""
    n = u.shape[0]
    nz = a0.shape[0]
    v = stellgroesse(gamma, u, a_arr)
    f_cache = np.zeros((2001, nz, nz))
    g_cache = np.zeros((2001, nz, nz))
    ok = np.zeros(2001, dtype=np.bool_)
    q = np.diag(qdiag * qdiag)
    mittel = np.full(schritte + 1, np.nan)
    varianz = np.full(schritte + 1, np.nan)
    x = x0.copy()
    p = p0.copy()
    mittel[0] = x[ia]
    varianz[0] = p[ia, ia]
    for k in range(schritte):
        i = start + k
        if i >= n - 1:
            break
        f, g = _fg(a0, a1, v[i], f_cache, g_cache, ok)
        d = mv(g, _eingang(b, t_aussen[i], sonne[i], a_st[i], v[i], t_nb[i]))
        x, p = vorhersage_linear(x, p, f, d, q)
        mittel[k + 1] = x[ia]
        varianz[k + 1] = p[ia, ia]
    return mittel, varianz


@njit(cache=True)
def vorhersagen_mehrere(a0, a1, b, ia, gamma, u, a_arr, a_st, t_aussen, sonne, t_nb, starts, xs, ps_voll,
                        qdiag, horizonte, mit_varianz):
    """Vorhersage der Luft für mehrere Horizonte (aufsteigend) ab jedem Start, freier Lauf
    ab dem gefilterten Zustand xs[start]. Mit Varianz (P ← F P Fᵀ + Q), wenn gewünscht.
    Die Nachbartemperatur bleibt auf ihrem Wert beim Start (Zukunft unbekannt)."""
    n = u.shape[0]
    nz = a0.shape[0]
    nh = horizonte.shape[0]
    hmax = horizonte[nh - 1]
    v = stellgroesse(gamma, u, a_arr)
    f_cache = np.zeros((2001, nz, nz))
    g_cache = np.zeros((2001, nz, nz))
    ok = np.zeros(2001, dtype=np.bool_)
    q = np.diag(qdiag * qdiag)
    mittel = np.full((starts.shape[0], nh), np.nan)
    varianz = np.full((starts.shape[0], nh), np.nan)
    for j in range(starts.shape[0]):
        s0 = starts[j]
        x = xs[s0].copy()
        p = ps_voll[s0].copy() if mit_varianz else np.zeros((nz, nz))
        hi = 0
        for k in range(1, hmax + 1):
            i = s0 + k - 1
            if i >= n - 1:
                break
            f, g = _fg(a0, a1, v[i], f_cache, g_cache, ok)
            d = mv(g, _eingang(b, t_aussen[i], sonne[i], a_st[i], v[i], t_nb[s0]))
            if mit_varianz:
                x, p = vorhersage_linear(x, p, f, d, q)
            else:
                x = mv(f, x) + d
            if k == horizonte[hi]:
                mittel[j, hi] = x[ia]
                varianz[j, hi] = p[ia, ia]
                hi += 1
                if hi >= nh:
                    break
    return mittel, varianz

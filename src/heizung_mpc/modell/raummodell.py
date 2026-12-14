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
    …2     Heizkörper mit zwei Speichern: Das Ventil lädt das Wasser (T_x), das Wasser den
           Körper (T_h), der Körper gibt an die Luft ab
    …s     Trägheit des Fühlers: Die Messung ist T_s mit T_s' = (T_a − T_s)/τ_s
Die Anhänge lassen sich verbinden (Reihenfolge 2, s, d/dr), z. B. LHWT2s oder LHWT2dr.

Für einen späteren EKF (z. B. Heizkörperleistung ~ ΔT^1,3) wird nur die Vorhersage
in `kalman_lauf` ersetzt (siehe kalman.py).

Diskretisierung exakt je Minute: F = e^A, G = ∫₀¹ e^(A s) ds an 2001 Stützstellen
v ∈ [0, 1] (Matrix-Exponential, bei Bedarf berechnet und gecacht), dazwischen linear
interpoliert (Fehler < 1e-7, glatt in den Parametern).
"""

from __future__ import annotations

import itertools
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
# Heizkurve (`s_vor`): Bei dieser Außentemperatur steht der Vorlauf auf T_VOR. Der Wert legt nur
# fest, bei welchem Wetter die übrigen Größen gelten (Mittel der Daten seit Ende November: +1 °C).
T_AUSSEN_BEZUG = 1.0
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
    Param("f_lw", 0.0, 0.9, False, 0.3, "–", "Anteil des Lüftverlusts direkt auf die Wand"),
    # Heizkörper-Dynamik (PLAN.md „Unerklärte Wärme erklären“, Schritt 3), nur wenn
    # ausdrücklich geschätzt
    Param("tau_wk", 0.3, 120.0, True, 5.0, "min", "Kopplung Wasser → Heizkörper (Wasserseite)"),
    Param("r_x", 0.02, 50.0, True, 0.5, "–", "Wärmekapazität Wasser / Heizkörper"),
    Param("f_str", 0.0, 0.8, False, 0.2, "–", "Anteil der Heizkörperwärme direkt auf die Wand"),
    Param("s_n", 0.3, 8.0, True, 1.5, "–", "S-Kurve des Ventils: Steilheit"),
    Param("s_m", 0.02, 50.0, True, 1.0, "–", "S-Kurve des Ventils: Lage"),
    Param("tz_fluss", 0.0, 10.0, False, 0.5, "min", "Totzeit-Zuschlag je (1/Öffnung − 1)"),
    Param("tau_s", 0.3, 60.0, True, 5.0, "min", "Trägheit des Fühlers"),
    # Kennlinie mit Sättigung (PLAN.md „Kennlinie und Fremdwärme von innen“), nur wenn
    # ausdrücklich geschätzt: (1 − e^(−x/u_s)) / (1 − e^(−1/u_s)) statt u^γ
    Param("u_s", 0.03, 5.0, True, 0.5, "–", "Ventilkennlinie: Öffnung, ab der sie abflacht"),
    # Tagesprofil der Fremdwärme von innen je Raum (Zusatzwärme auf die Luft), nur wenn
    # ausdrücklich geschätzt; mit …e ein eigenes Profil für das Wochenende
    *(Param(n + e, -0.02, 0.02, False, 0.0, "K/min",
            f"Fremdwärme {t}{' (Wochenende)' if e else ''}")
      for e in ("", "e") for n, t in (("f_c1", "cos(24 h)"), ("f_s1", "sin(24 h)"),
                                      ("f_c2", "cos(12 h)"), ("f_s2", "sin(12 h)"))),
    Param("q_d", 1e-6, 0.01, True, 3e-4, "K/min/√min", "Rauschen Störgröße"),
    Param("tau_d", 10.0, 1e4, True, 240.0, "min", "Rückkehr der Störgröße zu 0"),
    # Vorlauf-Zustand (nur in den Strukturen …v): Die Vorlauftemperatur am Heizkörper ist ein
    # Zustand, der um T_VOR schwankt. Zur Größenordnung: Im Gleichgewicht streut er mit
    # q_vor · √(tau_vor / 2); 0,37 K/√min und 12 h ergeben rund 7 K – so weit lag die passende
    # Vorlauftemperatur einzelner Aufheiz-Episoden im Wohnzimmer auseinander.
    Param("q_vor", 1e-3, 3.0, True, 0.37, "K/√min", "Rauschen Vorlauftemperatur"),
    Param("tau_vor", 30.0, 1e4, True, 720.0, "min", "Rückkehr der Vorlauftemperatur zum Mittel"),
    # Heizkurve (nur in den Strukturen …v, nur wenn ausdrücklich geschätzt): Das Mittel, zu dem
    # der Vorlauf zurückkehrt, folgt der Außentemperatur – T_VOR + s_vor · (T_AUSSEN_BEZUG −
    # T_außen). 0 = fest T_VOR wie bisher. In Kelvin des Modell-Vorlaufs je Kelvin kälter.
    Param("s_vor", -2.0, 6.0, False, 0.0, "K/K", "Heizkurve: Vorlauf je Kelvin kälter draußen"),
    # Morgen-Schub der Hausheizung (nur wenn ausdrücklich geschätzt): Nach dem Ende der
    # Nachtpause liefert sie über das Ventil mehr als im glatten Tagesprofil –
    # a(t) · (1 + a_schub · e^(−Δ/tau_schub)), Δ = Minuten seit dem Pausenende. 0 = kein Schub.
    Param("a_schub", -0.5, 3.0, False, 0.0, "–", "Morgen-Schub der Hausheizung: Höhe"),
    Param("tau_schub", 20.0, 600.0, True, 120.0, "min", "Morgen-Schub: Abklingzeit"),
    # Morgen-Form der Hausheizung (nur wenn ausdrücklich geschätzt): freie Form statt des
    # abklingenden Schubs – a(t) · (1 + f(t)) für das Ventil, f stückweise linear durch die
    # Werte bei 04:30, 05:30, 06:30, 07:30 und 08:30 Uhr, null bei 03:30 und ab 09:30 Uhr.
    *(Param(f"a_mo{i}", -0.5, 3.0, False, 0.0, "–", f"Morgen-Form der Hausheizung: Wert {i}")
      for i in range(1, 6)),
    # Strang-Kopplung (nur in den Strukturen …v, nur wenn ausdrücklich geschätzt): Der
    # Vorlauf-Zustand wärmt auch die Raumluft – k_sv · (T_Vorlauf − T_VOR), wie eine
    # Steigleitung, die mal heißer und mal kühler ist als im Mittel. Damit erfährt der Filter
    # den Zustand nicht nur aus den Pulsen, sondern laufend aus dem Gang des Raums.
    Param("k_sv", -0.002, 0.01, False, 0.0, "1/min", "Strang: Wärme auf die Luft je K Vorlauf"),
)
NAMEN = tuple(p.name for p in PARAMETER)
_NR = {n: i for i, n in enumerate(NAMEN)}  # Stelle jedes Parameters in PARAMETER
U0_ABSCHNITT = tuple(f"u0_d{j}" for j in range(MAX_ABSCHNITTE))  # Abweichung je Abschnitt
HAUSHEIZUNG = ("p_start", "p_ende", "tau_ab", "tau_an")
FREMD = ("f_c1", "f_s1", "f_c2", "f_s2")  # Tagesprofil der Fremdwärme (alle Tage / Werktag)
FREMD_WE = tuple(n + "e" for n in FREMD)  # eigenes Profil für das Wochenende (wahlweise)
TAGESGANG = ("a_c1", "a_s1", "a_c2", "a_s2")
_GEMEINSAM = ("g_sonne", "k_steig", "gamma", *HAUSHEIZUNG)


@dataclass(frozen=True)
class Struktur:
    name: str
    text: str
    # "h", "a", "w", dazu "x" (Wasser), "s" (Fühler), "d" (Störgröße), "v" (Vorlauf)
    zustaende: tuple[str, ...]
    parameter: tuple[str, ...]
    vorgaenger: str | None  # geschachteltes kleineres Modell (für den LR-Test)

    @property
    def luft(self) -> int:
        return self.zustaende.index("a")

    @property
    def mess(self) -> int:
        """Zustand, den der Fühler meldet: die Luft oder, mit Trägheit, der Fühler selbst."""
        return self.zustaende.index("s") if "s" in self.zustaende else self.luft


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
REIHE = ("h2", "h3")  # weitere Abschnitte des Heizkörpers in Reihe hinter „h“ (Strukturen …3)


def struktur_name(basis: str, wasser: bool = False, fuehler: bool = False, stoer: str = "",
                  vorlauf: bool = False, reihe: bool = False) -> str:
    """Name der Struktur mit den Anhängen: 2 = Wasserspeicher, 3 = Heizkörper aus drei
    Abschnitten in Reihe, s = Trägheit des Fühlers,
    d/dr = Störgrößen-Zustand, v = Vorlauftemperatur als Zustand. `basis` darf selbst schon
    Anhänge tragen."""
    kern_name = basis
    if kern_name.endswith("v") and kern_name[:-1] in STRUKTUREN:
        vorlauf, kern_name = True, kern_name[:-1]
    for anhang in ("dr", "d"):
        if kern_name.endswith(anhang) and kern_name[:-len(anhang)] in STRUKTUREN:
            stoer = stoer or anhang
            kern_name = kern_name[:-len(anhang)]
            break
    if kern_name.endswith("s") and kern_name[:-1] in STRUKTUREN:
        fuehler, kern_name = True, kern_name[:-1]
    if kern_name.endswith("3") and kern_name[:-1] in STRUKTUREN:
        reihe, kern_name = True, kern_name[:-1]
    if kern_name.endswith("2") and kern_name[:-1] in STRUKTUREN:
        wasser, kern_name = True, kern_name[:-1]
    return (kern_name + ("2" if wasser else "") + ("3" if reihe else "")
            + ("s" if fuehler else "") + stoer
            + ("v" if vorlauf else ""))


# Erweiterungen auf den Strukturen der aktiven Rezepte: Wasserspeicher des Heizkörpers (2),
# Trägheit des Fühlers (s), Störgrößen-Zustand als Random Walk (d) oder mit Rückkehr zu 0
# (dr; PLAN.md „Störgrößen-Zustand“ und „Unerklärte Wärme erklären“)
for _basis in ("LHW", "LHWT"):
    _b = STRUKTUREN[_basis]
    for _wasser in (False, True):
        for _fuehler in (False, True):
            for _stoer in ("", "d", "dr"):
                if not (_wasser or _fuehler or _stoer):
                    continue
                _name = _basis + ("2" if _wasser else "") + ("s" if _fuehler else "") + _stoer
                _teile = [t for t, an in (("Wasserspeicher im Heizkörper", _wasser),
                                          ("Trägheit des Fühlers", _fuehler),
                                          ("Störgrößen-Zustand (Random Walk)", _stoer == "d"),
                                          ("Störgrößen-Zustand, der zu 0 zurückkehrt",
                                           _stoer == "dr")) if an]
                _vor = _name[:-1]  # ohne den letzten Anhang (…dr → …d)
                STRUKTUREN[_name] = Struktur(
                    _name, f"wie {_basis}, mit " + ", ".join(_teile),
                    (*_b.zustaende, *(("x",) if _wasser else ()), *(("s",) if _fuehler else ()),
                     *(("d",) if _stoer else ())),
                    (*_b.parameter, *(("tau_wk", "r_x") if _wasser else ()),
                     *(("tau_s",) if _fuehler else ()), *(("q_d",) if _stoer else ()),
                     *(("tau_d",) if _stoer == "dr" else ())), _vor)
# Vorlauftemperatur als Zustand (Anhang v): Die Hausheizung liefert nicht immer gleich heißes
# Wasser, und niemand misst es. Im Modell ohne diesen Zustand ist die Vorlauftemperatur fest
# (T_VOR); bringt ein Puls mehr oder weniger Wärme als gerechnet, landet der Fehler in der
# Wand. Mit dem Zustand lernt der Filter bei jedem Puls, wie heiß der Vorlauf gerade ist, und
# rechnet Nachwärme und Folgepulse damit. Er kehrt mit `tau_vor` zum Mittel T_VOR zurück. Nur
# für Strukturen mit höchstens fünf Zuständen (der feste Kern rechnet bis sechs).
for _name, _b in list(STRUKTUREN.items()):
    if _name.startswith("LHW") and _name not in ("LHW+", "LHWT+", "LHWr") \
            and len(_b.zustaende) <= 5:
        STRUKTUREN[_name + "v"] = Struktur(
            _name + "v", _b.text + ", Vorlauftemperatur als Zustand",
            (*_b.zustaende, "v"), (*_b.parameter, "q_vor", "tau_vor"), _name)
# Heizkörper aus drei Abschnitten in Reihe (Anhang 3): Das heiße Wasser läuft als Front durch
# den Heizkörper. Solange sie den Auslauf nicht erreicht hat, bleibt seine ganze Wärme im
# Heizkörper (sie wächst mit Durchfluss mal Zeit); danach kommt nichts mehr dazu. Ein einzelner
# durchmischter Speicher flacht dagegen von Anfang an ab. Keine neue Größe: Ladezeit,
# Abkühlzeit und Kapazität gelten für den ganzen Heizkörper und werden auf die Abschnitte
# verteilt. Mit trägem Fühler sind es sechs Zustände (so viele rechnet der feste Kern).
for _basis in ("LHW", "LHWT"):
    _b = STRUKTUREN[_basis]
    for _fuehler in (False, True):
        _name = _basis + "3" + ("s" if _fuehler else "")
        STRUKTUREN[_name] = Struktur(
            _name, f"wie {_basis}, Heizkörper aus drei Abschnitten in Reihe"
            + (", Trägheit des Fühlers" if _fuehler else ""),
            (*_b.zustaende, *REIHE, *(("s",) if _fuehler else ())),
            (*_b.parameter, *(("tau_s",) if _fuehler else ())),
            _basis + ("s" if _fuehler else ""))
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
    "q_vor": (1e-4, 10.0), "tau_vor": (10.0, 1e5), "s_vor": (-5.0, 15.0),
    "a_schub": (-0.9, 10.0), "tau_schub": (5.0, 1440.0), "k_sv": (-0.01, 0.05),
    **{f"a_mo{i}": (-0.9, 10.0) for i in range(1, 6)},
    "tau_wk": (0.1, 600.0), "r_x": (0.005, 200.0), "s_n": (0.2, 20.0), "s_m": (0.005, 200.0),
    "tz_fluss": (0.0, 30.0), "tau_s": (0.1, 240.0), "u_s": (0.02, 20.0),
    **{n: (-0.05, 0.05) for n in (*FREMD, *FREMD_WE)},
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


def _param(name: str) -> Param:
    nr = _NR.get(name)
    if nr is None:
        raise ValueError(f"Unbekannter Parameter: {name}")
    return PARAMETER[nr]


def grenzen(name: str) -> tuple[float, float]:
    p = _param(name)
    if _weit and name in GRENZEN_WEIT:
        return GRENZEN_WEIT[name]
    return p.lo, p.hi


# (log lo, log hi − log lo) je Grenzpaar: Die Umrechnung läuft in jeder Auswertung eines Fits
# für jeden freien Parameter; die Logarithmen der Grenzen sind dabei immer dieselben Zahlen.
_LOG_GRENZEN: dict[tuple[float, float], tuple] = {}


def _log_grenzen(lo: float, hi: float) -> tuple:
    erg = _LOG_GRENZEN.get((lo, hi))
    if erg is None:
        erg = _LOG_GRENZEN[(lo, hi)] = (np.log(lo), np.log(hi) - np.log(lo))
    return erg


def z_aus_wert(name: str, wert: float) -> float:
    """Natürlicher Wert → normierter Optimierungswert in [0, 1]."""
    p = _param(name)
    lo, hi = grenzen(name)
    if p.log:
        log_lo, spanne = _log_grenzen(lo, hi)
        return (np.log(wert) - log_lo) / spanne
    return (wert - lo) / (hi - lo)


def wert_aus_z(name: str, z: float) -> float:
    p = _param(name)
    lo, hi = grenzen(name)
    if p.log:
        log_lo, spanne = _log_grenzen(lo, hi)
        return float(np.exp(log_lo + z * spanne))
    return float(lo + z * (hi - lo))


def ableitung_wert_nach_z(name: str, wert: float) -> float:
    p = _param(name)
    lo, hi = grenzen(name)
    return wert * _log_grenzen(lo, hi)[1] if p.log else hi - lo


# nur vorhanden, wenn ausdrücklich geschätzt
OPTIONAL = ("steig_verz", "tau_steig", *(f"u0_d{j}" for j in range(MAX_ABSCHNITTE)),
            "q_d", "tau_d", "kal_dauer", "k_fenster", "f_lw", "tau_wk", "r_x", "f_str", "s_n",
            "s_m", "tz_fluss", "tau_s", "u_s", *FREMD, *FREMD_WE, "q_vor", "tau_vor", "s_vor",
            "a_schub", "tau_schub", "k_sv", *(f"a_mo{i}" for i in range(1, 6)))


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
    k_lh = 0.0
    if "h" in s.zustaende:
        ih = s.zustaende.index("h")
        k_lade, k_hl = 1.0 / w["tau_lade"], 1.0 / w["tau_hk"]
        k_lh = k_hl * w["r_h"]
        # Heizkörper aus Abschnitten in Reihe (Strukturen …3): Das Wasser läuft von „h“ durch
        # die weiteren Abschnitte. Jeder hat denselben Anteil an Speicher und Fläche; ein
        # Abschnitt allein ist der durchmischte Heizkörper wie bisher.
        kette = [ih, *(s.zustaende.index(z) for z in REIHE if z in s.zustaende)]
        n_el = len(kette)
        for i in kette:
            a0[i, i] = -k_hl
            a0[i, ia] = k_hl
        for vorher, i in itertools.pairwise(kette):
            a1[i, vorher] = n_el * k_lade
            a1[i, i] = -n_el * k_lade
        # geladen wird das Wasser (zwei Speicher) oder der Heizkörper selbst
        i_lade = s.zustaende.index("x") if "x" in s.zustaende else ih
        if "x" in s.zustaende:
            # zwei Speicher: Das Ventil lädt das Wasser, das Wasser den Heizkörper-Körper
            ix = i_lade
            k_xh = 1.0 / w["tau_wk"]
            k_hx = k_xh * w["r_x"]
            a0[ix, ix] = -k_xh
            a0[ix, ih] = k_xh
            a0[ih, ix] = k_hx
            a0[ih, ih] -= k_hx
        a1[i_lade, i_lade] = -n_el * k_lade
        if "v" in s.zustaende:
            # Vorlauftemperatur als Zustand: v · k_lade · (T_Vorlauf − T_Speicher), der
            # Vorlauf kehrt mit tau_vor zum Mittel T_VOR zurück (Eingang 3 ist konstant 1)
            iv = s.zustaende.index("v")
            a1[i_lade, iv] = n_el * k_lade
            a0[iv, iv] = -1.0 / w["tau_vor"]
            b[iv, 3] = T_VOR / w["tau_vor"]
            if w.get("k_sv", 0.0):
                # Strang-Kopplung: Der Vorlauf-Zustand wärmt die Raumluft mit, soweit er vom
                # Mittel abweicht (steht er auf T_VOR, ändert sich nichts). Der Filter liest
                # ihn damit laufend aus dem Gang des Raums, nicht erst aus dem nächsten Puls.
                a0[ia, iv] = w["k_sv"]
                b[ia, 3] -= w["k_sv"] * T_VOR
            if "s_vor" in w:
                # Heizkurve: Das Mittel folgt der Außentemperatur. Sie kommt über Eingang 5
                # (sonst die Nachbarräume, `Modell.nachbarn`): Eingang 0 trägt beim Lüften
                # und mit Fremdwärme-Profil eine veränderte Außentemperatur und würde den
                # Vorlauf bei jedem Lüften verstellen.
                if k_nb:
                    raise ValueError("Heizkurve (s_vor) und Nachbarkopplung (k_nb) teilen "
                                     "sich einen Eingang – nur eines von beiden.")
                b[iv, 3] += w["s_vor"] * T_AUSSEN_BEZUG / w["tau_vor"]
                b[iv, 5] = -w["s_vor"] / w["tau_vor"]
        else:
            b[i_lade, 4] = n_el * k_lade * T_VOR
        for i in kette:
            a0[ia, i] = k_lh / n_el
            a0[ia, ia] -= k_lh / n_el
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
        f_str = w.get("f_str", 0.0)
        if f_str and "h" in s.zustaende:
            # Strahlung: Der Anteil f_str der Heizkörperwärme geht statt auf die Luft direkt
            # auf die Wand (dieselbe Wärmemenge, geteilt durch die Kapazität der Wand)
            a0[ia, ih] -= f_str * k_lh
            a0[ia, ia] += f_str * k_lh
            a0[iw, ih] += f_str * k_lh / w["r_w"]
            a0[iw, ia] -= f_str * k_lh / w["r_w"]
    if "s" in s.zustaende:  # Trägheit des Fühlers: Er folgt der Luft mit τ_s
        i_s = s.zustaende.index("s")
        a0[i_s, i_s] = -1.0 / w["tau_s"]
        a0[i_s, ia] = 1.0 / w["tau_s"]
    if "d" in s.zustaende:  # Störgröße: Zusatzwärme auf die Luft in K/min
        i_d = s.zustaende.index("d")
        a0[ia, i_d] = 1.0
        if "tau_d" in s.parameter:
            a0[i_d, i_d] = -1.0 / w["tau_d"]
    return a0, a1, b


def matrizen_offen(s: Struktur, w: dict[str, float], a0: np.ndarray, b: np.ndarray
                   ) -> tuple[np.ndarray, np.ndarray]:
    """A₀ und B für die Minuten mit offenem Fenster, wenn das Lüften dem Zustand folgt
    (`lueften_zustand`, PLAN.md „Bausteine je Raum“, E3b/E3c): Die Verlustrate der Luft nach
    außen ist um `k_fenster` erhöht – der Verlust folgt der aktuellen Lufttemperatur des
    Modells. Mit `f_lw` geht dieser Anteil des Lüftverlusts statt auf die Luft direkt auf die
    Wand (dieselbe Wärmemenge, geteilt durch die Kapazität der Wand)."""
    a0, b = a0.copy(), b.copy()
    ia = s.luft
    kf = w["k_fenster"]
    anteil = w.get("f_lw", 0.0) if "w" in s.zustaende else 0.0
    a0[ia, ia] -= (1.0 - anteil) * kf
    b[ia, 0] += (1.0 - anteil) * kf
    if anteil:
        iw = s.zustaende.index("w")
        a0[iw, ia] -= anteil * kf / w["r_w"]
        b[iw, 0] += anteil * kf / w["r_w"]
    return a0, b


def abschnitte_gleicher_art(art: np.ndarray) -> list[tuple[int, int]]:
    """Zerlegt die Übergänge Minute i → i+1 (Art = `art[i]`) in Abschnitte gleicher Art:
    Liste (von, bis) der Minuten; ein Abschnitt enthält die Übergänge von … bis − 1. Für
    Modelle mit zwei Sätzen von Matrizen (Fenster offen/zu)."""
    n = len(art)
    if n < 2:
        return [(0, max(n - 1, 0))]
    wechsel = np.flatnonzero(art[1:n - 1] != art[:n - 2]) + 1
    grenzen = [0, *(int(i) for i in wechsel), n - 1]
    return list(itertools.pairwise(grenzen))


def rauschen(s: Struktur, w: dict[str, float]) -> np.ndarray:
    """Prozessrauschen je Zustand; das Wasser rauscht wie der Heizkörper, der Fühler-Zustand
    hat keines (seine Unsicherheit ist das Messrauschen)."""
    return np.array([0.0 if z == "s" else
                     w[{"h": "q_h", "a": "q_a", "w": "q_w", "d": "q_d", "x": "q_h",
                        "h2": "q_h", "h3": "q_h", "v": "q_vor"}[z]]
                     for z in s.zustaende])


# Anfangsunsicherheit der Störgröße: 0,5 K/h (als K/min, quadriert)
VAR_D0 = (0.5 / 60.0) ** 2
# Anfangsunsicherheit der Vorlauftemperatur: 7 K (Streuung zwischen Aufheiz-Episoden)
VAR_VOR0 = 7.0 ** 2


def anfangs_kovarianz(s: Struktur) -> np.ndarray:
    return np.diag([{"h": 25.0, "a": 0.25, "w": 4.0, "d": VAR_D0, "x": 25.0, "s": 0.25,
                     "h2": 25.0, "h3": 25.0, "v": VAR_VOR0}[z] for z in s.zustaende])


def anfangszustand(s: Struktur, t0: float) -> np.ndarray:
    """Startwert des Filters: alle Speicher (auch Wasser und Fühler) auf der ersten
    Raumtemperatur, die Störgröße 0, der Vorlauf auf seinem Mittel."""
    return np.array([0.0 if z == "d" else T_VOR if z == "v" else t0 for z in s.zustaende])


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


def anteilig(wirksam: np.ndarray, anteil: np.ndarray | float, gamma: float) -> np.ndarray:
    """Wirksame Öffnung einer Minute, in der das Ventil nur einen Teil der Zeit offen war: die
    Öffnung, deren Durchfluss (wirksam^γ) dem Anteil des vollen Durchflusses entspricht, also
    wirksam · Anteil^(1/γ). Anteil 1 lässt die Öffnung unverändert, Anteil 0 ergibt 0."""
    return wirksam * np.clip(anteil, 0.0, 1.0) ** (1.0 / gamma)


def totbereich_verlauf(w: dict[str, float], abschnitt: np.ndarray | None) -> float | np.ndarray:
    """Totbereich je Minute: Raumwert + Abweichung des Kalibrier-Abschnitts. Ohne Abschnitts-
    Parameter der einfache Raumwert (Zahl). Eine Abhängigkeit vom Leerweg des Thermostats
    (Variante c) wurde im Walk-Forward geprüft und brachte nichts Belegbares – gestrichen."""
    u0 = w.get("u0", 0.0)
    deltas = {j: w[n] for j, n in enumerate(U0_ABSCHNITT) if n in w}
    if abschnitt is None or not deltas:
        return u0
    verlauf = np.full(len(abschnitt), u0)
    for j, v in deltas.items():
        verlauf[abschnitt == j] += v
    return verlauf


def prior_totbereich(w: dict[str, float], sd: float = PRIOR_SD_U0) -> float:
    """−log-Prior der Abschnitts-Abweichungen: Σ δ² / (2·sd²); `sd` = Standardabweichung der
    Abweichung eines Kalibrier-Abschnitts vom Raumwert (Standard: PRIOR_SD_U0)."""
    return sum(v * v for n, v in w.items() if n.startswith("u0_d")) / (2 * sd**2)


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


def s_kurve(u: np.ndarray, n: float, m: float) -> np.ndarray:
    """Ventilkennlinie als S-Kurve auf der Öffnung nach dem Totbereich:
    x^n / (x^n + m·(1 − x)^n). n = Steilheit, m = Lage; n = m = 1 lässt die Öffnung
    unverändert, 0 bleibt 0 und 1 bleibt 1."""
    x = np.clip(u, 0.0, 1.0)
    oben = x**n
    return oben / (oben + m * (1.0 - x) ** n + 1e-300)


def saettigung(u: np.ndarray, u_s: float) -> np.ndarray:
    """Ventilkennlinie mit Sättigung auf der Öffnung nach dem Totbereich:
    (1 − e^(−x/u_s)) / (1 − e^(−1/u_s)). Kleines u_s: Schon kleine Öffnungen lassen fast den
    vollen Durchfluss durch; großes u_s: nahezu linear. 0 bleibt 0 und 1 bleibt 1."""
    x = np.clip(u, 0.0, 1.0)
    return np.expm1(-x / u_s) / np.expm1(-1.0 / u_s)


def hat_fremdwaerme(w: dict[str, float]) -> bool:
    return FREMD[0] in w


def fremdwaerme_verlauf(minute_tag: np.ndarray, wochenende: np.ndarray,
                        w: dict[str, float]) -> np.ndarray:
    """Tagesprofil der Fremdwärme auf die Raumluft in K/min je Minute:
    c1·cos ω + s1·sin ω + c2·cos 2ω + s2·sin 2ω mit ω = 2π·Minute/1440 – dieselben Terme wie
    der Tagesgang der Hausheizung, aber je Raum und als Zusatzwärme (der Mittelwert über den
    Tag ist 0; eine konstante Zusatzwärme ist `k_fest`). Mit den Größen …e gilt am Wochenende
    ein eigenes Profil."""
    om = 2.0 * np.pi * minute_tag / 1440.0

    def kurve(namen: tuple[str, ...]) -> np.ndarray:
        c1, s1, c2, s2 = (w.get(n, 0.0) for n in namen)
        return c1 * np.cos(om) + s1 * np.sin(om) + c2 * np.cos(2 * om) + s2 * np.sin(2 * om)

    q = kurve(FREMD)
    if FREMD_WE[0] in w:
        q = np.where(wochenende, kurve(FREMD_WE), q)
    return q


def verzoegert_fluss(u: np.ndarray, totzeit: float, zuschlag: float) -> np.ndarray:
    """Ventilbefehl mit einer Totzeit, die vom Durchfluss abhängt: Jedes Öffnen (Befehl
    steigt) wirkt um totzeit + zuschlag·(1/Öffnung − 1) Minuten verzögert, jedes Schließen
    oder Verkleinern um `totzeit`. Ein späterer Befehl überholt keinen früheren: Kommt das
    Schließen vor dem verzögerten Öffnen an, bleibt von der Heizphase nichts übrig. Wechsel
    mitten in einer Minute zählen anteilig."""
    n = len(u)
    wechsel = np.flatnonzero(np.diff(u, prepend=u[0]) != 0)
    if len(wechsel) == 0:
        return u
    erg = np.full(n, u[0], dtype=float)
    t_vorher = 0.0
    wert_vorher = float(u[0])
    for i in wechsel:
        neu = float(u[i])
        verzug = totzeit + (zuschlag * (1.0 / max(neu, 0.02) - 1.0) if neu > u[i - 1] else 0.0)
        t = max(i + verzug, t_vorher)  # wirksam ab dieser (gebrochenen) Minute
        if t >= n:
            break
        k = int(np.floor(t))
        anteil = t - k  # so viel der Minute k gilt noch der alte Wert
        erg[k] = erg[k] + (neu - wert_vorher) * (1.0 - anteil)
        erg[k + 1:] = neu
        t_vorher, wert_vorher = t, neu
    return erg


def verzoegert(u: np.ndarray, totzeit: float) -> np.ndarray:
    """Ventilbefehl um `totzeit` Minuten verzögert (linear zwischen ganzen Minuten)."""
    if totzeit <= 0:
        return u
    k = int(np.floor(totzeit))
    f = totzeit - k
    u1 = np.concatenate([np.zeros(k), u[: len(u) - k]]) if k else u
    u2 = np.concatenate([np.zeros(k + 1), u[: len(u) - k - 1]])
    return (1 - f) * u1 + f * u2


# Störprofil (PLAN.md „Störprofil“): erwartete Zusatzwärme auf die Raumluft je Uhrzeit, in
# K/h je Abschnitt von `STOERPROFIL_MIN` Minuten. In den Werten eines Modells stehen die
# Abschnitte als sp_a_00 … (alle Tage gleich) oder sp_w_00 … (Werktag) und sp_e_00 …
# (Wochenende); zwischen den Mitten der Abschnitte wird linear gerechnet.
STOERPROFIL_MIN = 30
STOERPROFIL_FAKTOR_MIN = 1e-6  # kleinster Faktor `k_steig + k_nw`, mit dem es eingespeist wird
# Arten: "alle" = Mittel über alle Tage, "getrennt" = Mittel je Werktag/Wochenende,
# "haus" = Median über alle Tage (nur was jeden Tag kommt; Wärme, die nur manchmal kommt,
# bleibt draußen)
STOERPROFIL_GRUPPEN = {"alle": ("a",), "getrennt": ("w", "e"), "haus": ("a",)}


def stoerprofil_schluessel(gruppe: str) -> list[str]:
    return [f"sp_{gruppe}_{i:02d}" for i in range(1440 // STOERPROFIL_MIN)]


def hat_stoerprofil(w: dict[str, float]) -> bool:
    return "sp_a_00" in w or "sp_w_00" in w


def stoerprofil_verlauf(minute_tag: np.ndarray, wochenende: np.ndarray,
                        w: dict[str, float]) -> np.ndarray | None:
    """Zusatzwärme auf die Raumluft in K/min je Minute aus dem Profil in `w`; None, wenn
    das Modell keines hat."""
    mitte = (np.arange(1440 // STOERPROFIL_MIN) + 0.5) * STOERPROFIL_MIN

    def kurve(gruppe: str) -> np.ndarray:
        werte = np.array([w.get(n, 0.0) for n in stoerprofil_schluessel(gruppe)])
        return np.interp(minute_tag, mitte, werte, period=1440.0) / 60.0

    if "sp_a_00" in w:
        return kurve("a")
    if "sp_w_00" in w:
        return np.where(wochenende, kurve("e"), kurve("w"))
    return None


def _tagesgang(w: dict[str, float]) -> tuple[float, ...]:
    return tuple(w.get(n, 0.0) for n in TAGESGANG)


def hausheizung(minute_tag: np.ndarray, w: dict[str, float]) -> np.ndarray:
    return hausheizung_verlauf(minute_tag, w["p_start"], w["p_ende"], w["tau_ab"], w["tau_an"],
                               *_tagesgang(w))


TAU_SCHUB = 120.0  # min: Abklingzeit des Morgen-Schubs, wenn `tau_schub` fehlt (= Startwert)


def morgen_schub(minute_tag: np.ndarray, w: dict[str, float]) -> np.ndarray:
    """Faktor des Morgen-Schubs je Minute: 1 + a_schub · e^(−Δ/tau_schub), Δ = Minuten seit dem
    Ende der Nachtpause (`p_ende`; über den Tag gerechnet, in der Pause danach ist a(t) ohnehin
    klein). Nicht unter 0. Ohne `tau_schub` gilt dessen Startwert."""
    seit = np.mod(minute_tag - w["p_ende"] * 60.0, 1440.0)
    return np.maximum(1.0 + w["a_schub"] * np.exp(-seit / w.get("tau_schub", TAU_SCHUB)), 0.0)


# Morgen-Form: Namen der Werte und ihre Stützstellen in Minuten des Tages (dazu null eine
# Stunde davor und danach)
MORGEN = tuple(f"a_mo{i}" for i in range(1, 6))
MORGEN_STUETZEN = (270.0, 330.0, 390.0, 450.0, 510.0)


def morgen_form(minute_tag: np.ndarray, w: dict[str, float]) -> np.ndarray:
    """Faktor der Morgen-Form je Minute: 1 + f(t), f stückweise linear durch die Werte
    `a_mo1` … `a_mo5` an `MORGEN_STUETZEN`, null eine Stunde davor und danach. Nicht unter 0."""
    x = (MORGEN_STUETZEN[0] - 60.0, *MORGEN_STUETZEN, MORGEN_STUETZEN[-1] + 60.0)
    y = (0.0, *(w.get(n, 0.0) for n in MORGEN), 0.0)
    return np.maximum(1.0 + np.interp(minute_tag, x, y), 0.0)


def morgen_faktor(minute_tag: np.ndarray, w: dict[str, float]) -> np.ndarray:
    """Faktor auf a(t) für den Weg über das Ventil: Morgen-Schub (`a_schub`) und Morgen-Form
    (`a_mo1` …), soweit das Modell sie hat."""
    f = np.ones(len(minute_tag))
    if "a_schub" in w:
        f = f * morgen_schub(minute_tag, w)
    if MORGEN[0] in w:
        f = f * morgen_form(minute_tag, w)
    return f


def steigleitung(minute_tag: np.ndarray, w: dict[str, float], a_arr: np.ndarray) -> np.ndarray:
    """Verlauf für die Steigleitung: gleiche Pause wie die Hausheizung, aber eigene
    Verzögerung und eigener Anlauf (falls geschätzt), sonst = a(t)."""
    if "tau_steig" not in w:
        return a_arr
    m = np.mod(minute_tag - w["steig_verz"], 1440.0)
    return hausheizung_verlauf(m, w["p_start"], w["p_ende"], w["tau_steig"], w["tau_steig"],
                               *_tagesgang(w))


def hausheizung_verlauf(
    minute_tag: np.ndarray, p_start: float, p_ende: float, tau_ab: float, tau_an: float,
    c1: float = 0.0, s1: float = 0.0, c2: float = 0.0, s2: float = 0.0,
) -> np.ndarray:
    """a(t) je Minute. Anteil φ der Minute in der Pause (glatt in p_start/p_ende):
    a ← a·e^(−φ/τ_ab), danach a ← 1 − (1 − a)·e^(−(1−φ)/τ_an).
    Danach Tagesgang: a · max(0, 1 + c1·cos ω + s1·sin ω + c2·cos 2ω + s2·sin 2ω), ω = 2π·h/24."""
    return _hausheizung_kern(minute_tag, float(p_start), float(p_ende), float(tau_ab),
                             float(tau_an), float(c1), float(s1), float(c2), float(s2),
                             _TAGESGANG_TABELLE, _TAGESGANG_BELEGT)


# cos ω, sin ω, cos 2ω, sin 2ω je ganzer Minute des Tages. In Schätzungen der Hausheizung
# wird a(t) bei jeder Auswertung neu gerechnet; die Winkelfunktionen sind dabei immer
# dieselben. Die Einträge entstehen bei Bedarf in `_hausheizung_kern`, mit denselben Aufrufen
# wie ohne Tabelle (gleiche Zahlen).
_TAGESGANG_TABELLE = np.zeros((1440, 4))
_TAGESGANG_BELEGT = np.zeros(1440, dtype=np.bool_)


@njit(cache=True, nogil=True)
def _hausheizung_kern(minute_tag, p_start, p_ende, tau_ab, tau_an, c1, s1, c2, s2, tabelle,
                      belegt):
    """Rechnung von `hausheizung_verlauf`. Zwei Abkürzungen, die keine Zahl ändern (τ > 0):
    Für ganze Minuten kommen die Winkelfunktionen aus der Tabelle. Liegt die Minute ganz
    außerhalb der Pause (φ = 0) oder ganz darin (φ = 1), ist einer der beiden Faktoren
    e^0 = 1 und der andere für alle solchen Minuten derselbe."""
    n = minute_tag.shape[0]
    a_arr = np.empty(n)
    s = p_start * 60.0
    e = p_ende * 60.0 + 1440.0  # Pause geht über Mitternacht
    e_ab = np.exp(-1.0 / tau_ab)  # e^(−φ/τ_ab) mit φ = 1
    e_an = np.exp(-(1.0 - 0.0) / tau_an)  # e^(−(1−φ)/τ_an) mit φ = 0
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
        k = int(m0)
        if 0 <= k < 1440 and k == m0:
            if not belegt[k]:
                om = 2.0 * np.pi * m0 / 1440.0
                tabelle[k, 0] = np.cos(om)
                tabelle[k, 1] = np.sin(om)
                tabelle[k, 2] = np.cos(2 * om)
                tabelle[k, 3] = np.sin(2 * om)
                belegt[k] = True
            fak = (1.0 + c1 * tabelle[k, 0] + s1 * tabelle[k, 1] + c2 * tabelle[k, 2]
                   + s2 * tabelle[k, 3])
        else:  # gebrochene Minute (verschobener Verlauf der Steigleitung)
            om = 2.0 * np.pi * m0 / 1440.0
            fak = (1.0 + c1 * np.cos(om) + s1 * np.sin(om) + c2 * np.cos(2 * om)
                   + s2 * np.sin(2 * om))
        a_arr[i] = a * max(fak, 0.0)  # Wert zu Beginn der Minute
        if phi == 0.0:  # a·e^0 = a
            a = 1.0 - (1.0 - a) * e_an
        elif phi == 1.0:  # (1 − a)·e^0 = 1 − a
            a = a * e_ab
            a = 1.0 - (1.0 - a)
        else:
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


# Bei geschlossenem Ventil (v = 0, die allermeisten Minuten) hängen F, G nur noch von der Stufe
# von m ab. Sie werden je Aufruf eines Kerns einmal je Stufe gerechnet und dann abgelegt –
# dieselben Zahlen wie ohne Ablage, aber ohne ein Matrix-Exponential je Minute, während der
# Heizkörper abkühlt. Stufen jenseits der Ablage (m ≥ M_ABLAGE / M_STUFEN) werden wie bisher
# jedes Mal gerechnet.
M_ABLAGE = 512


@njit(cache=True, nogil=True)
def _cache_zu(nz, nl):
    """Leere Ablage für F, G bei geschlossenem Ventil je Stufe von m (ohne Exponent: leer)."""
    k = M_ABLAGE if nl else 1
    return (np.zeros((k, nz, nz)), np.zeros((k, nz, nz)), np.zeros(k, dtype=np.bool_))


@njit(cache=True, nogil=True)
def _fg_nl(a0, a1, v, m, ia, a_eff, f, g, zu):
    """F, G für A₀ + v·A₁ mit um m skalierter Kopplung Heizkörper ↔ Luft (ohne Stützstellen
    über v; bei v = 0 aus der Ablage `zu` je Stufe von m)."""
    nz = a0.shape[0]
    f_zu, g_zu, ok = zu
    stufe = int(np.round(m * M_STUFEN)) if v == 0.0 else -1
    if 0 <= stufe < ok.shape[0] and ok[stufe]:
        for r in range(nz):
            for c in range(nz):
                f[r, c] = f_zu[stufe, r, c]
                g[r, c] = g_zu[stufe, r, c]
        return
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
    if 0 <= stufe < ok.shape[0]:
        for r in range(nz):
            for c in range(nz):
                f_zu[stufe, r, c] = fi[r, c]
                g_zu[stufe, r, c] = gi[r, c]
        ok[stufe] = True


@njit(cache=True, nogil=True)
def _eingang(b, t_aussen, sonne, a, v, t_nb):
    return mv(b, np.array([t_aussen, sonne, a, 1.0, v, t_nb]))


@njit(cache=True, nogil=True)
def kalman_lauf(a0, a1, b, ia, gamma, u, a_arr, a_st, t_aussen, sonne, t_nb, y, sigma, ll_maske,
                x0, p0, qdiag, speichern, hk_exp=1.0, il=-1):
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
    ja = ia if il < 0 else il  # Zustand der Luft (mit trägem Fühler nicht der gemessene)
    nl = hk_exp != 1.0 and ja > 0  # nichtlinearer Heizkörper (nur mit Zustand „h“)
    zu = _cache_zu(nz, nl)
    m_alt = np.nan
    a_eff = np.empty((nz, nz))
    ll = 0.0
    n_mess = 0
    for i in range(n):
        if i > 0:
            if nl:
                m_k = _kopplung(x, ja, hk_exp)
                if v[i - 1] != v_alt or m_k != m_alt:
                    _fg_nl(a0, a1, v[i - 1], m_k, ja, a_eff, f, g, zu)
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
                        ps, qdiag, horizonte, mit_varianz, v_eigen, hk_exp=1.0, il=-1):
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
    ja = ia if il < 0 else il
    nl = hk_exp != 1.0 and ja > 0
    zu = _cache_zu(nz, nl)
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
                m_k = _kopplung(x, ja, hk_exp)
                if vi != v_alt or m_k != m_alt:
                    _fg_nl(a0, a1, vi, m_k, ja, a_eff, f, g, zu)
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
def simuliere_rauschen_zustand(a0, a1, b, v, a_st, t_aussen, sonne, t_nb, x0, qdiag, rausch):
    """Wie `simuliere_rauschen` (lineares Modell), aber mit fertiger Stellgröße `v` und allen
    Zuständen je Minute als Ergebnis – damit sich ein Lauf aus Abschnitten mit verschiedenen
    Matrizen zusammensetzen lässt (Fenster offen/zu)."""
    n = v.shape[0]
    nz = a0.shape[0]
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
    xs = np.empty((n, nz))
    for i in range(n):
        for r in range(nz):
            xs[i, r] = x[r]
        _fg_in(a0, a1, v[i], cache, f, g)
        ein[0] = t_aussen[i]
        ein[1] = sonne[i]
        ein[2] = a_st[i]
        ein[4] = v[i]
        ein[5] = t_nb[i]
        vorhersage_in(x, p, f, g, b, ein, q, d, xt, t1, False)
        for r in range(nz):
            x[r] += qdiag[r] * rausch[i, r]
    return xs


@njit(cache=True, nogil=True)
def simuliere_rauschen(a0, a1, b, ia, gamma, u, a_arr, a_st, t_aussen, sonne, t_nb, x0, qdiag,
                       rausch, hk_exp=1.0, il=-1):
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
    ja = ia if il < 0 else il
    nl = hk_exp != 1.0 and ja > 0
    zu = _cache_zu(nz, nl)
    a_eff = np.empty((nz, nz))
    for i in range(n):
        luft[i] = x[ia]
        if nl:
            _fg_nl(a0, a1, v[i], _kopplung(x, ja, hk_exp), ja, a_eff, f, g, zu)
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

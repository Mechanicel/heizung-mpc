"""Größen, die aus mehreren Parametern eines Raummodells folgen (Verluste, Zeitkonstanten).

Sie sind leichter zu deuten als die einzelnen Parameter und oft besser bestimmt: Mehrere
Parameter können sich gegenseitig ausgleichen, während ihr gemeinsames Ergebnis feststeht.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from . import raummodell as rm

T_AUSSEN, T_INNEN = 0.0, 17.0  # Bezugspunkt der Verluste: 17 °C innen, 0 °C außen


def _abkuehlrate(s: rm.Struktur, w: dict[str, float], a: float, t_innen: float,
                 t_aussen: float) -> float:
    """Abkühlrate der Luft in K/h im Gleichgewicht der übrigen Speicher (keine Sonne, kein
    Heizen); a = Lieferung der Hausheizung (0..1)."""
    a0, _a1, b = rm.matrizen(s, w)
    ia = s.luft
    andere = [i for i, z in enumerate(s.zustaende) if i != ia and z not in ("d", "s")]
    x = np.zeros(len(s.zustaende))
    x[ia] = t_innen
    c = b @ np.array([t_aussen, 0.0, a, 1.0, 0.0, t_innen])
    if andere:
        x[andere] = np.linalg.solve(a0[np.ix_(andere, andere)],
                                    -(c[andere] + a0[np.ix_(andere, [ia])][:, 0] * t_innen))
    return float(-60 * (a0 @ x + c)[ia])


def stoerprofil_mittel(w: dict[str, float]) -> float:
    """Mittel eines Störprofils über die Woche in K/h (0 ohne Profil)."""
    def mittel(gruppe: str) -> float:
        return float(np.mean([w.get(n, 0.0) for n in rm.stoerprofil_schluessel(gruppe)]))

    if "sp_a_00" in w:
        return mittel("a")
    if "sp_w_00" in w:
        return (5.0 * mittel("w") + 2.0 * mittel("e")) / 7.0
    return 0.0


def verlust_bilanz(struktur: str, w: dict[str, float], t_aussen: float = T_AUSSEN,
                   t_innen: float = T_INNEN) -> dict[str, float]:
    """Stationäre Bilanz der Luft in K/h bei `t_innen` innen und `t_aussen` außen, Hausheizung
    liefert voll: `verlust` = Abkühlrate ohne jede Zusatzwärme (das, was das Modell als
    Verlust nach außen rechnet), `steigleitung` und `nachbarn` = Wärme ∝ a(t), `fremd` =
    konstante Zusatzwärme und Mittel eines Störprofils (ein Tagesprofil der Fremdwärme hat im
    Mittel 0), `netto` = Verlust minus alle Zusatzwärme: so viel muss der Heizkörper im
    Gleichgewicht nachliefern. Am Fühler sieht man das nur im ersten Augenblick – danach
    kühlen die Wände mit ab und bremsen (siehe `abkuehlraten`)."""
    s = rm.STRUKTUREN[struktur]
    ohne = w | {"k_steig": 0.0, "k_nw": 0.0, "k_fest": 0.0}
    verlust = _abkuehlrate(s, ohne, 0.0, t_innen, t_aussen)
    steig, nachbarn = 60.0 * w.get("k_steig", 0.0), 60.0 * w.get("k_nw", 0.0)
    fremd = 60.0 * w.get("k_fest", 0.0) + stoerprofil_mittel(w)
    return {"verlust": verlust, "steigleitung": steig, "nachbarn": nachbarn, "fremd": fremd,
            "netto": verlust - steig - nachbarn - fremd}


def abkuehlraten(struktur: str, w: dict[str, float], t_aussen: float = T_AUSSEN,
                 t_innen: float = T_INNEN) -> tuple[float, float]:
    """Abkühlrate, die man am Fühler sieht, wenn der Raum bei `t_innen` gehalten wurde und
    dann nicht mehr geheizt wird (alle Speicher zu Beginn auf `t_innen`, Hausheizung liefert,
    keine Sonne): Mittel der ersten Stunde und der zweiten bis vierten Stunde, in K/h. Anders
    als in der stationären Bilanz kühlen hier die Wände mit ab – diese Größe lässt sich mit
    gemessenen Abkühlraten vergleichen."""
    s = rm.STRUKTUREN[struktur]
    a0, _a1, b = rm.matrizen(s, w)
    n = len(s.zustaende)
    c = b @ np.array([t_aussen, 0.0, 1.0, 1.0, 0.0, t_innen])
    c[s.luft] += stoerprofil_mittel(w) / 60.0
    gross = np.zeros((n + 1, n + 1))
    gross[:n, :n], gross[:n, n] = a0, c
    start = np.array([*(0.0 if z == "d" else t_innen for z in s.zustaende), 1.0])
    nach = lambda minuten: float((expm(gross * minuten) @ start)[s.mess])
    t60, t240 = nach(60.0), nach(240.0)
    return t_innen - t60, (t60 - t240) / 3.0


def abgeleitet(struktur: str, w: dict[str, float]) -> dict[str, float]:
    """Größen, die aus mehreren Parametern folgen (Einheiten: min, h, K/h)."""
    s = rm.STRUKTUREN[struktur]
    a0, a1, b = rm.matrizen(s, w)
    ia = s.luft
    # die Störgröße zählt nicht zum Gleichgewicht (sie bleibt hier 0), der Fühler-Zustand
    # folgt nur der Luft
    andere = [i for i, z in enumerate(s.zustaende) if i != ia and z not in ("d", "s")]

    def verlust(a: float) -> float:
        """Abkühlrate der Luft im Gleichgewicht (Luft 17 °C, übrige Speicher im Gleichgewicht,
        außen 0 °C, keine Sonne, kein Heizen); a = Lieferung der Hausheizung (0..1)."""
        x = np.zeros(len(s.zustaende))
        x[ia] = T_INNEN
        c = b @ np.array([T_AUSSEN, 0.0, a, 1.0, 0.0, T_INNEN])
        if andere:
            x[andere] = np.linalg.solve(a0[np.ix_(andere, andere)],
                                        -(c[andere] + a0[np.ix_(andere, [ia])][:, 0] * T_INNEN))
        return float(-60 * (a0 @ x + c)[ia])

    bilanz = verlust_bilanz(struktur, w)
    erg = {"verlust_tag": verlust(1.0), "verlust_nacht": verlust(0.0),
           "verlust_luft": 60 * (T_INNEN - T_AUSSEN) / w["tau_la"],
           # stationäre Bilanz: Verlust ohne jede Zusatzwärme und netto (mit Steigleitung,
           # Nachbarn, konstanter Fremdwärme und dem Mittel eines Störprofils)
           "verlust_brutto": bilanz["verlust"], "verlust_netto": bilanz["netto"]}
    erg["abkuehlrate_1h"], erg["abkuehlrate_2_4h"] = abkuehlraten(struktur, w)
    if "h" in s.zustaende:
        ih = s.zustaende.index("h")
        v30 = 0.3 ** w["gamma"]
        erg["lade30"] = float(-1 / (a0 + v30 * a1)[ih, ih])
    if "w" in s.zustaende:
        iw = s.zustaende.index("w")
        erg["tau_wand"] = float(-1 / a0[iw, iw] / 60)
    return erg

"""Größen, die aus mehreren Parametern eines Raummodells folgen (Verluste, Zeitkonstanten).

Sie sind leichter zu deuten als die einzelnen Parameter und oft besser bestimmt: Mehrere
Parameter können sich gegenseitig ausgleichen, während ihr gemeinsames Ergebnis feststeht.
"""

from __future__ import annotations

import numpy as np

from . import raummodell as rm

T_AUSSEN, T_INNEN = 0.0, 17.0  # Bezugspunkt der Verluste: 17 °C innen, 0 °C außen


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

    erg = {"verlust_tag": verlust(1.0), "verlust_nacht": verlust(0.0),
           "verlust_luft": 60 * (T_INNEN - T_AUSSEN) / w["tau_la"]}
    if "h" in s.zustaende:
        ih = s.zustaende.index("h")
        v30 = 0.3 ** w["gamma"]
        erg["lade30"] = float(-1 / (a0 + v30 * a1)[ih, ih])
    if "w" in s.zustaende:
        iw = s.zustaende.index("w")
        erg["tau_wand"] = float(-1 / a0[iw, iw] / 60)
    return erg

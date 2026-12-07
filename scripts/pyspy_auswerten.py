#!/usr/bin/env python3
"""Rohausgabe von py-spy (scripts/mit_pyspy.py) auswerten: teuerste Stellen.

    python scripts/pyspy_auswerten.py <datei.txt> [anzahl]

„eigen“ = Proben, in denen die Stelle zuoberst auf dem Stapel steht (dort wird gerechnet;
ein Aufruf eines numba-Kerns erscheint als Zeile, die ihn aufruft). „inklusive“ = Proben,
in denen die Funktion irgendwo auf dem Stapel steht. Anteile beziehen sich auf alle
aktiven Proben aller Prozesse (≈ CPU-Zeit; wartende Prozesse zählen nicht).
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

RAHMEN = re.compile(r"^(?P<fn>.*?) \((?P<datei>[^():]+?)(?::(?P<zeile>\d+))?\)$")


def kurz(datei: str) -> str:
    for marke in ("heizung_mpc/", "site-packages/", "lib/python3.12/"):
        if marke in datei:
            return datei.split(marke, 1)[1]
    return datei


def zerlege(rahmen: str) -> tuple[str, str]:
    """(Funktion mit Datei, Funktion mit Datei und Zeile)"""
    m = RAHMEN.match(rahmen.strip())
    if not m:
        return rahmen, rahmen
    fn, datei, zeile = m["fn"], kurz(m["datei"]), m["zeile"]
    return f"{fn} ({datei})", f"{fn} ({datei}:{zeile})" if zeile else f"{fn} ({datei})"


def main() -> int:
    datei = Path(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    eigen_zeile: Counter[str] = Counter()
    eigen_fn: Counter[str] = Counter()
    inklusiv: Counter[str] = Counter()
    gesamt = 0
    for zeile in datei.read_text(encoding="utf-8", errors="replace").splitlines():
        if not zeile.strip():
            continue
        stapel, _, zahl = zeile.rpartition(" ")
        try:
            k = int(zahl)
        except ValueError:
            continue
        rahmen = [r for r in stapel.split(";") if r and not r.startswith("process ")
                  and not r.startswith("thread ")]
        if not rahmen:
            continue
        gesamt += k
        fn, fz = zerlege(rahmen[-1])
        eigen_zeile[fz] += k
        eigen_fn[fn] += k
        for f in {zerlege(r)[0] for r in rahmen}:
            inklusiv[f] += k
    print(f"{gesamt} Proben\n")
    for titel, zaehler in (("eigen, je Zeile", eigen_zeile), ("eigen, je Funktion", eigen_fn),
                           ("inklusive, je Funktion", inklusiv)):
        print(f"## {titel}\n\n| Anteil | Stelle |\n|---:|---|")
        for stelle, k in zaehler.most_common(n):
            print(f"| {100 * k / gesamt:5.1f} % | `{stelle}` |")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

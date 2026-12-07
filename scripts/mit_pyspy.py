#!/usr/bin/env python3
"""Einen heizung-mpc-Befehl unter py-spy laufen lassen (Profiling im Labor).

    heizung-lab run <branch> py scripts/mit_pyspy.py <ziel.txt> <befehl …>
    z. B.  … py scripts/mit_pyspy.py privat/data/messung/profil_nt.txt messen nachtraining

py-spy (`uv tool install py-spy`) tastet alle Prozesse ab, auch die Rechenprozesse
(--subprocesses), ohne sie anzuhalten (--nonblocking). Ausgabe im Rohformat (eine Zeile je
Aufrufstapel mit Anzahl der Proben); Auswertung mit scripts/pyspy_auswerten.py.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    ziel = Path(sys.argv[1])
    ziel.parent.mkdir(parents=True, exist_ok=True)
    pyspy = shutil.which("py-spy") or str(Path.home() / ".local" / "bin" / "py-spy")
    befehl = [pyspy, "record", "--subprocesses", "--nonblocking", "--rate", "50",
              "--format", "raw", "--output", str(ziel), "--",
              sys.executable, "-m", "heizung_mpc.cli", *sys.argv[2:]]
    return subprocess.call(befehl)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Datenschutz-Check für das öffentliche Repo (vor jedem Push und in der CI).

Prüft die versionierten Dateien und die Commit-Nachrichten:
- keine Dateien aus privat/, keine .env, keine Daten (Parquet, Dumps)
- keine privaten IP-Adressen, keine Personen-/Handy-/Tracker-Entitäten
- keine weiteren privaten Begriffe: zusätzliche Muster (reguläre Ausdrücke, einer je Zeile)
  aus der Umgebungsvariable DATENSCHUTZ_MUSTER oder aus der Datei, die
  DATENSCHUTZ_MUSTER_DATEI nennt (Standard: privat/config/datenschutz_muster.txt).
  Die Muster selbst stehen nie im Repo.

Rückgabe 0 = sauber, 1 = Treffer. Ausgegeben werden nur Datei und Zeilennummer (bzw. der
Commit) und die Art des Treffers – nie der gefundene Text und nie ein Muster. Die Logs der CI
sind bei einem öffentlichen Repo für alle sichtbar.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

VERBOTENE_PFADE = re.compile(r"(^|/)privat/|(^|/)\.env$|\.parquet$|\.sql(\.gz)?$|\.dump$")
ALLGEMEIN = {
    "private IP-Adresse": re.compile(
        r"\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b"),
    "Personen-/Handy-/Tracker-Entität": re.compile(
        r"\b(?:person|notify|device_tracker)\.[a-z0-9_]+"),
}


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True,
                          encoding="utf-8", errors="replace").stdout


def _zusatzmuster() -> list[re.Pattern]:
    texte = [os.environ.get("DATENSCHUTZ_MUSTER", "")]
    datei = Path(os.environ.get("DATENSCHUTZ_MUSTER_DATEI",
                                "privat/config/datenschutz_muster.txt"))
    if datei.exists():
        texte.append(datei.read_text(encoding="utf-8"))
    muster = []
    for zeile in "\n".join(texte).splitlines():
        zeile = zeile.strip()
        if zeile and not zeile.startswith("#"):
            muster.append(re.compile(zeile, re.IGNORECASE))
    return muster


def main() -> int:
    treffer: list[str] = []
    zusatz = _zusatzmuster()
    dateien = [d for d in _git("ls-files").splitlines() if d]
    for d in dateien:
        if VERBOTENE_PFADE.search(d):
            treffer.append(f"{d}: Datei darf nicht im Repo sein")
    for d in dateien:
        try:
            text = Path(d).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for nr, zeile in enumerate(text.splitlines(), 1):
            for name, m in ALLGEMEIN.items():
                if m.search(zeile):
                    treffer.append(f"{d}:{nr}: {name}")
            if any(m.search(zeile) for m in zusatz):
                treffer.append(f"{d}:{nr}: privater Begriff")
    nachrichten = _git("log", "--format=%H%x09%B%x00").split("\x00")
    for eintrag in nachrichten:
        if "\t" not in eintrag:
            continue
        commit, text = eintrag.strip().split("\t", 1)
        for name, m in ALLGEMEIN.items():
            if m.search(text):
                treffer.append(f"Commit {commit[:10]}: {name} in der Nachricht")
        if any(m.search(text) for m in zusatz):
            treffer.append(f"Commit {commit[:10]}: privater Begriff in der Nachricht")
    if treffer:
        print("Datenschutz-Check: TREFFER")
        for t in treffer:
            print("  " + t)
        return 1
    print(f"Datenschutz-Check: sauber ({len(dateien)} Dateien, {len(nachrichten) - 1} Commits, "
          f"{'mit' if zusatz else 'ohne'} private Begriffe)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

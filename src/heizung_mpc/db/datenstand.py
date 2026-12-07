"""Eingefrorener Datenstand für Messläufe (Laufzeit und Regressionstest).

`einfrieren` schreibt das Minutenraster und die Kalibrierungen aller Räume als Parquet in einen
Ordner. Ist die Umgebungsvariable HEIZUNG_DATENSTAND auf diesen Ordner gesetzt, liest das Laden
der Raumdaten (`modell.raumdaten`) von dort statt aus der Datenbank. So rechnen Läufe vor und
nach einer Änderung auf denselben Daten, auch wenn das Labor inzwischen neue Daten von Prod
kopiert hat. Rechenprozesse erben die Variable.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from . import rohwerte

UMGEBUNG = "HEIZUNG_DATENSTAND"


def ordner() -> Path | None:
    """Ordner des eingefrorenen Datenstands oder None (dann gilt die Datenbank)."""
    o = os.environ.get(UMGEBUNG)
    return Path(o) if o else None


def pruefsumme(o: Path) -> str:
    """SHA-256 über alle Parquet-Dateien des Ordners (Name und Inhalt, sortiert)."""
    h = hashlib.sha256()
    for datei in sorted(o.glob("*.parquet")):
        h.update(datei.name.encode())
        h.update(datei.read_bytes())
    return h.hexdigest()


def einfrieren(eng, ziel: Path, raeume: list[str]) -> dict:
    """Minuten und Kalibrierungen der Räume nach `ziel` schreiben (vorhandene Dateien werden
    nicht überschrieben: ein Datenstand bleibt, wie er ist)."""
    if (ziel / "datenstand.json").exists():
        raise FileExistsError(f"Datenstand gibt es schon: {ziel}")
    ziel.mkdir(parents=True, exist_ok=True)
    info: dict = {"raeume": {}}
    for k in raeume:
        m = rohwerte.lade_minuten(eng, k)
        m.to_parquet(ziel / f"minuten_{k}.parquet")
        rohwerte.kalibrierungen(eng, k).to_parquet(ziel / f"kalibrierungen_{k}.parquet")
        info["raeume"][k] = {"minuten": len(m), "von": str(m.index[0]), "bis": str(m.index[-1])}
    info["pruefsumme"] = pruefsumme(ziel)
    (ziel / "datenstand.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


def lade_minuten(o: Path, raum: str) -> pd.DataFrame | None:
    datei = o / f"minuten_{raum}.parquet"
    return pd.read_parquet(datei) if datei.exists() else None


def kalibrierungen(o: Path, raum: str) -> pd.DataFrame:
    return pd.read_parquet(o / f"kalibrierungen_{raum}.parquet")

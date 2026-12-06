"""Zahlen sicher nach JSON und zurück (PostgreSQL-jsonb kennt kein NaN und kein ±inf)."""

from __future__ import annotations

import json
import math

import pandas as pd


def json_sicher(x: object) -> object:
    """Für jsonb: NaN → None, ±inf → "inf"/"-inf", numpy-Skalare → Python, Zeitstempel → ISO."""
    if isinstance(x, float):
        if math.isnan(x):
            return None
        if math.isinf(x):
            return "inf" if x > 0 else "-inf"
        return x
    if isinstance(x, dict):
        return {str(k): json_sicher(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_sicher(v) for v in x]
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):  # numpy-Skalare
        try:
            return json_sicher(x.item())
        except (ValueError, AttributeError):
            return str(x)
    if isinstance(x, pd.Timestamp):
        return x.isoformat()
    return x


def als_json(x: object) -> str:
    """JSON-Text für eine jsonb-Spalte."""
    return json.dumps(json_sicher(x), ensure_ascii=False)


def zahl(v: object) -> float:
    """Umkehrung von `json_sicher` für Einzelwerte."""
    if v is None:
        return float("nan")
    if v == "inf":
        return float("inf")
    if v == "-inf":
        return float("-inf")
    return float(v)  # type: ignore[arg-type]

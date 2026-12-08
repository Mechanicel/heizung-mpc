"""Störfaktor: der Störgrößen-Zustand je Raum und Minute, abgelegt und ausgewertet.

Die Reihe (Tabelle `stoerfaktor`) ist die unbekannte Zusatzwärme auf die Raumluft in K/h:
gefiltert (nur Vergangenheit – so viel weiß ein Regler) und geglättet (für die Analyse), je mit
Standardabweichung. Sie und alles daraus Abgeleitete gelten als persönliche Daten (sie
verraten, wann jemand zuhause ist): nur Datenbank und `privat/`, nie ins Repo.

Die Auswertungen unten rechnen auf übergebenen Tabellen und kennen die Datenbank nicht.
"""

from __future__ import annotations

import pandas as pd
from sqlalchemy import Engine, inspect, text

from . import db
from .konfig import TZ

TABELLE = "stoerfaktor"
SPALTEN = ("gefiltert", "sd_gefiltert", "geglaettet", "sd_geglaettet", "a")
ERHOEHT = 0.2  # K/h: ab hier gilt die Störgröße als „erhöht“ (gut eine Fühlerstufe in 1 h)
WOCHENTAGE = ("Mo", "Di", "Mi", "Do", "Fr", "Sa", "So")


def vorhanden(eng: Engine) -> bool:
    """Gibt es die Tabelle und Werte darin? (Alte Datenbanken ohne die Migration: nein.)"""
    if TABELLE not in inspect(eng).get_table_names():
        return False
    with eng.connect() as c:
        return c.execute(text(f"SELECT EXISTS (SELECT 1 FROM {TABELLE})")).scalar()


def speichere(eng: Engine, variante: str, reihen: dict[str, pd.DataFrame], meta: dict) -> int:
    """Ersetzt den ganzen Inhalt durch die Reihen der Variante (je Raum eine Tabelle mit den
    Spalten in `SPALTEN`, Index = Zeit). `meta` kommt in die Einstellungen."""
    teile = []
    for raum, df in reihen.items():
        t = df[list(SPALTEN)].copy()
        t.insert(0, "ts", df.index.tz_convert("UTC"))
        t.insert(0, "raum", raum)
        teile.append(t)
    alle = pd.concat(teile, ignore_index=True)
    alle["variante"] = variante
    with db.lauf(eng, "stoerfaktor", {"variante": variante}) as lauf:
        alle["lauf_id"] = lauf.id
        with lauf.conn.begin():
            lauf.conn.execute(text(f"DELETE FROM {TABELLE}"))
            db.kopiere(lauf.conn, TABELLE, alle)
            db.setze_einstellung(lauf.conn, "stoerfaktor", {"variante": variante, **meta})
        lauf.melde(f"{len(alle)} Minuten, Variante {variante}")
    return len(alle)


def lade(eng: Engine, raum: str | None = None, von: pd.Timestamp | None = None,
         bis: pd.Timestamp | None = None) -> pd.DataFrame:
    """Reihe(n) aus der Datenbank: Index = Zeit (lokal), Spalte `raum` und die Werte."""
    sql, params = f"SELECT raum, ts, {', '.join(SPALTEN)} FROM {TABELLE} WHERE TRUE", {}
    if raum is not None:
        sql, params["r"] = sql + " AND raum = :r", raum
    if von is not None:
        sql, params["v"] = sql + " AND ts >= :v", von.tz_convert("UTC").to_pydatetime()
    if bis is not None:
        sql, params["b"] = sql + " AND ts < :b", bis.tz_convert("UTC").to_pydatetime()
    df = pd.read_sql(text(sql + " ORDER BY raum, ts"), eng, params=params)
    df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("ts"), utc=True)).tz_convert(TZ)
    df.index.name = "zeit"
    return df


def meta(eng: Engine) -> dict:
    with eng.connect() as c:
        return db.einstellung(c, "stoerfaktor") or {}


# ---------------------------------------------------------------- Auswertungen


def raster(reihe: pd.Series, minuten: int = 30) -> pd.DataFrame:
    """Uhrzeit × Datum: Mittel je Abschnitt von `minuten` (Zeilen = Tage, Spalten = Uhrzeit)."""
    t = reihe.dropna()
    abschnitt = (t.index.hour * 60 + t.index.minute) // minuten * minuten
    tab = t.groupby([t.index.strftime("%Y-%m-%d"), abschnitt]).mean().unstack()
    tab = tab.reindex(columns=range(0, 1440, minuten))
    tab.columns = [f"{m // 60:02d}:{m % 60:02d}" for m in tab.columns]
    return tab


def je_wochentag(reihe: pd.Series) -> pd.DataFrame:
    """Mittel je Wochentag (Zeilen) und Stunde (Spalten), dazu die Zahl der Tage je Zeile."""
    t = reihe.dropna()
    tab = t.groupby([t.index.dayofweek, t.index.hour]).mean().unstack()
    tab = tab.reindex(index=range(7), columns=range(24))
    tage = pd.Series(t.index.strftime("%Y-%m-%d"), index=t.index.dayofweek).groupby(level=0
                                                                                   ).nunique()
    tab.insert(0, "Tage", tage.reindex(range(7)).fillna(0).astype(int))
    tab.index = list(WOCHENTAGE)
    return tab


def zusammenhang(reihe: pd.Series, andere: dict[str, pd.Series]) -> dict[str, float]:
    """Korrelation der Störgröße mit anderen Reihen (gleicher Index, z. B. a(t), Außen,
    Sonne). Hohe Werte mit a(t) heißen: Bei Steigleitung oder Hausheizprofil fehlt etwas."""
    erg = {}
    for name, x in andere.items():
        beide = pd.concat([reihe, x], axis=1, join="inner").dropna()
        ok = len(beide) > 10 and beide.iloc[:, 0].std() > 0 and beide.iloc[:, 1].std() > 0
        erg[name] = float(beide.iloc[:, 0].corr(beide.iloc[:, 1])) if ok else float("nan")
    return erg


def raumvergleich(breit: pd.DataFrame, schwelle: float = ERHOEHT) -> dict:
    """`breit`: Spalten = Räume, Werte = Störgröße (K/h). Korrelation zwischen den Räumen und
    wie oft die Störgröße in wie vielen Räumen gleichzeitig erhöht ist. Gleichzeitig in allen
    Räumen spricht für Haus oder Hausheizung, nur in einem Raum für Menschen oder Geräte."""
    t = breit.dropna()
    erhoeht = (t > schwelle).sum(axis=1)
    n = max(len(t), 1)
    return {"korrelation": t.corr(), "minuten": len(t),
            "anteil_je_anzahl": {int(k): float((erhoeht == k).sum()) / n
                                 for k in range(len(t.columns) + 1)},
            "anteil_mind_3": float((erhoeht >= 3).sum()) / n,
            "anteil_genau_1": float((erhoeht == 1).sum()) / n}


def watt(k_je_h: float, volumen_m3: float, faktor: float = 1.0) -> float:
    """Grobe Umrechnung in Watt: K/h × Wärmekapazität der Raumluft (1,2 kg/m³ × 1005 J/kg/K ×
    Volumen), mal `faktor` für Möbel und Oberflächen. ANNAHME: Mit faktor = 1 zählt nur die
    Luft; das ist eine untere Grenze, real eher das Zwei- bis Fünffache."""
    return k_je_h / 3600.0 * 1.2 * 1005.0 * volumen_m3 * faktor

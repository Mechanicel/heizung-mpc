"""Störfaktor: der Störgrößen-Zustand je Raum und Minute, abgelegt und ausgewertet.

Die Reihe (Tabelle `stoerfaktor`) ist die unbekannte Zusatzwärme auf die Raumluft in K/h:
gefiltert (nur Vergangenheit – so viel weiß ein Regler) und geglättet (für die Analyse), je mit
Standardabweichung. Sie und alles daraus Abgeleitete gelten als persönliche Daten (sie
verraten, wann jemand zuhause ist): nur Datenbank und `privat/`, nie ins Repo.

Die Auswertungen unten rechnen auf übergebenen Tabellen und kennen die Datenbank nicht.
"""

from __future__ import annotations

import numpy as np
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


def _alle_meta(conn) -> dict:
    """Angaben zu allen Varianten: {"standard": Name, "varianten": {Name: {...}}}. Der ältere
    Stand mit nur einer Variante wird beim Lesen in diese Form gebracht."""
    m = db.einstellung(conn, "stoerfaktor") or {}
    if "varianten" not in m:
        m = ({"standard": m["variante"], "varianten": {m["variante"]: m}} if "variante" in m
             else {"standard": None, "varianten": {}})
    return m


def speichere(eng: Engine, variante: str, reihen: dict[str, pd.DataFrame], meta: dict,
              standard: bool = True) -> int:
    """Ersetzt die Reihen dieser Variante (je Raum eine Tabelle mit den Spalten in `SPALTEN`,
    Index = Zeit); andere Varianten bleiben stehen. `meta` kommt in die Einstellungen;
    `standard`: Diese Variante zeigt die Seite zuerst."""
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
            lauf.conn.execute(text(f"DELETE FROM {TABELLE} WHERE variante = :v"),
                              {"v": variante})
            db.kopiere(lauf.conn, TABELLE, alle)
            m = _alle_meta(lauf.conn)
            m["varianten"][variante] = {"variante": variante, **meta}
            if standard or not m.get("standard"):
                m["standard"] = variante
            db.setze_einstellung(lauf.conn, "stoerfaktor", m)
        lauf.melde(f"{len(alle)} Minuten, Variante {variante}")
    return len(alle)


def varianten(eng: Engine) -> list[str]:
    """Namen der abgelegten Varianten, die Standard-Variante zuerst."""
    with eng.connect() as c:
        namen = [z[0] for z in c.execute(text(
            f"SELECT DISTINCT variante FROM {TABELLE} ORDER BY variante"))]
        standard = _alle_meta(c).get("standard")
    return sorted(namen, key=lambda n: (n != standard, n))


def lade(eng: Engine, raum: str | None = None, von: pd.Timestamp | None = None,
         bis: pd.Timestamp | None = None, variante: str | None = None) -> pd.DataFrame:
    """Reihe(n) einer Variante aus der Datenbank (ohne Angabe die Standard-Variante):
    Index = Zeit (lokal), Spalte `raum` und die Werte."""
    if variante is None:
        da = varianten(eng)
        variante = da[0] if da else ""
    sql = f"SELECT raum, ts, {', '.join(SPALTEN)} FROM {TABELLE} WHERE variante = :var"
    params: dict = {"var": variante}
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


def meta(eng: Engine, variante: str | None = None) -> dict:
    """Angaben zu einer Variante (ohne Angabe die Standard-Variante)."""
    with eng.connect() as c:
        m = _alle_meta(c)
    return m["varianten"].get(variante or m.get("standard") or "", {})


def wind(eng: Engine, index: pd.DatetimeIndex) -> pd.Series:
    """Windgeschwindigkeit aus dem Wetter-Eintrag je Minute von `index` (letzter Wert gilt
    weiter); leer, wenn der Verlauf keinen Wind enthält."""
    df = pd.read_sql(text(
        "SELECT ts, attribute->>'wind_speed' AS wind FROM rohwerte "
        "WHERE entity_id = 'weather.forecast_home' AND attribute ? 'wind_speed' ORDER BY ts"),
        eng)
    if df.empty:
        return pd.Series(np.nan, index=index)
    s = pd.Series(pd.to_numeric(df["wind"], errors="coerce").to_numpy(),
                  index=pd.DatetimeIndex(pd.to_datetime(df["ts"], utc=True)).tz_convert(TZ))
    s = s[~s.index.duplicated(keep="last")]
    return s.reindex(s.index.union(index)).ffill().reindex(index)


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


# ---------------------------------------------------------------- bekannte Ereignisse, Rückprall

EREIGNISSE = ("Leck/Ausfall", "Kalibrierung", "Lüften", "Kochen")
SCHWELLE_PHASE = 0.3  # K/h: ab hier zählt eine positive Phase für den Rückprall-Test
PHASE_MIN = 20  # min: Mindestdauer einer positiven Phase
RUECKPRALL_FENSTER = 360  # min: so lange nach der Phase wird die negative Fläche gezählt


def bekannte_ereignisse(df: pd.DataFrame) -> pd.DataFrame:
    """Je Minute, welches bekannte Ereignis läuft (Spalten wie `EREIGNISSE`, dazu „bekannt“):
    Leck/Ausfall = Ausschlüsse der Konfiguration außer dem reinen Kalibrier-Fenster,
    Kalibrierung = Kalibrier-Fenster des Ventils, Lüften = Fenster offen, Lüften vermutet oder
    die halbe Stunde danach, Kochen."""

    def spalte(name: str) -> np.ndarray:
        return (df[name].fillna(False).to_numpy(dtype=bool) if name in df
                else np.zeros(len(df), dtype=bool))

    grund = (df["ausschluss_grund"].fillna("").astype(str) if "ausschluss_grund" in df
             else pd.Series("", index=df.index))
    kal = grund.str.contains("Kalibrier-Fenster").to_numpy()
    nur_kal = grund.str.startswith("Kalibrier-Fenster").to_numpy()
    erg = pd.DataFrame({
        "Leck/Ausfall": spalte("ausschluss") & ~nur_kal, "Kalibrierung": kal,
        "Lüften": spalte("fenster_offen") | spalte("lueften_vermutet") | spalte("nach_lueften"),
        "Kochen": spalte("kochen")}, index=df.index)
    erg["bekannt"] = erg.any(axis=1)
    return erg


def rueckprall(reihe: np.ndarray, wand: np.ndarray | None = None,
               schwelle: float = SCHWELLE_PHASE, dauer: int = PHASE_MIN,
               fenster: int = RUECKPRALL_FENSTER) -> pd.DataFrame:
    """Rückprall-Test: je positiver Phase der Störgröße (über `schwelle` K/h, mindestens
    `dauer` min) ihre Fläche in K und die negative Fläche in den `fenster` Minuten danach
    (bis zur nächsten positiven Phase). `wand`: geschätzte Wandtemperatur je Minute; dann
    auch ihre Änderung über die Phase. Heben sich die Flächen regelmäßig auf, teilen sich
    Störgröße und Wandspeicher dieselbe Wärme (Artefakt)."""
    x = np.nan_to_num(np.asarray(reihe, dtype=float))
    oben = x > schwelle
    start = np.flatnonzero(oben & ~np.r_[False, oben[:-1]])
    ende = np.flatnonzero(oben & ~np.r_[oben[1:], False]) + 1
    phasen = [(int(a), int(e)) for a, e in zip(start, ende, strict=True) if e - a >= dauer]
    zeilen = []
    for j, (a, e) in enumerate(phasen):
        naechste = phasen[j + 1][0] if j + 1 < len(phasen) else len(x)
        bis = min(e + fenster, naechste, len(x))
        positiv = float(x[a:e].sum() / 60.0)
        negativ = float(-np.clip(x[e:bis], None, 0.0).sum() / 60.0)
        z = {"beginn": int(a), "ende": int(e), "dauer_min": int(e - a), "positiv": positiv,
             "negativ": negativ, "verhaeltnis": negativ / positiv if positiv > 0 else np.nan,
             "danach_min": int(bis - e)}
        if wand is not None:
            z["wand_aenderung"] = float(wand[e - 1] - wand[a])
        zeilen.append(z)
    return pd.DataFrame(zeilen)


def streuung(reihe: pd.Series, ohne: pd.Series | None = None) -> dict[str, float]:
    """Mittel und Streuung der Reihe, über alle Minuten und ohne die in `ohne` markierten."""
    t = reihe.dropna()
    erg = {"mittel": float(t.mean()), "streuung": float(t.std()), "minuten": len(t)}
    if ohne is not None:
        u = t[~ohne.reindex(t.index).fillna(False).to_numpy(dtype=bool)]
        erg |= {"mittel_ohne": float(u.mean()) if len(u) else float("nan"),
                "streuung_ohne": float(u.std()) if len(u) else float("nan"),
                "minuten_ohne": len(u)}
    return erg


# ---------------------------------------------------------------- C3 (geplant, kein Lauf)

TAGE_HALB = 7.0  # nach so vielen Tagen zählt das gelernte Profil zur Hälfte (Schrumpfung zu 0)


def stoerprofil(reihe: pd.Series, a: pd.Series | None = None, sperre: pd.Series | None = None,
                minuten: int = 30, getrennt: bool = False, tage_halb: float = TAGE_HALB
                ) -> pd.DataFrame:
    """Gerüst für Variante C3 (PLAN.md, „Heizkörper-Priors und Störgrößen-Zustand“): erwarteter
    Verlauf der Störgröße je Uhrzeit aus den vergangenen Tagen. Noch in keiner Variante
    verwendet; gerechnet wird C3 erst ab etwa drei Wochen Daten.

    - Mittel je Abschnitt von `minuten` über die Tage, zu 0 geschrumpft mit n / (n +
      `tage_halb`), n = Zahl der Tage mit Werten im Abschnitt.
    - Minuten in `sperre` (z. B. die zwei Stunden nach dem Pausenende der Hausheizung) zählen
      nicht: Das Profil darf den Anlauf der Hausheizung nicht aufsaugen.
    - Mit `a` (Verlauf der Hausheizung) wird vorher der Teil der Störgröße abgezogen, der mit
      a(t) läuft (Ausgleichsgerade); gelernt wird nur aus dem Rest.
    - `getrennt`: eigene Zeilen für Werktage (Mo–Fr) und Wochenende.
    Rückgabe: Zeilen = „alle“ bzw. „Werktag“/„Wochenende“, Spalten = Uhrzeit; dazu je Zeile
    die Zahl der Tage (`Tage`)."""
    t = reihe.dropna()
    if a is not None:
        beide = pd.concat([t, a], axis=1, join="inner").dropna()
        x, y = beide.iloc[:, 1].to_numpy(), beide.iloc[:, 0].to_numpy()
        if len(beide) > 10 and np.std(x) > 0:
            steigung, achse = np.polyfit(x, y, 1)
            t = pd.Series(y - (steigung * x + achse) + float(np.mean(y)), index=beide.index)
    if sperre is not None:
        t = t[~sperre.reindex(t.index).fillna(False).to_numpy(dtype=bool)]
    gruppe = (np.where(t.index.dayofweek < 5, "Werktag", "Wochenende") if getrennt
              else np.full(len(t), "alle"))
    abschnitt = (t.index.hour * 60 + t.index.minute) // minuten * minuten
    tag = t.index.strftime("%Y-%m-%d")
    je_tag = t.groupby([gruppe, abschnitt, tag]).mean()
    mittel = je_tag.groupby(level=[0, 1]).mean()
    n = je_tag.groupby(level=[0, 1]).size()
    tab = (mittel * n / (n + tage_halb)).unstack(1).reindex(columns=range(0, 1440, minuten))
    tab.columns = [f"{m // 60:02d}:{m % 60:02d}" for m in tab.columns]
    tage = pd.Series(tag, index=gruppe).groupby(level=0).nunique()
    tab.insert(0, "Tage", tage.reindex(tab.index).fillna(0).astype(int))
    return tab

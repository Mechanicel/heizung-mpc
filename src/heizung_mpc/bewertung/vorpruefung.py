"""Vorprüfungen ohne Modell (PLAN.md „Unerklärte Wärme erklären“, Schritt 2; nur Labor).

Was sagen die Daten selbst, bevor ein Baustein gebaut wird? Alle Auswertungen ohne bekannte
Ereignisse (Leck, Kalibrier-Fenster, Lüften, Kochen):
  (a) Verzug vom Öffnen bis zur ersten Fühlerstufe nach oben – gegen die wirksame Öffnung und
      die Uhrzeit. Wächst er bei kleiner Öffnung stark, hängt die Totzeit vom Durchfluss ab.
  (b) Hub je wirksamer Öffnung × Minute – gegen die Außentemperatur (aktuell, über 12 h und
      24 h gemittelt) und den Abstand zum Pausenende der Hausheizung. Gibt es eine Heizkurve?
  (c) Abweichung eines Raums (Fühler minus Modell B2 nach 60 min) gegen den Temperatur-
      unterschied zu den anderen Räumen. Wärmeaustausch durch Türen und Innenwände?
  (d) Verlauf nach dem Heizen, getrennt nach Auslöser: Aufheizen nach einem Soll-Sprung aus
      dem Zeitplan oder Puls des Reglers (der Regler heizt gerade dann, wenn der Raum
      unerwartet abkühlt – das verfälscht den Mittelwert über alle Heizphasen).

Unsicherheit: 90-%-Intervall per Block-Bootstrap über Kalendertage. Die „wirksame Öffnung“ ist
die Öffnung nach dem Totbereich je Kalibrier-Abschnitt aus Variante E1.
Ergebnisse und Abbildungen unter <daten>/modell/vorpruefung/ (privat).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .. import db
from ..entitaeten import RAEUME_MIT_VERLAUF as RAEUME
from ..konfig import modell_ordner
from ..modell import raummodell as rm
from ..modell.mehrschritt import startpunkte
from ..modell.raumdaten import RaumDaten, lade_raumdaten
from ..modell.rezept import BEGINN
from ..modell.schaetzung import Modell
from .pulsantwort import KURZ_MIN, ereignisse

ZIEHUNGEN = 2000
VERZUG_MAX = 90  # so lange nach dem Öffnen wird auf die erste Stufe nach oben gewartet
SOLL_SPRUNG = 0.5  # K: ab so viel nach oben gilt das Soll als „gesprungen“
SPRUNG_FENSTER = 10  # min: Heizbeginn so kurz nach dem Soll-Sprung = Aufheizen nach Zeitplan


def ordner() -> Path:
    o = modell_ordner() / "vorpruefung"
    o.mkdir(parents=True, exist_ok=True)
    return o


def bootstrap(tabelle: pd.DataFrame, statistik, ziehungen: int = ZIEHUNGEN, seed: int = 0
              ) -> tuple[float, float, float, int]:
    """(Wert, 5 %, 95 %, Zahl der Tage) einer Statistik mit Block-Bootstrap über Kalendertage.
    `tabelle` braucht eine Spalte „tag“; `statistik` bekommt eine Tabelle und liefert eine Zahl."""
    wert = float(statistik(tabelle))
    gruppen = [g for _, g in tabelle.groupby("tag")]
    if len(gruppen) < 3:
        return wert, float("nan"), float("nan"), len(gruppen)
    rng = np.random.default_rng(seed)
    werte = []
    for _ in range(ziehungen):
        idx = rng.integers(0, len(gruppen), size=len(gruppen))
        w = statistik(pd.concat([gruppen[i] for i in idx], ignore_index=True))
        if np.isfinite(w):
            werte.append(w)
    if len(werte) < ziehungen // 2:
        return wert, float("nan"), float("nan"), len(gruppen)
    lo, hi = np.quantile(werte, [0.05, 0.95])
    return wert, float(lo), float(hi), len(gruppen)


def rang_korrelation(x: str, y: str):
    """Statistik für `bootstrap`: Rangkorrelation (Spearman) zweier Spalten."""

    def f(t: pd.DataFrame) -> float:
        t = t[[x, y]].dropna()
        if len(t) < 5 or t[x].nunique() < 2 or t[y].nunique() < 2:
            return float("nan")
        return float(t[x].rank().corr(t[y].rank()))

    return f


def wirksame_oeffnung(d: RaumDaten, werte: dict[str, float]) -> np.ndarray:
    """Öffnung nach dem Totbereich (je Kalibrier-Abschnitt, falls geschätzt), 0 bis 1."""
    return rm.totbereich(d.u, rm.totbereich_verlauf(werte, d.abschnitt))


def heizereignisse(d: RaumDaten, werte: dict[str, float], p_ende: float) -> pd.DataFrame:
    """Je Heizereignis ab Trainingsbeginn (Pausen bis 10 min zählen dazu): Verzug bis zur
    ersten Fühlerstufe nach oben, Hub, wirksame Öffnung, Außentemperaturen, Auslöser. Ereignisse
    mit bekannten Ereignissen im Fenster zählen nicht (`gestoert`)."""
    x = wirksame_oeffnung(d, werte)
    f = d.fuehler
    aussen = pd.Series(d.t_aussen, index=d.index)
    aussen12 = aussen.rolling("12h", min_periods=60).mean().to_numpy()
    aussen24 = aussen.rolling("24h", min_periods=60).mean().to_numpy()
    soll = d.df["soll"].to_numpy(dtype=float) if "soll" in d.df else np.full(len(f), np.nan)
    sprung = np.r_[False, np.diff(soll) >= SOLL_SPRUNG]
    ab = int(d.index.searchsorted(BEGINN))
    zeilen = []
    for a, e, bis in ereignisse(d.u, ab, len(d.u)):
        gestoert = bool((~d.fit_ok[max(a - 10, 0):bis + 1]).any() or np.isnan(f[a]))
        offen = x[a:e] > 0
        z = {"raum": d.kuerzel, "beginn": d.index[a], "tag": str(d.index[a].date()),
             "gestoert": gestoert, "offen_min": int((d.u[a:e] > 0).sum()),
             "wirksam_min": int(offen.sum()),
             "oeffnung": float(d.u[a:e][d.u[a:e] > 0].mean() * 100),
             "wirksam": float(x[a:e][offen].mean() * 100) if offen.any() else 0.0,
             "staerke": float(x[a:e].sum() * 100),  # wirksame Öffnung in Prozent mal Minuten
             "stunde": float(d.index[a].hour + d.index[a].minute / 60),
             "aussen": float(d.t_aussen[a]), "aussen12": float(aussen12[a]),
             "aussen24": float(aussen24[a]),
             "seit_pausenende": float((d.index[a].hour + d.index[a].minute / 60 - p_ende) % 24),
             "nach_soll_sprung": bool(sprung[max(a - SPRUNG_FENSTER, 0):a + 1].any())}
        if not gestoert:
            ende = min(a + VERZUG_MAX, bis)
            hoeher = np.flatnonzero(f[a + 1:ende + 1] > f[a] + 1e-9)
            # steigt der Fühler schon vor dem Öffnen, sagt der Verzug nichts
            stieg_schon = bool(a >= 15 and f[a] > f[a - 15] + 1e-9)
            z["verzug_min"] = (float(hoeher[0] + 1) if len(hoeher) and not stieg_schon
                               else float("nan"))
            z["hub"] = float(np.nanmax(f[a + 1:bis + 1]) - f[a])
            z["hub_je_staerke"] = (z["hub"] / z["staerke"] * 100 if z["staerke"] > 0
                                   else float("nan"))  # K je 100 %·min
        zeilen.append(z)
    return pd.DataFrame(zeilen)


def nachbar_tabelle(d: RaumDaten, m: Modell) -> pd.DataFrame:
    """Je Startpunkt (alle 10 min, ohne bekannte Ereignisse bis zum Ziel): Fehler des Modells
    nach 60 min (Fühler − Vorhersage, mit den tatsächlichen Ventilbefehlen) und der
    Temperaturunterschied zu den anderen Räumen beim Start."""
    st = startpunkte(d, BEGINN, d.index[-1], schritt=10, hmax=60)
    if len(st) == 0:
        return pd.DataFrame()
    ok = np.array([d.fit_ok[i:i + 61].all() for i in st])
    st = st[ok]
    mu, _ = m.vorhersage(d, st, False, np.array([60], dtype=np.int64))
    nb = d.nachbarn()
    return pd.DataFrame({
        "raum": d.kuerzel, "tag": [str(t.date()) for t in d.index[st]],
        "fehler": d.fuehler[st + 60] - mu[:, 0], "unterschied": nb[st] - d.fuehler[st],
        "aenderung_nachbarn": nb[st + 60] - nb[st]}).dropna()


def nach_heizen(d: RaumDaten, reihen: dict[str, np.ndarray], vor: int = 30, nach: int = 180
                ) -> dict:
    """Ereignisgemittelter Verlauf nach dem Heizende, getrennt nach Auslöser. `reihen`: Name →
    Reihe je Minute (z. B. Fühler, Störgröße). Je Reihe der Mittelwert der Änderung seit dem
    Heizbeginn; ab dem nächsten Heizen wird nicht mehr gemittelt."""
    soll = d.df["soll"].to_numpy(dtype=float) if "soll" in d.df else np.full(len(d.u), np.nan)
    return nach_heizen_felder(d.u, soll, d.fit_ok, reihen, int(d.index.searchsorted(BEGINN)),
                              vor, nach)


def nach_heizen_felder(u: np.ndarray, soll: np.ndarray, ok: np.ndarray,
                       reihen: dict[str, np.ndarray], ab: int = 0, vor: int = 30,
                       nach: int = 180) -> dict:
    """Wie `nach_heizen`, auf einfachen Feldern je Minute: wirksame Öffnung `u`, Soll, `ok`
    (Minute ohne bekanntes Ereignis) und die Reihen."""
    sprung = np.r_[False, np.diff(soll) >= SOLL_SPRUNG]
    zeit = np.arange(-vor, nach + 1)
    sammlung: dict[str, dict[str, list]] = {
        a: {n: [] for n in reihen} for a in ("Soll-Sprung", "Puls des Reglers")}
    for a, e, bis in ereignisse(u, ab, len(u)):
        if e - vor < 0 or e + nach >= len(u) or (~ok[a:min(bis, e + nach) + 1]).any():
            continue
        art = "Soll-Sprung" if sprung[max(a - SPRUNG_FENSTER, 0):a + 1].any() \
            else "Puls des Reglers"
        for n, r in reihen.items():
            z = r[e - vor:e + nach + 1] - r[a]
            z = z.copy()
            z[max(bis - (e - vor), 0):] = np.nan
            sammlung[art][n].append(z)
    erg: dict = {"zeit": [int(t) for t in zeit]}
    for art, je_reihe in sammlung.items():
        erg[art] = {"n": len(next(iter(je_reihe.values()), []))}
        for n, zeilen in je_reihe.items():
            with warnings.catch_warnings():  # Spalten ganz ohne Werte: Mittel bleibt leer
                warnings.simplefilter("ignore", category=RuntimeWarning)
                mittel = (np.nanmean(np.vstack(zeilen), axis=0) if zeilen
                          else np.full(len(zeit), np.nan))
            erg[art][n] = [float(v) for v in mittel]
    return erg


# ---------------------------------------------------------------- Lauf und Bericht


def _z(v, stellen: int = 2, einheit: str = "", vz: bool = False) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    return f"{v:{'+' if vz else ''}.{stellen}f}".replace(".", ",") + einheit


def _mit_intervall(t: tuple[float, float, float, int]) -> str:
    wert, lo, hi, _tage = t
    if not np.isfinite(lo):
        return _z(wert, 2, "", True)
    return f"{_z(wert, 2, '', True)} [{_z(lo, 2, '', True)}; {_z(hi, 2, '', True)}]"


def _tab(kopf: list[str], zeilen: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(kopf) + " |", "|" + "---|" * len(kopf),
            *("| " + " | ".join(z) + " |" for z in zeilen), ""]


def rechne(eng, totbereich: dict[str, dict[str, float]],
           modelle: dict[str, tuple[str, dict[str, float]]], p_ende: float,
           stoer: pd.DataFrame | None = None, ausgabe=print) -> dict:
    """Alle Vorprüfungen rechnen und als JSON ablegen (Rohtabellen als Parquet daneben).
    `totbereich`: je Raum die Werte mit dem Totbereich je Abschnitt (Variante E1); `modelle`:
    je Raum (Struktur, Werte) des Vergleichsmodells B2; `p_ende`: Pausenende der Hausheizung
    (Stunde); `stoer`: Störfaktor-Reihen aus der Datenbank (Spalten raum, geglaettet)."""
    teile, nachbarn, verlauf = [], [], {}
    for k in RAEUME:
        if k not in totbereich or k not in modelle:
            continue
        d = lade_raumdaten(k, eng=eng)
        teile.append(heizereignisse(d, totbereich[k], p_ende))
        m = Modell(rm.STRUKTUREN[modelle[k][0]], modelle[k][1])
        nachbarn.append(nachbar_tabelle(d, m))
        reihen = {"Fühler": pd.Series(d.fuehler).ffill().to_numpy()}
        if stoer is not None:
            s = stoer[stoer["raum"] == k]["geglaettet"].reindex(d.index)
            if s.notna().any():
                reihen["Störgröße"] = s.ffill().bfill().to_numpy()
        verlauf[k] = nach_heizen(d, reihen)
        ausgabe(f"  {k}: {len(teile[-1])} Heizereignisse, {len(nachbarn[-1])} Startpunkte")
    ereig = pd.concat(teile, ignore_index=True)
    nb = pd.concat(nachbarn, ignore_index=True)
    ereig.to_parquet(ordner() / "heizereignisse.parquet")
    nb.to_parquet(ordner() / "nachbarn.parquet")
    aussen_tage = None
    d = lade_raumdaten("WZ", eng=eng)
    t = pd.Series(d.t_aussen, index=d.index)[d.index >= BEGINN]
    tagesmittel = t.groupby(t.index.date).mean()
    aussen_tage = {"tage": len(tagesmittel), "min": float(tagesmittel.min()),
                   "max": float(tagesmittel.max())}
    erg = {"stand": db.stand_zeile(), "verlauf": verlauf, "aussen": aussen_tage,
           "p_ende": p_ende}
    (ordner() / "vorpruefung.json").write_text(json.dumps(erg), encoding="utf-8")
    return erg


def h5_urteil(ereig: pd.DataFrame, aussen: dict) -> tuple[bool, str]:
    """Regel aus PLAN.md: H5 (Vorlauf abhängig von der Außentemperatur) nur, wenn der
    Zusammenhang Hub je Stärke ↔ gedämpfte Außentemperatur (24 h) die 0 ausschließt und die
    Tagesmittel der Außentemperatur um mindestens 5 K streuen."""
    lang = ereig[(~ereig["gestoert"]) & (ereig["offen_min"] >= KURZ_MIN)
                 & ereig["hub_je_staerke"].notna()]
    wert, lo, hi, tage = bootstrap(lang, rang_korrelation("aussen24", "hub_je_staerke"))
    spanne = aussen["max"] - aussen["min"]
    schliesst_aus = bool(np.isfinite(lo) and (lo > 0 or hi < 0))
    ja = schliesst_aus and spanne >= 5.0
    text = (f"Rangkorrelation Hub je Stärke ↔ Außentemperatur (24 h) {_mit_intervall((wert, lo, hi, tage))}"
            f" über {tage} Tage; Tagesmittel der Außentemperatur von {_z(aussen['min'], 1)} bis "
            f"{_z(aussen['max'], 1)} °C (Spanne {_z(spanne, 1)} K). "
            + ("Beide Bedingungen erfüllt: H5 wird gerechnet." if ja else
               "H5 entfällt: " + ("das Intervall schließt die 0 ein" if not schliesst_aus
                                  else "") + (" und " if not schliesst_aus and spanne < 5 else "")
               + ("die Außentemperatur streut zu wenig" if spanne < 5 else "") + "."))
    return ja, text


def bericht() -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    erg = json.loads((ordner() / "vorpruefung.json").read_text(encoding="utf-8"))
    ereig = pd.read_parquet(ordner() / "heizereignisse.parquet")
    nb = pd.read_parquet(ordner() / "nachbarn.parquet")
    sauber = ereig[~ereig["gestoert"]]
    raeume = [k for k in RAEUME if k in set(ereig["raum"])]
    t = ["# Vorprüfungen ohne Modell", "", erg["stand"], "", __doc__.split("\n\n")[1], "",
         (f"Heizereignisse seit {BEGINN:%d.%m.}: {len(ereig)}, davon {len(sauber)} ohne bekannte "
          "Ereignisse im Fenster. Intervalle: 90 %, Block-Bootstrap über Kalendertage. Bei rund "
          "zehn Tagen sind das Hinweise, keine Belege."), ""]

    # (a) Verzug
    t += ["## (a) Verzug vom Öffnen bis zur ersten Fühlerstufe nach oben", "",
          ("Nur Ereignisse, bei denen der Fühler vor dem Öffnen nicht schon stieg und innerhalb "
           f"von {VERZUG_MAX} min eine Stufe nach oben kam. „wirksam“: Öffnung nach dem "
           "Totbereich aus E1."), ""]
    v = sauber[sauber["verzug_min"].notna() & (sauber["wirksam"] > 0)]
    zeilen = []
    for k in [*raeume, "alle"]:
        g = v if k == "alle" else v[v["raum"] == k]
        if len(g) < 6:
            zeilen.append([k, str(len(g)), "–", "–", "–", "–", "–"])
            continue
        drittel = g["wirksam"].quantile([1 / 3, 2 / 3]).to_numpy()
        klein, gross = g[g["wirksam"] <= drittel[0]], g[g["wirksam"] > drittel[1]]
        zeilen.append([
            k, str(len(g)), _z(g["verzug_min"].median(), 0, " min"),
            f"{_z(klein['verzug_min'].median(), 0, ' min')} (bis {_z(drittel[0], 0, ' %')})",
            f"{_z(gross['verzug_min'].median(), 0, ' min')} (über {_z(drittel[1], 0, ' %')})",
            _mit_intervall(bootstrap(g, rang_korrelation("wirksam", "verzug_min"))),
            _mit_intervall(bootstrap(g, rang_korrelation("stunde", "verzug_min")))])
    t += _tab(["Raum", "Ereignisse", "Verzug (Median)", "kleinstes Drittel der Öffnung",
               "größtes Drittel", "Rangkorrelation mit der wirksamen Öffnung",
               "mit der Uhrzeit"], zeilen)
    t += [("Lesehilfe: Eine deutlich negative Korrelation mit der Öffnung (kleine Öffnung, "
           "langer Verzug) spricht für eine Totzeit, die vom Durchfluss abhängt (H4)."), ""]

    # (b) Hub je Stärke
    t += ["## (b) Hub je wirksamer Öffnung × Minute", "",
          ("Lange Pulse (mindestens 5 min offen). Hub = höchste Meldung im Fenster minus Meldung "
           "beim Öffnen, geteilt durch die Stärke (wirksame Öffnung in Prozent mal Minuten), in "
           "K je 100 %·min."), ""]
    lang = sauber[(sauber["offen_min"] >= KURZ_MIN) & sauber["hub_je_staerke"].notna()]
    zeilen = []
    for k in [*raeume, "alle"]:
        g = lang if k == "alle" else lang[lang["raum"] == k]
        if len(g) < 6:
            zeilen.append([k, str(len(g)), "–", "–", "–", "–", "–"])
            continue
        zeilen.append([
            k, str(len(g)), _z(g["hub_je_staerke"].median(), 2),
            *(_mit_intervall(bootstrap(g, rang_korrelation(s, "hub_je_staerke")))
              for s in ("aussen", "aussen12", "aussen24", "seit_pausenende"))])
    t += _tab(["Raum", "Ereignisse", "Hub je 100 %·min (Median)", "mit der Außentemperatur",
               "über 12 h gemittelt", "über 24 h gemittelt", "mit den Stunden seit Pausenende"],
              zeilen)
    _h5, text = h5_urteil(ereig, erg["aussen"])
    t += [f"**Urteil zu H5 nach der Regel:** {text}", ""]

    # (c) Nachbarräume
    t += ["## (c) Abweichung gegen den Temperaturunterschied zu den anderen Räumen", "",
          ("Fehler = Fühler minus Vorhersage von B2 nach 60 min (mit den tatsächlichen "
           "Ventilbefehlen; B2 ist auf 28.11. bis 05.12. geschätzt, für diese Tage also im "
           "Training). Unterschied = mittlere Temperatur der anderen Räume minus eigene, beim "
           "Start. Positive Korrelation: Der Raum wird wärmer als vorhergesagt, wenn die anderen "
           "wärmer sind – Wärmeaustausch, den das Modell nicht kennt."), ""]
    zeilen = []
    for k in raeume:
        g = nb[nb["raum"] == k]
        if len(g) < 30:
            continue
        steigung = float(np.polyfit(g["unterschied"], g["fehler"], 1)[0])
        zeilen.append([k, str(len(g)), _z(g["unterschied"].mean(), 2, " K", True),
                       _z(g["unterschied"].std(), 2, " K"),
                       _mit_intervall(bootstrap(g, rang_korrelation("unterschied", "fehler"))),
                       _z(steigung, 3, " K je K", True)])
    t += _tab(["Raum", "Startpunkte", "Unterschied (Mittel)", "Streuung",
               "Rangkorrelation Fehler ↔ Unterschied", "Steigung (Fehler nach 60 min)"], zeilen)

    # (d) Verlauf nach dem Heizen
    t += ["## (d) Verlauf nach dem Heizen, getrennt nach Auslöser", "",
          ("Mittlere Änderung seit dem Heizbeginn, 30 / 60 / 120 min nach dem Heizende. "
           "„Soll-Sprung“: Heizbeginn höchstens "
           f"{SPRUNG_FENSTER} min nach einem Soll-Sprung nach oben (Zeitplan). „Puls des "
           "Reglers“: alle anderen. Steigt die Störgröße auch nach einem Soll-Sprung, ist es "
           "kein Effekt des Regelkreises."), ""]
    zeilen = []
    fig, achsen = plt.subplots(1, len(raeume), figsize=(4.2 * len(raeume), 3.6), squeeze=False)
    for ax, k in zip(achsen[0], raeume, strict=True):
        vk = erg["verlauf"].get(k)
        if not vk:
            continue
        zeit = np.array(vk["zeit"])
        for art, farbe in (("Soll-Sprung", "#d62728"), ("Puls des Reglers", "#1f77b4")):
            a = vk[art]
            for reihe in [r for r in a if r != "n"]:
                w = np.array(a[reihe], dtype=float)

                def bei(minute: int, w=w, zeit=zeit) -> float:
                    return float(w[zeit == minute][0])

                zeilen.append([k, art, str(a["n"]), reihe,
                               _z(bei(30), 2, "", True), _z(bei(60), 2, "", True),
                               _z(bei(120), 2, "", True)])
                if reihe == "Störgröße":
                    ax.plot(zeit, w, color=farbe, label=f"{art} ({a['n']})")
        ax.axvline(0, color="k", lw=0.6)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(k, fontsize=9)
        ax.set_xlabel("min nach dem Heizende")
        ax.grid(alpha=0.3)
    achsen[0][0].set_ylabel("Störgröße: Änderung seit Heizbeginn (K/h)")
    achsen[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ordner() / "nach_heizen.png", dpi=100)
    plt.close(fig)
    t += _tab(["Raum", "Auslöser", "Heizphasen", "Reihe", "+30 min", "+60 min", "+120 min"],
              zeilen)
    t += ["Fühler in K, Störgröße (C2) in K/h.", "", "![Verlauf nach dem Heizen](nach_heizen.png)",
          ""]

    # Abbildungen zu (a) und (b)
    fig, achsen = plt.subplots(1, 2, figsize=(11, 4))
    for k in raeume:
        g = v[v["raum"] == k]
        achsen[0].scatter(g["wirksam"], g["verzug_min"], s=12, label=k, alpha=0.7)
        g = lang[lang["raum"] == k]
        achsen[1].scatter(g["aussen24"], g["hub_je_staerke"], s=12, label=k, alpha=0.7)
    achsen[0].set_xlabel("wirksame Öffnung (%)")
    achsen[0].set_ylabel("Verzug bis zur ersten Stufe (min)")
    achsen[1].set_xlabel("Außentemperatur, über 24 h gemittelt (°C)")
    achsen[1].set_ylabel("Hub je 100 %·min (K)")
    for ax in achsen:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ordner() / "verzug_und_hub.png", dpi=100)
    plt.close(fig)
    t += ["![Verzug und Hub](verzug_und_hub.png)", ""]
    datei = ordner() / "bericht_vorpruefung.md"
    datei.write_text("\n".join(t) + "\n", encoding="utf-8")
    return datei

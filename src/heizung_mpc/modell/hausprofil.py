"""Prüfung des gemeinsamen Hausheizprofils (Pausenbeginn/-ende, Abklingen, Anlauf).

a) Profil-Likelihood (Brastein et al. 2020) der vier Zeiten: Ein Wert wird festgehalten, alle
   übrigen gemeinsamen Parameter (auch der Tagesgang) und alle Raumparameter werden neu
   geschätzt. Δ = 2·(Σ log L_max − Σ log L); Δ > 3,84 liegt außerhalb des 95-%-Bereichs.
b) Gegenprobe direkt aus den Fühlermeldungen, ohne Modell: Wann beginnt der Raum bei
   geschlossenem Ventil frühmorgens zu steigen, wann fällt er abends schneller?
   Der Fühler meldet nur 0,2-K-Stufen; der Beginn des Anstiegs liegt deshalb zwischen der
   letzten Meldung davor und der ersten steigenden Meldung.

Dieses Modul kennt die Datenbank nur über `lade_raumdaten` (wie `modellbau`).
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .modellbau import _fit_gemeinsam, _parallel, _w_schaetze, zusatz_von
from .raumdaten import RaumDaten, lade_raumdaten, training
from .schaetzung import FitErgebnis

SCHWELLE = 3.84  # χ²(1), 95 %
RUHE_MIN = 60  # Ventil und Fenster so lange zu, bevor eine Minute zählt


# ---------------------------------------------------------------- a) Profil-Likelihood


def gitter(name: str, ml: float) -> list[float]:
    """Rasterpunkte um den Schätzwert (Uhrzeiten in Stunden, Zeitkonstanten in Minuten)."""
    if name in ("p_start", "p_ende"):
        lo, hi = (21.5, 24.5) if name == "p_start" else (2.0, 5.5)
        pts = ml + np.array([-1.2, -0.7, -0.35, -0.15, 0.0, 0.15, 0.35, 0.7, 1.2])
    else:
        lo, hi = 5.0, 300.0
        pts = ml * np.array([0.2, 0.4, 0.65, 1.0, 1.6, 2.6, 4.5, 8.0])
    pts = np.unique(np.round(np.clip(pts, lo, hi), 4))
    return sorted({float(x) for x in pts} | {float(ml)})


def _punkt(daten: dict[str, RaumDaten], fits: dict[str, FitErgebnis], gem: dict[str, float],
           fest: dict[str, float], tage: int | None, kerne: int, runden: int = 2
           ) -> tuple[float, dict[str, FitErgebnis], dict[str, float]]:
    """Beste Σ log L, wenn `fest` (gemeinsame Parameter) festgehalten wird: abwechselnd die
    übrigen gemeinsamen Parameter und die Räume schätzen (wie im Modellbau)."""
    raeume = list(daten)
    frei = tuple(n for n in gem if n not in fest)
    train = training(tage)
    g = gem | fest
    zusatz = {k: zusatz_von(fits[k], tuple(gem)) for k in raeume}
    bestes: tuple | None = None
    ll_alt = -np.inf
    for _ in range(runden):
        if frei:
            g = _fit_gemeinsam(daten, fits, g, frei, train) | fest
        auftraege = [(k, fits[k].struktur, fits[k].werte | g, g, tage, False, zusatz[k])
                     for k in raeume]
        res = _parallel(_w_schaetze, auftraege, kerne, lambda s: None)
        fits = {r["k"]: FitErgebnis.aus_dict(r["fit"]) for r in res}
        ll = float(sum(f.ll for f in fits.values()))
        if bestes is None or ll > bestes[0]:
            bestes = (ll, fits, g)
        if ll - ll_alt < 0.3:
            break
        ll_alt = ll
    return bestes


def profil_gemeinsam(raeume: list[str], fits: dict[str, FitErgebnis], gem: dict[str, float],
                     namen: tuple[str, ...], zusatzpunkte: dict[str, dict[str, float]],
                     tage: int | None = None, kerne: int = 4, ausgabe=print) -> dict:
    """Profile der gemeinsamen Parameter `namen`; dazu einzelne Punkte, an denen mehrere
    Werte zugleich festgehalten werden (`zusatzpunkte`, z. B. das bisherige Profil)."""
    daten = {k: lade_raumdaten(k) for k in raeume}
    ll_ref, f_ref, g_ref = _punkt(daten, fits, gem, {}, tage, kerne)
    ausgabe(f"  Referenz Σ log L = {ll_ref:.2f}: "
            + ", ".join(f"{n} = {v:.4g}" for n, v in g_ref.items()))
    erg: dict = {"ll_ref": ll_ref, "gem_ref": g_ref, "parameter": {}, "punkte": {}}
    for name in namen:
        pts = gitter(name, g_ref[name])
        ml = g_ref[name]
        lls = {ml: ll_ref}
        gems = {ml: g_ref}
        for seite in ([p for p in pts if p > ml], [p for p in reversed(pts) if p < ml]):
            f_akt, g_akt = f_ref, g_ref  # je Seite vom Optimum aus nach außen, warm gestartet
            for v in seite:
                ll, f_akt, g_akt = _punkt(daten, f_akt, g_akt, {name: v}, tage, kerne)
                lls[v], gems[v] = ll, g_akt
                ausgabe(f"  {name} = {v:.4g}: Σ log L = {ll:.2f} (Δ = {2 * (ll_ref - ll):.2f})")
        erg["parameter"][name] = {"gitter": pts, "ll": [lls[p] for p in pts], "ml": ml,
                                  "gem": [gems[p] for p in pts]}
    for titel, fest in zusatzpunkte.items():
        ll, _f, g = _punkt(daten, f_ref, g_ref, fest, tage, kerne)
        erg["punkte"][titel] = {"fest": fest, "ll": ll, "gem": g}
        ausgabe(f"  {titel}: Σ log L = {ll:.2f} (Δ = {2 * (ll_ref - ll):.2f})")
    # Liegt ein Rasterpunkt über der Referenz, war die Referenz kein Optimum: Bezug = Bestwert
    ll_best = max([ll_ref, *(x for p in erg["parameter"].values() for x in p["ll"])])
    erg["ll_best"] = ll_best
    for p in erg["parameter"].values():
        p["delta"] = [max(0.0, 2 * (ll_best - x)) for x in p["ll"]]
        p["bereich"] = bereich_95(p["gitter"], p["delta"])
    for p in erg["punkte"].values():
        p["delta"] = max(0.0, 2 * (ll_best - p["ll"]))
    return erg


def bereich_95(werte: list[float], delta: list[float]) -> dict:
    """95-%-Bereich aus der Profilkurve (linear interpoliert); None = Seite offen (die Kurve
    erreicht die Schwelle bis zum Rand des Rasters nicht)."""
    i0 = int(np.argmin(delta))

    def kreuzung(idx: list[int]) -> float | None:
        for a, b in itertools.pairwise(idx):
            if delta[a] <= SCHWELLE < delta[b]:
                t = (SCHWELLE - delta[a]) / (delta[b] - delta[a])
                return float(werte[a] + t * (werte[b] - werte[a]))
        return None

    lo = kreuzung(list(range(i0, -1, -1)))
    hi = kreuzung(list(range(i0, len(werte))))
    if lo is not None and hi is not None:
        klasse = "identifizierbar"
    elif lo is not None or hi is not None:
        klasse = "praktisch nicht identifizierbar (einseitig offen)"
    else:
        klasse = "nicht identifizierbar (flach)"
    return {"von": lo, "bis": hi, "klasse": klasse, "bestwert": float(werte[i0])}


# ---------------------------------------------------------------- b) Gegenprobe aus den Daten


def _bool(df: pd.DataFrame, name: str) -> np.ndarray:
    if name not in df.columns:
        return np.zeros(len(df), dtype=bool)
    return df[name].fillna(False).to_numpy(dtype=bool)


def ruhe(d: RaumDaten, minuten: int = RUHE_MIN) -> np.ndarray:
    """Minuten, in denen seit mindestens `minuten` nicht geheizt wird (Ventil zu), kein Fenster
    offen war (auch nicht vermutet) und die Daten in Ordnung sind."""
    df = d.df
    stoerung = ((d.u > 0) | _bool(df, "fenster_offen") | _bool(df, "lueften_vermutet")
                | _bool(df, "thermostat_aus") | _bool(df, "kochen") | ~d.fit_ok)
    frei = pd.Series((~stoerung).astype(float)).rolling(minuten, min_periods=minuten).min()
    return frei.to_numpy() == 1.0


def meldungen(d: RaumDaten) -> np.ndarray:
    """+1 in der Minute einer steigenden Fühlermeldung, −1 bei einer fallenden, sonst 0."""
    f = pd.Series(d.fuehler)
    schritt = f.diff().to_numpy()
    r = np.zeros(len(f), dtype=np.int64)
    r[schritt > 0.05] = 1
    r[schritt < -0.05] = -1
    return r


def _stunde(t: pd.Timestamp, tag: pd.Timestamp) -> float:
    return float((t - tag).total_seconds() / 3600.0)


def morgen_ereignisse(d: RaumDaten) -> pd.DataFrame:
    """Je Tag: letzte Meldung vor dem Anstieg (`vor`), erste bis vierte steigende Meldung
    (`auf1`…`auf4`), in Stunden nach Mitternacht. Gültig nur, wenn von 01:30 bis zur ersten
    steigenden Meldung durchgehend Ruhe war (Ventil seit ≥ 60 min zu, Fenster zu). Spätere
    Meldungen zählen, solange die Ruhe anhält. Der Anstieg beginnt zwischen `vor` und `auf1`."""
    r, ru = meldungen(d), ruhe(d)
    zeilen = []
    for tag in pd.date_range(d.index[0].normalize(), d.index[-1].normalize(), freq="D"):
        a = int(d.index.searchsorted(tag + pd.Timedelta(hours=1.5)))
        e = int(d.index.searchsorted(tag + pd.Timedelta(hours=9)))
        if e - a < 300 or a == 0:
            continue
        auf = a + np.flatnonzero(r[a:e] == 1)
        if len(auf) == 0 or not ru[a: auf[0] + 1].all():
            continue
        ende_ruhe = auf[0] + int(np.argmin(ru[auf[0]: e])) if not ru[auf[0]: e].all() else e
        davor = np.flatnonzero(r[: auf[0]] != 0)
        z = {"tag": f"{tag:%Y-%m-%d}",
             "vor": _stunde(d.index[davor[-1]], tag) if len(davor) else np.nan,
             "ruhe_bis": _stunde(d.index[min(ende_ruhe, len(d.index) - 1)], tag),
             "start_wert": float(d.fuehler[auf[0] - 1])}
        gueltig = [i for i in auf if i < ende_ruhe][:4]
        for j in range(4):
            z[f"auf{j + 1}"] = _stunde(d.index[gueltig[j]], tag) if j < len(gueltig) else np.nan
        zeilen.append(z)
    return pd.DataFrame(zeilen)


def abend_ereignisse(d: RaumDaten) -> pd.DataFrame:
    """Je Abend (21:00 bis 02:30 des Folgetags): ab wann Ruhe herrscht (`ruhe_ab`) und die
    ersten drei fallenden Meldungen in Ruhe (`ab1`…`ab3`), in Stunden nach Mitternacht des
    Abends (24,5 = 00:30). Achtung: Um 23:00 sinkt auch das Soll; Ruhe (Ventil ≥ 60 min zu)
    beginnt deshalb oft erst nach dem Pausenbeginn."""
    r, ru = meldungen(d), ruhe(d)
    zeilen = []
    for tag in pd.date_range(d.index[0].normalize(), d.index[-1].normalize(), freq="D"):
        a = int(d.index.searchsorted(tag + pd.Timedelta(hours=21)))
        e = int(d.index.searchsorted(tag + pd.Timedelta(hours=26.5)))
        if e - a < 300:
            continue
        in_ruhe = np.flatnonzero(ru[a:e])
        if len(in_ruhe) == 0:
            continue
        ab = a + np.flatnonzero((r[a:e] == -1) & ru[a:e])
        z = {"tag": f"{tag:%Y-%m-%d}", "ruhe_ab": _stunde(d.index[a + in_ruhe[0]], tag),
             "ruhe_min": len(in_ruhe)}
        for j in range(3):
            z[f"ab{j + 1}"] = _stunde(d.index[ab[j]], tag) if j < len(ab) else np.nan
        zeilen.append(z)
    return pd.DataFrame(zeilen)


def stufenrate(d: RaumDaten, bin_min: int = 30) -> pd.DataFrame:
    """Mittlere Änderung des Fühlers nach Uhrzeit, nur in Ruhe-Minuten: (steigende − fallende
    Meldungen) · 0,2 K je Stunde Beobachtungszeit, je `bin_min`-Fenster. Ohne Modell."""
    r, ru = meldungen(d), ruhe(d)
    fach = (d.minute_tag // bin_min).astype(int)
    df = pd.DataFrame({"fach": fach[ru], "auf": (r[ru] == 1), "ab": (r[ru] == -1)})
    g = df.groupby("fach").agg(minuten=("auf", "size"), auf=("auf", "sum"), ab=("ab", "sum"))
    g = g.reindex(range(1440 // bin_min), fill_value=0)
    g["uhr"] = g.index * bin_min / 60.0
    g["rate"] = np.where(g["minuten"] >= 60,
                         0.2 * (g["auf"] - g["ab"]) / (g["minuten"].clip(lower=1) / 60.0), np.nan)
    return g.reset_index(drop=True)


def modell_morgen(d: RaumDaten, m, tage: list[str]) -> pd.DataFrame:
    """Freier Lauf des Modells ab 01:00 je Morgen (tatsächliche Eingänge): Uhrzeit des
    Tiefpunkts (`wende`) und wann die Vorhersage 0,1 / 0,3 / 0,5 K über dem Tiefpunkt liegt.
    0,1 K über dem Tiefpunkt entspricht im Mittel der ersten steigenden Meldung, je weitere
    0,2 K der nächsten."""
    horizonte = np.arange(5, 8 * 60 + 1, 5)
    zeilen = []
    for tag in tage:
        t0 = pd.Timestamp(tag, tz=d.index.tz) + pd.Timedelta(hours=1)
        s = int(d.index.searchsorted(t0))
        if s + horizonte[-1] >= len(d.index) or d.index[s] != t0:
            continue
        mu, _ = m.vorhersage(d, np.array([s]), False, horizonte)
        y = mu[0]
        i_min = int(np.nanargmin(y[: 6 * 12]))  # Tiefpunkt bis 07:00
        z = {"tag": tag, "wende": 1.0 + horizonte[i_min] / 60.0}
        for name, hub in (("plus01", 0.1), ("plus03", 0.3), ("plus05", 0.5)):
            ueber = np.flatnonzero(y[i_min:] >= y[i_min] + hub)
            z[name] = 1.0 + horizonte[i_min + ueber[0]] / 60.0 if len(ueber) else np.nan
        zeilen.append(z)
    return pd.DataFrame(zeilen)

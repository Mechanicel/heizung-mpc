"""Kennwerte des Rechenkerns auf synthetischen Daten (schnelles Netz für Umbauten).

Rechnet auf einem kleinen, fest vorgegebenen Datensatz (ein Raum, drei Tage, fester
Zufallskeim, keine Datenbank, keine privaten Einstellungen) eine Reihe von Kennwerten:
Filterlauf, log L, a(t), Vorhersagen, dazu kurze Schätzungen. Zwei Verwendungen:

  schreibe <datei.npz>          alle Kennwerte in voller Genauigkeit ablegen
  vergleiche <a.npz> <b.npz>    zwei Stände vergleichen (derselbe Rechner: bitgleich erwartet)
  sollwerte <datei.json>        verdichtete Sollwerte für tests/test_kennwerte.py schreiben

Für reines Umstellen des Codes gilt: `schreibe` vor und nach der Änderung auf demselben
Rechner, `vergleiche` meldet dann keine Abweichung. Über Rechner hinweg (andere CPU, andere
Bibliotheken) unterscheiden sich die letzten Stellen; dafür prüft der pytest mit Toleranz.

Die Daten entstehen hier im Skript (eigene einfache Raumsimulation), nicht mit dem Modell des
Pakets: Eine Änderung am Kern verändert so nie die Eingangsdaten.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import platform
import sys
import threading
import time
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd

from heizung_mpc.modell import raummodell as rm
from heizung_mpc.modell.mehrschritt import kalibriere, mehrschritt_fit, startpunkte
from heizung_mpc.modell.raumdaten import VORLAUF, RaumDaten, messungen
from heizung_mpc.modell.schaetzung import Modell, schaetze

TAGE = 3
ZEITZONE = "Europe/Berlin"
BASIS = {"p_heiz": 0.03, "tau_lade": 4.0, "tau_hk": 20.0, "r_h": 0.08, "tau_la": 2500.0,
         "tau_lw": 40.0, "r_w": 12.0, "tau_wa": 15000.0, "g_sonne": 0.003, "k_steig": 0.0015,
         "gamma": 0.6, "totzeit": 2.4, "p_start": 23.0, "p_ende": 4.0, "tau_ab": 30.0,
         "tau_an": 60.0}
STRUKTUREN = ("L", "LH", "LHT", "LHW", "LHW+", "LHWT", "LHWT+", "LHWr")
GESTOERT = ("L", "LHT", "LHW", "LHWT", "LHWT+")  # je drei zufällig gestörte Parametersätze
VARIANTEN = {  # alle auf LHWT
    "Nachbarräume": {"k_nb": 0.004},
    "Totbereich": {"u0": 0.12},
    "Totbereich je Abschnitt": {"u0": 0.10, "u0_d0": 0.03, "u0_d1": -0.04},
    "Steigleitung eigen": {"tau_steig": 25.0, "steig_verz": 20.0},
    "Heizkörperexponent": {"hk_exp": 1.3},
    "Fühlerversatz": {"fuehler_versatz": 0.06},
    "Nachbarwohnungen und Zusatzwärme": {"k_nw": 0.002, "k_fest": 0.001},
    "Tagesgang": {"a_c1": 0.15, "a_s1": -0.1, "a_c2": 0.05, "a_s2": 0.08},
    "Totzeit ganzzahlig": {"totzeit": 3.0},
    "Totzeit null": {"totzeit": 0.0},
}
H_KURZ = np.array([30, 60], dtype=np.int64)
H_TEST = np.array([30, 60, 120], dtype=np.int64)
H_LANG = np.arange(5, 241, 5, dtype=np.int64)


# ---------------------------------------------------------------- Daten


def daten(seed: int = 11, tage: int = TAGE) -> RaumDaten:
    """Ein Raum mit Thermostat (heizt bei Fühler ≤ Soll − 0,2 K bis zum Soll), Nachtpause der
    Hausheizung, Sonne, Außen- und Nachbartemperatur; Fühler in 0,2-K-Stufen. Dazu eine
    Fühlerlücke (nachts am zweiten Tag) und ein offenes Fenster (mittags am dritten Tag)."""
    n = tage * 1440
    idx = pd.date_range("2030-01-07", periods=n, freq="min", tz=ZEITZONE)
    mt = (idx.hour * 60 + idx.minute).to_numpy(dtype=float)
    t = np.arange(n, dtype=float)
    rng = np.random.default_rng(seed)
    rausch = rng.normal(size=n)
    t_aussen = 3.0 + 4.0 * np.sin(2 * np.pi * (t - 540.0) / 1440.0) + 0.5 * np.sin(t / 700.0)
    hoehe = np.clip(np.sin(np.pi * (mt - 480.0) / 480.0), 0.0, None)
    sonne = hoehe * np.where((t // 1440) == 1, 0.6, 0.2)
    t_nb = 18.5 + 0.8 * np.sin(2 * np.pi * (t - 900.0) / 1440.0)
    a = np.where((mt >= 23 * 60) | (mt < 4 * 60), 0.0, 1.0)
    soll = np.where((mt >= 390) & (mt < 1350), 20.0, 17.0)
    luft, hk = 18.5, 18.5
    u = np.zeros(n)
    fuehler = np.empty(n)
    heizt = False
    for i in range(n):
        fuehler[i] = round(luft * 5.0) / 5.0
        heizt = fuehler[i] <= soll[i] - 0.2 + (0.2 if heizt else 0.0) - 1e-9
        if heizt:
            u[i] = round(min(max(0.25 + 0.5 * (soll[i] - fuehler[i]), 0.2), 0.9), 2)
        zufluss = (u[i] ** 0.6) * a[i] * (50.0 - hk) / 4.0
        abgabe = (hk - luft) / 20.0
        luft += (0.08 * abgabe - (luft - t_aussen[i]) / 2500.0 + 0.003 * sonne[i]
                 + 0.0015 * a[i] + 0.002 * (t_nb[i] - luft) + 0.004 * rausch[i])
        hk += zufluss - abgabe
    fit_ok = np.ones(n, dtype=bool)
    luecke = (t >= 1440 + 130) & (t < 1440 + 205)  # Fühler stumm
    fenster = (t >= 2 * 1440 + 720) & (t < 2 * 1440 + 810)  # Fenster offen
    lebt = ~luecke
    fuehler[luecke] = np.nan
    fit_ok[luecke | fenster] = False
    y, sigma, richtung = messungen(pd.Series(fuehler), pd.Series(fit_ok), mit_richtung=True)
    df = pd.DataFrame({"fuehler_korr": fuehler, "fit_ok": fit_ok, "heizt": u > 0,
                       "ventil": u * 100.0, "soll": soll, "fenster_offen": fenster,
                       "thermostat_aus": False, "ausschluss": False, "fuehler_lebt": lebt,
                       "kochen": False}, index=idx)
    abschnitt = (t >= 1.5 * 1440).astype(np.int64)  # eine Neukalibrierung in der Mitte
    return RaumDaten(kuerzel="WZ", index=idx, u=u, t_aussen=t_aussen, sonne=sonne,
                     minute_tag=mt, y=y, sigma=sigma, fit_ok=fit_ok, fuehler=fuehler, df=df,
                     richtung=richtung, t_nb=t_nb, abschnitt=abschnitt)


def training(d: RaumDaten) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Training ab 12 h nach Datenbeginn (Einschwingen des Filters) bis zum Datenende."""
    return d.index[0] + pd.Timedelta(hours=12), d.index[-1] + pd.Timedelta(minutes=1)


# ---------------------------------------------------------------- Fälle


def _gestoert(struktur: str, rng: np.random.Generator) -> dict[str, float]:
    """Parameter der Struktur zufällig um die Basis gestört (innerhalb der Grenzen)."""
    info = {p.name: p for p in rm.PARAMETER}
    w = rm.startwerte() | BASIS
    for name in rm.STRUKTUREN[struktur].parameter:
        p, z = info[name], float(rng.normal())
        if p.log:
            w[name] = float(np.clip(w[name] * np.exp(0.4 * z), p.lo, p.hi))
        else:
            w[name] = float(np.clip(w[name] + 0.15 * (p.hi - p.lo) * z, p.lo, p.hi))
    return w


def faelle() -> dict[str, tuple[str, dict[str, float]]]:
    """Name → (Struktur, Parameterwerte)."""
    basis = rm.startwerte() | BASIS
    erg = {f"Struktur {s}": (s, dict(basis)) for s in STRUKTUREN}
    for name, extra in VARIANTEN.items():
        erg[f"LHWT {name}"] = ("LHWT", basis | extra)
    rng = np.random.default_rng(23)
    for s in GESTOERT:
        for j in range(3):
            erg[f"gestört {s} {j}"] = (s, _gestoert(s, rng))
    return erg


# ---------------------------------------------------------------- Kennwerte


def kern(d: RaumDaten, m: Modell) -> dict[str, np.ndarray]:
    """Filterlauf, log L, a(t) und Vorhersagen eines Modells auf `d`."""
    maske = d.maske(*training(d))
    (ll, n_mess, xs, ps, innov, svar), a_arr = m.lauf(d, maske, True)
    starts = np.arange(720, len(d.u) - 245, 37, dtype=np.int64)
    mu, var = m.vorhersage(d, starts, True, H_TEST)
    lang_mu, lang_var = m.vorhersage(d, starts[::4], True, H_LANG)
    return {"ll": ll, "n_mess": n_mess, "ll_ohne_verlauf": m.log_likelihood(d, maske),
            "xs": xs, "ps": ps, "innovation": innov, "innovationsvarianz": svar, "a": a_arr,
            "mu_30_60": m.vorhersage(d, starts, False, H_KURZ)[0], "mu": mu, "var": var,
            "mu_halten": m.vorhersage(d, starts, False, H_TEST, zukunft="halten")[0],
            "mu_zu": m.vorhersage(d, starts, False, H_TEST, zukunft="zu")[0],
            "lang_mu": lang_mu, "lang_var": lang_var}


class _Zaehler:
    """Zählt die Aufrufe einer Methode von `Modell` (Zahl der Auswertungen eines Fits)."""

    def __init__(self, name: str) -> None:
        self.name, self.n, self._sperre = name, 0, threading.Lock()

    def __enter__(self) -> Self:
        self.original = getattr(Modell, self.name)
        original = self.original

        def gezaehlt(*args, **kwargs):
            with self._sperre:
                self.n += 1
            return original(*args, **kwargs)

        setattr(Modell, self.name, gezaehlt)
        return self

    def __exit__(self, *args) -> None:
        setattr(Modell, self.name, self.original)


def _vektor(werte: dict[str, float]) -> np.ndarray:
    """Zahlenwerte eines Parametersatzes in fester Reihenfolge (nach Name)."""
    return np.array([float(werte[n]) for n in sorted(werte)
                     if isinstance(werte[n], (int, float))])


def _rezept_training():
    """`Rezept` und `trainiere_rezept`, gleich wo sie im Paket liegen."""
    try:
        from heizung_mpc.modell.rezept import Rezept, trainiere_rezept
    except ImportError:
        from heizung_mpc.bewertung.walkforward import Rezept, trainiere_rezept
    return Rezept, trainiere_rezept


def _guete(d: RaumDaten, train, struktur: str, ml: dict[str, float],
           endwerte: dict[str, float]) -> dict[str, float]:
    """Wie gut ein trainiertes Rezept ist: log L der ML-Werte und RMS der 30/60-min-Vorhersage
    der Endwerte im Training. Zwischen Rechnern endet der Optimierer in flachen Richtungen an
    anderen Parametern; diese beiden Zahlen bleiben dabei gleich."""
    dd = d.ausschnitt(train[0] - VORLAUF, train[1])
    st = startpunkte(dd, *train, schritt=15, hmax=int(H_KURZ.max()))
    ziel = np.column_stack([dd.fuehler[st + h] for h in H_KURZ])
    s = rm.STRUKTUREN[struktur]
    mu, _ = Modell(s, endwerte).vorhersage(dd, st, False, H_KURZ)
    return {"ll_ml": float(Modell(s, ml).log_likelihood(dd, dd.maske(*train))),
            "rms": float(np.sqrt(np.nansum((mu - ziel) ** 2) / np.isfinite(ziel).sum()))}


def fits(d: RaumDaten) -> dict[str, np.ndarray]:
    """Kurze Schätzungen: Maximum-Likelihood (mit und ohne Unsicherheiten), Nachtraining auf
    die Mehrschritt-Vorhersage, Kalibrierung, Training eines Rezepts."""
    still = lambda s: None
    train = training(d)
    start = rm.startwerte() | BASIS | {"tau_la": 1800.0, "tau_hk": 28.0, "r_h": 0.12}
    hausheizung = {n: BASIS[n] for n in rm.HAUSHEIZUNG}
    erg: dict[str, np.ndarray] = {}

    with _Zaehler("log_likelihood") as z:
        f1 = schaetze(d, "LH", start=start, fest=hausheizung, hesse=True, powell=False,
                      train=train, ausgabe=still)
    erg |= {"ML LH/werte": _vektor(f1.werte), "ML LH/ll": f1.ll, "ML LH/n_mess": f1.n_mess,
            "ML LH/sigma": np.array([f1.sigma[n] for n in f1.frei]),
            "ML LH/korrelation": f1.korrelation.to_numpy(dtype=float),
            "ML LH/am_rand": len(f1.am_rand), "ML LH/auswertungen": z.n}

    # Raum ohne Steigleitung (k_steig fest 0), Zusatzparameter, ohne Unsicherheiten
    ku = dataclasses.replace(d, kuerzel="KU")
    with _Zaehler("log_likelihood") as z:
        f2 = schaetze(ku, "LHT", start=start | {"fuehler_versatz": 0.05}, fest=hausheizung,
                      hesse=False, powell=False, train=train, zusatz=("fuehler_versatz",),
                      ausgabe=still)
    erg |= {"ML LHT KU/werte": _vektor(f2.werte), "ML LHT KU/ll": f2.ll,
            "ML LHT KU/am_rand": len(f2.am_rand), "ML LHT KU/auswertungen": z.n}

    fest = (*rm.HAUSHEIZUNG, "q_h", "q_a", "q_w")
    with _Zaehler("vorhersage") as z:
        werte, info = mehrschritt_fit(d, "LH", f1.werte, fest, train, ausgabe=still)
    erg |= {"Mehrschritt LH/werte": _vektor(werte),
            "Mehrschritt LH/rms": np.array([info["rms_vorher"], info["rms_nachher"]]),
            "Mehrschritt LH/starts": info["starts"], "Mehrschritt LH/auswertungen": z.n}
    c = kalibriere(Modell(rm.STRUKTUREN["LH"], werte), d, train)
    erg["Kalibrierung LH/faktoren"] = np.array([c[k] for k in sorted(c)])

    Rezept, trainiere_rezept = _rezept_training()
    for name, totbereich in (("Rezept", ""), ("Rezept Totbereich je Abschnitt", "b")):
        r = Rezept(name, "LH", (), dict(f1.werte), ("q_h", "q_a", "q_w"), 0,
                   totbereich=totbereich)
        endwerte, ml, c = trainiere_rezept(d, r, train)
        erg |= {f"{name}/werte": _vektor(endwerte), f"{name}/werte_ml": _vektor(ml),
                f"{name}/faktoren": np.array([c[k] for k in sorted(c)])}
        erg |= {f"{name}/{k}": v for k, v in _guete(d, train, "LH", ml, endwerte).items()}

    # Struktur und Einstellungen wie die aktiven Rezepte (config/aktive_modelle.toml):
    # Wände, Totzeit, Fühler-Versatz als Zusatz, im Nachtraining fest
    r = Rezept("wie aktiv", "LHWT", ("fuehler_versatz",), start | {"fuehler_versatz": 0.05},
               ("fuehler_versatz", "k_nw"), 0)
    endwerte, ml, c = trainiere_rezept(d, r, train)
    erg |= {"Rezept LHWT/werte": _vektor(endwerte), "Rezept LHWT/werte_ml": _vektor(ml),
            "Rezept LHWT/faktoren": np.array([c[k] for k in sorted(c)])}
    erg |= {f"Rezept LHWT/{k}": v for k, v in _guete(d, train, "LHWT", ml, endwerte).items()}
    return erg


def alle(mit_fits: bool = True) -> dict[str, np.ndarray]:
    """Alle Kennwerte, Schlüssel „Fall/Kennwert“."""
    d = daten()
    erg: dict[str, np.ndarray] = {
        "Daten/fuehler": d.fuehler, "Daten/u": d.u, "Daten/y": d.y, "Daten/sigma": d.sigma}
    for name, (struktur, werte) in faelle().items():
        for k, v in kern(d, Modell(rm.STRUKTUREN[struktur], werte)).items():
            erg[f"{name}/{k}"] = v
    if mit_fits:
        erg |= fits(d)
    return {k: np.asarray(v) for k, v in erg.items()}


# ---------------------------------------------------------------- Ablegen und Vergleichen


def stand() -> dict:
    import numba
    import scipy

    return {"python": sys.version.split()[0], "numpy": np.__version__,
            "scipy": scipy.__version__, "numba": numba.__version__,
            "plattform": platform.platform(), "prozessor": platform.processor()}


def schreibe(datei: Path, mit_fits: bool = True) -> dict[str, np.ndarray]:
    t0 = time.perf_counter()
    werte = alle(mit_fits)
    np.savez_compressed(datei, __stand__=np.array(json.dumps(stand())), **werte)
    print(f"{len(werte)} Kennwerte in {time.perf_counter() - t0:.1f} s, Datei: {datei}")
    return werte


def lade(datei: Path) -> tuple[dict[str, np.ndarray], dict]:
    with np.load(datei) as z:
        werte = {k: z[k] for k in z.files if k != "__stand__"}
        return werte, json.loads(str(z["__stand__"]))


def abweichungen(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> list[str]:
    """Je abweichendem Kennwert eine Zeile (leer = bitgleich)."""
    zeilen = [f"{k}: fehlt in {'B' if k in a else 'A'}" for k in sorted(set(a) ^ set(b))]
    for k in sorted(set(a) & set(b)):
        x, y = a[k], b[k]
        if x.shape != y.shape or x.dtype != y.dtype:
            zeilen.append(f"{k}: Form/Typ {x.shape} {x.dtype} gegen {y.shape} {y.dtype}")
        elif not np.array_equal(x, y, equal_nan=x.dtype.kind == "f"):
            diff = np.abs(x.astype(float) - y.astype(float))
            ungleich = ~((x == y) | (np.isnan(diff) & (np.isnan(x.astype(float))
                                                       == np.isnan(y.astype(float)))))
            bezug = np.maximum(np.abs(x.astype(float)), np.abs(y.astype(float)))
            rel = np.nanmax(np.where(bezug > 0, diff / np.where(bezug > 0, bezug, 1.0), 0.0))
            zeilen.append(f"{k}: {int(ungleich.sum())} von {x.size} Werten verschieden, "
                          f"größte Abweichung absolut {np.nanmax(diff):.3e}, relativ {rel:.3e}")
    return zeilen


def vergleiche(datei_a: Path, datei_b: Path) -> int:
    (a, stand_a), (b, stand_b) = lade(datei_a), lade(datei_b)
    if stand_a != stand_b:
        print("Achtung, verschiedene Umgebungen (Abweichungen in den letzten Stellen möglich):")
        print(f"  A: {stand_a}\n  B: {stand_b}")
    zeilen = abweichungen(a, b)
    for z in zeilen:
        print(z)
    print(f"{len(set(a) & set(b))} Kennwerte verglichen: "
          + ("bitgleich" if not zeilen else f"{len(zeilen)} mit Abweichung"))
    return 1 if zeilen else 0


def verdichte(werte: dict[str, np.ndarray], proben: int = 8) -> dict[str, dict]:
    """Je Kennwert Form, Zahl der NaN, Summe und einige gleichmäßig verteilte Werte: klein
    genug für das Repo, eng genug, um Änderungen am Kern zu bemerken."""
    erg = {}
    for k, v in werte.items():
        x = np.asarray(v, dtype=float).ravel()
        gut = x[np.isfinite(x)]
        pos = np.unique(np.linspace(0, max(len(gut) - 1, 0), proben).astype(int))
        erg[k] = {"form": list(np.shape(v)), "nan": int(len(x) - len(gut)),
                  "summe": float(gut.sum()), "betragssumme": float(np.abs(gut).sum()),
                  "proben": [float(gut[i]) for i in pos] if len(gut) else []}
    return erg


def schreibe_sollwerte(datei: Path) -> None:
    """Eine Zeile je Kennwert (lesbare Diffs). Ohne Angaben zum Rechner: nur die Versionen
    der Bibliotheken, mit denen die Sollwerte entstanden sind."""
    bibliotheken = {k: v for k, v in stand().items() if k not in ("plattform", "prozessor")}
    zeilen = [f"{json.dumps(k, ensure_ascii=False)}: {json.dumps(v)}"
              for k, v in verdichte(alle()).items()]
    datei.parent.mkdir(parents=True, exist_ok=True)
    nz = chr(10)
    datei.write_text('{"stand": ' + json.dumps(bibliotheken) + f',{nz}"werte": {{{nz}'
                     + f",{nz}".join(zeilen) + f"{nz}}}}}{nz}", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="befehl", required=True)
    s = sub.add_parser("schreibe")
    s.add_argument("datei", type=Path)
    s.add_argument("--ohne-fits", action="store_true", help="nur Filter und Vorhersagen")
    v = sub.add_parser("vergleiche")
    v.add_argument("a", type=Path)
    v.add_argument("b", type=Path)
    so = sub.add_parser("sollwerte")
    so.add_argument("datei", type=Path)
    args = p.parse_args(argv)
    if args.befehl == "schreibe":
        schreibe(args.datei, not args.ohne_fits)
        return 0
    if args.befehl == "vergleiche":
        return vergleiche(args.a, args.b)
    schreibe_sollwerte(args.datei)
    print(f"Sollwerte: {args.datei}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

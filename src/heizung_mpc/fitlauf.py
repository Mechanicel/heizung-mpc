"""Modell-Fit für mehrere Räume, parallel auf mehreren CPU-Kernen (ein Prozess je Raum)."""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def fit_raum(kuerzel: str, tage: int | None) -> dict:
    """Vorwärtsauswahl, Bewertung, Plots und Berichtsteil für einen Raum (läuft im Prozess)."""
    from . import schaetzung as sz
    from .modell_plots import plot_gesamt, plot_heute, plot_test

    t0 = time.perf_counter()
    protokoll: list[str] = []
    train = sz.training(tage)
    d = sz.lade_raumdaten(kuerzel)
    ergebnisse, tests, gewaehlt = sz.vorwaertsauswahl(d, train=train, ausgabe=protokoll.append)
    bewertungen = {}
    unterordner = "strukturen" if tage is None else f"strukturen_{tage}tage"
    for e in ergebnisse:
        b = sz.bewerte(d, e, train=train)
        bewertungen[e.struktur] = b
        sz.speichere(e, b, sz.MODELL_ORDNER / unterordner)
    b = bewertungen[gewaehlt]
    ordner = sz.MODELL_ORDNER / ("plots" if tage is None else f"plots_{tage}tage")
    plot_test(d, b, ordner / f"{kuerzel}_{gewaehlt}_test.png")
    plot_gesamt(d, b, ordner / f"{kuerzel}_{gewaehlt}_gesamt.png")
    plot_heute(d, b, ordner / f"{kuerzel}_{gewaehlt}_heute.png")
    return {
        "kuerzel": kuerzel,
        "protokoll": protokoll,
        "bericht": sz.bericht_raum(d, ergebnisse, tests, gewaehlt, bewertungen),
        "laufzeit_s": time.perf_counter() - t0,
        "ll": {e.struktur: e.ll for e in ergebnisse},
        "gewaehlt": gewaehlt,
        "kennzahlen": {e: bw.kennzahlen for e, bw in bewertungen.items()},
    }


def fit_alle(raeume: list[str], tage: int | None = None, kerne: int | None = None,
             ausgabe=print) -> Path:
    from . import schaetzung as sz

    train = sz.training(tage)
    t0 = time.perf_counter()
    kerne = kerne or min(len(raeume), 8)
    ergebnisse: dict[str, dict] = {}
    if kerne > 1 and len(raeume) > 1:
        with ProcessPoolExecutor(max_workers=kerne) as pool:
            auftraege = {pool.submit(fit_raum, k, tage): k for k in raeume}
            for f in as_completed(auftraege):
                r = f.result()
                ergebnisse[r["kuerzel"]] = r
                ausgabe(f"Raum {r['kuerzel']} fertig nach {r['laufzeit_s']:.0f} s")
                for zeile in r["protokoll"]:
                    ausgabe(zeile)
    else:
        for k in raeume:
            r = fit_raum(k, tage)
            ergebnisse[k] = r
            ausgabe(f"Raum {k} fertig nach {r['laufzeit_s']:.0f} s")
            for zeile in r["protokoll"]:
                ausgabe(zeile)
    von, bis = train
    teile = [
        "# Raummodell – schrittweiser Aufbau (Bacher & Madsen 2011)", "",
        (f"Training {von:%d.%m.}–{bis - __import__('pandas').Timedelta(days=1):%d.%m.}"
         f"{' (Entwicklungslauf)' if tage else ''}, Test 04.–05.12. "
         f"LR-Test: 2·Δlog L gegen χ²(df), Signifikanz {sz.SIGNIFIKANZ:.0%}. "
         "Parameter am Rand: Test nur näherungsweise."), "",
        *[ergebnisse[k]["bericht"] for k in raeume if k in ergebnisse],
    ]
    name = "bericht_modell.md" if tage is None else f"bericht_modell_{tage}tage.md"
    datei = sz.MODELL_ORDNER / name
    datei.parent.mkdir(parents=True, exist_ok=True)
    datei.write_text("\n".join(teile), encoding="utf-8")
    ausgabe(f"Gesamt {time.perf_counter() - t0:.0f} s. Bericht: {datei}")
    return datei

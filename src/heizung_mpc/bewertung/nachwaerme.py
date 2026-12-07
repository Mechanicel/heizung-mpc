"""Nachwärme-Prüffälle: Wie gut sagt das Modell die Nachwärme nach einem Heizpuls vorher?

Die Fälle (Raum und Zeitpunkt) stehen in der privaten Konfiguration
(`nachwaerme_faelle.toml`, Einträge `[[fall]]` mit `raum` und `zeit`). Es sind Phasen, in
denen der Raum bei geschlossenem Ventil deutlich über das Soll stieg, ohne dass das Ventil
undicht war.

Je Fall wird das Rezept ohne den betreffenden Tag trainiert (der Tag liefert keine Messung
und keinen Startpunkt), dann zweimal vorhergesagt:
- ab Pulsbeginn mit den tatsächlichen Ventilbefehlen (so plant später der MPC),
- ab Pulsende (Ventil zu): reine Nachwärme.
Verglichen werden Höhe und Zeitpunkt der Spitze und die mittlere Abweichung über das Fenster,
dazu „bleibt wie jetzt“ und das heutige Blueprint-Modell.
"""

from __future__ import annotations

import dataclasses
import tomllib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..konfig import KONFIG_ORDNER, TZ
from ..modell import blueprint as bp
from ..modell import raummodell as rm
from ..modell.mehrschritt import faktoren
from ..modell.modellbau import _parallel
from ..modell.raumdaten import VAR_STUFE, RaumDaten, lade_raumdaten
from ..modell.schaetzung import Modell
from .walkforward import BEGINN, Rezept, trainiere_rezept

FENSTER_MIN = 180  # so lange nach dem Pulsende wird verglichen (oder bis zum nächsten Heizen)
SCHRITT = 5


def lade_faelle(datei: Path | None = None) -> list[tuple[str, pd.Timestamp]]:
    datei = datei or KONFIG_ORDNER / "nachwaerme_faelle.toml"
    if not datei.exists():
        return []
    daten = tomllib.loads(datei.read_text(encoding="utf-8"))
    return [(f["raum"], pd.Timestamp(f["zeit"], tz=TZ)) for f in daten.get("fall", [])]


def ohne_tag(d: RaumDaten, tag: pd.Timestamp) -> RaumDaten:
    """Kopie, in der der Kalendertag `tag` weder Messungen noch Startpunkte liefert."""
    m = d.maske(tag.normalize(), tag.normalize() + pd.Timedelta(days=1))
    y, fit_ok = d.y.copy(), d.fit_ok.copy()
    y[m] = np.nan
    fit_ok[m] = False
    return dataclasses.replace(d, y=y, fit_ok=fit_ok)


def puls_vor(d: RaumDaten, zeit: pd.Timestamp, nachlauf: int = 20) -> tuple[int, int] | None:
    """Heizpuls, der bei `zeit` endet oder ihr vorausgeht: (erste Minute, erste Minute nach
    dem Puls). Die Fallzeit liegt meist in den letzten Minuten des Pulses; deshalb zählt auch
    Heizen bis `nachlauf` Minuten danach noch zum Puls. Pausen bis 10 min innerhalb des
    Pulses zählen mit (das Thermostat taktet)."""
    i = int(d.index.searchsorted(zeit + pd.Timedelta(minutes=nachlauf)))
    an = np.flatnonzero(d.u[:i] > 0)
    if len(an) == 0:
        return None
    ende = an[-1] + 1
    start = an[-1]
    while True:
        davor = np.flatnonzero(d.u[max(start - 10, 0): start] > 0)
        if len(davor) == 0:
            break
        start = max(start - 10, 0) + davor[0]
    return int(start), int(ende)


def _spitze(x: np.ndarray, t_min: np.ndarray) -> tuple[float, float]:
    i = int(np.nanargmax(x))
    return float(x[i]), float(t_min[i])


def werte_fall(d: RaumDaten, m: Modell, c: dict, zeit: pd.Timestamp) -> dict | None:
    """Kennzahlen und Verläufe eines Falls (Modell `m` kennt den Tag nicht)."""
    p = puls_vor(d, zeit)
    if p is None:
        return None
    start, ende = p
    n = len(d.u)
    naechstes = np.flatnonzero(d.u[ende: ende + FENSTER_MIN] > 0)
    bis = min(ende + (naechstes[0] if len(naechstes) else FENSTER_MIN), n - 2)
    if bis - ende < 30:
        return None
    hor_ende = np.arange(SCHRITT, bis - ende + 1, SCHRITT)
    hor_start = np.arange(SCHRITT, bis - start + 1, SCHRITT)
    mu_e, var_e = m.vorhersage(d, np.array([ende]), True, hor_ende)
    mu_s, _var_s = m.vorhersage(d, np.array([start]), True, hor_start)
    fak = float(faktoren(c, "Änderung", 2)[1])
    df = d.df
    v17, vpg = bp.lade_verlust(d.kuerzel)
    te = bp.te_verlauf(d.fuehler, df["restwaerme"].to_numpy(float),
                       df["nachheiz_faktor"].to_numpy(float), df["ventil"].to_numpy(float),
                       v17, vpg)
    bpv = bp.vorhersage(te, df["restwaerme"].to_numpy(float),
                        df["nachheiz_faktor"].to_numpy(float), v17, vpg, np.array([ende]),
                        hor_ende)[0]
    ist = d.fuehler[ende + hor_ende]
    ist_s = d.fuehler[start + hor_start]
    t0 = float(d.fuehler[ende])
    sp_ist, t_ist = _spitze(ist, hor_ende)
    sp_mod, t_mod = _spitze(mu_e[0], hor_ende)
    sp_bp, _ = _spitze(bpv, hor_ende)
    nach_puls = hor_start > (ende - start)  # Teil der Vorhersage ab Pulsbeginn nach dem Pulsende
    sp_mod_s = float(np.nanmax(mu_s[0][nach_puls])) if nach_puls.any() else np.nan
    hw = np.sqrt(var_e[0] + VAR_STUFE) * fak
    return {
        "raum": d.kuerzel, "zeit": f"{zeit:%d.%m. %H:%M}",
        "puls_start": f"{d.index[start]:%H:%M}", "puls_ende": f"{d.index[ende]:%H:%M}",
        "puls_min": int(ende - start), "oeffnung": float(d.u[start:ende][d.u[start:ende] > 0].mean()),
        "soll": float(df["soll"].iloc[ende]) if "soll" in df else np.nan,
        "fenster_min": int(bis - ende), "t_ende": t0, "t_puls_start": float(d.fuehler[start]),
        "hub_ist": sp_ist - t0, "hub_modell": sp_mod - t0, "hub_blueprint": sp_bp - t0,
        "hub_modell_ab_pulsbeginn": sp_mod_s - t0,
        "spitze_ist": sp_ist, "spitze_modell": sp_mod, "spitze_nach_ist": t_ist,
        "spitze_nach_modell": t_mod,
        "mae_modell": float(np.nanmean(np.abs(mu_e[0] - ist))),
        "mae_modell_ab_pulsbeginn": float(np.nanmean(np.abs(mu_s[0] - ist_s))),
        "mae_blueprint": float(np.nanmean(np.abs(bpv - ist))),
        "mae_bleibt": float(np.nanmean(np.abs(t0 - ist))),
        "im_intervall": float(np.nanmean(np.abs(mu_e[0] - ist) <= hw)),
        "verlauf": {"min": [int(x) for x in hor_ende], "ist": [float(x) for x in ist],
                    "modell": [float(x) for x in mu_e[0]], "hw": [float(x) for x in hw],
                    "blueprint": [float(x) for x in bpv],
                    "min_start": [int(x) - (ende - start) for x in hor_start],
                    "modell_start": [float(x) for x in mu_s[0]],
                    "ist_start": [float(x) for x in ist_s]},
    }


def _w_fall(k: str, zeit_iso: str, rezepte: dict[str, dict], verluste: dict | None = None
            ) -> dict:
    d = lade_raumdaten(k)
    zeit = pd.Timestamp(zeit_iso)
    d_train = ohne_tag(d, zeit)
    ende = d.index[-1].normalize()  # trainiert mit allen vollständigen Tagen außer dem Falltag
    erg = {}
    for name, rz in rezepte.items():
        r = Rezept(**rz)
        werte, _ml, c = trainiere_rezept(d_train, r, (BEGINN, ende))
        erg[name] = werte_fall(d, Modell(rm.STRUKTUREN[r.struktur], werte), c, zeit)
    return {"k": k, "zeit": zeit_iso, "ergebnis": erg,
            "protokoll": [f"  {k} {zeit:%d.%m. %H:%M}: gerechnet"]}


def rechne(rezepte: dict[str, dict[str, Rezept]], kerne: int = 4, ausgabe=print) -> list[dict]:
    """`rezepte`: Variante → Raum → Rezept. Liefert je Fall die Ergebnisse je Variante."""
    faelle = lade_faelle()
    if not faelle:
        ausgabe("Keine Fälle (nachwaerme_faelle.toml fehlt in der privaten Konfiguration).")
        return []
    auftraege = [(k, z.isoformat(), {n: asdict(r[k]) for n, r in rezepte.items() if k in r})
                 for k, z in faelle]
    return _parallel(_w_fall, auftraege, kerne, ausgabe)


def bericht(erg: list[dict], ordner: Path, stand: str) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordner.mkdir(parents=True, exist_ok=True)
    namen = list(erg[0]["ergebnis"]) if erg else []
    z = ["# Nachwärme-Prüffälle", "", stand, "",
         ("Phasen, in denen der Raum bei geschlossenem Ventil deutlich über das Soll stieg "
          "(keine undichten Ventile, sondern Nachwärme des Heizkörpers). Je Fall wurde das "
          "Rezept ohne den betreffenden Tag trainiert. „Hub“ = Spitze nach dem Pulsende minus "
          "Fühlerwert am Pulsende; der Fühler meldet in 0,2-K-Stufen, ein Hub ist also nur auf "
          "etwa ±0,1 K bestimmt. Fenster: bis 180 min nach dem Pulsende oder bis zum nächsten "
          "Heizen."), ""]
    for name in namen:
        zeilen = [e["ergebnis"][name] for e in erg if e["ergebnis"].get(name)]
        if not zeilen:
            continue
        t = pd.DataFrame(zeilen)
        z += [f"## Variante „{name}“", "",
              ("| Fall | Puls | Öffnung | Hub gemessen | Hub Modell (ab Pulsende) | Hub Modell "
               "(ab Pulsbeginn) | Hub Blueprint | Spitze nach (gemessen / Modell) | mittlere "
               "Abweichung Modell / ab Pulsbeginn / Blueprint / bleibt | im Intervall |"),
              "|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in t.iterrows():
            z.append(
                f"| {r['raum']} {r['zeit']} | {r['puls_start']}–{r['puls_ende']} "
                f"({r['puls_min']} min) | {r['oeffnung'] * 100:.0f} % | {r['hub_ist']:+.2f} K | "
                f"{r['hub_modell']:+.2f} K | {r['hub_modell_ab_pulsbeginn']:+.2f} K | "
                f"{r['hub_blueprint']:+.2f} K | {r['spitze_nach_ist']:.0f} / "
                f"{r['spitze_nach_modell']:.0f} min | {r['mae_modell']:.2f} / "
                f"{r['mae_modell_ab_pulsbeginn']:.2f} / {r['mae_blueprint']:.2f} / "
                f"{r['mae_bleibt']:.2f} K | {r['im_intervall'] * 100:.0f} % |")
        z += ["", (f"Mittel über {len(t)} Fälle: Hub gemessen {t['hub_ist'].mean():+.2f} K, "
                   f"Modell ab Pulsende {t['hub_modell'].mean():+.2f} K, ab Pulsbeginn "
                   f"{t['hub_modell_ab_pulsbeginn'].mean():+.2f} K, Blueprint "
                   f"{t['hub_blueprint'].mean():+.2f} K. Mittlere Abweichung: Modell "
                   f"{t['mae_modell'].mean():.2f} K, ab Pulsbeginn "
                   f"{t['mae_modell_ab_pulsbeginn'].mean():.2f} K, Blueprint "
                   f"{t['mae_blueprint'].mean():.2f} K, „bleibt wie jetzt“ "
                   f"{t['mae_bleibt'].mean():.2f} K."), ""]
    if erg and namen:
        fig, achsen = plt.subplots(1, len(erg), figsize=(4.2 * len(erg), 3.8), squeeze=False)
        farben = ["#c0392b", "#1f6f8b", "#27ae60", "#8e44ad"]
        for ax, e in zip(achsen[0], erg, strict=True):
            erster = next((e["ergebnis"][n] for n in namen if e["ergebnis"].get(n)), None)
            if erster is None:
                continue
            v = erster["verlauf"]
            ax.step(v["min_start"], np.asarray(v["ist_start"]), where="post", color="k", lw=1.6,
                    label="Fühler")
            for name, farbe in zip(namen, farben, strict=False):
                r = e["ergebnis"].get(name)
                if not r:
                    continue
                vv = r["verlauf"]
                ax.plot(vv["min"], vv["modell"], color=farbe, lw=1.6, label=f"{name} ab Pulsende")
                ax.plot(vv["min_start"], vv["modell_start"], color=farbe, lw=1.0, ls="--",
                        label=f"{name} ab Pulsbeginn")
            ax.plot(v["min"], v["blueprint"], color="#7f8c8d", lw=1.2, ls=":", label="Blueprint")
            ax.axvline(0, color="k", lw=0.6)
            ax.set_title(f"{erster['raum']} {erster['zeit']}", fontsize=9)
            ax.set_xlabel("min nach Pulsende")
            ax.grid(alpha=0.3)
        achsen[0][0].set_ylabel("°C")
        achsen[0][0].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(ordner / "nachwaerme.png", dpi=100)
        plt.close(fig)
        z += ["![Verläufe](nachwaerme.png)", ""]
    datei = ordner / "bericht_nachwaerme.md"
    datei.write_text("\n".join(z), encoding="utf-8")
    return datei

"""Modellparameter als Vergleichstabelle (Zeilen = Parameter, Spalten = Räume), ohne UI.

Je Zeile: verständlicher Name (Code-Name nur als Zusatz), Einheit, Definition, erlaubter
Bereich, physikalische Erwartung; je Zelle: Wert ± σ, Markierung „am Rand“ und „außerhalb der
Erwartung“. Abgeleitete Größen (Verluste, Zeitkonstanten) werden aus den Parametern berechnet;
ihre Unsicherheit stammt aus Stichproben der geschätzten Kovarianz.

σ stammt aus der Maximum-Likelihood-Schätzung (Hesse-Matrix). Das Endmodell ist danach noch
auf die 30/60-min-Vorhersage nachgestellt; dort gilt σ nur als Anhalt.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text

from .db import modelle as dbm
from .entitaeten import RAEUME, RAUMNAMEN
from .jsonwerte import zahl
from .modell import raummodell as rm
from .modell.kenngroessen import abgeleitet

# ---------------------------------------------------------------- abgeleitete Größen


def sigma_abgeleitet(struktur: str, werte: dict[str, float], sigma: dict[str, float],
                     korr: pd.DataFrame, n: int = 400) -> dict[str, float]:
    """Unsicherheit der abgeleiteten Größen: Stichproben aus N(Schätzwert, Kovarianz)."""
    namen = [p for p in korr.index if p in werte and np.isfinite(sigma.get(p, np.nan))]
    if not namen:
        return {}
    r = korr.loc[namen, namen].to_numpy(float)
    r = np.nan_to_num(r, nan=0.0)
    np.fill_diagonal(r, 1.0)
    sd = np.array([sigma[p] for p in namen])
    kov = r * np.outer(sd, sd)
    ew, ev = np.linalg.eigh((kov + kov.T) / 2)
    kov = (ev * np.clip(ew, 0.0, None)) @ ev.T  # positiv semidefinit machen
    rng = np.random.default_rng(0)
    ziehungen = rng.multivariate_normal(np.array([werte[p] for p in namen]), kov, size=n,
                                        method="eigh")
    grenzen = {p.name: (p.lo, p.hi) for p in rm.PARAMETER}
    proben: dict[str, list[float]] = {}
    for z in ziehungen:
        w = dict(werte)
        for p, v in zip(namen, z, strict=True):
            lo, hi = grenzen[p]
            w[p] = float(np.clip(v, lo, hi))
        try:
            for k, v in abgeleitet(struktur, w).items():
                proben.setdefault(k, []).append(v)
        except np.linalg.LinAlgError:
            continue
    return {k: float(np.std(v)) for k, v in proben.items() if len(v) > 10}


# ---------------------------------------------------------------- Zeilen der Tabelle


@dataclass(frozen=True)
class Zeile:
    gruppe: str
    name: str  # Parametername (Code) oder Schlüssel einer abgeleiteten Größe
    label: str
    einheit: str
    definition: str
    faktor: float = 1.0  # Parameterwert × faktor = Anzeigewert
    erwartung: tuple[float | None, float | None] | None = None  # in Anzeigeeinheit
    erwartung_text: str = ""
    abgeleitet: bool = False
    nur_raeume: tuple[str, ...] | None = None  # sonst „–“
    stellen: int = 2
    # Stellgröße des Filters (Prozessrauschen): kein physikalischer Wert – Rand und Erwartung
    # werden nicht gewertet, die Zelle wird nur als Stellgröße gekennzeichnet
    stellgroesse: bool = False
    extra: dict = field(default_factory=dict, compare=False)


G_HK, G_VERLUST, G_WAND = "Heizkörper", "Verluste", "Wände"
G_FREMD, G_VENTIL, G_FUEHLER = "Fremdwärme", "Ventil", "Fühler"
G_RAUSCH, G_INTERVALL, G_HAUS = ("Filter-Stellgrößen (Prozessrauschen, keine Physik)",
                                  "Intervall", "Hausheizung (gemeinsam)")

ZEILEN: tuple[Zeile, ...] = (
    Zeile(G_HK, "tau_lade", "Ladezeit Heizkörper bei Ventil 100 %", "min",
          "Zeitkonstante, mit der sich der Heizkörper bei voll geöffnetem Ventil auf die "
          "Vorlauftemperatur erwärmt."),
    Zeile(G_HK, "lade30", "Ladezeit Heizkörper bei Ventil 30 %", "min",
          "Wie oben, aber bei 30 % Öffnung (Abkühlen durch die Luft wirkt dagegen mit).",
          abgeleitet=True),
    Zeile(G_HK, "tau_hk", "Abkühlzeit Heizkörper (Ventil zu)", "min",
          "Zeitkonstante, mit der der Heizkörper bei geschlossenem Ventil Wärme an die Luft "
          "abgibt. Lange Werte ersetzen oft den Nachlauf, den eigentlich die Wände erklären.",
          erwartung=(20, 45), erwartung_text="20–45 min (Spitze 25–35 min nach dem Zumachen)",
          stellen=0),
    Zeile(G_HK, "r_h", "Wärmekapazität Heizkörper im Verhältnis zur Luft", "×",
          "Wie viel Wärme der Heizkörper (mit Wasserfüllung) im Verhältnis zur Raumluft "
          "speichert; bestimmt die Leistung an die Luft."),
    Zeile(G_HK, "totzeit", "Totzeit Ventil → Heizkörper", "min",
          "Verzögerung zwischen Ventilbefehl und Wirkung (Motor, Wasserweg).", stellen=1,
          erwartung=(0, 10), erwartung_text="wenige Minuten"),
    Zeile(G_VERLUST, "tau_la", "Verlustzeit Luft → außen (direkt)", "min",
          "Zeitkonstante, mit der die Luft direkt (Fenster, Lüftung, Wand ohne Speicher) auf "
          "die Außentemperatur zuläuft. Lang = wenig Verlust.", stellen=0),
    Zeile(G_VERLUST, "verlust_luft", "Direkter Verlust Luft → außen bei 17 K Differenz", "K/h",
          "Abkühlrate der Luft allein durch den direkten Verlust nach außen "
          "(60 · 17 K / Verlustzeit).", abgeleitet=True),
    Zeile(G_VERLUST, "tau_wa", "Verlustzeit Wand → außen", "min",
          "Zeitkonstante, mit der die Wand nach außen Wärme verliert. Nur in Modellen mit "
          "Wandverlust (LHW+); sonst nicht geschätzt.", stellen=0),
    Zeile(G_VERLUST, "verlust_brutto", "Stationärer Verlust bei 17 °C: Modellwert ohne "
          "Zusatzwärme", "K/h",
          "Abkühlrate der Luft im Gleichgewicht, wenn keine Zusatzwärme ankäme: Luft 17 °C, "
          "außen 0 °C, übrige Speicher (Heizkörper, Wände) im Gleichgewicht, keine Sonne, kein "
          "Heizen, ohne Steigleitung, Nachbarn und Fremdwärme. Das ist der Verlust, den das "
          "Modell nach außen rechnet.",
          abgeleitet=True,
          erwartung_text="kein Messwert zum Vergleich: gemessen wird immer netto"),
    Zeile(G_VERLUST, "verlust_netto", "Netto bei 17 °C, Hausheizung an: Verlust minus "
          "Steigleitung, Nachbarn und Fremdwärme", "K/h",
          "Der Modellwert darüber minus alle Zusatzwärme bei laufender Hausheizung: "
          "Steigleitung, Nachbarwohnungen, konstante Fremdwärme und das Mittel eines "
          "Störprofils. So viel muss der Heizkörper im Gleichgewicht nachliefern. Am Fühler "
          "sieht man diese Rate nur im ersten Augenblick: Danach kühlen die Wände mit ab und "
          "bremsen – vergleichbar mit Messungen ist die Abkühlrate darunter.",
          abgeleitet=True,
          erwartung_text="nicht direkt messbar (Wärmebedarf im Gleichgewicht)"),
    Zeile(G_VERLUST, "verlust_nacht", "Netto bei 17 °C in der Nachtpause (ohne Steigleitung "
          "und Nachbarn)", "K/h",
          "Wie der Netto-Wert darüber, aber ohne Lieferung der Hausheizung (Nachtpause).",
          abgeleitet=True,
          erwartung_text="nicht direkt messbar (Wärmebedarf im Gleichgewicht)"),
    Zeile(G_VERLUST, "abkuehlrate_1h", "Abkühlrate am Fühler nach dem Halten bei 17 °C: "
          "erste Stunde", "K/h",
          "Was der Fühler zeigt, wenn der Raum bei 17 °C gehalten wurde und dann nicht mehr "
          "geheizt wird (außen 0 °C, Hausheizung an, keine Sonne): mittlere Abkühlrate der "
          "ersten Stunde. Die Wände kühlen mit ab und bremsen – deshalb kleiner als der "
          "Netto-Wert. Diese Größe lässt sich mit gemessenen Abkühlraten vergleichen.",
          abgeleitet=True, erwartung=(0.2, 0.9),
          erwartung_text="gemessen etwa 0,2–0,9 K/h (WZ ~0,3 bei 17 °C tagsüber)"),
    Zeile(G_VERLUST, "abkuehlrate_2_4h", "Abkühlrate am Fühler nach dem Halten bei 17 °C: "
          "zweite bis vierte Stunde", "K/h",
          "Wie darüber, aber das Mittel der zweiten bis vierten Stunde: Luft und Wände "
          "kühlen dann gemeinsam ab.", abgeleitet=True,
          erwartung_text="gemessen etwa 0,2–0,9 K/h (über mehrere Stunden)"),
    Zeile(G_WAND, "tau_lw", "Kopplungszeit Luft ↔ Wand (Luftseite)", "min",
          "Zeitkonstante des Wärmeaustauschs zwischen Luft und Wand, gesehen von der Luft. "
          "Kurz = starke Kopplung.", stellen=0),
    Zeile(G_WAND, "r_w", "Massenverhältnis Wand / Luft", "×",
          "Wärmekapazität der Wand im Verhältnis zur Luft. Groß = träge, große Masse."),
    Zeile(G_WAND, "tau_wand", "Einschwingzeit der Wandtemperatur", "h",
          "Zeit, in der sich die Wandtemperatur an die Luft angleicht "
          "(= Kopplungszeit × Massenverhältnis; z. B. 60 min × 32 = 32 h). Eigene, "
          "abgeleitete Größe; die beiden Faktoren stehen darüber getrennt.", abgeleitet=True),
    Zeile(G_FREMD, "k_steig", "Steigleitung bei laufender Hausheizung", "K/h",
          "Erwärmung der Luft durch die ungedämmten Steigleitungen, wenn die Hausheizung voll "
          "liefert. Nur WZ und AZ (je zwei Rohre).", faktor=60,
          nur_raeume=("WZ", "AZ"), erwartung_text="ähnlich in WZ und AZ; SZ und KU fest 0"),
    Zeile(G_FREMD, "k_nw", "Nachbarwohnungen über die Hausheizung", "K/h",
          "Zusätzliche Wärme aus den Nachbarwohnungen, proportional zur Hausheizung; ein "
          "gemeinsamer Term für alle Räume (0 = nicht gebraucht).", faktor=60),
    Zeile(G_FREMD, "g_sonne", "Sonne bei voller Einstrahlung", "K/h",
          "Erwärmung der Luft bei voller Sonne (Sonnenhöhe × (1 − Bewölkung) = 1).",
          faktor=60, erwartung=(0, 1.0), erwartung_text="Dezember, tiefe Sonne: klein (≤ 1 K/h)"),
    Zeile(G_FREMD, "sonnenstunden", "Sonnenstunden im Training (Sonne > 5 %)", "h",
          "Stunden im Trainingszeitraum, in denen Sonne vorkam und die Daten im Fit lagen – "
          "so viel Information hat das Training über den Sonneneinfluss.", stellen=0),
    Zeile(G_VENTIL, "gamma", "Ventilkennlinie γ (1 = linear)", "",
          "Wirksame Öffnung = Öffnung^γ. Unter 1: kleine Öffnungen wirken stärker, über 1 "
          "(hier nicht erlaubt): schwächer. Am Rand 1 = Modell will schwächer als linear.",
          erwartung_text="identische Thermostate sollten ähnliche γ haben"),
    Zeile(G_VENTIL, "u0", "Totbereich des Ventils", "%",
          "Unterhalb dieser Öffnung fließt kein Wasser (Leerweg des Ventilstifts). Wirksame "
          "Öffnung = (Öffnung − Totbereich) / (1 − Totbereich). Nur gezeigt, wenn der LR-Test "
          "ihn verlangt.", faktor=100, stellen=0,
          erwartung_text="identische Thermostate: ähnlich in allen Räumen"),
    Zeile(G_FUEHLER, "fuehler_versatz", "Fühler-Versatz zur Stufengrenze", "K",
          "Lage der echten Temperatur zur Stufengrenze, wenn der Fühler eine neue Stufe "
          "meldet (steigend: darunter, fallend: darüber).", stellen=3),
    Zeile(G_RAUSCH, "q_h", "Filter-Stellgröße: Rauschen Heizkörper", "K/√min",
          "Wie stark der Filter dem Heizkörpermodell je Minute misstraut. KEINE Zusatzwärme "
          "und kein physikalischer Wert: Das Nachtraining stellt diese Größe so ein, dass die "
          "Vorhersage über 30 bis 60 min am besten wird.", stellen=3, stellgroesse=True,
          erwartung_text="Stellgröße des Filters – wird nicht als Physik gewertet"),
    Zeile(G_RAUSCH, "q_a", "Filter-Stellgröße: Rauschen Luft", "K/√min",
          "Wie stark der Filter dem Luftmodell je Minute misstraut (Störungen: Türen, "
          "Personen, Kochen). KEINE Zusatzwärme und kein physikalischer Wert.", stellen=3,
          stellgroesse=True,
          erwartung_text="Stellgröße des Filters – wird nicht als Physik gewertet"),
    Zeile(G_RAUSCH, "q_w", "Filter-Stellgröße: Rauschen Wände", "K/√min",
          "Wie stark der Filter dem Wandmodell misstraut. Ein großer Wert heißt: Der Filter "
          "hält die Wandtemperatur kaum fest und folgt den Meldungen. KEINE Zusatzwärme und "
          "kein physikalischer Wert.", stellen=4, stellgroesse=True,
          erwartung_text="Stellgröße des Filters – wird nicht als Physik gewertet"),
    Zeile(G_INTERVALL, "c_ruhig", "Intervall-Faktor 60 min, ruhig", "×",
          "Faktor, mit dem die Modellunsicherheit für das 95-%-Intervall skaliert wird "
          "(1,96 = Modellunsicherheit passt genau).", erwartung_text="nahe 1,96 wäre ideal"),
    Zeile(G_INTERVALL, "c_aenderung", "Intervall-Faktor 60 min, mit Änderung", "×",
          "Wie oben für Situationen mit Puls, Morgen oder nach Lüften."),
    Zeile(G_HAUS, "p_start", "Beginn der Nachtpause", "Uhr",
          "Gemeinsam für alle Räume: ab dann liefert die Hausheizung weniger.", stellen=2),
    Zeile(G_HAUS, "p_ende", "Ende der Nachtpause", "Uhr",
          "Gemeinsam: ab dann läuft die Hausheizung wieder an (real 03:35–04:40).",
          stellen=2),
    Zeile(G_HAUS, "tau_ab", "Abklingzeit nach Pausenbeginn", "min",
          "Gemeinsam: wie schnell die Lieferung nach Pausenbeginn abnimmt.", stellen=0),
    Zeile(G_HAUS, "tau_an", "Anlaufzeit nach Pausenende", "min",
          "Gemeinsam: wie langsam die Lieferung morgens wieder ansteigt.", stellen=0),
)
PARAM_INFO = {p.name: p for p in rm.PARAMETER}


def _anzeigewert(z: Zeile, wert: float) -> float:
    if z.name in ("p_start", "p_ende"):
        return wert  # Stunden; Formatierung als Uhrzeit in der Oberfläche
    return wert * z.faktor


def _rand(name: str, wert: float) -> str | None:
    """'unten'/'oben', wenn der Wert innerhalb von 1 % des erlaubten Bereichs am Rand liegt."""
    p = PARAM_INFO.get(name)
    if p is None:
        return None
    f = (lambda x: math.log(max(x, 1e-300))) if p.log else (lambda x: x)
    pos = (f(wert) - f(p.lo)) / (f(p.hi) - f(p.lo))
    return "unten" if pos <= 0.01 else "oben" if pos >= 0.99 else None


@dataclass
class Zelle:
    wert: float | None = None
    sigma: float | None = None  # in Anzeigeeinheit; inf = nicht bestimmbar
    rand: str | None = None
    ausserhalb: bool = False
    aenderung: float | None = None  # gegenüber dem vorherigen Modell (Anzeigeeinheit)
    stellgroesse: bool = False  # Stellgröße des Filters: weder Rand noch Erwartung gewertet


def bereich_text(z: Zeile) -> str:
    p = PARAM_INFO.get(z.name)
    if p is None:
        return ""
    lo, hi = _anzeigewert(z, p.lo), _anzeigewert(z, p.hi)

    def f(x: float) -> str:
        if abs(x) >= 1000:
            return f"{x:,.0f}".replace(",", ".")
        if x != 0 and abs(x) < 0.001:
            return f"{x:.5f}".rstrip("0").replace(".", ",")
        return f"{x:.3g}".replace(".", ",")

    return f"{f(lo)} … {f(hi)}" + (" (log.)" if p.log else "")


def baue_tabelle(modelle: dict[str, dict], vorher: dict[str, dict] | None = None) -> list[dict]:
    """Zeilen der Vergleichstabelle.

    `modelle[raum]` = {"struktur", "werte", "sigma", "korrelation", "zusatz" (Liste),
    "c" (Kalibrierung), "sonnenstunden"}; `vorher` optional im selben Format.
    """
    abl: dict[str, dict] = {}
    for k, m in modelle.items():
        a = abgeleitet(m["struktur"], m["werte"])
        # σ der abgeleiteten Größen nur, wenn die angezeigten Werte die ML-Schätzung sind
        ml = m.get("werte_ml") or {}
        ist_ml = all(math.isclose(v, m["werte"].get(k_, v), rel_tol=1e-6, abs_tol=1e-12)
                     for k_, v in ml.items() if isinstance(v, (int, float)))
        sa = sigma_abgeleitet(m["struktur"], m["werte"], m.get("sigma") or {},
                              m.get("korrelation", pd.DataFrame()))             if (m.get("sigma") and ist_ml) else {}
        abl[k] = {"w": a, "s": sa}
    abl_vor = {k: abgeleitet(m["struktur"], m["werte"]) for k, m in (vorher or {}).items()}

    gruppen: dict[str, list[dict]] = {}
    for z in ZEILEN:
        zellen: dict[str, Zelle] = {}
        for k, m in modelle.items():
            w = m["werte"]
            benutzt = set(rm.STRUKTUREN[m["struktur"]].parameter) | set(m.get("zusatz", []))
            zelle = Zelle()
            if z.nur_raeume and k not in z.nur_raeume:
                zellen[k] = zelle
                continue
            if z.abgeleitet:
                wert = abl[k]["w"].get(z.name)
                sig = abl[k]["s"].get(z.name)
            elif z.name == "sonnenstunden":
                wert, sig = m.get("sonnenstunden"), None
            elif z.name in ("c_ruhig", "c_aenderung"):
                c = m.get("c") or {}
                wert = (c.get("ruhig") or [None, None])[1] if z.name == "c_ruhig" \
                    else (c.get("Änderung") or [None, None])[1]
                sig = None
            elif z.name in w and (z.name in benutzt or z.name in ("k_nw", "fuehler_versatz",
                                                                   "g_sonne", "k_steig")
                                  or z.gruppe == G_HAUS):
                wert = _anzeigewert(z, w[z.name])
                s = (m.get("sigma") or {}).get(z.name)
                ml = (m.get("werte_ml") or {}).get(z.name)
                if ml is not None and not math.isclose(ml, w[z.name], rel_tol=1e-6,
                                                       abs_tol=1e-12):
                    s = None  # σ gehört zur ML-Schätzung, nicht zum nachgestellten Wert
                sig = None if s is None else (math.inf if not np.isfinite(s) else
                                              _anzeigewert(z, s))
                # k_nw = 0: vom LR-Test abgelehnt, nicht geschätzt → kein Randwert;
                # Stellgrößen des Filters haben keinen physikalischen Bereich
                zelle.rand = None if ((z.name == "k_nw" and w[z.name] == 0)
                                      or z.stellgroesse) else _rand(z.name, w[z.name])
                zelle.stellgroesse = z.stellgroesse
            else:
                wert, sig = None, None
            zelle.wert, zelle.sigma = wert, sig
            if wert is not None and z.erwartung is not None:
                lo, hi = z.erwartung
                zelle.ausserhalb = (lo is not None and wert < lo) or (hi is not None
                                                                      and wert > hi)
            if vorher and k in vorher and wert is not None:
                vw = vorher[k]["werte"]
                alt = (abl_vor[k].get(z.name) if z.abgeleitet
                       else _anzeigewert(z, vw[z.name]) if z.name in vw else None)
                zelle.aenderung = None if alt is None else wert - alt
            zellen[k] = zelle
        gruppen.setdefault(z.gruppe, []).append({"zeile": z, "zellen": zellen,
                                                 "bereich": bereich_text(z)})
    # Gesamtbild: Zahl der Parameter am Rand je Raum (je mehr, desto weniger belastbar)
    zaehler = Zeile("Gesamtbild", "anzahl_rand", "Parameter am Rand ihres Bereichs", "Anzahl",
                    "Zahl der Parameter, die an der Grenze ihres erlaubten Bereichs liegen. Dort "
                    "ist der Wert unsicher bzw. ersetzt etwas, das das Modell nicht kennt; je "
                    "mehr, desto schlechter bisher die Vorhersage. Die Stellgrößen des Filters "
                    "(Prozessrauschen) zählen nicht mit.", stellen=0)
    gruppen["Gesamtbild"] = [{"zeile": zaehler, "bereich": "", "zellen": {
        k: Zelle(wert=float(sum(1 for gz in gruppen.values() for e in gz
                                if e["zellen"].get(k) and e["zellen"][k].rand)))
        for k in modelle}}]
    return [{"gruppe": g, "zeilen": zs} for g, zs in gruppen.items()]


# ---------------------------------------------------------------- aus der Datenbank


def _passende_stufe(eng: Engine, raum: str, werte_ml: dict) -> dict | None:
    """Zwischenstand (aus irgendeinem Lauf), dessen Werte der Maximum-Likelihood-Schätzung des
    Endmodells entsprechen – liefert σ und Korrelation."""
    with eng.connect() as c:
        zeilen = c.execute(text(
            "SELECT stufe, werte, sigma, korrelation FROM modelle WHERE raum = :r AND "
            "stufe IN ('C4','C3','D','C2','C','B3','V','B2','B') AND sigma IS NOT NULL "
            "ORDER BY id DESC LIMIT 60"), {"r": raum}).all()
    for stufe, werte, sigma, korr in zeilen:
        if sigma and all(abs(werte.get(k, np.nan) - v) <= 1e-9 * max(1.0, abs(v))
                         for k, v in werte_ml.items() if isinstance(v, (int, float))
                         and k in werte):
            return {"stufe": stufe, "sigma": {k: zahl(v) for k, v in sigma.items()},
                    "korrelation": pd.DataFrame(korr or {}).apply(pd.to_numeric,
                                                                  errors="coerce")}
    return None


def _sonnenstunden(eng: Engine, raum: str, train: tuple) -> float:
    with eng.connect() as c:
        n = c.execute(text(
            "SELECT count(*) FROM minuten WHERE raum = :r AND ts >= :v AND ts < :b AND fit_ok "
            "AND sonne > 0.05"), {"r": raum, "v": train[0], "b": train[1]}).scalar()
    return float(n) / 60


def _modell(eng: Engine, raum: str, quelle: str, versuch: bool = False) -> dict | None:
    fin = dbm.lade_final(eng, raum, versuch=versuch)
    if fin is None:
        return None
    zusatz = (fin.get("zusatz") or {})
    ml = zusatz.get("werte_ml") or {}
    st = _passende_stufe(eng, raum, ml) if ml else None
    werte = fin["werte"] if quelle == "endmodell" else {**fin["werte"], **ml}
    return {"id": fin["id"], "versuch": zusatz.get("versuch"), "struktur": fin["struktur"], "werte": werte,
            "werte_endmodell": fin["werte"], "werte_ml": ml, "zusatz": zusatz.get("zusatz", []),
            "c": fin["c"], "sigma": (st or {}).get("sigma"),
            "korrelation": (st or {}).get("korrelation", pd.DataFrame()),
            "erstellt": fin["erstellt"], "train": fin["train"],
            "sonnenstunden": _sonnenstunden(eng, raum, fin["train"])}


def _vorheriges(eng: Engine, raum: str, modell_id: int, quelle: str,
                versuch: bool = False) -> dict | None:
    """Vergleichsmodell: beim Versuch das aktive, sonst das Endmodell, das davor aktiv war
    (Versuche und beim Nachtraining abgelehnte Modelle zählen nicht)."""
    bedingung = "aktiv" if versuch else "id < :i AND NOT (coalesce(zusatz, '{}') ? 'versuch')"
    with eng.connect() as c:
        z = c.execute(text(
            "SELECT struktur, werte, zusatz FROM modelle WHERE raum = :r AND stufe = 'final' "
            f"AND {bedingung} ORDER BY id DESC LIMIT 1"), {"r": raum, "i": modell_id}).first()
    if z is None:
        return None
    ml = (z.zusatz or {}).get("werte_ml") or {}
    return {"struktur": z.struktur,
            "werte": z.werte if quelle == "endmodell" else {**z.werte, **ml}}


def modelltabelle(eng: Engine, quelle: str = "endmodell", vergleich: bool = False,
                  versuch: bool = False) -> dict:
    """Vergleichstabelle der aktiven Modelle. `quelle`: 'endmodell' oder 'ml' (Maximum-
    Likelihood-Schätzung vor dem Nachtraining); `vergleich`: Änderung zum vorherigen Modell."""
    modelle = {k: m for k in RAEUME if (m := _modell(eng, k, quelle, versuch)) is not None}
    vorher = None
    if vergleich:
        vorher = {k: v for k, m in modelle.items()
                  if (v := _vorheriges(eng, k, m["id"], quelle, versuch)) is not None}
    return {"raeume": list(modelle), "namen": {k: RAUMNAMEN[k] for k in modelle},
            "gruppen": baue_tabelle(modelle, vorher),
            "roh": {k: {"endmodell": m["werte_endmodell"], "ml": m["werte_ml"]}
                    for k, m in modelle.items()},
            "erstellt": {k: m["erstellt"] for k, m in modelle.items()},
            "strukturen": {k: m["struktur"] for k, m in modelle.items()},
            "modell_ids": {k: m["id"] for k, m in modelle.items()},
            "versuch": {k: m["versuch"] for k, m in modelle.items()}}

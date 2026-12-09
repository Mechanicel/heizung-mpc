"""Wahl des Heizpulses aus der Vorhersage des aktiven Modells (PLAN.md „Direkte Steuerung mit
dem Modell“). Rein rechnerisch: keine Datenbank, kein Home Assistant.

Geplant wird, wenn der Raum (geschätzt) unter Soll − 0,1 K liegt und ohne weiteres Heizen
auch nicht mehr dorthin kommt (kein Puls wirkt nach). Kandidaten sind Öffnungen von der
Untergrenze (10 %, mindestens Totbereich + Abstand; nach einer Kalibrierung mehr Abstand) bis
100 % und Dauern von 30 s bis 30 min in 5-s-Schritten. Eine angebrochene Minute zählt im
Minutenraster des Modells anteilig (wirksame Öffnung × Sekunden/60).

Gewählt wird der Puls, dessen vorhergesagte Spitze am nächsten an Soll − 0,1 K liegt und dessen
obere Grenze (oberes Ende des mittleren 80-%-Bereichs, mit den kalibrierten Intervallen des
Modells) Soll + 0,1 K nicht überschreitet; bei Gleichstand der mit weniger Motorweg.

Nicht berücksichtigt (bekannt, noch nicht gemessen): Funklaufzeit des Befehls und Fahrzeit des
Ventilmotors. Der Puls beginnt im Modell mit der nächsten vollen Minute.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..modell import raummodell as rm
from ..modell.raumdaten import VAR_STUFE, RaumDaten
from ..modell.schaetzung import Modell


@dataclass(frozen=True)
class Vorgaben:
    ziel_unter_soll: float = 0.1  # K: Zielwert bewusst unter Soll
    grenze_ueber_soll: float = 0.1  # K: die obere Grenze der Vorhersage darf so weit über Soll
    # oberes Ende des mittleren 80-%-Bereichs (90. Perzentil), bezogen auf das kalibrierte
    # 95-%-Intervall des Modells: 1,2816 / 1,96
    anteil_oben: float = 1.2816 / 1.96
    oeffnung_min: float = 0.10
    abstand: float = 0.10  # über dem Totbereich
    abstand_frisch: float = 0.20  # in den ersten Tagen nach einer Kalibrierung
    frisch_stunden: float = 72.0
    oeffnung_schritt: float = 0.05
    dauer_min_s: int = 30
    dauer_max_s: int = 1800
    dauer_schritt_s: int = 5
    horizont_min: int = 150
    gleichstand: float = 0.02  # K: so nah an der besten Spitze gilt als gleich gut
    auskuehlschutz: float = 1.5  # K unter Soll: heizen auch in der Nachtpause
    pause_a: float = 0.1  # a(t) darunter: Nachtpause der Hausheizung laut Modell
    rueckblick_stunden: float = 36.0  # so weit zurück läuft der Filter vor dem Planen


@dataclass
class Entscheidung:
    art: str  # "puls" oder "warten"
    grund: str
    soll: float
    temperatur: float  # geschätzter Fühlerwert jetzt
    oeffnung: int = 0  # Prozent
    dauer_s: int = 0
    spitze: float = float("nan")  # vorhergesagte Spitze
    spitze_min: int = 0  # Minuten bis zur Spitze
    oben: float = float("nan")  # obere Grenze an der Spitze
    ohne_puls: float = float("nan")  # Spitze ohne weiteres Heizen
    verlauf: list[float] = field(default_factory=list)  # vorhergesagter Fühlerwert je Minute
    kandidaten: list[dict] = field(default_factory=list)  # je Öffnung der beste Puls

    def als_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["verlauf"] = [round(float(v), 3) for v in self.verlauf]
        return {k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                for k, v in d.items()}


def dauern(v: Vorgaben) -> np.ndarray:
    return np.arange(v.dauer_min_s, v.dauer_max_s + 1, v.dauer_schritt_s)


def puls_profil(oeffnung: float, dauer_s: int, u0: float) -> np.ndarray:
    """Öffnung je Minute für einen Puls: volle Minuten mit der Öffnung, die angebrochene
    Minute mit der Öffnung, deren wirksamer Anteil (nach dem Totbereich) dem Bruchteil
    entspricht."""
    voll, rest = divmod(int(dauer_s), 60)
    profil = [float(oeffnung)] * voll
    if rest:
        if u0 > 0:
            wirksam = max(oeffnung - u0, 0.0) / (1.0 - u0) * rest / 60.0
            profil.append(u0 + wirksam * (1.0 - u0) if wirksam > 0 else 0.0)
        else:
            profil.append(oeffnung * rest / 60.0)
    return np.array(profil)


def untergrenze(d: RaumDaten, m: Modell, v: Vorgaben) -> tuple[float, float]:
    """(kleinste erlaubte Öffnung, Totbereich jetzt). Nach einer Kalibrierung ist der
    Totbereich des neuen Abschnitts unsicher: dann mehr Abstand."""
    u0 = rm.totbereich_verlauf(m.werte, d.abschnitt)
    u0 = float(u0[-1]) if np.ndim(u0) else float(u0)
    kal = d.kalibrier_minuten()
    frisch = len(kal) > 0 and (len(d.u) - 1 - int(kal[-1])) <= v.frisch_stunden * 60
    roh = max(v.oeffnung_min, u0 + (v.abstand_frisch if frisch else v.abstand))
    stufen = math.ceil(round(roh / v.oeffnung_schritt, 6))
    return min(stufen * v.oeffnung_schritt, 1.0), u0


def plane(d: RaumDaten, m: Modell, c: dict[str, list[float]], soll: float,
          v: Vorgaben | None = None) -> Entscheidung:
    """Entscheidung für jetzt (= letzte Minute von `d`): Puls oder warten, mit Begründung."""
    v = v or Vorgaben()
    ende = d.index[-1]
    u_min, u0 = untergrenze(d, m, v)  # auf allen Daten: Kalibrierungen der letzten Tage
    d = d.ausschnitt(ende - pd.Timedelta(hours=v.rueckblick_stunden),
                     ende + pd.Timedelta(minutes=1))
    s = len(d.u) - 1
    ext = d.verlaengere(v.horizont_min + 2)
    if len(d.df) == len(d.u):
        # das Minutenraster mit verlängern (leere Zeilen): Das Modell liest daraus Fenster und
        # Messungen der Vergangenheit; ohne passendes Raster fiele das Lüften-Modell weg
        ext = dataclasses.replace(ext, df=d.df.reindex(ext.index))
    hor = np.arange(1, v.horizont_min + 1, dtype=np.int64)
    start = np.array([s], dtype=np.int64)
    faktor = np.interp(hor, [30, 60], c["Änderung"][:2])
    ia = m.struktur.mess
    ziel, grenze = soll - v.ziel_unter_soll, soll + v.grenze_ueber_soll

    def vorhersage(profil: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u = ext.u.copy()
        u[s + 1: s + 1 + len(profil)] = profil
        mu, var = m.vorhersage(dataclasses.replace(ext, u=u), start, True, hor)
        return mu[0], var[0]

    (_ll, _n, xs, _ps, _i, _sv), a_arr = m.lauf(d, np.zeros(len(d.u), dtype=bool), True)
    temperatur = float(xs[s, ia])
    # Die Schätzung darf der letzten Meldung nicht widersprechen: Wäre der Raum mehr als eine
    # Stufe davon entfernt, hätte der Fühler es gemeldet
    gemeldet = d.fuehler[np.isfinite(d.fuehler)]
    if len(gemeldet):
        temperatur = float(np.clip(temperatur, gemeldet[-1] - 0.2, gemeldet[-1] + 0.2))
    mu0, _var0 = vorhersage(np.empty(0))
    ohne = float(np.nanmax(mu0[:90]))
    erg = Entscheidung("warten", "", soll, temperatur, ohne_puls=ohne,
                       verlauf=[float(x) for x in mu0[:90]])
    auskuehlen = temperatur <= soll - v.auskuehlschutz
    if not math.isfinite(soll) or not math.isfinite(temperatur):
        erg.grund = "kein Soll oder kein Zustand"
    elif d.fenster_offen()[-1] or d.lueften_erkannt()[0][-1]:
        erg.grund = "Fenster offen oder Lüften erkannt"
    elif d.u[-1] > 0:
        erg.grund = "Ventil ist offen"
    elif temperatur >= ziel:
        erg.grund = "am Ziel"
    elif ohne >= ziel:
        erg.grund = "Nachwärme reicht bis zum Ziel"
    elif float(a_arr[s]) < v.pause_a and not auskuehlen:
        erg.grund = "Nachtpause der Hausheizung laut Modell"
    if erg.grund:
        return erg

    alle_dauern = dauern(v)
    gerechnet: dict[tuple[float, int], tuple[float, int, float, np.ndarray]] = {}

    def werte(oeffnung: float, i: int) -> tuple[float, int, float, np.ndarray]:
        """(Spitze, Minuten bis zur Spitze, obere Grenze dort, Verlauf) für Dauer Nr. i."""
        if (oeffnung, i) not in gerechnet:
            mu, var = vorhersage(puls_profil(oeffnung, int(alle_dauern[i]), u0))
            k = int(np.nanargmax(mu))
            oben = float(mu[k] + v.anteil_oben * faktor[k] * math.sqrt(var[k] + VAR_STUFE))
            gerechnet[(oeffnung, i)] = (float(mu[k]), k + 1, oben, mu)
        return gerechnet[(oeffnung, i)]

    def erste(oeffnung: float, bedingung) -> int:
        """Kleinste Dauer-Nr., für die `bedingung` gilt (wächst mit der Dauer); len = keine."""
        lo, hi = 0, len(alle_dauern)
        while lo < hi:
            mitte = (lo + hi) // 2
            if bedingung(werte(oeffnung, mitte)):
                hi = mitte
            else:
                lo = mitte + 1
        return lo

    kandidaten = []
    for oeffnung in np.arange(u_min, 1.0 + 1e-9, v.oeffnung_schritt):
        oeffnung = round(float(oeffnung), 4)
        zu_hoch = erste(oeffnung, lambda w: w[2] > grenze)  # ab hier über der oberen Grenze
        if zu_hoch == 0:
            continue  # schon der kürzeste Puls überschreitet die Grenze
        am_ziel = erste(oeffnung, lambda w: w[0] >= ziel)
        wahl = [i for i in (am_ziel - 1, am_ziel) if 0 <= i < min(zu_hoch, len(alle_dauern))]
        if not wahl:
            wahl = [zu_hoch - 1]
        i = min(wahl, key=lambda i: abs(werte(oeffnung, i)[0] - ziel))
        spitze, minuten, oben, _mu = werte(oeffnung, i)
        kandidaten.append({"oeffnung": round(100 * oeffnung), "dauer_s": int(alle_dauern[i]),
                           "spitze": round(spitze, 3), "spitze_min": minuten,
                           "oben": round(oben, 3), "nr": i, "u": oeffnung})
    erg.kandidaten = [{k: w for k, w in x.items() if k not in ("nr", "u")} for x in kandidaten]
    if not kandidaten:
        erg.grund = "kein Puls bleibt unter der oberen Grenze"
        return erg
    naechste = min(abs(x["spitze"] - ziel) for x in kandidaten)
    gleich = [x for x in kandidaten if abs(x["spitze"] - ziel) <= naechste + v.gleichstand]
    beste = min(gleich, key=lambda x: (x["oeffnung"], abs(x["spitze"] - ziel)))
    spitze, minuten, oben, mu = werte(beste["u"], beste["nr"])
    if spitze <= ohne + 0.02:
        erg.grund = "kein Puls hebt die Spitze (Hausheizung liefert nichts)"
        return erg
    return Entscheidung("puls", "Auskühlschutz" if auskuehlen else "unter dem Ziel", soll,
                        temperatur, beste["oeffnung"], beste["dauer_s"], spitze, minuten, oben,
                        ohne, [float(x) for x in mu[:max(minuten + 30, 60)]], erg.kandidaten)

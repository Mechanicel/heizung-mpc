"""Wahl des Heizpulses aus der Vorhersage des aktiven Modells (PLAN.md „Direkte Steuerung mit
dem Modell“). Rein rechnerisch: keine Datenbank, kein Home Assistant.

Vorausschauend mit gleitendem Horizont (2 h): Jede Minute werden „nichts tun“ und Pulse
verglichen, die jetzt oder in bis zu 30 min beginnen (Beginn im 5-Minuten-Raster) – Öffnung
von der Untergrenze (10 %, mindestens Totbereich + Abstand; nach einer Kalibrierung mehr
Abstand) bis 100 %, Dauer 30 s bis 30 min in 5-s-Schritten. Ausgeführt wird nur ein Puls, der
jetzt beginnt; sonst wird gewartet und in der nächsten Minute neu gerechnet.

Angebrochene Minuten: Ein Puls wird sekundengenau auf die Minuten gelegt – ab dem Zeitpunkt,
zu dem er ausgelöst würde, mit dem Anteil jeder Minute, in dem das Ventil offen ist
(`puls_minuten`). In die wirksame Öffnung rechnet das Modell diesen Anteil selbst um
(`Modell.wirksam`: der Anteil zählt beim Durchfluss, nicht bei der Öffnung). Das Minutenraster
legt die gemessenen Pulse mit denselben beiden Funktionen ab: Was der Planer erwartet und was
das Modell danach aus dem Raster liest, ist dieselbe Rechnung.

Kosten eines Plans = mittlere Kosten je Minute über seinen Zyklus: von jetzt, bis die
Vorhersage nach der Spitze wieder auf das Ziel (das Soll) gefallen ist – dann wäre der
nächste Puls an der Reihe. Je Minute zählt die quadrierte Abweichung vom Ziel (über dem Ziel
doppelt), dazu einmal je Puls die Strafe für die beiden Ventilbewegungen. So lassen sich kurze
Zyklen mit kleinen Pulsen und lange mit großen fair vergleichen. Harte Grenze: Die obere
Grenze der Vorhersage (80. Perzentil, kalibrierte Intervalle) bleibt im Zyklus unter
Soll + 0,3 K (`Vorgaben.grenze_ueber_soll`). Ein Puls kommt nur in Frage, wenn er über seinen eigenen Zyklus besser ist als
„nichts tun“ im selben Zeitraum – ein Puls ohne Wirkung kostet nur die Strafe.

Öffnungskosten (Vorgabe des Nutzers vom 10.12.): Große Öffnungen sollen die Ausnahme sein –
der Heizkreis des Hauses soll einen kühlen Rücklauf sehen. Bis zur freien Öffnung (50 %) kostet
ein Puls nichts extra; darüber steigen die Kosten quadratisch bis 100 %, gezählt je Minute, die
das Ventil offen ist. Dagegen steht die Abweichung vom Ziel: Liegt der Raum weit unter dem
Soll, lohnt sich die große Öffnung trotzdem. Das ist eine Vorliebe, keine Aussage des Modells
(dort hängt der Rücklauf fast nur an der Wärmemenge je Puls).

Der Planer nutzt alle Meldungen des Fühlers, auch aus Zeiten, die für das Training
ausgenommen sind (Kochen, Lüften vermutet, Kalibrier-Fenster): Ein Regler muss auf die
Temperatur reagieren, die wirklich herrscht.

Rechenweg: Der Filter läuft einmal bis jetzt; alle Pläne einer Runde rechnet der übersetzte
Kern in einem Aufruf (`raummodell.vorhersagen_mehrere` mit eigener Stellgröße je Plan). Die
Dauer wird je Beginn und Öffnung per Dreiteilungssuche auf dem 5-s-Raster gefunden, nicht
durch Ausprobieren aller Schritte.

Funklaufzeit: Das Thermostat meldet das Heizen einige Sekunden nach dem Auslösen, das Skript
schließt rund eine Sekunde nach der befohlenen Dauer (`Vorgaben.verzug_auf_s`, `verzug_zu_s`).
Die Fahrzeit des Ventilmotors ist nicht gemessen und bleibt unberücksichtigt.
"""

from __future__ import annotations

import dataclasses
import math
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ..daten.ventil import puls_je_minute
from ..konfig import TZ
from ..modell import raummodell as rm
from ..modell.raumdaten import SIGMA_STUFE, VAR_STUFE, RaumDaten, messungen
from ..modell.schaetzung import Modell


@dataclass(frozen=True)
class Vorgaben:
    # Ziel = Soll (Entscheidung des Nutzers, 09.12.): Soll − 0,1 K läge genau auf einer
    # Stufengrenze des Fühlers, der dann ständig zwischen zwei Stufen wechselte
    ziel_unter_soll: float = 0.0
    # Entscheidung des Nutzers vom 10.12.: 0,3 statt 0,1 K. Mit 0,1 K lag die vorhergesagte
    # Spitze stets 0,15 bis 0,25 K unter dem Soll, die Räume blieben zu kalt.
    grenze_ueber_soll: float = 0.3  # K: die obere Grenze der Vorhersage darf so weit über Soll
    # obere 80-%-Grenze = 80. Perzentil der Vorhersage (Entscheidung des Nutzers, 09.12.),
    # bezogen auf das kalibrierte 95-%-Intervall des Modells: 0,8416 / 1,96
    anteil_oben: float = 0.8416 / 1.96
    # Gewichte der Kosten. Abweichung über dem Ziel zählt doppelt („lieber etwas drunter“).
    gewicht_ueber: float = 2.0
    # Strafe je Puls (zwei Ventilbewegungen) in K²·min. Maßstab: 0,02 entspricht einer
    # Abweichung von 0,05 K über 8 min. Bei einem Verlust von 0,3 K/h ergibt das Haltepulse
    # etwa alle 17 min mit weniger als 0,1 K Schwankung – der ruhige Raum hat Vorrang,
    # sinnlose Kleinstpulse lohnen sich trotzdem nicht.
    strafe_puls: float = 0.02
    # Öffnungskosten (Vorgabe des Nutzers vom 10.12.): bis `oeffnung_frei` nichts, darüber
    # quadratisch bis 100 %; `gewicht_oeffnung` = Kosten in K²·min je Minute bei 100 %.
    # 0,5 nach der Probe vom 10.12.: Mit 0,02 und 0,1 blieb es beim Aufheizen bei 100 %; mit
    # 0,5 lag die größte Öffnung bei 60 bis 90 %, bei gleicher Lage zum Soll (PLAN.md).
    oeffnung_frei: float = 0.5
    gewicht_oeffnung: float = 0.5
    oeffnung_min: float = 0.10
    # Abstand der kleinsten Öffnung zum Totbereich des Ventils (darunter fließt kein Wasser).
    # Entscheidung des Nutzers vom 10.12.: kleine Öffnungen sind in Ordnung – mit 10 bzw. 20
    # Punkten Abstand war der kleinste Puls so groß, dass ihn die obere Grenze verbot.
    abstand: float = 0.05
    abstand_frisch: float = 0.05  # in den ersten Tagen nach einer Kalibrierung
    frisch_stunden: float = 72.0
    oeffnung_schritt: float = 0.05
    dauer_min_s: int = 40  # Mindestdauer (Entscheidung des Nutzers vom 10.12., vorher 60 s)
    dauer_max_s: int = 1800
    dauer_schritt_s: int = 5
    horizont_min: int = 120
    start_max_min: int = 30  # so weit in der Zukunft darf ein geplanter Puls beginnen
    start_schritt_min: int = 5
    # Folgepuls-Sperre, ABGESCHALTET (Entscheidung des Nutzers vom 10.12. abends): So viele
    # Minuten nach dem Ende eines Pulses käme kein neuer, solange der Fühler mindestens das
    # Soll meldet. Sie gliche einen Modellfehler aus (im WZ lagen alle vier Folgepulse über
    # der Vorhersage) und verhinderte genau die Daten, aus denen das Modell die Überlagerung
    # von Pulsen lernen kann. Der Fehler wird im Modell behoben. Einschalten nur mit dem OK
    # des Nutzers, mit Ablaufkriterium und eigener Kennzahl (PLAN.md, Grundsatz zum Regler).
    folge_sperre_min: float = 0.0
    # Versuch „Folgepuls auf warmem Heizkörper“ (PLAN.md), EINGESCHALTET mit 8 K (Entscheidung
    # des Nutzers vom 13.12.; 0 = aus): Gilt der Heizkörper im Modell beim Planen noch als warm
    # (mindestens so viele K über der Luft), plant der Regler in den genannten Räumen an
    # geraden Tagen des Jahres nur mit voller Öffnung und ohne Öffnungskosten („voll“), an
    # ungeraden wie sonst („teil“). Anlass (13.12.): Auf warmem Heizkörper brachten Pulse mit
    # 30 bis 50 % Öffnung das 1,5- bis 1,8-Fache der gerechneten Wirkung und führten über das
    # Soll, die mit 100 % brachten das Gerechnete. Der Versuch trennt die Öffnung von allem
    # anderen, bevor das Ladegesetz des Modells geändert wird. Er widerspricht an den
    # Versuchstagen den Öffnungskosten (kühler Rücklauf). Ablaufkriterium: `versuch_bis`
    # (letzter Tag, Ortszeit), früher bei fünf gewerteten Pulsen je Arm. Kennzahl: Abschnitt
    # „Versuch“ im Bericht der eigenen Pulse.
    versuch_warm_k: float = 8.0
    versuch_raeume: tuple[str, ...] = ("WZ",)
    versuch_bis: str = "2026-12-21"
    # Wie das Minutenraster einen ausgelösten Puls zeigt (gemessen an 54 Pulsen vom 09. und
    # 10.12.): Das Thermostat meldet das Heizen im Median 3,6 s nach dem Auslösen, das Skript
    # schließt rund 1,3 s nach der befohlenen Dauer. Im Raster ist ein Puls deshalb im Median
    # 2,3 s kürzer als befohlen (5 bis 95 %: 1,2 bis 4,1 s).
    verzug_auf_s: float = 3.6
    verzug_zu_s: float = 1.3
    # Befund vom 10.12.: Der gehaltene Fühlerwert (alle 5 min als schwache Messung) und der
    # Rand des Fühlerbands kommen bei Modellen mit Lüften-Baustein (WZ, SZ) gar nicht im
    # Filter an, weil diese Modelle ihre Messungen aus dem Minutenraster bilden. Mit True
    # gelten sie in allen Räumen. Standard aus = Verhalten wie bisher; einschalten nur mit
    # dem OK des Nutzers (ändert die Zustandsschätzung in WZ und SZ).
    gehalten_immer: bool = False
    # Der Regler führt den Puls (Entscheidung des Nutzers vom 20.12., PLAN.md): Solange ein
    # Puls läuft, rechnet der Dienst jede Minute die beste Restdauer neu (`fuehre`) und
    # verschiebt das Ende. Raster der Restdauer; Änderungen unter `fuehren_schritt_s` werden
    # nicht gesendet (kein Hin und Her um wenige Sekunden).
    fuehren: bool = True
    fuehren_raster_s: int = 15
    fuehren_schritt_s: int = 30
    # „Puls ohne Wirkung“: Die Vorhersage vom Pulsbeginn erwartet schon so viel Anstieg, der
    # Fühler hat aber noch keine steigende Meldung geschickt (keine Zufuhr der Hausheizung).
    # Dann schließt der Dienst und plant nach `ohne_wirkung_sperre_min` neu, statt bis zur
    # vorhergesagten Spitze zu warten. Verlängert wird ein Puls nur nach einer steigenden
    # Meldung: Ohne sie ist nicht belegt, dass überhaupt Wärme ankommt.
    ohne_wirkung_k: float = 0.4
    ohne_wirkung_sperre_min: int = 10
    auskuehlschutz: float = 1.5  # K unter Soll: heizen auch in der Nachtpause
    pause_a: float = 0.1  # a(t) darunter: Nachtpause der Hausheizung laut Modell
    rueckblick_stunden: float = 36.0  # so weit zurück läuft der Filter vor dem Planen


KEIN_PULS = "kein Puls schneidet besser ab als Nichtstun (oder die obere Grenze verbietet ihn)"


@dataclass
class Entscheidung:
    art: str  # "puls" oder "warten"
    grund: str
    soll: float
    temperatur: float  # geschätzter Fühlerwert jetzt
    oeffnung: int = 0  # Prozent
    dauer_s: int = 0
    start_min: int = 0  # geplanter Beginn in Minuten (0 = jetzt)
    spitze: float = float("nan")  # vorhergesagte Spitze
    spitze_min: int = 0  # Minuten bis zur Spitze
    oben: float = float("nan")  # höchste obere Grenze im Zyklus
    ohne_puls: float = float("nan")  # höchster Wert der nächsten 90 min ohne weiteres Heizen
    kosten: float = float("nan")  # mittlere Kosten je Minute des besten Plans
    kosten_nichts: float = float("nan")  # dasselbe für „nichts tun“
    rechenzeit_ms: float = float("nan")
    ram_mb: float = float("nan")  # Arbeitsspeicher des Prozesses (nur Linux)
    plaene: int = 0  # Zahl der gerechneten Pläne
    verlauf: list[float] = field(default_factory=list)  # vorhergesagter Fühlerwert je Minute
    kandidaten: list[dict] = field(default_factory=list)  # die besten Pläne
    versuch: str = ""  # Arm des Versuchs auf warmem Heizkörper: "voll", "teil" oder leer

    def als_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["verlauf"] = [round(float(v), 3) for v in self.verlauf]
        return {k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                for k, v in d.items()}


def ram_mb() -> float:
    """Arbeitsspeicher des Prozesses in MB (Linux: VmRSS; sonst NaN)."""
    try:
        for zeile in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if zeile.startswith("VmRSS:"):
                return float(zeile.split()[1]) / 1024.0
    except OSError:
        pass
    return float("nan")


def dauern(v: Vorgaben) -> np.ndarray:
    return np.arange(v.dauer_min_s, v.dauer_max_s + 1, v.dauer_schritt_s)


def puls_minuten(v: Vorgaben, versatz_s: float, start_min: int, dauer_s: float) -> np.ndarray:
    """Öffnungsanteil je Minute für einen Puls, so wie ihn das Minutenraster danach zeigt.
    Das erste Feld gehört zur letzten Minute der Daten; ausgelöst wird `versatz_s` Sekunden
    nach deren Beginn, bei einem später geplanten Puls `start_min` Minuten danach. Das
    Thermostat meldet das Heizen `verzug_auf_s` nach dem Auslösen, geschlossen wird
    `verzug_zu_s` nach der befohlenen Dauer. Gerechnet mit derselben Funktion wie das Raster
    (`daten.ventil.puls_je_minute`)."""
    beginn = versatz_s + 60.0 * start_min + v.verzug_auf_s
    return puls_je_minute(beginn, max(dauer_s + v.verzug_zu_s - v.verzug_auf_s, 0.0))


def mit_puls(d: RaumDaten, s: int, oeffnung: float, dauer_s: float,
             v: Vorgaben | None = None) -> RaumDaten:
    """Kopie von `d` für „was wäre, wenn“: Ab der Minute `s` fährt das Ventil nur einen Puls –
    `oeffnung` (0 … 1) für `dauer_s` Sekunden, ausgelöst zum Beginn der Minute `s` und auf die
    Minuten gelegt wie ein Puls des Reglers (`puls_minuten`, mit Funklaufzeit). Was dort
    tatsächlich gefahren wurde, entfällt; bis zur Minute davor bleibt das Ventil, wie es war.
    Das Minutenraster `df` und die Messungen bleiben unverändert."""
    v = v or Vorgaben()
    u = d.u.copy()
    anteil = d.anteil.copy() if d.anteil is not None else (d.u > 0).astype(float)
    u[s:], anteil[s:] = 0.0, 0.0
    if oeffnung > 0 and dauer_s > 0:
        teil = puls_minuten(v, 0.0, 0, dauer_s)[:len(u) - s]
        u[s:s + len(teil)] = np.where(teil > 0, oeffnung, 0.0)
        anteil[s:s + len(teil)] = teil
    return dataclasses.replace(d, u=u, anteil=anteil)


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


def versuchsarm(raum: str, m: Modell, zustand: np.ndarray, jetzt: pd.Timestamp,
                v: Vorgaben) -> str:
    """Arm des Versuchs „Folgepuls auf warmem Heizkörper“ für diese Entscheidung: "voll" (nur
    volle Öffnung), "teil" (planen wie sonst) oder leer (kein Versuch: ausgeschaltet, anderer
    Raum, abgelaufen, Modell ohne Heizkörper oder Heizkörper nicht warm). `zustand`: Zustand
    des Filters jetzt. Gerade Tage des Jahres sind „voll“, ungerade „teil“ – ohne Gedächtnis,
    damit ein Neustart des Dienstes nichts verschiebt."""
    s = m.struktur
    if v.versuch_warm_k <= 0 or raum not in v.versuch_raeume or "h" not in s.zustaende:
        return ""
    tag = jetzt.tz_convert(TZ)
    if tag.date() > date.fromisoformat(v.versuch_bis):
        return ""
    if float(zustand[s.zustaende.index("h")] - zustand[s.luft]) < v.versuch_warm_k:
        return ""
    return "voll" if tag.day_of_year % 2 == 0 else "teil"


def oeffnungskosten(oeffnung: np.ndarray, dauer_s: np.ndarray, v: Vorgaben) -> np.ndarray:
    """Kosten der Öffnung je Puls in K²·min: bis zur freien Öffnung 0, darüber quadratisch bis
    100 % (dort `gewicht_oeffnung` je Minute), mal die Dauer in Minuten."""
    ueber = np.clip((np.asarray(oeffnung, dtype=float) - v.oeffnung_frei)
                    / max(1.0 - v.oeffnung_frei, 1e-9), 0.0, 1.0)
    return v.gewicht_oeffnung * ueber * ueber * np.asarray(dauer_s, dtype=float) / 60.0


def zyklus_kosten(mu: np.ndarray, oben: np.ndarray, beginn: np.ndarray, ziel: float,
                  grenze: float, v: Vorgaben, mu_nichts: np.ndarray | None = None,
                  zusatz: np.ndarray | float = 0.0) -> tuple[np.ndarray, ...]:
    """Je Plan (Zeile; Spalte k = Minute k + 1 ab jetzt): mittlere Kosten je Minute über den
    Zyklus, Länge des Zyklus (min), Minute und Höhe der Spitze, höchste obere Grenze im
    Zyklus. `beginn`: Spalte, ab der der Puls wirkt. Pläne, deren obere Grenze im Zyklus über
    `grenze` liegt, kosten unendlich – ebenso Pläne, die über ihren Zyklus nicht besser sind
    als „nichts tun“ im selben Zeitraum (`mu_nichts`: Vorhersage ohne Puls). `zusatz`: weitere
    Kosten je Plan in K²·min, einmal je Puls (Öffnungskosten)."""
    n, h = mu.shape
    minute = np.arange(h)[None, :]
    nach_beginn = minute >= beginn[:, None]
    k_spitze = np.where(nach_beginn, mu, -np.inf).argmax(axis=1)
    spitze = mu[np.arange(n), k_spitze]
    # Ende: erste Minute nach der Spitze, in der die Vorhersage wieder am Ziel ist; bleibt
    # die Spitze unter dem Ziel, endet der Zyklus mit ihr (dann ist der nächste Puls dran)
    gefallen = (minute > k_spitze[:, None]) & (mu <= ziel)
    ende = np.where(gefallen.any(axis=1), gefallen.argmax(axis=1), h - 1)
    ende = np.where(spitze <= ziel, k_spitze, ende)
    im_zyklus = minute <= ende[:, None]
    abw = mu - ziel
    je_minute = np.where(abw > 0, v.gewicht_ueber, 1.0) * abw * abw
    kosten = ((je_minute * im_zyklus).sum(axis=1) + v.strafe_puls + zusatz) / (ende + 1)
    hoechste = np.where(im_zyklus & nach_beginn, oben, -np.inf).max(axis=1)
    kosten = np.where(hoechste > grenze, np.inf, kosten)
    if mu_nichts is not None:
        abw0 = mu_nichts[None, :] - ziel
        nichts = ((np.where(abw0 > 0, v.gewicht_ueber, 1.0) * abw0 * abw0) * im_zyklus
                  ).sum(axis=1) / (ende + 1)
        kosten = np.where(kosten >= nichts, np.inf, kosten)
    return kosten, ende + 1, k_spitze + 1, spitze, hoechste


def mit_regel_messungen(d: RaumDaten, jetzt: int | None = None, gehalten: bool = True,
                        fest: bool = False) -> RaumDaten:
    """Die Messungen, mit denen der Regler den Zustand schätzt: alle Meldungen des Fühlers
    (nicht nur die des Trainings). In der letzten Stunde vor `jetzt` (Index, Standard: letzte
    Minute) zählt der gehaltene Wert alle 5 min als schwache Messung: Ohne neue Meldung liegt
    der Raum weniger als eine Stufe neben der letzten – der Filter soll davon nicht
    wegdriften. `gehalten=False` lässt diese Messungen weg (Gegenprobe im Labor).

    ACHTUNG: Ein Modell mit Lüften-Baustein (`k_fenster`, heute WZ und SZ) bildet seine
    Messungen selbst aus dem Minutenraster – der gehaltene Wert kommt dort nur an, wenn
    `fest` gesetzt ist (`RaumDaten.messung_fest`). Im Regler steuert das die Vorgabe
    `gehalten_immer` (Standard aus: Verhalten wie bisher)."""
    alle = np.ones(len(d.u), dtype=bool)
    y, sigma, richtung = messungen(pd.Series(d.fuehler), pd.Series(alle), mit_richtung=True)
    n = len(y) if jetzt is None else jetzt + 1
    if gehalten:
        wert = pd.Series(d.fuehler).ffill().to_numpy()
        for i in range(max(n - 60, 0), n, 5):
            if np.isnan(y[i]) and np.isfinite(wert[i]):
                y[i], sigma[i], richtung[i] = wert[i], SIGMA_STUFE, 0.0
    return dataclasses.replace(d, y=y, sigma=sigma, richtung=richtung, fit_ok=alle,
                               messung_fest=fest)


class Rechnung:
    """Was eine Runde des Planers gemeinsam hat: der Filter bis jetzt (mit den Messungen des
    Reglers) und die Vorhersage für beliebige Pulse ab dort. `plane` sucht damit den besten
    Puls, `beurteile` prüft damit einen vorgegebenen – mit denselben Zahlen."""

    def __init__(self, d: RaumDaten, m: Modell, c: dict[str, list[float]], soll: float,
                 v: Vorgaben, versatz_s: float) -> None:
        self.m, self.v, self.soll, self.versatz_s = m, v, soll, versatz_s
        ende = d.index[-1]
        # auf allen Daten: Kalibrierungen der letzten Tage
        self.u_min, self.u0 = untergrenze(d, m, v)
        d = d.ausschnitt(ende - pd.Timedelta(hours=v.rueckblick_stunden),
                         ende + pd.Timedelta(minutes=1))
        self.d = d = mit_regel_messungen(d, fest=v.gehalten_immer)
        self.s = s = len(d.u) - 1
        self.h = h = v.horizont_min
        ext = d.verlaengere(h + 2)
        if len(d.df) == len(d.u):
            # das Minutenraster mit verlängern (leere Zeilen): Das Modell liest daraus Fenster
            # und Messungen der Vergangenheit; ohne passendes Raster fiele das Lüften-Modell weg
            ext = dataclasses.replace(ext, df=d.df.reindex(ext.index))
        self.hor = np.arange(1, h + 1, dtype=np.int64)
        self.faktor = np.interp(self.hor, [30, 60], c["Änderung"][:2])
        self.ia = ia = m.struktur.mess
        self.ziel, self.grenze = soll - v.ziel_unter_soll, soll + v.grenze_ueber_soll

        keine = np.zeros(len(ext.u), dtype=bool)
        (_ll, _n, xs, ps, _i, _sv), a_arr = m.lauf(ext, keine, True)
        # Die Schätzung darf der letzten Meldung nicht widersprechen: Wäre der Raum mehr als
        # eine Stufe davon entfernt, hätte der Fühler es gemeldet. Liegt sie außerhalb, zählt
        # der Rand dieses Bandes als Messung von jetzt, und der Filter läuft damit noch einmal.
        gemeldet = d.fuehler[np.isfinite(d.fuehler)]
        self.letzte = letzte = float(gemeldet[-1]) if len(gemeldet) else float("nan")
        if math.isfinite(letzte) and abs(float(xs[s, ia]) - letzte) > 0.2:
            y2, sigma2 = ext.y.copy(), ext.sigma.copy()
            y2[s], sigma2[s] = float(np.clip(xs[s, ia], letzte - 0.2, letzte + 0.2)), 0.03
            ext = dataclasses.replace(ext, y=y2, sigma=sigma2,
                                      fit_ok=np.ones(len(ext.u), dtype=bool),
                                      messung_fest=v.gehalten_immer)
            (_ll, _n, xs, ps, _i, _sv), a_arr = m.lauf(ext, keine, True)
        self.ext, self.xs, self.ps, self.a_arr = ext, xs, ps, a_arr
        self.temperatur = float(xs[s, ia])  # geschätzter Fühlerwert in der letzten Minute
        self.arm = versuchsarm(d.kuerzel, m, xs[s], ende, v)

        # wirksame Öffnung der Vergangenheit (wirkt über die Totzeit noch nach), danach 0
        tz = m.werte["totzeit"] if "totzeit" in m.struktur.parameter else 0.0
        self.k_tz, self.f_tz = math.floor(tz), tz - math.floor(tz)
        # Feld `vor` gehört zur letzten Minute der Daten (dort beginnt die Vorhersage), die
        # Felder davor zu den Minuten davor: Was dort offen war, wirkt über die Totzeit nach
        self.vor = vor = self.k_tz + 2
        self.wirksam0 = np.zeros(vor + h)
        alt = np.asarray(m.u_wirksam(d), dtype=float)[-(vor + 1):]
        self.wirksam0[vor + 1 - len(alt):vor + 1] = alt
        self.spalten = vor + np.arange(h)
        # Minuten bis zum Auslösen eines Pulses „jetzt“ (ganze Minuten: so viele Spalten später)
        self.spalte_jetzt = int((versatz_s + v.verzug_auf_s) // 60)
        self._anteile: dict[tuple[int, int], np.ndarray] = {}
        self.a0, self.a1, self.b = m.kern()
        self.q = rm.rauschen(m.struktur, m.werte)
        self.feste = (m.a_steig(ext, a_arr), m.t_aussen(ext), ext.sonne, ext.nachbarn())
        self.gerechnet = 0

    @property
    def auskuehlen(self) -> bool:
        return self.temperatur <= self.soll - self.v.auskuehlschutz

    @property
    def nachtpause(self) -> bool:
        return float(self.a_arr[self.s]) < self.v.pause_a

    def befehle(self, wirksam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vorhersage (Mittel, Varianz) je Zeile aus wirksamen Öffnungen; Spalte `vor` gehört
        zur letzten Minute der Daten."""
        m, f_tz, k_tz, spalten = self.m, self.f_tz, self.k_tz, self.spalten
        verzoegert = ((1 - f_tz) * wirksam[:, spalten - k_tz]
                      + f_tz * wirksam[:, spalten - k_tz - 1])
        gamma = m.werte["gamma"]
        a_zukunft = self.a_arr[self.s:self.s + self.h]
        stell = np.where(verzoegert > 0, verzoegert ** gamma * a_zukunft[None, :], 0.0)
        mu, var = rm.vorhersagen_mehrere(
            self.a0, self.a1, self.b, self.ia, gamma, self.ext.u, self.a_arr, *self.feste,
            np.full(len(wirksam), self.s, dtype=np.int64), self.xs, self.ps, self.q, self.hor,
            True, np.ascontiguousarray(stell), m.hk_exp)
        self.gerechnet += len(wirksam)
        return mu, var

    def halb95(self, var: np.ndarray) -> np.ndarray:
        """Halbe Breite des kalibrierten 95-%-Intervalls (Faktoren für „mit Änderung“)."""
        return self.faktor[None, :] * np.sqrt(var + VAR_STUFE)

    def rechne(self, beginn: np.ndarray, oeffnung: np.ndarray, dauer: np.ndarray):
        """Vorhersage (Mittel, obere Grenze) je Plan; Öffnung 0 = nichts tun."""
        v, vor, h = self.v, self.vor, self.h
        wirksam = np.tile(self.wirksam0, (len(beginn), 1))
        for j in range(len(beginn)):
            if oeffnung[j] > 0:
                schluessel = (int(beginn[j]), int(dauer[j]))
                if schluessel not in self._anteile:
                    self._anteile[schluessel] = puls_minuten(v, self.versatz_s, *schluessel)
                # angebrochene Minuten rechnet das Modell um – wie bei den Pulsen des Rasters
                teil = self.m.wirksam(float(oeffnung[j]), self.u0,
                                      self._anteile[schluessel])[:h]
                wirksam[j, vor:vor + len(teil)] = np.maximum(wirksam[j, vor:vor + len(teil)],
                                                             teil)
        mu, var = self.befehle(wirksam)
        return mu, mu + v.anteil_oben * self.faktor[None, :] * np.sqrt(var + VAR_STUFE)

    def nichts(self) -> np.ndarray:
        """Vorhersage ohne weiteres Heizen (eine Zeile)."""
        return self.rechne(np.zeros(1), np.zeros(1), np.zeros(1))[0]

    def mit_befehlen(self, wirksam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(Mittel, halbe Breite 95 %) je Minute, wenn ab der Minute nach der letzten Datenminute
        diese wirksamen Öffnungen gelten (danach nichts mehr) – für bekannte Befehle: die
        tatsächlich gefahrenen im Rückblick oder den Rest eines laufenden Pulses."""
        w = self.wirksam0.copy()
        teil = np.asarray(wirksam, dtype=float)[:self.h - 1]
        w[self.vor + 1:self.vor + 1 + len(teil)] = teil
        mu, var = self.befehle(w[None, :])
        return mu[0], self.halb95(var)[0]

    def sperrgrund(self, seit_puls_min: float | None = None) -> str:
        """Warum jetzt gar kein Puls in Frage kommt (leer: Pulse sind möglich)."""
        v, soll, letzte = self.v, self.soll, self.letzte
        if not math.isfinite(soll) or not math.isfinite(self.temperatur):
            return "kein Soll oder kein Zustand"
        if self.m.fenster(self.d)[-1] or self.d.lueften_erkannt()[0][-1]:
            return "Fenster offen oder Lüften erkannt"
        if self.d.u[-1] > 0:
            return "Ventil ist offen"
        if math.isfinite(letzte) and letzte >= soll + 0.2 - 1e-6:
            return "Fühler meldet über Soll"
        if (seit_puls_min is not None and seit_puls_min < v.folge_sperre_min
                and math.isfinite(letzte) and letzte >= soll - 1e-6):
            return "Folgepuls gesperrt: Fühler am Soll"
        if self.nachtpause and not self.auskuehlen:
            return "Nachtpause der Hausheizung laut Modell"
        return ""

    def bewerte(self, beginn: np.ndarray, oeffnung: np.ndarray, dauer: np.ndarray,
                mu_nichts: np.ndarray) -> tuple[np.ndarray, ...]:
        """(Vorhersage, Kosten, Zyklus, Minute und Höhe der Spitze, höchste obere Grenze) je
        Plan, siehe `zyklus_kosten`."""
        mu, oben = self.rechne(beginn, oeffnung, dauer)
        # im Arm „voll“ ohne Öffnungskosten: Sie hingen dort nur an der Dauer und zögen den
        # Puls kürzer, als es die Temperatur verlangt
        zusatz = 0.0 if self.arm == "voll" else oeffnungskosten(oeffnung, dauer, self.v)
        return (mu, *zyklus_kosten(mu, oben, beginn + self.spalte_jetzt, self.ziel, self.grenze,
                                   self.v, mu_nichts, zusatz))

    def suche(self, mu_nichts: np.ndarray) -> Suche:
        """Bester Puls über alle Paare (Beginn, Öffnung); je Paar die Dauer per
        Dreiteilungssuche auf dem 5-s-Raster."""
        v = self.v
        oeffnungen = np.arange(self.u_min, 1.0 + 1e-9, v.oeffnung_schritt).round(4)
        if self.arm == "voll":  # Versuch: nur die volle Öffnung, die Dauer wie sonst
            oeffnungen = np.array([1.0])
        beginne = np.arange(0, v.start_max_min + 1, v.start_schritt_min)
        p_beginn = np.repeat(beginne, len(oeffnungen))
        p_oeffnung = np.tile(oeffnungen, len(beginne))
        alle_dauern = dauern(v)
        n = len(p_beginn)

        def bewerte(nr: np.ndarray):
            return self.bewerte(p_beginn, p_oeffnung, alle_dauern[nr], mu_nichts)

        lo, hi = np.zeros(n, dtype=np.int64), np.full(n, len(alle_dauern) - 1, dtype=np.int64)
        while int((hi - lo).max()) > 2:
            drittel = (hi - lo) // 3
            m1, m2 = lo + drittel, hi - drittel
            k1, k2 = bewerte(m1)[1], bewerte(m2)[1]
            # unendliche Kosten (obere Grenze verletzt) liegen bei den langen Dauern
            links = (k1 <= k2) | ~np.isfinite(k2)
            hi = np.where(links, m2 - 1, hi)
            lo = np.where(links, lo, m1 + 1)
            hi = np.maximum(hi, lo)
        beste_nr, beste_kosten = lo.copy(), np.full(n, np.inf)
        for versatz in range(3):
            nr = np.minimum(lo + versatz, hi)
            kosten = bewerte(nr)[1]
            besser = kosten < beste_kosten
            beste_nr, beste_kosten = np.where(besser, nr, beste_nr), np.where(besser, kosten,
                                                                             beste_kosten)
        return Suche(p_beginn, p_oeffnung, alle_dauern[beste_nr], *bewerte(beste_nr))


@dataclass
class Suche:
    """Ergebnis von `Rechnung.suche`: je Paar (Beginn, Öffnung) der Puls mit der besten Dauer."""

    beginn: np.ndarray
    oeffnung: np.ndarray
    dauer: np.ndarray
    mu: np.ndarray
    kosten: np.ndarray
    zyklus: np.ndarray
    k_spitze: np.ndarray
    spitze: np.ndarray
    hoechste: np.ndarray

    def beste(self, anzahl: int = 5) -> list[int]:
        return [int(i) for i in np.argsort(self.kosten)[:anzahl] if np.isfinite(self.kosten[i])]

    def als_dict(self, i: int) -> dict:
        return {"start_min": int(self.beginn[i]), "oeffnung": round(100 * float(self.oeffnung[i])),
                "dauer_s": int(self.dauer[i]), "kosten": float(self.kosten[i]),
                "spitze": round(float(self.spitze[i]), 3), "zyklus_min": int(self.zyklus[i])}


def plane(d: RaumDaten, m: Modell, c: dict[str, list[float]], soll: float,
          v: Vorgaben | None = None, seit_puls_min: float | None = None,
          versatz_s: float = 60.0) -> Entscheidung:
    """Entscheidung für jetzt: Puls oder warten, mit Begründung.
    `seit_puls_min`: Minuten seit dem Ende des letzten Pulses (für die Folgepuls-Sperre);
    ohne Angabe aus dem Minutenraster. `versatz_s`: so viele Sekunden nach dem Beginn der
    letzten Minute von `d` würde ein Puls jetzt ausgelöst (Standard: mit der nächsten vollen
    Minute)."""
    t0 = time.perf_counter()
    v = v or Vorgaben()
    if seit_puls_min is None and v.folge_sperre_min > 0:
        offen = np.flatnonzero(d.u > 0)
        seit_puls_min = float(len(d.u) - 1 - offen[-1]) if len(offen) else None
    r = Rechnung(d, m, c, soll, v, versatz_s)

    def fertig(e: Entscheidung) -> Entscheidung:
        e.rechenzeit_ms = 1000.0 * (time.perf_counter() - t0)
        e.ram_mb, e.plaene = ram_mb(), r.gerechnet
        return e

    mu0 = r.nichts()
    ohne = float(np.nanmax(mu0[0, :90]))
    # „nichts tun“ über die Zeit, in der ein Puls noch beginnen könnte
    abw0 = mu0[0, :v.start_max_min + 1] - r.ziel
    kosten_nichts = float((np.where(abw0 > 0, v.gewicht_ueber, 1.0) * abw0 * abw0).mean())
    erg = Entscheidung("warten", "", soll, r.temperatur, ohne_puls=ohne,
                       kosten_nichts=kosten_nichts, verlauf=[float(x) for x in mu0[0, :90]],
                       versuch=r.arm)
    erg.grund = r.sperrgrund(seit_puls_min)
    if erg.grund:
        return fertig(erg)

    such = r.suche(mu0[0])
    reihenfolge = such.beste()
    erg.kandidaten = [such.als_dict(i) for i in reihenfolge]
    if not erg.kandidaten:
        erg.grund = KEIN_PULS
        return fertig(erg)
    i = reihenfolge[0]
    erg.kosten = float(such.kosten[i])
    oeffnung, dauer = round(100 * float(such.oeffnung[i])), int(such.dauer[i])
    if such.beginn[i] > 0:
        erg.grund = f"Puls in {int(such.beginn[i])} min geplant ({oeffnung} % für {dauer} s)"
        erg.start_min = int(such.beginn[i])
        return fertig(erg)
    return fertig(Entscheidung(
        "puls", ("Auskühlschutz" if r.auskuehlen and r.nachtpause else "kleinste Kosten"), soll,
        r.temperatur, oeffnung, dauer, 0, float(such.spitze[i]), int(such.k_spitze[i]),
        float(such.hoechste[i]), ohne, float(such.kosten[i]), kosten_nichts,
        verlauf=[float(x) for x in such.mu[i, :max(int(such.zyklus[i]) + 15, 60)]],
        kandidaten=erg.kandidaten, versuch=r.arm))


@dataclass
class Urteil:
    """Würde der Planer diesen Puls jetzt senden, und warum (nicht)? (`beurteile`)"""

    senden: bool
    regel: str  # gesperrt, oeffnung, dauer, versuch, grenze, nutzen, besser oder passt
    grund: str  # Text des Reglers, wenn etwas sperrt; sonst leer
    soll: float
    temperatur: float  # geschätzter Fühlerwert beim Auslösen
    spitze: float
    spitze_min: int
    oben: float  # höchste obere Grenze (80 %) im Zyklus
    grenze: float  # so hoch darf sie liegen
    zyklus_min: int
    kosten: float  # mittlere Kosten je Minute (unendlich: verboten oder ohne Nutzen)
    kleinste_oeffnung: int  # Prozent
    totbereich: float  # Prozent
    planer: dict | None  # der Puls, den der Planer nähme (start_min, oeffnung, dauer_s …)
    mit: np.ndarray  # Vorhersage mit dem Puls je Minute ab der letzten Datenminute
    ohne: np.ndarray  # dasselbe ohne weiteres Heizen
    halb95: np.ndarray  # halbe Breite des 95-%-Intervalls


def beurteile(d: RaumDaten, m: Modell, c: dict[str, list[float]], soll: float,
              oeffnung: float, dauer_s: float, v: Vorgaben | None = None,
              versatz_s: float = 60.0, warten: str = "") -> Urteil:
    """Einen vorgegebenen Puls (`oeffnung` 0 … 1, `dauer_s` Sekunden) mit den Regeln des
    Planers prüfen: dieselbe Rechnung, Grenze, Kosten und Suche wie in `plane`. `warten`:
    Grund des Dienstes, gerade gar nicht zu planen (Puls läuft, Spitze noch nicht erreicht).
    Gesendet würde der Puls nur, wenn der Planer jetzt keinen günstigeren fände; trifft er den
    besten auf das Raster des Planers genau, ist es derselbe Puls."""
    v = v or Vorgaben()
    r = Rechnung(d, m, c, soll, v, versatz_s)
    mu0 = r.nichts()[0]
    eins = lambda x: np.array([x], dtype=float)
    mu, kosten, zyklus, k_spitze, spitze, hoechste = r.bewerte(
        np.zeros(1, dtype=np.int64), eins(oeffnung), eins(dauer_s), mu0)
    # nur die Streuung fehlt noch: obere Grenze − Mittel ist der feste Anteil davon
    _mu, oben = r.rechne(np.zeros(1), eins(oeffnung), eins(dauer_s))
    halb = (oben[0] - mu[0]) / v.anteil_oben
    grund = warten or r.sperrgrund()
    planer = None
    if not grund:
        such = r.suche(mu0)
        if reihenfolge := such.beste(1):
            planer = such.als_dict(reihenfolge[0])
    derselbe = planer is not None and planer["start_min"] == 0 and (
        abs(100 * oeffnung - planer["oeffnung"]) < 50 * v.oeffnung_schritt
        and abs(dauer_s - planer["dauer_s"]) <= v.dauer_schritt_s / 2)
    if grund:
        regel = "gesperrt"
    elif oeffnung < r.u_min - 1e-9 or oeffnung > 1.0 + 1e-9:
        regel = "oeffnung"
    elif not v.dauer_min_s <= dauer_s <= v.dauer_max_s:
        regel = "dauer"
    elif r.arm == "voll" and oeffnung < 1.0 - 1e-9:
        regel = "versuch"
    elif float(hoechste[0]) > r.grenze:
        regel = "grenze"
    elif not np.isfinite(kosten[0]):
        regel = "nutzen"
    elif planer is not None and not derselbe and planer["kosten"] < float(kosten[0]):
        regel = "besser"
    else:
        regel = "passt"
    return Urteil(regel == "passt", regel, grund, soll, r.temperatur, float(spitze[0]),
                  int(k_spitze[0]), float(hoechste[0]), r.grenze, int(zyklus[0]),
                  float(kosten[0]), round(100 * r.u_min), 100.0 * r.u0, planer, mu[0], mu0, halb)


@dataclass
class Fuehrung:
    """Beste Restdauer eines laufenden Pulses (`fuehre`)."""

    rest_s: int  # so lange bleibt das Ventil ab jetzt am besten noch offen
    spitze: float  # vorhergesagte Spitze damit
    spitze_min: int  # Minuten bis dahin
    oben: float  # höchste obere Grenze (80 %) im Zyklus
    temperatur: float  # geschätzter Fühlerwert jetzt
    spitze_sofort: float  # Spitze, wenn das Ventil jetzt schließt
    # mittlere Kosten je Minute; unendlich: auch sofortiges Schließen verletzt die obere Grenze
    kosten: float


def offen_ab_jetzt(v: Vorgaben, versatz_s: float, offen_seit_s: float, rest_s: float) -> np.ndarray:
    """Öffnungsanteil je Minute für einen laufenden Puls, der noch `rest_s` Sekunden offen
    bleibt. Das erste Feld gehört zur letzten Minute der Daten; „jetzt“ liegt `versatz_s`
    Sekunden nach deren Beginn, geöffnet wurde vor `offen_seit_s` Sekunden. Seit dem Öffnen
    gilt das Ventil als durchgehend offen – auch für Minuten, die das Raster noch nicht kennt."""
    beginn = max(versatz_s - offen_seit_s, 0.0)
    ende = max(versatz_s + rest_s + v.verzug_zu_s, beginn)
    return puls_je_minute(beginn, ende - beginn)


def fuehre(d: RaumDaten, m: Modell, c: dict[str, list[float]], soll: float, oeffnung: float,
           offen_seit_s: float, v: Vorgaben | None = None, versatz_s: float = 60.0,
           max_rest_s: float | None = None) -> Fuehrung:
    """Einen laufenden Puls nachstellen: Welche Restdauer ist jetzt die beste? `d` reicht bis
    zur laufenden Minute und enthält die Meldungen des Fühlers seit dem Öffnen; `oeffnung`
    (0 … 1) ist die Öffnung des Pulses, `offen_seit_s` die Zeit seit dem Öffnen. Verglichen
    werden Restdauern von 0 („jetzt schließen“) bis `max_rest_s` im Raster
    `Vorgaben.fuehren_raster_s`, mit derselben Rechnung, denselben Kosten und derselben oberen
    Grenze wie beim Planen (`Rechnung`, `zyklus_kosten`). Verletzt auch das sofortige
    Schließen die Grenze, ist die Restdauer 0."""
    v = v or Vorgaben()
    r = Rechnung(d, m, c, soll, v, versatz_s)
    hoechstens = v.dauer_max_s - offen_seit_s if max_rest_s is None else max_rest_s
    rest = np.arange(0.0, max(hoechstens, 0.0) + 1e-9, v.fuehren_raster_s)
    wirksam = np.tile(r.wirksam0, (len(rest), 1))
    for i, s in enumerate(rest):
        teil = m.wirksam(float(oeffnung), r.u0,
                         offen_ab_jetzt(v, versatz_s, offen_seit_s, float(s)))[:r.h]
        wirksam[i, r.vor:r.vor + len(teil)] = teil
    mu, var = r.befehle(wirksam)
    oben = mu + v.anteil_oben * r.halb95(var)
    zusatz = 0.0 if r.arm == "voll" else oeffnungskosten(np.full(len(rest), oeffnung), rest, v)
    kosten, _zyklus, k_spitze, spitze, hoechste = zyklus_kosten(
        mu, oben, np.zeros(len(rest), dtype=np.int64), r.ziel, r.grenze, v, None, zusatz)
    i = int(np.argmin(kosten)) if np.isfinite(kosten).any() else 0
    return Fuehrung(int(rest[i]), float(spitze[i]), int(k_spitze[i]), float(hoechste[i]),
                    r.temperatur, float(spitze[0]), float(kosten[i]))

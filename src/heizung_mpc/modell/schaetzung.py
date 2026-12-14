"""Raummodelle schätzen (Maximum-Likelihood über Kalman-Innovationen) und schrittweise
auswählen (Likelihood-Quotienten-Test, kurz LR-Test: lohnt ein zusätzlicher Speicher oder
Pfad, gemessen an der Verbesserung von log L?).

- `Modell`: Struktur + Parameterwerte, mit Filterlauf, Likelihood und Vorhersage.
- `Parametrisierung`: die freien Parameter auf [0, 1] normiert, für alle Optimierer.
- `schaetze`: ML-Fit einer Struktur; `vorwaertsauswahl`: L → LH → LHW → LHW+.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2

from ..jsonwerte import zahl
from . import kern, parallel
from . import raummodell as rm
from .parallel import abbilden, vorwaerts_gradient
from .raumdaten import TRAIN, VORLAUF, Arbeitsspeicher, RaumDaten, Zeitraum

FTOL = 1e-7  # relative Abbruchschwelle; Unterschiede < 0,01 in log L sind bedeutungslos
SIGNIFIKANZ = 0.05
REIHENFOLGE = ("L", "LH", "LHW", "LHW+")  # Vorwärtsauswahl; LHWr nur zum Vergleich
HORIZONTE = np.array([30, 60], dtype=np.int64)  # Horizonte des Nachtrainings (Minuten)
# Horizonte der Bewertung: 120 min zusätzlich als Prüfung der langsamen Physik (Wände,
# Verluste, Steigleitung). Trainiert wird weiter auf 30/60 min.
HORIZONTE_TEST = np.array([30, 60, 120], dtype=np.int64)


# ---------------------------------------------------------------- Modell auswerten


@dataclass
class Modell:
    """Struktur + Parameterwerte, mit bequemen Aufrufen des numba-Kerns.

    Eine Schätzung wertet viele Modelle nacheinander auf demselben `RaumDaten` aus. Was sich
    von Auswertung zu Auswertung nicht ändert, bleibt deshalb am Datensatz liegen
    (`d.speicher`) und wird wiederverwendet: a(t), die verzögerte Ventilöffnung, die
    Stellgröße, die Stützstellen der Diskretisierung und die Arbeitsfelder. Das ändert keine
    Zahl. Die Felder, die `a_verlauf`, `u`, `y` zurückgeben, darf der Aufrufer nicht verändern.
    """

    struktur: rm.Struktur
    werte: dict[str, float]

    def kern(self):
        return rm.matrizen(self.struktur, self.werte)

    @property
    def hk_exp(self) -> float:
        """Exponent der Wärmeabgabe des Heizkörpers (1 = linear; fester Wert, nicht geschätzt)."""
        return float(self.werte.get("hk_exp", 1.0))

    def _a_basis_schluessel(self) -> tuple:
        w = self.werte
        return (w["p_start"], w["p_ende"], w["tau_ab"], w["tau_an"], *rm._tagesgang(w))

    def _a_schluessel(self) -> tuple:
        """Woran a(t) für das Ventil hängt (auch Schlüssel der Stellgröße am Datensatz)."""
        w = self.werte
        return (*self._a_basis_schluessel(), w.get("a_schub"), w.get("tau_schub"),
                *(w.get(n) for n in rm.MORGEN))

    def _a_ohne_schub(self, d: RaumDaten) -> np.ndarray:
        return d.speicher.zuletzt("a", self._a_basis_schluessel(),
                                  lambda: rm.hausheizung(d.minute_tag, self.werte))

    def morgen_schub(self) -> bool:
        """Hat das Modell einen Morgen-Schub (`a_schub`) oder eine Morgen-Form (`a_mo1` …)
        der Hausheizung?"""
        return "a_schub" in self.werte or rm.MORGEN[0] in self.werte

    def a_verlauf(self, d: RaumDaten) -> np.ndarray:
        """a(t) der Hausheizung je Minute, wie sie über das Ventil wirkt (in den Raum-Fits
        sind ihre Parameter fest: dann wird der Verlauf nur einmal gerechnet). Mit Morgen-Schub
        (`a_schub`, `tau_schub`) nach dem Ende der Nachtpause erhöht (`rm.morgen_schub`)."""
        a = self._a_ohne_schub(d)
        if not self.morgen_schub():
            return a
        w = self.werte
        return d.speicher.zuletzt(
            "a_schub", self._a_schluessel(),
            lambda: a * rm.morgen_faktor(d.minute_tag, w))

    def a_steig(self, d: RaumDaten, a_arr: np.ndarray) -> np.ndarray:
        """Verlauf des Eingangs ∝ a(t) auf die Raumluft (Steigleitung, Nachbarwärme). Hat das
        Modell ein Störprofil, kommt dessen Zusatzwärme über denselben Eingang dazu: Der
        Eingang wirkt mit `k_steig + k_nw` K/min, das Profil wird durch diesen Faktor geteilt
        und kommt so unverändert in K/min bei der Luft an. Der Morgen-Schub gilt nur für den
        Weg über das Ventil: Dieser Eingang rechnet mit a(t) ohne Schub."""
        if self.morgen_schub():
            a_arr = self._a_ohne_schub(d)
        a_st = rm.steigleitung(d.minute_tag, self.werte, a_arr)
        if not rm.hat_stoerprofil(self.werte):
            return a_st
        faktor = self.werte["k_steig"] + self.werte.get("k_nw", 0.0)
        if faktor < rm.STOERPROFIL_FAKTOR_MIN:
            return a_st  # Raum ohne diesen Eingang: Das Profil lässt sich nicht einspeisen
        zusatz = rm.stoerprofil_verlauf(d.minute_tag, np.asarray(d.index.day_of_week >= 5),
                                        self.werte)
        return a_st + zusatz / faktor

    def y(self, d: RaumDaten) -> np.ndarray:
        """Messwerte; bei geschätztem Versatz liegt die echte Temperatur bei einer
        steigenden Meldung um den Versatz darunter, bei einer fallenden darüber."""
        y0, _sigma, richtung = self._messung(d)
        dv = self.werte.get("fuehler_versatz", 0.0)
        if dv == 0.0 or richtung is None:
            return y0
        return d.speicher.zuletzt("y", (dv, *self._mess_schluessel()),
                                  lambda: y0 - richtung * dv)

    def _erkannt(self) -> bool:
        """Lüften nur aus dem eigenen Fühler erkannt (`lueften_erkannt` = 1 in den Werten)
        statt über den Fensterkontakt."""
        return self.werte.get("lueften_erkannt", 0.0) > 0.5

    def _zustandsabhaengig(self) -> bool:
        """Lüften folgt dem Zustand (`lueften_zustand` = 1): Bei offenem Fensterkontakt gilt
        ein zweiter Satz Matrizen (`rm.matrizen_offen`) statt eines Eingangs aus der
        Temperatur beim Öffnen."""
        return "k_fenster" in self.werte and self.werte.get("lueften_zustand", 0.0) > 0.5

    def _lang(self) -> bool:
        """Lüften mit dem verlängerten gemeinsamen Eingang (`lueften_lang` = 1 in den Werten,
        für Räume ohne eigenen Fensterkontakt): offen ab „alle Fenster offen“, bis der Kontakt
        des Bezugsraums wieder zu ist; sonst der Eingang, wie er im Raster steht."""
        return self.werte.get("lueften_lang", 0.0) > 0.5

    def fenster(self, d: RaumDaten) -> np.ndarray:
        """Minuten, in denen für dieses Modell das Fenster offen ist: der Fensterkontakt des
        Rasters oder – mit `lueften_lang` – der verlängerte gemeinsame Eingang."""
        return d.fenster_lang() if self._lang() else d.fenster_offen()

    def _q_fenster(self) -> float:
        """Unsicherer Luftverlust beim Lüften (`q_fenster` in K/√min, fester Wert; 0 = aus):
        In den Minuten mit offenem Fenster kommt dieses Rauschen zum Prozessrauschen der Luft
        dazu. Wie stark ein Lüften kühlt, weiß das Modell nicht (Durchzug, Wind, wie lange
        genau dieses Fenster offen war). Fällt der Fühler stärker oder schwächer als erwartet,
        schreibt der Filter das damit der Luft zu und nicht der Wand – die Wand-Schätzung
        bleibt warm, und das Modell erwartet danach die Erholung von selbst."""
        return max(float(self.werte.get("q_fenster", 0.0)), 0.0)

    def _mess_schluessel(self) -> tuple[bool, bool, bool]:
        """Welche zusätzlichen Minuten als Messung zählen: Wer das Lüften (`k_fenster`) oder
        den Kalibrier-Stoß (`kal_dauer`) selbst abbildet, nutzt auch die Minuten, die sonst
        nur deshalb ausgeschlossen sind; wer das Lüften nur aus dem Fühler erkennt, alle
        Minuten mit Lüften."""
        fenster = "k_fenster" in self.werte
        return fenster, "kal_dauer" in self.werte, fenster and self._erkannt()

    def _messung(self, d: RaumDaten):
        return d.messung(*self._mess_schluessel())

    def sigma(self, d: RaumDaten) -> np.ndarray:
        return self._messung(d)[1]

    def _fremd_schluessel(self) -> tuple:
        return tuple(self.werte.get(n) for n in (*rm.FREMD, *rm.FREMD_WE))

    def fremdwaerme(self, d: RaumDaten) -> np.ndarray | None:
        """Tagesprofil der Fremdwärme auf die Raumluft in K/min je Minute; None, wenn das
        Modell keines hat."""
        if not rm.hat_fremdwaerme(self.werte):
            return None
        return d.speicher.zuletzt(
            "fremd", self._fremd_schluessel(),
            lambda: rm.fremdwaerme_verlauf(d.minute_tag, np.asarray(d.index.day_of_week >= 5),
                                           self.werte))

    def t_aussen(self, d: RaumDaten) -> np.ndarray:
        """Außentemperatur als Eingang; beim Lüften (`k_fenster`) um so viel abgesenkt, dass
        der direkte Verlust der Luft um k_fenster·(Raum beim Öffnen − außen) steigt. Das
        Tagesprofil der Fremdwärme kommt über denselben Eingang zur Luft: Er wirkt mit
        1/τ_la, das Profil wird mit τ_la malgenommen und kommt so unverändert in K/min an."""
        kf = self.werte.get("k_fenster", 0.0)
        fremd = self.fremdwaerme(d)
        lueften = bool(kf) and not self._zustandsabhaengig()
        if fremd is None and not lueften:
            return d.t_aussen
        tau_la = self.werte["tau_la"]
        erkannt, lang = self._erkannt(), self._lang()
        if fremd is None:
            return d.speicher.zuletzt(
                "t_aussen", (kf, tau_la, erkannt, lang),
                lambda: d.t_aussen - kf * tau_la * d.fenster_antrieb(erkannt, lang))
        return d.speicher.zuletzt(
            "t_aussen_fremd",
            (kf if lueften else 0.0, tau_la, erkannt, lang, self._fremd_schluessel()),
            lambda: (d.t_aussen + tau_la * fremd
                     - (kf * tau_la * d.fenster_antrieb(erkannt, lang) if lueften else 0.0)))

    def t_aussen_offen(self, d: RaumDaten, b_offen: np.ndarray) -> np.ndarray:
        """Wie `t_aussen` für die Minuten mit offenem Fenster, wenn das Lüften dem Zustand
        folgt (`b_offen` aus `rm.matrizen_offen`): Dort wirkt der Eingang stärker auf die
        Luft, die Fremdwärme wird entsprechend durch diesen Faktor geteilt."""
        fremd = self.fremdwaerme(d)
        if fremd is None:
            return d.t_aussen
        return d.t_aussen + fremd / b_offen[self.struktur.luft, 0]

    def heizkurve(self) -> bool:
        """Folgt die Vorlauftemperatur der Außentemperatur (`s_vor` in einer Struktur …v)?"""
        return "s_vor" in self.werte and "v" in self.struktur.zustaende

    def nachbarn(self, d: RaumDaten) -> np.ndarray:
        """Eingang 5 des Modells: die Temperatur der Nachbarräume – oder, mit Heizkurve, die
        unveränderte Außentemperatur (`rm.matrizen`; die Nachbarkopplung gibt es dann nicht).
        In einer Vorhersage mit Annahmen über die Zukunft (`rm.vorhersagen_mehrere`, so plant
        der Regler) gilt dieser Eingang ab dem Start als gleichbleibend."""
        return d.t_aussen if self.heizkurve() else d.nachbarn()

    def _u_schluessel(self, d: RaumDaten | None = None) -> tuple:
        w = self.werte
        tz = w["totzeit"] if "totzeit" in self.struktur.parameter else None
        # mit Öffnungsanteil hängt die wirksame Öffnung auch von γ ab (`rm.anteilig`)
        g = w["gamma"] if d is not None and d.anteil is not None else None
        return (tz, w.get("u0", 0.0), w.get("kal_dauer", 0.0), w.get("s_n"), w.get("s_m"),
                w.get("tz_fluss", 0.0), w.get("u_s"), g, *(w.get(n) for n in rm.U0_ABSCHNITT))

    def forme(self, wirksam: np.ndarray) -> np.ndarray:
        """Eigene Kennlinie des Modells auf der Öffnung nach dem Totbereich: S-Kurve (`s_n`)
        oder Sättigung (`u_s`). Ohne beides unverändert – dann wirkt nur u^γ."""
        w = self.werte
        if "s_n" in w:
            wirksam = rm.s_kurve(wirksam, w["s_n"], w.get("s_m", 1.0))
        if "u_s" in w:
            wirksam = rm.saettigung(wirksam, w["u_s"])
        return wirksam

    def wirksam(self, oeffnung: np.ndarray | float, u0: np.ndarray | float,
                anteil: np.ndarray | float | None = None) -> np.ndarray:
        """Wirksame Öffnung, mit der das Modell rechnet, aus Öffnung (0 … 1), Totbereich und
        – wenn bekannt – dem Anteil der Minute, in dem das Ventil offen war. Die eine Stelle,
        an der eine (auch angebrochene) Minute umgerechnet wird: für die gemessenen Pulse des
        Rasters (`u_wirksam`) und für die geplanten des Reglers (`regler.planer`)."""
        w = self.forme(rm.totbereich(np.asarray(oeffnung, dtype=float), u0))
        return w if anteil is None else rm.anteilig(w, anteil, self.werte["gamma"])

    def u_wirksam(self, d: RaumDaten) -> np.ndarray:
        """Wirksame Öffnung ohne Verzögerung: Totbereich abgezogen, Kalibrier-Stoß ergänzt,
        durch die eigene Kennlinie des Modells geformt (`forme`); mit Öffnungsanteil im
        Raster zählt eine angebrochene Minute anteilig (`wirksam`).

        Gerechnet wird nur für die Minuten mit offenem Ventil (`d.offene_minuten`): Bei
        Öffnung 0 ist die wirksame Öffnung 0, was auch immer Totbereich und Kennlinie sind.
        Nur der Kalibrier-Stoß öffnet auch dort; mit ihm wird über alle Minuten gerechnet."""
        w = self.werte
        if w.get("kal_dauer", 0.0) > 0 and len(d.kalibrier_minuten()):
            return self._u_wirksam_alle(d)
        wo, oeffnung, abschnitt, anteil = d.offene_minuten()
        u0 = rm.totbereich_verlauf(w, abschnitt)
        u = np.zeros(len(d.u))
        u[wo] = (self.forme(rm.totbereich(oeffnung, u0)) if anteil is None
                 else self.wirksam(oeffnung, u0, anteil))
        return u

    def _u_wirksam_alle(self, d: RaumDaten) -> np.ndarray:
        """Wie `u_wirksam`, über alle Minuten gerechnet (mit Kalibrier-Stoß)."""
        w = self.werte
        u0 = rm.totbereich_verlauf(w, d.abschnitt)
        if d.anteil is not None:
            return rm.kalibrier_stoss(self.wirksam(d.u, u0, d.anteil), d.kalibrier_minuten(),
                                      w.get("kal_dauer", 0.0))
        u = rm.totbereich(d.u, u0)
        u = rm.kalibrier_stoss(u, d.kalibrier_minuten(), w.get("kal_dauer", 0.0))
        return self.forme(u)

    def _u(self, d: RaumDaten) -> np.ndarray:
        u = self.u_wirksam(d)
        tz = self.werte["totzeit"] if "totzeit" in self.struktur.parameter else 0.0
        if self.werte.get("tz_fluss", 0.0) > 0:  # Totzeit hängt vom Durchfluss ab
            return rm.verzoegert_fluss(u, tz, self.werte["tz_fluss"])
        if "totzeit" in self.struktur.parameter:
            return rm.verzoegert(u, tz)
        return u

    def u(self, d: RaumDaten) -> np.ndarray:
        """Wirksame Ventilöffnung je Minute: Totbereich abgezogen, um die Totzeit verzögert."""
        return d.speicher.zuletzt("u", self._u_schluessel(d), lambda: self._u(d))

    def _schnell(self) -> bool:
        """Lineares Modell mit höchstens sechs Zuständen: der feste Kern (`modell/kern.py`)."""
        s = self.struktur
        return ((self.hk_exp == 1.0 or s.luft == 0)
                and len(s.zustaende) <= kern.MAX_ZUSTAENDE)

    def _stuetzstellen(self, sp: Arbeitsspeicher | None, offen: bool, nz: int, a0, a1):
        """Stützstellen der Diskretisierung zu (A₀, A₁): die des geliehenen Arbeitsspeichers
        (verworfen, wenn sie zu anderen Matrizen gehören) oder frische. `offen`: der zweite
        Satz für die Minuten mit offenem Fenster."""
        if sp is None:
            return kern.neuer_cache(nz, rm.STUETZ)
        schluessel = a0.tobytes() + a1.tobytes()
        name = "fg_offen" if offen else "fg"
        cache = getattr(sp, name)
        if cache is None or cache[0].shape[0] != (rm.STUETZ + 1) * nz * kern.breite(nz):
            cache = kern.neuer_cache(nz, rm.STUETZ)
            setattr(sp, name, cache)
        elif getattr(sp, name + "_schluessel") != schluessel:  # andere Matrizen: verwerfen
            cache[2][:] = False
        setattr(sp, name + "_schluessel", schluessel)
        return cache

    def _filter(self, d: RaumDaten, maske: np.ndarray, a0, a1, b, a_arr: np.ndarray,
                sp: Arbeitsspeicher | None, verlauf: bool, fuer_vorhersage: bool,
                starts: np.ndarray | None = None, horizonte: np.ndarray | None = None):
        """Ein Filterlauf mit dem festen Kern. `sp`: der geliehene Arbeitsspeicher des
        Datensatzes oder None (dann frische Stützstellen und Felder).

        - `verlauf`: Zustände, Kovarianzen, Innovationen je Minute in neuen Feldern (für den
          Aufrufer).
        - `fuer_vorhersage`: Zustände, Kovarianzen und die Übergänge je Minute (F, d) in den
          Arbeitsfeldern (nur gültig, solange der Speicher geliehen ist).
        - `starts`, `horizonte` (beide streng aufsteigend): Vorhersage des Mittelwerts ab
          diesen Startpunkten im selben Durchgang (`mittel`; ohne Angabe leer).
        Folgt das Lüften dem Zustand (`lueften_zustand`), rechnen die Minuten mit offenem
        Fenster mit `rm.matrizen_offen`, alle anderen wie sonst – der Kern wechselt je
        Abschnitt die Matrizen.
        Rückgabe: (log L, Zahl der Messungen, xs, ps, innov, svar, fk, dk, mittel, varianz)."""
        s = self.struktur
        n, nz = len(d.u), len(s.zustaende)
        zw = d.speicher
        u = self.u(d)
        v = zw.zuletzt("v", (self.werte["gamma"], self._u_schluessel(), self._a_schluessel()),
                       lambda: rm.stellgroesse(self.werte["gamma"], u, a_arr))
        x0 = zw.zuletzt("x0", s.zustaende, lambda: rm.anfangszustand(s, d.t0))
        p0 = zw.zuletzt("p0", s.zustaende, lambda: rm.anfangs_kovarianz(s))
        groesse = (n if fuer_vorhersage else 1, nz)  # ohne Vorhersage nur Platzhalter
        if sp is None:
            felder = _Felder(*groesse)
        else:
            felder = sp.felder.get(groesse)
            if felder is None:
                felder = sp.felder[groesse] = _Felder(*groesse)
        cache = self._stuetzstellen(sp, False, nz, a0, a1)
        if verlauf:
            xs, ps = np.full((n, nz), np.nan), np.full((n, nz, nz), np.nan)
            innov, svar = np.full(n, np.nan), np.full(n, np.nan)
        elif fuer_vorhersage:
            xs, ps, innov, svar = felder.xs, felder.ps, felder.leer1, felder.leer1
        else:
            xs, ps, innov, svar = felder.leer_x, felder.leer_p, felder.leer1, felder.leer1
        fk, dk = (felder.fk, felder.dk) if fuer_vorhersage else (felder.leer_p, felder.leer_x)
        ta = self.t_aussen(d)
        q = q_o = rm.rauschen(s, self.werte)
        folgt, unsicher = self._zustandsabhaengig(), self._q_fenster()
        offen = self.fenster(d) if folgt or unsicher > 0 else None
        a0_o, b_o, cache_o, ta_o = a0, b, cache, ta
        if offen is not None and offen[:-1].any():
            art = offen
            if folgt:  # zweiter Satz Matrizen für die Minuten mit offenem Fenster
                a0_o, b_o = rm.matrizen_offen(s, self.werte, a0, b)
                cache_o = self._stuetzstellen(sp, True, nz, a0_o, a1)
                ta_o = self.t_aussen_offen(d, b_o)
            if unsicher > 0:  # unsicherer Luftverlust: mehr Prozessrauschen auf der Luft
                q_o = q.copy()
                q_o[s.luft] = math.hypot(q[s.luft], unsicher)
        else:  # ein Satz Matrizen und ein Rauschen für alle Minuten
            art = zw.zuletzt("keine_abschnitte", n, lambda: np.zeros(n, dtype=bool))
        if starts is None:
            starts = horizonte = _KEINE_STARTS
            mittel = varianz = _KEINE_VORHERSAGE
        else:
            mittel = np.full((len(starts), len(horizonte)), np.nan)
            varianz = np.full((len(starts), len(horizonte)), np.nan)
        filterlauf, _ = kern.kerne(nz)
        ll, n_mess = filterlauf(
            a0, a1, b, a0_o, b_o, art, s.mess, v, self.a_steig(d, a_arr), ta, ta_o, d.sonne,
            self.nachbarn(d), self.y(d), self.sigma(d), maske, x0, p0, q, q_o,
            cache[0], cache[1], cache[2], cache_o[0], cache_o[1], cache_o[2],
            verlauf or fuer_vorhersage, xs, ps, verlauf, innov, svar, fuer_vorhersage, fk, dk,
            starts, horizonte, mittel, varianz)
        return ll, n_mess, xs, ps, innov, svar, fk, dk, mittel, varianz

    def lauf(self, d: RaumDaten, maske: np.ndarray, speichern: bool):
        """Kalman-Filter über `d`. Rückgabe: (Ergebnis wie `rm.kalman_lauf`, a(t))."""
        a0, a1, b = self.kern()
        s = self.struktur
        a_arr = self.a_verlauf(d)
        if not self._schnell():
            if self._zustandsabhaengig() or self._q_fenster() > 0:
                raise ValueError("Lüften, das dem Zustand folgt, und den unsicheren "
                                 "Luftverlust beim Lüften gibt es nur im festen Kern "
                                 "(lineares Modell mit höchstens sechs Zuständen).")
            x0 = rm.anfangszustand(s, d.t0)
            erg = rm.kalman_lauf(a0, a1, b, s.mess, self.werte["gamma"], self.u(d), a_arr,
                                 self.a_steig(d, a_arr), self.t_aussen(d), d.sonne,
                                 self.nachbarn(d), self.y(d), self.sigma(d), maske, x0,
                                 rm.anfangs_kovarianz(s),
                                 rm.rauschen(s, self.werte), speichern, self.hk_exp, s.luft)
            return erg, a_arr
        sp = d.speicher if d.speicher.leihen() else None
        try:
            ll, n_mess, xs, ps, innov, svar, *_ = self._filter(
                d, maske, a0, a1, b, a_arr, sp, speichern, False)
        finally:
            if sp is not None:
                sp.zurueck()
        if not speichern:  # wie `rm.kalman_lauf`: Felder der Länge 1
            nz = len(s.zustaende)
            xs, ps = np.full((1, nz), np.nan), np.full((1, nz, nz), np.nan)
            innov, svar = np.full(1, np.nan), np.full(1, np.nan)
        return (ll, n_mess, xs, ps, innov, svar), a_arr

    def filter_mit_uebergaengen(self, d: RaumDaten
                                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Für die Glättung (nur Modelle des festen Kerns): gefilterte Zustände `xs[i]` und
        Kovarianzen `ps[i]` nach der Messung der Minute i und die Übergänge zur nächsten
        Minute, x⁻[i+1] = fk[i]·x[i] + dk[i] (die letzte Zeile von fk/dk ist unbelegt)."""
        if not self._schnell():
            raise ValueError("Nur für lineare Modelle des festen Kerns.")
        a0, a1, b = self.kern()
        _ll, _n, xs, ps, _innov, _svar, fk, dk, *_ = self._filter(
            d, np.zeros(len(d.u), bool), a0, a1, b, self.a_verlauf(d), None, True, True)
        return xs, ps, fk, dk

    def log_likelihood(self, d: RaumDaten, maske: np.ndarray) -> float:
        if not self._schnell():
            (ll, *_), _ = self.lauf(d, maske, False)
            return ll
        a0, a1, b = self.kern()
        a_arr = self.a_verlauf(d)
        sp = d.speicher if d.speicher.leihen() else None
        try:
            return self._filter(d, maske, a0, a1, b, a_arr, sp, False, False)[0]
        finally:
            if sp is not None:
                sp.zurueck()

    def stellgroesse_zukunft(self, d: RaumDaten, starts: np.ndarray, hmax: int,
                             zukunft: str, a_arr: np.ndarray) -> np.ndarray:
        """Stellgröße je Start und Minute, wenn die künftigen Ventilbefehle nicht bekannt
        sind: „halten“ = der Befehl beim Start gilt weiter, „zu“ = ab dem Start kein Heizen.
        Befehle bis zum Start wirken (über die Totzeit) wie tatsächlich gegeben."""
        u = self.u_wirksam(d)
        tz = self.werte["totzeit"] if "totzeit" in self.struktur.parameter else 0.0
        k, f = int(np.floor(tz)), tz - np.floor(tz)
        n = len(u)
        i = starts[:, None] + np.arange(hmax)[None, :]  # Minute, in der die Stellgröße wirkt
        s0 = starts[:, None]

        def befehl(t: np.ndarray) -> np.ndarray:
            tt = np.clip(t, 0, n - 1)
            if zukunft == "halten":
                wert = u[np.minimum(tt, s0)]
            else:
                wert = np.where(tt <= s0, u[tt], 0.0)
            return np.where(t < 0, 0.0, wert)

        ud = (1 - f) * befehl(i - k) + f * befehl(i - k - 1)
        a = a_arr[np.clip(i, 0, n - 1)]
        return np.where(ud > 0, ud ** self.werte["gamma"] * a, 0.0)

    def vorhersage(self, d: RaumDaten, starts: np.ndarray, mit_varianz: bool,
                   horizonte: np.ndarray = HORIZONTE, zukunft: str = "echt"
                   ) -> tuple[np.ndarray, np.ndarray]:
        """Mittel und Varianz der Luft je Start und Horizont: Filter bis zum Start (mit
        allen Messungen), dann freier Lauf mit den tatsächlichen Ventilbefehlen
        (`zukunft` = "echt") oder mit einer Annahme ("halten", "zu"; siehe
        `stellgroesse_zukunft`). Folgt das Lüften dem Zustand (`lueften_zustand`), rechnet
        der freie Lauf mit einer Annahme ohne den Fensterzustand im Vorhersageweg."""
        a0, a1, b = self.kern()
        s = self.struktur
        # Mit Heizkurve trägt Eingang 5 die Außentemperatur: Sie ist wie Eingang 0 auch nach
        # dem Start bekannt, der schnelle Weg rechnet mit ihrem tatsächlichen Verlauf.
        if zukunft == "echt" and self._schnell() and (self.heizkurve() or not b[:, 5].any()):
            return self._vorhersage_schnell(d, starts, mit_varianz, horizonte, a0, a1, b)
        (_ll, _n, xs, ps, _i, _s), a_arr = self.lauf(d, np.zeros(len(d.u), bool), True)
        u, a_st, nb = self.u(d), self.a_steig(d, a_arr), self.nachbarn(d)
        q = rm.rauschen(s, self.werte)
        v_eigen = (np.empty((0, 0)) if zukunft == "echt" else
                   self.stellgroesse_zukunft(d, starts, int(np.max(horizonte)), zukunft, a_arr))

        def teil(sel: np.ndarray):
            return rm.vorhersagen_mehrere(a0, a1, b, s.mess, self.werte["gamma"], u, a_arr,
                                          a_st, self.t_aussen(d), d.sonne, nb, starts[sel], xs,
                                          ps,
                                          q, horizonte, mit_varianz,
                                          v_eigen[sel] if len(v_eigen) else v_eigen,
                                          self.hk_exp, s.luft)

        return _in_stuecken(teil, len(starts))

    def _vorhersage_schnell(self, d: RaumDaten, starts: np.ndarray, mit_varianz: bool,
                            horizonte: np.ndarray, a0, a1, b) -> tuple[np.ndarray, np.ndarray]:
        """Vorhersage mit den tatsächlichen Ventilbefehlen im linearen Modell ohne
        Nachbarkopplung. Jede Minute liegt im Vorhersageweg mehrerer Starts; ohne
        Nachbarkopplung hängt ihr Übergang (F und Eingangsanteil d) nicht vom Start ab.
        Ohne Varianz laufen die Vorhersagen deshalb im Filterlauf mit (ein Durchgang). Mit
        Varianz legt der Filterlauf die Übergänge je Minute ab, und die Vorhersagen ab allen
        Starts nutzen sie. Gleiche Zahlen wie der allgemeine Weg (`rm.vorhersagen_mehrere`)."""
        s = self.struktur
        n = len(d.u)
        a_arr = self.a_verlauf(d)
        maske = d.speicher.zuletzt("keine_maske", n, lambda: np.zeros(n, bool))
        starts = np.ascontiguousarray(starts, dtype=np.int64)
        horizonte = np.ascontiguousarray(horizonte, dtype=np.int64)
        sp = d.speicher if d.speicher.leihen() else None
        try:
            if not mit_varianz and _aufsteigend(starts, 0) and _aufsteigend(horizonte, 1):
                *_, mittel, varianz = self._filter(d, maske, a0, a1, b, a_arr, sp, False, False,
                                                   starts, horizonte)
                return mittel, varianz
            _ll, _n, xs, ps, _i, _s, fk, dk, *_ = self._filter(d, maske, a0, a1, b, a_arr, sp,
                                                               False, True)
            _, vorhersagen = kern.kerne(len(s.zustaende))
            # nicht auf Rechenfäden verteilt: Ein Start kostet hier weniger als das Verteilen
            return vorhersagen(fk, dk, s.mess, starts, xs, ps, rm.rauschen(s, self.werte),
                               horizonte, mit_varianz)
        finally:
            if sp is not None:
                sp.zurueck()


def _in_stuecken(teil: Callable, anzahl: int) -> tuple[np.ndarray, np.ndarray]:
    """`teil(Auswahl)` für alle Startpunkte; mit mehreren Rechenfäden in Stücken parallel
    (die Startpunkte sind voneinander unabhängig, das Ergebnis ist identisch)."""
    n = parallel.THREADS
    if n <= 1 or anzahl < 2 * n:
        return teil(np.arange(anzahl))
    teile = abbilden(teil, np.array_split(np.arange(anzahl), n), threads=n)
    return (np.concatenate([t[0] for t in teile]), np.concatenate([t[1] for t in teile]))


# Platzhalter für „keine Vorhersagen im Filterlauf“ (der Kern schreibt nicht hinein)
_KEINE_STARTS = np.empty(0, dtype=np.int64)
_KEINE_VORHERSAGE = np.empty((0, 0))


def _aufsteigend(werte: np.ndarray, kleinster: int) -> bool:
    """Eine Dimension, streng aufsteigend und nicht unter `kleinster` (leer gilt als ja)."""
    return werte.ndim == 1 and (len(werte) == 0 or (
        int(werte[0]) >= kleinster and bool((np.diff(werte) > 0).all())))


class _Felder:
    """Arbeitsfelder eines Filterlaufs über n Minuten mit nz Zuständen."""

    def __init__(self, n: int, nz: int) -> None:
        self.xs, self.ps = np.empty((n, nz)), np.empty((n, nz, nz))
        self.fk, self.dk = np.empty((n, nz, nz)), np.empty((n, nz))
        # Platzhalter für nicht verlangte Ausgaben (der Kern schreibt nicht hinein)
        self.leer_x, self.leer_p = np.empty((1, nz)), np.empty((1, nz, nz))
        self.leer1 = np.empty(1)


@dataclass
class Parametrisierung:
    """Freie Parameter auf [0, 1] normiert (log oder linear zwischen ihren Grenzen); alle
    übrigen bleiben auf `werte`. So arbeiten alle Optimierer im gleichen Würfel."""

    werte: dict[str, float]
    frei: list[str]

    def z0(self) -> np.ndarray:
        return np.clip([rm.z_aus_wert(n, self.werte[n]) for n in self.frei], 0.0, 1.0)

    @property
    def grenzen(self) -> list[tuple[float, float]]:
        return [(0.0, 1.0)] * len(self.frei)

    def werte_aus(self, z: np.ndarray) -> dict[str, float]:
        w = dict(self.werte)
        for n, zi in zip(self.frei, z, strict=True):
            w[n] = rm.wert_aus_z(n, float(zi))
        return w


@dataclass
class FitErgebnis:
    kuerzel: str
    struktur: str
    werte: dict[str, float]
    frei: list[str]
    ll: float
    n_mess: int
    sigma: dict[str, float]
    korrelation: pd.DataFrame
    am_rand: list[str]
    hesse_ok: bool
    laufzeit_s: float

    @property
    def n_param(self) -> int:
        return len(self.frei)

    def mit_werten(self, zusatz: dict[str, float]) -> FitErgebnis:
        """Kopie mit ergänzten/geänderten Werten (Startpunkt für die nächste Stufe)."""
        return FitErgebnis(**{**self.__dict__, "werte": self.werte | zusatz})

    def als_dict(self) -> dict:
        return {"kuerzel": self.kuerzel, "struktur": self.struktur, "werte": self.werte,
                "frei": self.frei, "ll": self.ll, "n_mess": self.n_mess, "sigma": self.sigma,
                "korrelation": self.korrelation.to_dict(), "am_rand": self.am_rand,
                "hesse_ok": self.hesse_ok, "laufzeit_s": self.laufzeit_s}

    @classmethod
    def aus_dict(cls, d: dict) -> FitErgebnis:
        korr = pd.DataFrame(d["korrelation"]).apply(pd.to_numeric, errors="coerce")
        return cls(d["kuerzel"], d["struktur"], d["werte"], d["frei"], d["ll"], d["n_mess"],
                   {k: zahl(v) for k, v in d["sigma"].items()}, korr, d["am_rand"],
                   d["hesse_ok"], d["laufzeit_s"])

    @property
    def aic(self) -> float:
        return -2 * self.ll + 2 * self.n_param

    @property
    def bic(self) -> float:
        return -2 * self.ll + np.log(self.n_mess) * self.n_param


def raum_fest(kuerzel: str) -> dict[str, float]:
    """Physikalisch bekannte Festwerte je Raum: SZ und KU haben keine Steigleitung."""
    from ..entitaeten import OHNE_STEIGLEITUNG

    return {"k_steig": 0.0} if kuerzel in OHNE_STEIGLEITUNG else {}


def schaetze(
    d: RaumDaten,
    struktur: str,
    start: dict[str, float] | None = None,
    fest: dict[str, float] | None = None,
    hesse: bool = True,
    powell: bool = True,
    train: Zeitraum = TRAIN,
    zusatz: tuple[str, ...] = (),
    ausgabe=print,
    auswahl: Callable[[RaumDaten], np.ndarray] | None = None,
    strafe: Callable[[dict[str, float]], float] | None = None,
    polieren: bool = True,
) -> FitErgebnis:
    """Maximum-Likelihood-Fit einer Struktur auf den Trainingstagen.

    Ablauf: optional Powell (robust, ohne Ableitungen; nur nötig bei schlechten
    Startwerten), dann L-BFGS-B mit Neustarts, bis keine Verbesserung mehr.
    Unsicherheiten aus der Hesse-Matrix.
    """
    s = rm.STRUKTUREN[struktur]
    fest = raum_fest(d.kuerzel) | (fest or {})
    par = Parametrisierung(rm.startwerte() | (start or {}) | fest,
                           [n for n in (*s.parameter, *zusatz) if n not in fest])
    frei = par.frei
    # Filter nur über Training + Vorlauf (Einschwingen) rechnen
    d = d.ausschnitt(train[0] - VORLAUF, train[1])
    maske = d.maske(*train)
    if auswahl is not None:  # nur diese Minuten zählen in die Likelihood (z. B. Nächte)
        maske = maske & auswahl(d)

    def nll(z: np.ndarray) -> float:
        w = par.werte_aus(z)
        v = -Modell(s, w).log_likelihood(d, maske)
        if strafe is not None:  # z. B. Nebenbedingung auf eine abgeleitete Größe (Profil)
            v += strafe(w)
        return v if np.isfinite(v) else 1e12

    z = par.z0()
    grenzen = par.grenzen
    t0 = time.perf_counter()
    if powell:
        z = minimize(nll, z, method="Powell", bounds=grenzen,
                     options={"maxfev": 30000, "xtol": 1e-4, "ftol": FTOL}).x

    def lbfgsb(z: np.ndarray) -> tuple[np.ndarray, float]:
        f_alt = nll(z)
        def nll_und_gradient(zz: np.ndarray) -> tuple[float, np.ndarray]:
            f0 = nll(zz)
            return f0, vorwaerts_gradient(nll, zz, f0, grenzen)

        for _ in range(10):
            res = minimize(nll_und_gradient, z, jac=True, method="L-BFGS-B", bounds=grenzen,
                           options={"maxiter": 3000, "maxfun": 300000, "ftol": FTOL})
            if res.fun < f_alt:
                z = res.x
            if f_alt - res.fun < 0.01:
                return z, min(f_alt, res.fun)
            f_alt = res.fun
        return z, f_alt

    z, f = lbfgsb(z)
    # kurzes Nachpolieren ohne Ableitungen: L-BFGS-B bleibt in flachen Senken hängen
    for _ in range(3 if polieren else 0):
        pol = minimize(nll, z, method="Powell", bounds=grenzen,
                       options={"maxfev": 3000, "xtol": 1e-4, "ftol": FTOL})
        if f - pol.fun < 0.01:
            break
        z, f = lbfgsb(pol.x)
    laufzeit = time.perf_counter() - t0

    m = Modell(s, par.werte_aus(z))
    (ll, n_mess, *_), _ = m.lauf(d, maske, False)
    ausgabe(f"  {d.kuerzel} {struktur:5s}: log L = {ll:9.1f}, {len(frei)} Parameter, "
            f"{laufzeit:.0f} s")

    innen = [i for i, zi in enumerate(z) if 0.01 < zi < 0.99]
    am_rand = [frei[i] for i in range(len(frei)) if i not in innen]
    sigma = {n: float("nan") for n in frei}
    korr = pd.DataFrame()
    hesse_ok = False
    if hesse and innen:
        cov, hesse_ok, flach_idx = _kovarianz(nll, np.asarray(z), innen)
        namen = [frei[i] for i in innen if i not in flach_idx]
        for i in flach_idx:
            sigma[frei[i]] = float("inf")
        for k, n in enumerate(namen):
            sigma[n] = float(np.sqrt(max(cov[k, k], 0.0))
                             * abs(rm.ableitung_wert_nach_z(n, m.werte[n])))
        dg = np.sqrt(np.clip(np.diag(cov), 1e-300, None))
        korr = pd.DataFrame(cov / np.outer(dg, dg), index=namen, columns=namen)
    return FitErgebnis(d.kuerzel, struktur, m.werte, frei, ll, n_mess, sigma, korr, am_rand,
                       hesse_ok, laufzeit)


def _kovarianz(f, z: np.ndarray, innen: list[int], h: float = 1e-3):
    """Inverse der numerischen Hesse-Matrix der −log L (in normierten Koordinaten).

    Richtungen, in denen die Likelihood flach ist (Krümmung ≈ 0), sind aus den Daten
    nicht bestimmbar; sie werden gemeldet und nicht mit invertiert.
    Rückgabe: (Kovarianz der übrigen, positiv definit?, Indizes der flachen)."""
    n = len(innen)
    hm = np.zeros((n, n))
    f0 = f(z)

    # alle benötigten Punkte einsammeln und parallel auswerten (Reihenfolge unverändert)
    punkte: dict[tuple, np.ndarray] = {}

    def punkt(delta: dict[int, float]) -> tuple:
        schluessel = tuple(sorted(delta.items()))
        if schluessel not in punkte:
            zz = z.copy()
            for i, dlt in delta.items():
                zz[i] += dlt
            punkte[schluessel] = zz
        return schluessel

    plan = []
    for a in range(n):
        ia = innen[a]
        plan.append(("d", a, punkt({ia: h}), punkt({ia: -h})))
        for b in range(a + 1, n):
            ib = innen[b]
            plan.append(("o", a, b, punkt({ia: h, ib: h}), punkt({ia: h, ib: -h}),
                         punkt({ia: -h, ib: h}), punkt({ia: -h, ib: -h})))
    schluessel = list(punkte)
    werte = dict(zip(schluessel, abbilden(f, [punkte[k] for k in schluessel]), strict=True))
    for eintrag in plan:
        if eintrag[0] == "d":
            _, a, p, m = eintrag
            hm[a, a] = (werte[p] - 2 * f0 + werte[m]) / h**2
        else:
            _, a, b, pp, pm, mp, mm = eintrag
            v = (werte[pp] - werte[pm] - werte[mp] + werte[mm]) / (4 * h * h)
            hm[a, b] = hm[b, a] = v
    flach_pos = [a for a in range(n) if hm[a, a] <= 1e-3]
    behalten = [a for a in range(n) if a not in flach_pos]
    hb = hm[np.ix_(behalten, behalten)]
    flach = [innen[a] for a in flach_pos]
    try:
        np.linalg.cholesky(hb)
        return np.linalg.inv(hb), True, flach
    except np.linalg.LinAlgError:
        return np.linalg.pinv(hb), False, flach


# ---------------------------------------------------------------- LR-Test, Vorwärtsauswahl


def lr_p(ll_klein: float, ll_gross: float, df: int) -> dict:
    """LR-Test aus zwei log L: 2·ΔlogL ist bei gültigem kleinerem Modell χ²(df)-verteilt."""
    lr = 2 * (ll_gross - ll_klein)
    p = float(chi2.sf(max(lr, 0.0), df)) if df > 0 else float("nan")
    return {"lr": lr, "df": df, "p": p}


@dataclass
class LrTest:
    klein: str
    gross: str
    lr: float
    df: int
    p: float

    @property
    def angenommen(self) -> bool:
        return self.p < SIGNIFIKANZ


def lr_test(klein: FitErgebnis, gross: FitErgebnis) -> LrTest:
    t = lr_p(klein.ll, gross.ll, gross.n_param - klein.n_param)
    return LrTest(klein.struktur, gross.struktur, t["lr"], t["df"], t["p"])


def vorwaertsauswahl(
    d: RaumDaten, train: Zeitraum = TRAIN, ausgabe=print, fest: dict[str, float] | None = None
) -> tuple[list[FitErgebnis], list[LrTest], str]:
    """L → LH → LHW → LHW+; ein Schritt zählt nur, wenn der LR-Test signifikant ist.
    Alle Stufen werden geschätzt (zum Vergleich), gewählt wird die letzte signifikante.
    Jede Stufe startet bei den Werten der vorigen. LHWr läuft zusätzlich zum Vergleich."""
    ergebnisse: list[FitErgebnis] = []
    tests: list[LrTest] = []
    gewaehlt = REIHENFOLGE[0]
    weiter = True
    start: dict[str, float] = {}
    # Wandverlust aus den Nächten festgelegt (Schalter wandverlust): LHW+ entfällt als Stufe
    reihenfolge = tuple(n for n in REIHENFOLGE if not (n == "LHW+" and fest and "wandverlust"
                                                       in fest))
    for name in reihenfolge:
        # Powell nur für die erste Stufe; danach Start bei den Werten der vorigen
        e = schaetze(d, name, start=start, fest=fest, powell=not ergebnisse, train=train,
                     ausgabe=ausgabe)
        if ergebnisse:
            t = lr_test(ergebnisse[-1], e)
            tests.append(t)
            ausgabe(f"    LR-Test {t.klein} → {t.gross}: 2ΔlogL = {t.lr:.1f}, df = {t.df}, "
                    f"p = {t.p:.2g} → {'ja' if t.angenommen else 'nein'}")
            if weiter and t.angenommen:
                gewaehlt = name
            else:
                weiter = False
        ergebnisse.append(e)
        start = e.werte
    # Vergleich: Wände in Reihe (nicht geschachtelt), Start bei LHW
    lhw = next(e for e in ergebnisse if e.struktur == "LHW")
    ergebnisse.append(schaetze(d, "LHWr", start=lhw.werte, fest=fest, powell=False,
                               train=train, ausgabe=ausgabe))
    return ergebnisse, tests, gewaehlt


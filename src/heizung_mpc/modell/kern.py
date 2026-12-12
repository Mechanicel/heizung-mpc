"""Rechenkern mit fester Zahl der Zustände (1 bis 6) für das lineare Raummodell.

Die allgemeinen Kerne in `raummodell` (`kalman_lauf`, `vorhersagen_mehrere`) rechnen mit
Schleifen über die Zahl der Zustände, die erst zur Laufzeit feststeht. Hier steht dieselbe
Rechnung noch einmal für eine feste Zustandszahl `nz` (numba behandelt die Variable der
umschließenden Funktion als Konstante). Die Ergebnisse sind dieselben Zahlen wie dort, Bit für
Bit (geprüft in tests/test_kern.py). Wer dort die Rechnung ändert, muss sie hier genauso
ändern, sonst schlägt der Test fehl.

Was den Kern schnell macht – nichts davon ändert eine Zahl:

1. **Zeilenweise in SIMD.** Jede Summe Σ_k a[k]·M[k, :] wird für alle Spalten gleichzeitig
   gerechnet: Eine Matrixzeile liegt in einem SIMD-Register (4 Zahlen; bei 5 oder 6 Zuständen
   in zweien), aufgefüllt mit Nullen. Je Element sind es dieselben Produkte und Additionen in
   derselben Reihenfolge wie in der Schleife über die Elemente, ohne zusammengezogene
   Operationen (kein FMA in den Summen) und ohne umgestellte Summen. Die Bausteine dafür
   (`_zs`, `_zsp`, …) erzeugen die Maschinenbefehle ausdrücklich; auf die automatische
   Vektorisierung des Übersetzers ist kein Verlass (in numba ist sie für solche kleinen
   Schleifen abgeschaltet).
2. **Ein gemeinsames Arbeitsfeld.** Alle kleinen Matrizen und Vektoren sind Ausschnitte eines
   einzigen Feldes. Der Übersetzer sieht dann, dass sie sich nicht überlappen, und lädt eine
   Zeile nicht nach jedem Schreiben in ein anderes Feld neu.
3. **Stützstellen bei Bedarf.** F = e^A und G = ∫₀¹ e^(A s) ds an den Rasterpunkten von v
   werden gerechnet, wenn der Filter sie braucht (exakt wie `kalman.diskretisiere`), und
   liegen schon so da, wie der Filter sie liest (transponiert, aufgefüllt).
4. **Division ohne Divisionsbefehl.** Die Reihenglieder werden durch 1 … 16 geteilt. Für eine
   kleine ganze Zahl d rechnet `_Bau.geteilt` q₀ = x·c mit c = RN(1/d), den Rest
   r = x − q₀·d (ein FMA, exakt) und q = q₀ + r·c (ein FMA). Das ist die korrekt gerundete
   Division x/d: q₀ liegt höchstens 1,5 Einheiten der letzten Stelle neben x/d, r ist deshalb
   eine kleine ganze Zahl solcher Einheiten und exakt darstellbar; q₀ + r·c weicht vom exakten
   x/d nur um r·(c − 1/d) ab, weniger als 10⁻¹⁵ Einheiten, während x/d von jeder Rundungsgrenze
   mindestens 1/(4d) Einheiten entfernt ist (der Quotient zweier Gleitkommazahlen liegt nie
   auf einer Grenze). Beide runden also auf dieselbe Zahl. Gilt für endliche Werte ohne
   Unterlauf (Beträge über etwa 10⁻³⁰⁰); das Vorzeichen einer Null wird eigens übernommen.
   Ohne FMA-Befehl im Prozessor wird normal dividiert.
5. **Messupdate über die Struktur der Messung.** Gemessen wird genau ein Zustand (H ist ein
   Einheitsvektor). In den Summen der Joseph-Form haben dann fast alle Summanden den Faktor
   0 oder 1; sie werden nicht gerechnet. Für endliche Werte ist das dieselbe Zahl: Ein
   Summand ±0 ändert eine Summe nicht, und x + y = y + x gilt auch in Gleitkommazahlen exakt.
6. **Abschnitte mit zwei Sätzen von Matrizen** (Fenster offen/zu, `art`) laufen in einem
   Aufruf statt in einem Aufruf je Abschnitt; die log-Likelihood wird dabei wie bisher je
   Abschnitt aufsummiert.
7. **Vorhersagen im selben Durchgang.** Für die Vorhersage des Mittelwerts ab Startpunkten
   (Nachtraining) laufen die freien Verläufe im Filterlauf mit, statt dass F und d je Minute
   abgelegt und danach noch einmal gelesen werden.

Nicht abgedeckt (dafür bleiben die allgemeinen Kerne): der nichtlineare Heizkörper
(`hk_exp` ≠ 1), mehr als sechs Zustände und Vorhersagen mit eigener Stellgröße oder mit
Nachbarkopplung.

Dieses Modul ruft bewusst keine übersetzten Funktionen aus anderen Dateien auf: numba merkt
sich übersetzten Code je Datei und bemerkt Änderungen in einer anderen Datei nicht. Die
Bausteine stehen auf Modulebene (nicht in `_baue`): Was in der umschließenden Funktion steht,
geht in den Schlüssel des numba-Zwischenspeichers ein und muss dafür stabil ablegbar sein.
"""

from __future__ import annotations

from functools import cache

import llvmlite.binding as llvm
import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.extending import intrinsic

LOG_2PI = float(np.log(2 * np.pi))
# Heizkörper, Luft, Wand, dazu wahlweise Wasserspeicher, Fühler und Störgröße
MAX_ZUSTAENDE = 6
STUETZ = 2000  # Stützstellen-Intervalle für v ∈ [0, 1] (wie raummodell.STUETZ)
_FMA = bool(llvm.get_host_cpu_features().get("fma", False))


def breite(nz: int) -> int:
    """Länge einer Matrixzeile im Kern: die Zustände, aufgefüllt auf ganze SIMD-Register
    (4 Zahlen, bei 5 oder 6 Zuständen 8)."""
    return 4 if nz <= 4 else 8


def neuer_cache(nz: int, stuetz: int = STUETZ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Leere Stützstellen für F und G und die Marke „schon gerechnet“. Je Stützstelle i liegen
    die Matrizen transponiert und aufgefüllt: Eintrag [i·nz·w + c·w + r] = F[r, c]."""
    nzw = nz * breite(nz)
    return (np.zeros((stuetz + 1) * nzw), np.zeros((stuetz + 1) * nzw),
            np.zeros(stuetz + 1, dtype=np.bool_))


def stuetzstelle(nz: int, feld: np.ndarray, i: int) -> np.ndarray:
    """Matrix F bzw. G der Stützstelle i in gewohnter Form (Zeile r, Spalte c) – für Tests."""
    w = breite(nz)
    return feld.reshape(-1, nz, w)[i, :, :nz].T.copy()


# ---------------------------------------------------------------- SIMD-Bausteine
#
# Jeder Baustein rechnet eine ganze Matrixzeile (w Zahlen) auf einmal, siehe Moduldoku (1).
# Die Felder sind flach (eine Dimension); eine Zeile beginnt am angegebenen Index. `n` und `w`
# müssen beim Übersetzen feststehen (Zahlen im Quelltext oder Konstanten der umschließenden
# Funktion). Es gibt keine Prüfung der Feldgrenzen.

_I32 = ir.IntType(32)
_DBL = ir.DoubleType()
_I = types.intp
_F = types.float64


class _Bau:
    """Hilfen, um die Befehle eines Bausteins zu erzeugen (LLVM-Zwischencode über llvmlite)."""

    def __init__(self, context, builder, signature, args, w: int) -> None:
        self.context, self.b, self.sig, self.args, self.w = context, builder, signature, args, w
        self.vec = ir.VectorType(_DBL, w)
        self.null = ir.Constant(self.vec, [0.0] * w)

    def _zeiger(self, pos: int, index):
        feld = self.context.make_array(self.sig.args[pos])(self.context, self.b, self.args[pos])
        return self.b.gep(feld.data, [index], inbounds=True)

    def wert(self, pos: int, index):
        """Eine Zahl: Feld an Argumentposition `pos`, Element `index`."""
        return self.b.load(self._zeiger(pos, index))

    def zeile(self, pos: int, index):
        """w Zahlen ab Element `index`."""
        return self.b.load(self.b.bitcast(self._zeiger(pos, index), self.vec.as_pointer()),
                           align=8)

    def ablegen(self, wert, pos: int, index) -> None:
        self.b.store(wert, self.b.bitcast(self._zeiger(pos, index), self.vec.as_pointer()),
                     align=8)

    def streuen(self, skalar):
        """Dieselbe Zahl in alle w Plätze."""
        undef = ir.Constant(self.vec, ir.Undefined)
        eins = self.b.insert_element(undef, skalar, ir.Constant(_I32, 0))
        return self.b.shuffle_vector(eins, undef,
                                     ir.Constant(ir.VectorType(_I32, self.w), [0] * self.w))

    def summe(self, k: int, ik, sk, m: int, im, n: int):
        """((0 + k[ik]·m[im:]) + k[ik+sk]·m[im+w:]) + … über n Summanden. Das „0 +“ am Anfang
        steht auch in der Schleife (s = 0.0; s += …) und bleibt: Es macht aus −0 eine +0."""
        acc = self.null
        for t in range(n):
            koeff = self.wert(k, self.b.add(ik, self.b.mul(sk, ir.Constant(ik.type, t))))
            zeile = self.zeile(m, self.b.add(im, ir.Constant(im.type, t * self.w)))
            acc = self.b.fadd(acc, self.b.fmul(self.streuen(koeff), zeile))
        return acc

    def _funktion(self, name: str, anzahl: int):
        voll = f"{name}.v{self.w}f64"
        modul = self.b.module
        if voll in modul.globals:
            return modul.globals[voll]
        return ir.Function(modul, ir.FunctionType(self.vec, [self.vec] * anzahl), name=voll)

    def geteilt(self, x, teiler, kehrwert):
        """x / teiler für eine kleine ganze Zahl `teiler` (1 … 16) und `kehrwert` = 1/teiler,
        korrekt gerundet und ohne Divisionsbefehl (Moduldoku, Punkt 4)."""
        if not _FMA:
            return self.b.fdiv(x, self.streuen(teiler))
        fma = self._funktion("llvm.fma", 3)
        minus = self.streuen(self.b.fmul(teiler, ir.Constant(_DBL, -1.0)))
        c = self.streuen(kehrwert)
        q0 = self.b.fmul(x, c)
        rest = self.b.call(fma, [q0, minus, x])
        q = self.b.call(fma, [rest, c, q0])
        return self.b.call(self._funktion("llvm.copysign", 2), [q, x])


def _fest(*werte):
    """Zahlen, die beim Übersetzen feststehen (sonst None: Baustein nicht anwendbar)."""
    if all(isinstance(x, types.IntegerLiteral) for x in werte):
        return tuple(int(x.literal_value) for x in werte)
    return None


def _felder_ok(*felder) -> bool:
    return all(isinstance(f, types.Array) and f.ndim == 1 and f.layout == "C"
               and f.dtype == types.float64 for f in felder)


@intrinsic(prefer_literal=True)
def _zs(typingctx, ziel, iz, k, ik, sk, m, im, n, w):
    """ziel[iz:iz+w] = Σ_t k[ik + t·sk] · m[im + t·w : im + (t+1)·w]   (t = 0 … n−1)"""
    fest = _fest(n, w)
    if fest is None or not _felder_ok(ziel, k, m):
        return None

    def codegen(context, builder, signature, args):
        bau = _Bau(context, builder, signature, args, fest[1])
        bau.ablegen(bau.summe(2, args[3], args[4], 5, args[6], fest[0]), 0, args[1])
        return context.get_dummy_value()

    return types.void(ziel, _I, k, _I, _I, m, _I, n, w), codegen


@intrinsic(prefer_literal=True)
def _zsp(typingctx, ziel, iz, k, ik, sk, m, im, p, ip, n, w):
    """wie `_zs`, am Ende + p[ip:ip+w]"""
    fest = _fest(n, w)
    if fest is None or not _felder_ok(ziel, k, m, p):
        return None

    def codegen(context, builder, signature, args):
        bau = _Bau(context, builder, signature, args, fest[1])
        summe = bau.summe(2, args[3], args[4], 5, args[6], fest[0])
        bau.ablegen(builder.fadd(summe, bau.zeile(7, args[8])), 0, args[1])
        return context.get_dummy_value()

    return types.void(ziel, _I, k, _I, _I, m, _I, p, _I, n, w), codegen


@intrinsic(prefer_literal=True)
def _zsd(typingctx, ziel, iz, k, ik, sk, m, im, teiler, kehrwert, n, w):
    """wie `_zs`, am Ende geteilt durch die kleine ganze Zahl `teiler` (`kehrwert` = 1/teiler)"""
    fest = _fest(n, w)
    if fest is None or not _felder_ok(ziel, k, m):
        return None

    def codegen(context, builder, signature, args):
        bau = _Bau(context, builder, signature, args, fest[1])
        summe = bau.summe(2, args[3], args[4], 5, args[6], fest[0])
        bau.ablegen(bau.geteilt(summe, args[7], args[8]), 0, args[1])
        return context.get_dummy_value()

    return types.void(ziel, _I, k, _I, _I, m, _I, _F, _F, n, w), codegen


@intrinsic(prefer_literal=True)
def _skal(typingctx, ziel, iz, x, ix, faktor, teiler, kehrwert, w):
    """ziel[iz:iz+w] = (0 + x[ix:ix+w] · faktor) / teiler   (`teiler` wie bei `_zsd`)"""
    fest = _fest(w)
    if fest is None or not _felder_ok(ziel, x):
        return None

    def codegen(context, builder, signature, args):
        bau = _Bau(context, builder, signature, args, fest[0])
        produkt = builder.fmul(bau.zeile(2, args[3]), bau.streuen(args[4]))
        summe = builder.fadd(bau.null, produkt)
        bau.ablegen(bau.geteilt(summe, args[5], args[6]), 0, args[1])
        return context.get_dummy_value()

    return types.void(ziel, _I, x, _I, _F, _F, _F, w), codegen


@intrinsic(prefer_literal=True)
def _plus(typingctx, ziel, iz, x, ix, w):
    """ziel[iz:iz+w] = ziel[iz:iz+w] + x[ix:ix+w]"""
    fest = _fest(w)
    if fest is None or not _felder_ok(ziel, x):
        return None

    def codegen(context, builder, signature, args):
        bau = _Bau(context, builder, signature, args, fest[0])
        bau.ablegen(builder.fadd(bau.zeile(0, args[1]), bau.zeile(2, args[3])), 0, args[1])
        return context.get_dummy_value()

    return types.void(ziel, _I, x, _I, w), codegen


@intrinsic(prefer_literal=True)
def _misch(typingctx, ziel, iz, a, x, ix, b, y, iy, w):
    """ziel[iz:iz+w] = a · x[ix:ix+w] + b · y[iy:iy+w]"""
    fest = _fest(w)
    if fest is None or not _felder_ok(ziel, x, y):
        return None

    def codegen(context, builder, signature, args):
        bau = _Bau(context, builder, signature, args, fest[0])
        links = builder.fmul(bau.streuen(args[2]), bau.zeile(3, args[4]))
        rechts = builder.fmul(bau.streuen(args[5]), bau.zeile(6, args[7]))
        bau.ablegen(builder.fadd(links, rechts), 0, args[1])
        return context.get_dummy_value()

    return types.void(ziel, _I, _F, x, _I, _F, y, _I, w), codegen


@intrinsic(prefer_literal=True)
def _zwei(typingctx, ziel, iz, a, x, ix, b, y, iy, w):
    """ziel[iz:iz+w] = (0 + a · x[ix:ix+w]) + b · y[iy:iy+w]"""
    fest = _fest(w)
    if fest is None or not _felder_ok(ziel, x, y):
        return None

    def codegen(context, builder, signature, args):
        bau = _Bau(context, builder, signature, args, fest[0])
        links = builder.fadd(bau.null, builder.fmul(bau.streuen(args[2]), bau.zeile(3, args[4])))
        rechts = builder.fmul(bau.streuen(args[5]), bau.zeile(6, args[7]))
        bau.ablegen(builder.fadd(links, rechts), 0, args[1])
        return context.get_dummy_value()

    return types.void(ziel, _I, _F, x, _I, _F, y, _I, w), codegen


@intrinsic(prefer_literal=True)
def _joseph(typingctx, ziel, iz, t, it, maske, g, tia, kv, kr, rr, w):
    """ziel[iz:iz+w] = ((0 + t[it:it+w] · maske[0:w]) + tia · g[0:w]) + (kr · kv[0:w]) · rr"""
    fest = _fest(w)
    if fest is None or not _felder_ok(ziel, t, maske, g, kv):
        return None

    def codegen(context, builder, signature, args):
        bau = _Bau(context, builder, signature, args, fest[0])
        null = ir.Constant(args[1].type, 0)
        summe = builder.fadd(bau.null, builder.fmul(bau.zeile(2, args[3]), bau.zeile(4, null)))
        summe = builder.fadd(summe, builder.fmul(bau.streuen(args[6]), bau.zeile(5, null)))
        kk = builder.fmul(builder.fmul(bau.streuen(args[8]), bau.zeile(7, null)),
                          bau.streuen(args[9]))
        bau.ablegen(builder.fadd(summe, kk), 0, args[1])
        return context.get_dummy_value()

    return types.void(ziel, _I, t, _I, maske, g, _F, kv, _F, _F, w), codegen


# ---------------------------------------------------------------- Kerne je Zustandszahl


def _baue(nz: int):
    """Filterlauf und Vorhersage für genau `nz` Zustände."""
    w = breite(nz)
    nzw = nz * w

    @njit(cache=True, nogil=True)
    def filterlauf(a0, a1, b, a0_o, b_o, art, ia, v, a_st, t_aussen, t_aussen_o, sonne, t_nb,
                   y, sigma, ll_maske, x0, p0, qdiag, qdiag_o, fc, gc, ok, fc_o, gc_o, ok_o,
                   mit_x, xs, ps, mit_innov, innov, svar, mit_fd, fk, dk,
                   starts, horizonte, mittel, varianz):
        """Kalman-Filter über alle Minuten, wie `raummodell.kalman_lauf` (lineares Modell).

        Je Minute i ≥ 1: F, G linear zwischen den Stützstellen (nur wenn sich v ändert; fehlende
        Stützstellen werden dann gerechnet), Vorhersage mit den Eingängen der Minute i − 1,
        Messupdate mit y[i] (NaN = keine Messung) auf Zustand `ia`, Beitrag zur log-Likelihood
        (wenn `ll_maske[i]`).

        - `art[i]` (bool): Art des Übergangs von Minute i nach i + 1. False: Matrizen
          `a0`, `b`, Außentemperatur `t_aussen`, Stützstellen `fc`, `gc`, `ok`. True (Fenster
          offen): `a0_o`, `b_o`, `t_aussen_o`, `fc_o`, `gc_o`, `ok_o` und das Prozessrauschen
          `qdiag_o` statt `qdiag`. Ohne zweite Art zweimal dasselbe übergeben. Die
          log-Likelihood wird je Abschnitt gleicher Art aufsummiert und dann zusammengezählt.
        - `mit_x`: Zustände und Kovarianzen je Minute nach `xs`, `ps`; `mit_innov`:
          Innovationen und ihre Varianzen nach `innov`, `svar`; `mit_fd`: Übergänge je Minute
          (x⁻[i+1] = fk[i]·x[i] + dk[i]) nach `fk`, `dk`. Nicht verlangte Felder werden
          nicht angefasst.
        - `starts` (streng aufsteigend), `horizonte` (streng aufsteigend, in Minuten): freier
          Lauf ab dem gefilterten Zustand jedes Starts mit den Übergängen der folgenden
          Minuten; der Zustand `ia` nach jedem Horizont kommt nach `mittel[Start, Horizont]`
          (dazu 0 nach `varianz`). Felder vorher mit NaN füllen: Was über das Datenende
          reicht, bleibt unbelegt. Leere `starts`: keine Vorhersagen.
        Rückgabe: (log L, Anzahl Messungen)."""
        n = v.shape[0]
        stuetz = ok.shape[0] - 1  # Intervalle für v ∈ [0, 1]

        # ---- ein gemeinsames Arbeitsfeld (Moduldoku, Punkt 2); Matrizen flach, Zeile r ab
        # Index r·w, aufgefüllt mit Nullen
        ws = np.zeros(14 * nzw + 20 * w)
        o = 0
        xsr = ws[o:o + nzw]  # Stützstelle: A / 2^k
        o += nzw
        e1 = ws[o:o + 2 * nzw]  # Summe der Reihe, Block oben links (→ F); alt/neu im Wechsel
        o += 2 * nzw
        g1 = ws[o:o + 2 * nzw]  # Block oben rechts (→ G)
        o += 2 * nzw
        tt = ws[o:o + 2 * nzw]  # aktuelles Reihenglied; alt/neu im Wechsel
        o += 2 * nzw
        un = ws[o:o + nzw]
        o += nzw
        q = ws[o:o + nzw]  # Prozessrauschen
        o += nzw
        p = ws[o:o + nzw]  # Kovarianz
        o += nzw
        ft = ws[o:o + nzw]  # Fᵀ: ft[c·w + r] = F[r, c]
        o += nzw
        gt = ws[o:o + nzw]  # Gᵀ
        o += nzw
        t1 = ws[o:o + nzw]
        o += nzw
        bt = ws[o:o + 6 * w]  # Bᵀ: bt[e·w + r] = B[r, e]
        o += 6 * w
        bt_o = ws[o:o + 6 * w]
        o += 6 * w
        x = ws[o:o + w]  # Zustand
        o += w
        d = ws[o:o + w]  # Eingangsanteil G·(B·ein)
        o += w
        xt = ws[o:o + w]
        o += w
        kv = ws[o:o + w]  # Kalman-Verstärkung K
        o += w
        gv = ws[o:o + w]  # Spalte ia von I − K·H
        o += w
        mk = ws[o:o + w]  # 1 für alle Zustände außer ia
        o += w
        ein = ws[o:o + w]  # Eingänge [T_außen, Sonne, a, 1, v, T_Nachbarn]
        o += w
        ph = ws[o:o + w]
        o += w
        q_o = ws[o:o + nzw]  # Prozessrauschen bei offenem Fenster (am Ende: die Lage der
        # anderen Felder bleibt, wie sie war)
        am = np.empty((nz, nz))
        for r in range(nz):
            q[r * w + r] = qdiag[r] * qdiag[r]
            q_o[r * w + r] = qdiag_o[r] * qdiag_o[r]
            x[r] = x0[r]
            mk[r] = 0.0 if r == ia else 1.0
            for c_ in range(nz):
                p[r * w + c_] = p0[r, c_]
            for e_ in range(6):
                bt[e_ * w + r] = b[r, e_]
                bt_o[e_ * w + r] = b_o[r, e_]
        ein[3] = 1.0

        # ---- Vorhersagen ab Startpunkten: ein Verlauf je Start; es laufen erster … naechster−1
        ns = starts.shape[0]
        nh = horizonte.shape[0]
        if nh == 0:
            ns = 0
        hmax = horizonte[nh - 1] if ns > 0 else 0
        tr = np.zeros(max(ns, 1) * w)
        faellig = np.zeros(max(nh, 1), dtype=np.int64)  # je Horizont: nächster offener Start
        erster = 0
        naechster = 0

        v_alt = np.nan
        ll = 0.0
        ll_teil = 0.0
        n_mess = 0
        for i in range(n):
            if i > 0:
                offen = art[i - 1]
                if i > 1 and offen != art[i - 2]:  # neuer Abschnitt mit den anderen Matrizen
                    ll += ll_teil
                    ll_teil = 0.0
                    v_alt = np.nan
                vi = v[i - 1]
                if vi != v_alt:  # F, G zwischen den Stützstellen (wie raummodell._fg_in)
                    if offen:
                        a0x, fcx, gcx, okx = a0_o, fc_o, gc_o, ok_o
                    else:
                        a0x, fcx, gcx, okx = a0, fc, gc, ok
                    pos = min(max(vi, 0.0), 1.0) * stuetz
                    i0 = min(int(pos), stuetz - 1)
                    w_ = pos - i0
                    for j in (i0, i0 + 1):
                        if okx[j]:
                            continue
                        # ---- fehlende Stützstelle: F = e^A, G = ∫₀¹ e^(A s) ds, exakt
                        # gerechnet wie kalman.diskretisiere (Reihe, Skalieren und Quadrieren)
                        anteil = j / stuetz
                        norm = 0.0
                        for r in range(nz):
                            s = 0.0
                            for c_ in range(nz):
                                am[r, c_] = a0x[r, c_] + anteil * a1[r, c_]
                                s += abs(am[r, c_])
                            s += 1.0  # Eintrag der Einheitsmatrix im oberen rechten Block
                            norm = max(norm, s)
                        k = 0
                        while norm > 0.5:
                            norm /= 2.0
                            k += 1
                        skal = 2.0**k
                        c = 1.0 / skal
                        for z in range(2 * nzw):
                            e1[z] = 0.0
                            g1[z] = 0.0
                            tt[z] = 0.0
                        for r in range(nz):
                            for c_ in range(nz):
                                xsr[r * w + c_] = am[r, c_] / skal
                            e1[r * w + r] = 1.0
                            tt[r * w + r] = 1.0
                        alt = 0
                        neu = nzw
                        for glied in range(1, 17):
                            gl = float(glied)
                            kw = 1.0 / gl
                            for r in range(nz):
                                _zsd(tt, neu + r * w, tt, alt + r * w, 1, xsr, 0, gl, kw, nz, w)
                                _skal(un, r * w, tt, alt + r * w, c, gl, kw, w)
                            for r in range(nz):
                                _plus(e1, r * w, tt, neu + r * w, w)
                                _plus(g1, r * w, un, r * w, w)
                            alt, neu = neu, alt
                        alt = 0
                        neu = nzw
                        for _ in range(k):
                            for r in range(nz):
                                _zs(e1, neu + r * w, e1, alt + r * w, 1, e1, alt, nz, w)
                                _zsp(g1, neu + r * w, e1, alt + r * w, 1, g1, alt,
                                     g1, alt + r * w, nz, w)
                            alt, neu = neu, alt
                        for r in range(nz):
                            for c_ in range(nz):
                                fcx[j * nzw + c_ * w + r] = e1[alt + r * w + c_]
                                gcx[j * nzw + c_ * w + r] = g1[alt + r * w + c_]
                        okx[j] = True
                    for c_ in range(nz):
                        _misch(ft, c_ * w, 1.0 - w_, fcx, i0 * nzw + c_ * w,
                               w_, fcx, (i0 + 1) * nzw + c_ * w, w)
                        _misch(gt, c_ * w, 1.0 - w_, gcx, i0 * nzw + c_ * w,
                               w_, gcx, (i0 + 1) * nzw + c_ * w, w)
                    v_alt = vi
                ein[0] = t_aussen_o[i - 1] if offen else t_aussen[i - 1]
                ein[1] = sonne[i - 1]
                ein[2] = a_st[i - 1]
                ein[4] = vi
                ein[5] = t_nb[i - 1]
                # ---- Vorhersage: x ← F x + G·(B·ein), P ← F P Fᵀ + Q (kalman.vorhersage_in)
                if offen:
                    _zs(xt, 0, ein, 0, 1, bt_o, 0, 6, w)
                else:
                    _zs(xt, 0, ein, 0, 1, bt, 0, 6, w)  # xt = B·ein
                _zs(d, 0, xt, 0, 1, gt, 0, nz, w)  # d = G·xt
                _zsp(x, 0, x, 0, 1, ft, 0, d, 0, nz, w)  # x = F·x + d
                for r in range(nz):  # t1 = F·P
                    _zs(t1, r * w, ft, r, w, p, 0, nz, w)
                qx = q_o if offen else q
                for r in range(nz):  # P = t1·Fᵀ + Q
                    _zsp(p, r * w, t1, r * w, 1, ft, 0, qx, r * w, nz, w)
                if mit_fd:
                    for r in range(nz):
                        dk[i - 1, r] = d[r]
                        for c_ in range(nz):
                            fk[i - 1, r, c_] = ft[c_ * w + r]
                # ---- laufende Vorhersagen um dieselbe Minute weiter (ohne Messungen)
                if naechster > erster:
                    for j in range(erster, naechster):
                        _zsp(tr, j * w, tr, j * w, 1, ft, 0, d, 0, nz, w)
                    for hi in range(nh):  # je Horizont kann nur der älteste offene fällig sein
                        j = faellig[hi]
                        if j < naechster and i - starts[j] == horizonte[hi]:
                            mittel[j, hi] = tr[j * w + ia]
                            varianz[j, hi] = 0.0
                            faellig[hi] = j + 1
                    while erster < naechster and i - starts[erster] >= hmax:
                        erster += 1
            if not np.isnan(y[i]):
                # ---- Messupdate in Joseph-Form (kalman.aktualisiere_in):
                # P ← (I − K H) P (I − K H)ᵀ + K Kᵀ r². H greift genau den Zustand ia heraus;
                # Summanden mit dem Faktor 0 entfallen (Moduldoku, Punkt 5).
                rausch = sigma[i]
                rr = rausch * rausch
                for r in range(nz):
                    ph[r] = 0.0 + p[r * w + ia]  # P·Hᵀ
                s = (0.0 + ph[ia]) + rr
                hx = 0.0 + x[ia]
                e = y[i] - hx
                for r in range(nz):
                    kv[r] = ph[r] / s
                    x[r] = x[r] + kv[r] * e
                    gv[r] = (1.0 if r == ia else 0.0) - kv[r]
                for r in range(nz):  # t1 = (I − K H)·P
                    _zwei(t1, r * w, mk[r], p, r * w, gv[r], p, ia * w, w)
                for r in range(nz):  # P = t1·(I − K H)ᵀ + K Kᵀ r²
                    _joseph(p, r * w, t1, r * w, mk, gv, t1[r * w + ia], kv, kv[r], rr, w)
                if ll_maske[i]:
                    ll_teil += -0.5 * (LOG_2PI + np.log(s) + e * e / s)
                    n_mess += 1
                if mit_innov:
                    innov[i] = e
                    svar[i] = s
            if mit_x:
                for r in range(nz):
                    xs[i, r] = x[r]
                    for c_ in range(nz):
                        ps[i, r, c_] = p[r * w + c_]
            if naechster < ns and starts[naechster] == i:  # hier beginnt eine Vorhersage
                for r in range(nz):
                    tr[naechster * w + r] = x[r]
                naechster += 1
        ll += ll_teil
        return ll, n_mess

    @njit(cache=True, nogil=True)
    def vorhersagen(fk, dk, ia, starts, xs, ps, qdiag, horizonte, mit_varianz):
        """Vorhersage der Luft für mehrere Horizonte ab jedem Start mit den Übergängen je
        Minute aus dem Filterlauf (`mit_fd`), wie `raummodell.vorhersagen_mehrere`. Für
        Vorhersagen mit Varianz; ohne Varianz rechnet der Filterlauf sie selbst mit."""
        n = xs.shape[0]
        nh = horizonte.shape[0]
        hmax = horizonte[nh - 1]
        q = np.zeros((nz, nz))
        for r in range(nz):
            q[r, r] = qdiag[r] * qdiag[r]
        mittel = np.full((starts.shape[0], nh), np.nan)
        varianz = np.full((starts.shape[0], nh), np.nan)
        x = np.empty(nz)
        xt = np.empty(nz)
        p = np.zeros((nz, nz))
        t1 = np.empty((nz, nz))
        for j in range(starts.shape[0]):
            s0 = starts[j]
            for r in range(nz):
                x[r] = xs[s0, r]
                for c_ in range(nz):
                    p[r, c_] = ps[s0, r, c_] if mit_varianz else 0.0
            hi = 0
            for k in range(1, hmax + 1):
                i = s0 + k - 1
                if i >= n - 1:
                    break
                for r in range(nz):
                    s = 0.0
                    for c_ in range(nz):
                        s += fk[i, r, c_] * x[c_]
                    xt[r] = s + dk[i, r]
                for r in range(nz):
                    x[r] = xt[r]
                if mit_varianz:
                    for r in range(nz):
                        for c_ in range(nz):
                            s = 0.0
                            for z in range(nz):
                                s += fk[i, r, z] * p[z, c_]
                            t1[r, c_] = s
                    for r in range(nz):
                        for c_ in range(nz):
                            s = 0.0
                            for z in range(nz):
                                s += t1[r, z] * fk[i, c_, z]
                            p[r, c_] = s + q[r, c_]
                if k == horizonte[hi]:
                    mittel[j, hi] = x[ia]
                    varianz[j, hi] = p[ia, ia]
                    hi += 1
                    if hi >= nh:
                        break
        return mittel, varianz

    return filterlauf, vorhersagen


@cache
def kerne(nz: int):
    """(filterlauf, vorhersagen) für `nz` Zustände; übersetzt wird beim ersten Aufruf."""
    if not 1 <= nz <= MAX_ZUSTAENDE:
        raise ValueError(f"Kein fester Kern für {nz} Zustände")
    return _baue(nz)

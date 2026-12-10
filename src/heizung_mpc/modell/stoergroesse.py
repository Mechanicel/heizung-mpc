"""Störgrößen-Zustand je Minute: gefiltert und geglättet.

Der Zustand d (Strukturen …d und …dr) ist die unbekannte Zusatzwärme auf die Raumluft in
K/min, geschätzt nur aus den Fühlermeldungen.
- **gefiltert:** Schätzung aus den Meldungen bis zu dieser Minute – so viel weiß ein Regler.
- **geglättet:** Schätzung aus allen Meldungen, auch den späteren (Rauch-Tung-Striebel) – für
  die Analyse im Nachhinein.
Beide mit Standardabweichung. Bei 0,2-K-Stufen des Fühlers verschmiert ein Ereignis auf grob
15 bis 30 Minuten: Der Fühler meldet eine zusätzliche Wärme erst, wenn die Temperatur die
nächste Stufe erreicht.

Die Minutenreihe verrät, wann jemand zuhause ist. Sie gehört nur in die Datenbank und unter
`privat/` (CLAUDE.md, Regel 1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import raummodell as rm
from .raumdaten import RaumDaten
from .schaetzung import Modell


def glaette(xs: np.ndarray, ps: np.ndarray, fk: np.ndarray, dk: np.ndarray, q: np.ndarray
            ) -> tuple[np.ndarray, np.ndarray]:
    """Rauch-Tung-Striebel-Glättung. Eingang: gefilterte Zustände und Kovarianzen je Minute,
    Übergänge x⁻[i+1] = fk[i]·x[i] + dk[i], Prozessrauschen `q` (Standardabweichung je
    Zustand). Rückgabe: geglättete Zustände und Kovarianzen."""
    n = len(xs)
    xg, pg = xs.copy(), ps.copy()
    qm = np.diag(q * q)
    for i in range(n - 2, -1, -1):
        f = fk[i]
        x_vor = f @ xs[i] + dk[i]
        p_vor = f @ ps[i] @ f.T + qm
        c = np.linalg.solve(p_vor, f @ ps[i]).T  # P Fᵀ P⁻⁻¹ (p_vor ist symmetrisch)
        xg[i] = xs[i] + c @ (xg[i + 1] - x_vor)
        pg[i] = ps[i] + c @ (pg[i + 1] - p_vor) @ c.T
    return xg, pg


# Detektor (PLAN.md „Unerklärte Wärme erklären“, Schritt 4): Rauschen der Störgröße fest und in
# allen Räumen gleich, 0,13 K/h je √min. Damit wandert sie in 45 min um etwa 0,9 K/h: Ein
# Sprung von 1 K/h wird in 30 bis 60 min sichtbar, ohne dass die Reihe jeder Fühlerstufe folgt.
Q_DETEKTOR = 0.13 / 60.0


def detektor_modell(m: Modell) -> Modell:
    """Dasselbe Modell mit Störgröße als Random Walk und festem Rauschen `Q_DETEKTOR`; alle
    anderen Größen bleiben. Nur zur Analyse, nicht für die Vorhersage."""
    name = rm.struktur_name(m.struktur.name.removesuffix("dr").removesuffix("d")
                            if "d" in m.struktur.zustaende else m.struktur.name, stoer="d")
    return Modell(rm.STRUKTUREN[name], m.werte | {"q_d": Q_DETEKTOR})


def verlauf(d: RaumDaten, m: Modell) -> pd.DataFrame:
    """Störgröße je Minute in K/h: gefiltert und geglättet, je mit Standardabweichung."""
    s = m.struktur
    if "d" not in s.zustaende:
        raise ValueError(f"Struktur {s.name} hat keinen Störgrößen-Zustand.")
    i_d = s.zustaende.index("d")
    xs, ps, fk, dk = m.filter_mit_uebergaengen(d)
    xg, pg = glaette(xs, ps, fk, dk, rm.rauschen(s, m.werte))
    erg = pd.DataFrame({
        "gefiltert": 60.0 * xs[:, i_d],
        "sd_gefiltert": 60.0 * np.sqrt(np.clip(ps[:, i_d, i_d], 0.0, None)),
        "geglaettet": 60.0 * xg[:, i_d],
        "sd_geglaettet": 60.0 * np.sqrt(np.clip(pg[:, i_d, i_d], 0.0, None)),
    }, index=d.index)
    if "w" in s.zustaende:  # geschätzter Wandspeicher (°C), für den Rückprall-Test
        erg["wand"] = xg[:, s.zustaende.index("w")]
    return erg


# Störprofil (PLAN.md „Störprofil“, festgelegt vor dem ersten Lauf)
TAGE_HALB = 7.0  # nach so vielen Tagen zählt das gelernte Profil zur Hälfte (Schrumpfung zu 0)
ANLAUF_MIN = 120  # so lange nach dem Pausenende der Hausheizung wird nicht gelernt


def lerne_profil(d: RaumDaten, m: Modell, train: tuple[pd.Timestamp, pd.Timestamp],
                 art: str = "alle") -> dict[str, float]:
    """Störprofil eines Raums aus den Trainingstagen: erwartete Zusatzwärme je Uhrzeit in K/h
    (Schlüssel wie `rm.stoerprofil_schluessel`), dazu `sp_steigung` (K/h je Einheit a(t),
    der abgezogene Anteil, nur zur Auswertung).

    1. Detektor-Reihe (Störgröße als Random Walk, festes Rauschen, geglättet) auf dem Modell
       `m` – nur über die Trainingstage, damit kein Wert vom Testtag einfließt.
    2. Der Anteil, der mit a(t) läuft, wird abgezogen (Ausgleichsgerade): Tag-Nacht-Stufe
       und Anlauf der Hausheizung gehören ins Modell, nicht ins Profil.
    3. Nicht gelernt wird in Minuten mit bekannten Ereignissen (alles, was auch aus dem Fit
       fällt: Fenster, Lüften, Kochen, Ausschlüsse, stummer Fühler; dazu die halbe Stunde
       nach dem Lüften und „Lüften erkannt“) und in den `ANLAUF_MIN` Minuten nach dem
       Pausenende der Hausheizung.
    4. Mittel je Abschnitt und Tag, dann über die Tage, zu 0 geschrumpft mit n / (n +
       `TAGE_HALB`), n = Zahl der Tage mit Werten im Abschnitt. Abschnitte ohne Werte: 0.
    `art`: "alle" = eine Kurve, Mittel über die Tage; "getrennt" = eigene Kurven für Werktage
    (Mo–Fr) und Wochenende; "haus" = eine Kurve, Median über die Tage – was an den meisten
    Tagen da ist. Wärme, die nur an manchen Tagen kommt (Menschen, Geräte), hebt den Median
    kaum und bleibt so aus dem Profil."""
    if art not in rm.STOERPROFIL_GRUPPEN:
        raise ValueError(f"Unbekannte Art des Störprofils: {art}")
    faktor = m.werte["k_steig"] + m.werte.get("k_nw", 0.0)
    if faktor < rm.STOERPROFIL_FAKTOR_MIN:
        raise ValueError(f"{d.kuerzel}: kein Eingang ∝ a(t) (k_steig + k_nw = 0) – das "
                         "Störprofil lässt sich in diesem Raum nicht einspeisen.")
    t, steigung = tageswerte(d, m, train)
    t["gruppe"] = np.where(t["wochenende"], "e", "w") if art == "getrennt" else "a"
    je_tag = t.groupby(["gruppe", "abschnitt", "tag"])["wert"].mean()
    gruppen = je_tag.groupby(level=[0, 1])
    mittel = gruppen.median() if art == "haus" else gruppen.mean()
    n = gruppen.size()
    geschrumpft = (mittel * n / (n + TAGE_HALB)).to_dict()
    erg = {"sp_steigung": steigung}
    for gruppe in rm.STOERPROFIL_GRUPPEN[art]:
        for i, name in enumerate(rm.stoerprofil_schluessel(gruppe)):
            erg[name] = float(geschrumpft.get((gruppe, i), 0.0))
    return erg


def tageswerte(d: RaumDaten, m: Modell, train: tuple[pd.Timestamp, pd.Timestamp]
               ) -> tuple[pd.DataFrame, float]:
    """Schritte 1 bis 3 von `lerne_profil`: die Minuten, aus denen gelernt wird, als Tabelle
    (wochenende, abschnitt, tag, wert = unerklärte Wärme in K/h ohne den Anteil ∝ a(t)),
    dazu die abgezogene Steigung."""
    dt = d.ausschnitt(*train)
    ohne = {n: v for n, v in m.werte.items() if not n.startswith("sp_")}
    det = detektor_modell(Modell(m.struktur, ohne))
    reihe = verlauf(dt, det)["geglaettet"].to_numpy()
    a = det.a_verlauf(dt)

    def spalte(name: str) -> np.ndarray:
        return (dt.df[name].fillna(False).to_numpy(dtype=bool)
                if name in dt.df.columns and len(dt.df) == len(dt.u)
                else np.zeros(len(dt.u), dtype=bool))

    ereignis = ~dt.fit_ok | spalte("nach_lueften") | dt.lueften_erkannt()[0]
    anlauf = np.mod(dt.minute_tag - 60.0 * m.werte["p_ende"], 1440.0) < ANLAUF_MIN
    ok = np.isfinite(reihe) & ~ereignis
    steigung = 0.0
    if ok.sum() > 10 and np.std(a[ok]) > 0:
        steigung = float(np.polyfit(a[ok], reihe[ok], 1)[0])
    rest = reihe - steigung * (a - (a[ok].mean() if ok.any() else 0.0))
    gut = ok & ~anlauf
    t = pd.DataFrame({
        "wochenende": np.asarray(dt.index.day_of_week >= 5),
        "abschnitt": (dt.minute_tag // rm.STOERPROFIL_MIN).astype(int),
        "tag": np.asarray(dt.index.strftime("%Y-%m-%d")), "wert": rest})[gut]
    return t.copy(), steigung


ERHOEHT = 0.2  # K/h über dem „Haus“-Wert des Abschnitts: ab hier gilt „Zusatzwärme da“


def muster(d: RaumDaten, m: Modell, train: tuple[pd.Timestamp, pd.Timestamp]) -> pd.DataFrame:
    """Wann kommt Wärme, die nicht jeden Tag da ist? Je Tagesart (Werktag/Wochenende) und
    Abschnitt: Zahl der Tage mit Werten, Anteil der Tage, an denen die unerklärte Wärme um
    mehr als `ERHOEHT` über dem Median aller Tage („Haus“) liegt, und die mittlere Stärke an
    diesen Tagen (K/h). Nur zur Auswertung – ein Muster hier passt zu Anwesenheit."""
    t, _steigung = tageswerte(d, m, train)
    je_tag = t.groupby(["wochenende", "abschnitt", "tag"])["wert"].mean().reset_index()
    haus = je_tag.groupby("abschnitt")["wert"].median()
    je_tag["mehr"] = je_tag["wert"] - je_tag["abschnitt"].map(haus)
    je_tag["da"] = je_tag["mehr"] > ERHOEHT
    g = je_tag.groupby(["wochenende", "abschnitt"])
    staerke = je_tag[je_tag["da"]].groupby(["wochenende", "abschnitt"])["mehr"].mean()
    return pd.DataFrame({"tage": g.size(), "anteil": g["da"].mean(),
                         "staerke": staerke}).reset_index()


def heizleistung_voll(m: Modell, t_raum: float = 20.0) -> float:
    """Bezugsgröße für den Anteil: Dauerleistung des Heizkörpers auf die Luft in K/h bei
    Ventil 100 %, voller Hausheizung und der Raumtemperatur `t_raum` (eingeschwungen)."""
    w = m.werte
    if "h" not in m.struktur.zustaende:
        return 60.0 * w["p_heiz"]
    k_lade, k_hl = 1.0 / w["tau_lade"], 1.0 / w["tau_hk"]
    return 60.0 * k_hl * w["r_h"] * k_lade * (rm.T_VOR - t_raum) / (k_lade + k_hl)


def um_heizende(reihe: np.ndarray, u: np.ndarray, vor: int = 30, nach: int = 120,
                pause: int = 10) -> tuple[np.ndarray, np.ndarray, int]:
    """Ereignisgemittelter Verlauf um das Ende jeder Heizphase (Pausen bis `pause` min zählen
    zur Phase): Minuten relativ zum Ende, Mittel der Reihe abzüglich ihres Werts beim
    Heizbeginn, Zahl der Ereignisse. Springt die Störgröße regelmäßig nach dem Heizen, steckt
    der Fehler im Heizkörper des Modells, nicht in einer Störung."""
    offen = np.flatnonzero(u > 0)
    zeit = np.arange(-vor, nach + 1)
    if len(offen) == 0:
        return zeit, np.full(len(zeit), np.nan), 0
    neu = np.r_[True, np.diff(offen) > pause + 1]
    starts = offen[neu]
    enden = np.r_[offen[np.flatnonzero(neu)[1:] - 1], offen[-1]] + 1
    zeilen = []
    for j, (a, e) in enumerate(zip(starts, enden, strict=True)):
        bis = starts[j + 1] if j + 1 < len(starts) else len(u)
        if e - vor < 0 or e + nach >= len(reihe):
            continue
        z = reihe[e - vor:e + nach + 1] - reihe[a]
        z[max(bis - (e - vor), 0):] = np.nan  # ab dem nächsten Heizen nicht mehr mitteln
        zeilen.append(z)
    if not zeilen:
        return zeit, np.full(len(zeit), np.nan), 0
    with np.errstate(invalid="ignore"):
        mittel = np.nanmean(np.vstack(zeilen), axis=0)
    return zeit, mittel, len(zeilen)

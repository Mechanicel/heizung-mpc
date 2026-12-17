"""Die aktiven Modelle als Datei im Repo (config/aktive_modelle.toml) und ihr Nachtraining.

Die Datei legt je Raum das „Rezept“ fest (`modell/rezept.py`): Struktur, Zusatzparameter,
Variante des Totbereichs, was im Nachtraining fest bleibt, und Startwerte; bei Bedarf auch
Schätzung mit Priors (`prior`), weitere feste gemeinsame Größen (`fest`), die Horizonte des
Nachtrainings (`nachtraining`) und eigene Grenzen (`[<Raum>.grenzen]`). Sie enthält nur
Modellgrößen, keine persönlichen Daten. „Aktivieren“ heißt: diese Datei ändern und committen.

Jede Instanz (Entwicklung, Prod) schätzt die Parameter aus ihren eigenen Daten:
`nachtrainieren` trainiert jedes Rezept mit allen Tagen bis heute 00:00 Uhr und setzt das
Ergebnis als aktives Modell. Fest bleiben die Struktur und die gemeinsamen Parameter der
Hausheizung (Pause, Anlauf, Tagesgang) aus der Datei.

Sicherung (Vorgabe des Nutzers vom 10.12.): Das neue Modell wird nur aktiv, wenn es den Vortag
nicht schlechter vorhersagt als das bisherige – mittlere Abweichung nach 60 min, Starts „mit
Änderung“, höchstens `RAND_K` schlechter. Sonst bleibt das bisherige aktiv, und der Grund steht
beim Lauf und beim abgelehnten Modell. Größen, die sich gegenüber dem bisherigen Modell um
mehr als Faktor `SPRUNG_FAKTOR` ändern, werden gemeldet. Gilt nur, wenn das Rezept des Raums
dasselbe ist wie beim bisherigen Modell: Ein geändertes Rezept ist eine Entscheidung des
Nutzers und wird immer aktiv. Einschränkung: Das neue Modell kennt den Vortag aus dem
Training, das bisherige nicht – die Sicherung fängt deshalb nur grobe Ausreißer.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from . import db
from .db import modelle as dbm
from .entitaeten import RAEUME, RAEUME_MIT_VERLAUF, RAUM_BEGINN
from .konfig import REPO_KONFIG, TZ
from .modell import raummodell as rm
from .modell.mehrschritt import situationen, startpunkte, ziele
from .modell.modellbau import kalibrier_text
from .modell.raumdaten import RaumDaten, lade_raumdaten, zwischenspeicher
from .modell.rezept import GEMEINSAM, Rezept, beginn, trainiere_rezept
from .modell.schaetzung import Modell

DATEI = REPO_KONFIG / "aktive_modelle.toml"
RAND_K = 0.02  # so viel schlechter darf das neue Modell den Vortag höchstens vorhersagen (K)
MIN_STARTS = 5  # weniger Starts am Vortag: kein Urteil
# so viele Daten braucht ein Raum mindestens; ein eingemessener Raum (RAUM_BEGINN) kommt mit
# den Pulsen seines Einmess-Tags aus (Entscheidung des Nutzers vom 17.12.)
MIN_DATEN = pd.Timedelta(days=3)
MIN_DATEN_EINGEMESSEN = pd.Timedelta(hours=18)
SPRUNG_FAKTOR = 2.0  # Änderung einer Größe gegenüber dem bisherigen Modell, die gemeldet wird
HORIZONT_SICHERUNG = 60  # Minuten


def lade_rezepte(datei: Path | None = None) -> dict[str, Rezept]:
    daten = tomllib.loads((datei or DATEI).read_text(encoding="utf-8"))
    erg = {}
    for k in RAEUME:
        if k not in daten:
            continue
        r = daten[k]
        erg[k] = Rezept(name=r.get("variante", "aktiv"), struktur=r["struktur"],
                        zusatz=tuple(r.get("zusatz", [])),
                        start={n: float(v) for n, v in r["start"].items()},
                        nachtraining_fest=tuple(r.get("nachtraining_fest", [])),
                        modell_id=int(r.get("herkunft_modell", 0)),
                        totbereich=r.get("totbereich", ""),
                        prior=bool(r.get("prior", False)),
                        fest=tuple(r.get("fest", [])),
                        nachtraining=tuple(int(h) for h in r.get("nachtraining", (30, 60))),
                        grenzen=({n: [float(lo), float(hi)]
                                  for n, (lo, hi) in r["grenzen"].items()}
                                 if r.get("grenzen") else None),
                        stoerprofil=str(r.get("stoerprofil", "")))
    return erg


def lade_rezepte_mit_verlauf(datei: Path | None = None) -> dict[str, Rezept]:
    """Die Rezepte der Räume mit dem ganzen Verlauf (für die Auswertungen im Labor)."""
    return {k: r for k, r in lade_rezepte(datei).items() if k in RAEUME_MIT_VERLAUF}


def schreibe_rezepte(rezepte: dict[str, Rezept], datei: Path | None = None) -> Path:
    """Rezepte als TOML schreiben (Werte auf 6 gültige Stellen). `prior`, `fest`,
    `nachtraining`, `grenzen` und `stoerprofil` stehen nur in der Datei, wenn sie vom Standard
    abweichen."""
    zahl = lambda v: repr(float(f"{v:.6g}"))
    z = ["# Aktive Modelle je Raum: Struktur, Variante und Startwerte (nur Modellgrößen).",
         "# „Aktivieren“ = diese Datei ändern und committen. Jede Instanz schätzt die Parameter",
         "# aus ihren eigenen Daten (heizung-mpc nachtraining); Struktur und die gemeinsamen",
         "# Parameter der Hausheizung bleiben wie hier angegeben.", ""]
    for k, r in rezepte.items():
        liste = lambda x: "[" + ", ".join(f'"{n}"' for n in x) + "]"
        z += [f"[{k}]", f'variante = "{r.name}"', f'struktur = "{r.struktur}"',
              f"zusatz = {liste(r.zusatz)}", f'totbereich = "{r.totbereich}"',
              f"nachtraining_fest = {liste(r.nachtraining_fest)}",
              f"herkunft_modell = {r.modell_id}"]
        if r.prior:
            z.append("prior = true")
        if r.fest:
            z.append(f"fest = {liste(r.fest)}")
        if tuple(r.nachtraining) != (30, 60):
            z.append("nachtraining = [" + ", ".join(str(int(h)) for h in r.nachtraining) + "]")
        if r.stoerprofil:
            z.append(f'stoerprofil = "{r.stoerprofil}"')
        z += ["", f"[{k}.start]"]
        z += [f"{n} = {zahl(v)}" for n, v in sorted(r.start.items())
              if isinstance(v, (int, float))]
        z.append("")
        if r.grenzen:
            z += [f"[{k}.grenzen]"]
            z += [f"{n} = [{zahl(lo)}, {zahl(hi)}]" for n, (lo, hi) in sorted(r.grenzen.items())]
            z.append("")
    datei = datei or DATEI
    datei.parent.mkdir(parents=True, exist_ok=True)
    datei.write_text("\n".join(z), encoding="utf-8")
    return datei


def trainingsende(jetzt: pd.Timestamp | None = None) -> pd.Timestamp:
    """Heute 00:00 Uhr (lokal): trainiert wird mit allen vollständigen Tagen davor."""
    return (jetzt or pd.Timestamp.now(tz=TZ)).tz_convert(TZ).normalize()


def spruenge(struktur: str, zusatz: tuple[str, ...] | list[str], alt: dict[str, float],
             neu: dict[str, float]) -> dict[str, tuple[float, float]]:
    """Größen des Modells, die sich gegenüber dem bisherigen um mehr als Faktor
    `SPRUNG_FAKTOR` geändert haben: Name → (bisher, neu). Die Abweichungen des Totbereichs je
    Kalibrier-Abschnitt zählen nicht (sie liegen um 0); Größen, die null sein dürfen, zählen
    erst ab 1 % ihres Bereichs."""
    erg = {}
    for n in dict.fromkeys((*rm.STRUKTUREN[struktur].parameter, *zusatz)):
        if n not in alt or n not in neu or n not in rm.NAMEN or n.startswith("u0_d"):
            continue
        p = rm.PARAMETER[rm.NAMEN.index(n)]
        a, b = abs(float(alt[n])), abs(float(neu[n]))
        boden = 0.0 if p.log else 0.01 * (p.hi - p.lo)
        if max(a, b) > boden and max(a, b) > SPRUNG_FAKTOR * max(min(a, b), boden):
            erg[n] = (float(alt[n]), float(neu[n]))
    return erg


def vortag_fehler(d: RaumDaten, m: Modell, von: pd.Timestamp, bis: pd.Timestamp
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Betrag des Fehlers der Vorhersage nach `HORIZONT_SICHERUNG` Minuten je Start in
    [von, bis) (Auswahl „realistisch“, tatsächliche Ventilbefehle) und ob der Start „mit
    Änderung“ ist."""
    st = startpunkte(d, von, bis, schritt=10, hmax=HORIZONT_SICHERUNG, realistisch=True)
    if len(st) == 0:
        return np.empty(0), np.empty(0, dtype=bool)
    hor = np.array([HORIZONT_SICHERUNG], dtype=np.int64)
    mu, _ = m.vorhersage(d, st, False, hor)
    return (np.abs(mu[:, 0] - ziele(d, st, hor)[:, 0]),
            situationen(d, st)["Änderung"].to_numpy(dtype=bool))


def pruefe_vortag(d: RaumDaten, alt: Modell, neu: Modell, ende: pd.Timestamp) -> dict:
    """Sicherung beim Nachtraining: Sagt das neue Modell den Tag vor `ende` nicht schlechter
    vorher als das bisherige? Verglichen wird die mittlere Abweichung auf denselben Starts
    „mit Änderung“ (bei weniger als `MIN_STARTS` solchen Starts auf allen); ohne genug Starts
    gibt es kein Urteil, und das neue Modell wird aktiv."""
    von = ende - pd.Timedelta(days=1)
    f_alt, aenderung = vortag_fehler(d, alt, von, ende)
    f_neu, _ = vortag_fehler(d, neu, von, ende)
    ok = np.isfinite(f_alt) & np.isfinite(f_neu)
    auswahl, art = aenderung & ok, "mit Änderung"
    if auswahl.sum() < MIN_STARTS:
        auswahl, art = ok, "alle Starts"
    n = int(auswahl.sum())
    if n < MIN_STARTS:
        return {"aktivieren": True, "starts": n, "auswahl": art,
                "grund": "zu wenige Starts am Vortag für einen Vergleich"}
    a, b = float(f_alt[auswahl].mean()), float(f_neu[auswahl].mean())
    aktivieren = b <= a + RAND_K
    zahl = lambda x: f"{x:.3f}".replace(".", ",")
    return {"aktivieren": aktivieren, "starts": n, "auswahl": art, "alt": a, "neu": b,
            "grund": (f"Vortag ({art}, {n} Starts, {HORIZONT_SICHERUNG} min): neu {zahl(b)} K, "
                      f"bisher {zahl(a)} K" + ("" if aktivieren else
                                               f" – mehr als {zahl(RAND_K)} K schlechter"))}


def _sprung_text(sp: dict[str, tuple[float, float]]) -> str:
    return ", ".join(f"{n} {a:.3g} → {b:.3g}" for n, (a, b) in sp.items())


# so wurden alle Modelle trainiert, bei denen die Angabe noch nicht im Modell steht
ALT_NACHTRAINING_FEST = ("fuehler_versatz", "k_nw")


def rezept_gleich(bisher: dict | None, r: Rezept) -> bool:
    """Wurde das bisher aktive Modell mit demselben Rezept trainiert? Verglichen werden
    Struktur, Variante und die im Nachtraining festen Größen. Ein geändertes Rezept ist eine
    Entscheidung des Nutzers: Sein Modell wird ohne die Sicherung aktiv."""
    if bisher is None:
        return False
    z = bisher["zusatz"] or {}
    return (bisher["struktur"] == r.struktur and z.get("variante") == r.name
            and tuple(z.get("nachtraining_fest", ALT_NACHTRAINING_FEST))
            == tuple(r.nachtraining_fest))


def nachtrainieren(eng, raeume: list[str] | None = None, ausgabe=print,
                   rezepte: dict[str, Rezept] | None = None,
                   ende: pd.Timestamp | None = None, sicherung: bool = True) -> dict[str, int]:
    """Aktive Rezepte auf den eigenen Daten neu schätzen und als aktive Modelle speichern –
    mit `sicherung` nur, wenn das neue Modell den Vortag nicht schlechter vorhersagt als das
    bisherige (siehe Moduldoku). Rückgabe: ID des neuen Modells je Raum (auch wenn es nicht
    aktiv wurde)."""
    rezepte = rezepte or lade_rezepte()
    raeume = [k for k in (raeume or list(RAEUME)) if k in rezepte]
    bis = ende or trainingsende()
    ids = {}
    abgelehnt, gesprungen = [], []
    # geladene Minuten behalten: jeder Raum braucht auch die Fühler der anderen Räume
    with db.lauf(eng, "nachtraining", {"raeume": raeume, "bis": str(bis)}) as lauf, \
            zwischenspeicher():
        for k in raeume:
            r = rezepte[k]
            train = (beginn(k), bis)
            d = lade_raumdaten(k, eng=eng)
            genug = MIN_DATEN_EINGEMESSEN if k in RAUM_BEGINN else MIN_DATEN
            if min(d.index[-1], bis) < train[0] + genug:
                ausgabe(f"  {k}: zu wenig Daten für das Training, übersprungen")
                continue
            bisher = dbm.lade_final(eng, k)
            werte, werte_ml, c = trainiere_rezept(d, r, train)
            gem = [n for n in GEMEINSAM if n in r.start]
            zusatz = {"zusatz": list(r.zusatz), "werte_ml": werte_ml, "variante": r.name,
                      "quelle": "nachtraining", "gemeinsam_fest": gem,
                      "nachtraining_fest": list(r.nachtraining_fest),
                      "train": [str(t) for t in train]}
            aktivieren = True
            gleich = rezept_gleich(bisher, r)
            if sicherung and gleich:
                sp = spruenge(r.struktur, r.zusatz, bisher["werte"], werte)
                urteil = pruefe_vortag(d, Modell(rm.STRUKTUREN[r.struktur], bisher["werte"]),
                                       Modell(rm.STRUKTUREN[r.struktur], werte), train[1])
                aktivieren = urteil["aktivieren"]
                zusatz |= {"sicherung": urteil, "spruenge": {n: list(v) for n, v in sp.items()}}
                if sp:
                    gesprungen.append(f"{k}: {_sprung_text(sp)}")
                    ausgabe(f"  {k}: Sprung um mehr als Faktor {SPRUNG_FAKTOR:g} gegenüber "
                            f"Modell #{bisher['id']}: {_sprung_text(sp)}")
                if not aktivieren:
                    zusatz["abgelehnt"] = urteil["grund"]
                    abgelehnt.append(f"{k} ({urteil['grund']})")
            ids[k] = dbm.speichere_final(
                lauf.conn, lauf.id, k, r.struktur, werte, c, zusatz, train,
                versuch=None if aktivieren else "abgelehnt (Nachtraining)",
                aktiv_setzen=aktivieren)
            if aktivieren:
                ausgabe(f"  {k}: Modell #{ids[k]} ({r.name}, {r.struktur}) trainiert bis "
                        f"{train[1]:%d.%m. %H:%M}"
                        + (f" – {zusatz['sicherung']['grund']}" if "sicherung" in zusatz else ""))
            else:
                ausgabe(f"  {k}: Modell #{ids[k]} NICHT aktiviert, #{bisher['id']} bleibt aktiv "
                        f"– {zusatz['abgelehnt']}")
            ausgabe(kalibrier_text(k, c))
        lauf.melde(f"{len(ids) - len(abgelehnt)} Räume nachtrainiert bis {bis:%d.%m.}"
                   + ("; nicht aktiviert: " + "; ".join(abgelehnt) if abgelehnt else "")
                   + ("; Sprünge über Faktor 2: " + "; ".join(gesprungen) if gesprungen
                      else ""))
    return ids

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
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pandas as pd

from . import db
from .db import modelle as dbm
from .entitaeten import RAEUME
from .konfig import REPO_KONFIG, TZ
from .modell.modellbau import kalibrier_text
from .modell.raumdaten import lade_raumdaten, zwischenspeicher
from .modell.rezept import BEGINN, GEMEINSAM, Rezept, trainiere_rezept

DATEI = REPO_KONFIG / "aktive_modelle.toml"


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


def nachtrainieren(eng, raeume: list[str] | None = None, ausgabe=print,
                   rezepte: dict[str, Rezept] | None = None,
                   ende: pd.Timestamp | None = None) -> dict[str, int]:
    """Aktive Rezepte auf den eigenen Daten neu schätzen und als aktive Modelle speichern.
    Rückgabe: Modell-ID je Raum."""
    rezepte = rezepte or lade_rezepte()
    raeume = [k for k in (raeume or list(RAEUME)) if k in rezepte]
    train = (BEGINN, ende or trainingsende())
    ids = {}
    # geladene Minuten behalten: jeder Raum braucht auch die Fühler der anderen Räume
    with db.lauf(eng, "nachtraining", {"raeume": raeume, "bis": str(train[1])}) as lauf, \
            zwischenspeicher():
        for k in raeume:
            r = rezepte[k]
            d = lade_raumdaten(k, eng=eng)
            if d.index[-1] < train[0] + pd.Timedelta(days=3):
                ausgabe(f"  {k}: zu wenig Daten für das Training, übersprungen")
                continue
            werte, werte_ml, c = trainiere_rezept(d, r, train)
            gem = [n for n in GEMEINSAM if n in r.start]
            ids[k] = dbm.speichere_final(
                lauf.conn, lauf.id, k, r.struktur, werte, c,
                {"zusatz": list(r.zusatz), "werte_ml": werte_ml, "variante": r.name,
                 "quelle": "nachtraining", "gemeinsam_fest": gem,
                 "train": [str(t) for t in train]}, train, aktiv_setzen=True)
            ausgabe(f"  {k}: Modell #{ids[k]} ({r.name}, {r.struktur}) trainiert bis "
                    f"{train[1]:%d.%m. %H:%M}")
            ausgabe(kalibrier_text(k, c))
        lauf.melde(f"{len(ids)} Räume nachtrainiert bis {train[1]:%d.%m.}")
    return ids

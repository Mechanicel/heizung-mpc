"""Diagnose der aktiven Endmodelle: Residuen, Informationsgehalt, Profil-Likelihood.

Es wird kein neues Modell gebaut. Ergebnisse stehen in `modelle` (Stufen 'diagnose' und
'profil', je Raum) und werden von Bericht und Oberfläche gelesen.
"""

from __future__ import annotations

from .. import db
from ..db import modelle as dbm
from . import diagnose as dg
from . import profil
from .modellbau import _parallel
from .raumdaten import TRAIN, lade_raumdaten


def _w_residuen(k: str) -> dict:
    eng = db.engine()
    fin = dbm.lade_final(eng, k)
    d = lade_raumdaten(k, eng=eng)
    m = dg.modell_aus_final(fin, ml=True)
    res = dg.standardisierte_residuen(d, m)
    befunde = dg.phasenbefunde(res)
    acfs = {}
    for ph in dg.PHASEN:
        z = res["z"].to_numpy() if ph == "alle" else res.loc[res[ph], "z"].to_numpy()
        if len(z) >= 30:
            acfs[ph] = [float(x) for x in dg.acf(z)]
    f, c, band = dg.kumuliertes_periodogramm(res["z"].to_numpy())
    schritt = max(1, len(f) // 150)
    return {"k": k, "modell_id": fin["id"], "struktur": fin["struktur"],
            "befunde": [vars(b) for b in befunde], "acf": acfs,
            "periodogramm": {"f": [float(x) for x in f[::schritt]],
                             "c": [float(x) for x in c[::schritt]], "band": float(band)},
            "info": dg.informationsgehalt(d), "n_residuen": len(res),
            "referenz": dg.referenz_simulation(d, m)}


def _w_profil(k: str) -> dict:
    prot: list[str] = []
    eng = db.engine()
    fin = dbm.lade_final(eng, k)
    ml = {**fin["werte"], **fin["zusatz"]["werte_ml"]}
    d = lade_raumdaten(k, eng=eng)
    erg = profil.profile_raum(d, fin["struktur"], ml, tuple(fin["zusatz"]["zusatz"]),
                              ausgabe=prot.append)
    return {"k": k, "modell_id": fin["id"], "struktur": fin["struktur"], **erg,
            "protokoll": prot}


def diagnostiziere(eng, raeume: list[str], mit_profil: bool = True, kerne: int | None = None,
                   ausgabe=print) -> None:
    with db.lauf(eng, "diagnose", {"raeume": raeume, "profil": mit_profil}) as lauf:
        ausgabe("Residuen und Informationsgehalt …")
        for r in _parallel(_w_residuen, [(k,) for k in raeume], kerne or len(raeume), ausgabe):
            dbm.speichere_stufe(lauf.conn, lauf.id, r["k"], "diagnose", r, TRAIN)
        if mit_profil:
            ausgabe("Profil-Likelihood (je Raum ein Prozess, dauert) …")
            for r in _parallel(_w_profil, [(k,) for k in raeume], kerne or len(raeume), ausgabe):
                dbm.speichere_stufe(lauf.conn, lauf.id, r["k"], "profil", r, TRAIN)
        lauf.melde(f"{len(raeume)} Räume diagnostiziert")

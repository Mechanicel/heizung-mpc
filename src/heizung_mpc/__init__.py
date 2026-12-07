"""Raummodell und modellprädiktive Regelung (MPC) für Heizkörperthermostate."""

import os as _os

__version__ = "0.1.0"

# Ein Thread je Prozess für die Rechenbibliotheken (BLAS/OpenMP in numpy und scipy). Sonst
# startet jede von ihnen in jedem Prozess einen Hilfs-Thread je Kern. Unsere Matrizen sind
# winzig (im Optimierer höchstens 20×20), die Hilfs-Threads rechnen nichts, drehen aber nach
# jedem Aufruf kurz leer weiter und nehmen den Rechenprozessen die Kerne weg (gemessen: ein
# Nachtraining belegte 2,6 Kerne für die Arbeit von einem). Das muss vor dem ersten Import
# von numpy gesetzt sein; Rechenprozesse erben es. Wer es anders will, setzt die Variablen
# vor dem Start selbst.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_name, "1")

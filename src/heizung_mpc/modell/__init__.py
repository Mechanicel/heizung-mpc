"""Physikalisches Raummodell: Aufbau, Schätzung, Endabstimmung.

- `kalman`: modellunabhängige Bausteine des Kalman-Filters (numba)
- `raummodell`: Strukturen (L, LH, LHW …), Parameter, Hausheizung, numba-Kern
- `raumdaten`: Eingänge und Messungen eines Raums, Trainings- und Testzeiträume
- `schaetzung`: Modell, Maximum-Likelihood-Fit, LR-Test, Vorwärtsauswahl
- `mehrschritt`: Endabstimmung auf die 30/60-min-Vorhersage, Kalibrierung der Intervalle
- `modellbau`: alle Stufen A–E für alle Räume (parallel), Endmodelle in der Datenbank
- `blueprint`: Nachbildung des heutigen Modells als Vergleich
"""

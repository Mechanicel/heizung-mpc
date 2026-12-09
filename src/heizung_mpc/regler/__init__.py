"""Direkte Steuerung mit dem Modell (PLAN.md „Direkte Steuerung mit dem Modell“).

Der Regler setzt je Raum einzelne Heizpulse: eine Ventilöffnung für eine sekundengenaue Dauer,
dann zu. Er läuft als eigener Dienst (`heizung-mpc regler`) und steuert nur Räume, deren
Schalter „Modell steuert“ in Home Assistant an ist; sonst plant und protokolliert er nur.

- `namen`     Namen der Helfer und des Puls-Skripts aus der privaten Konfiguration
- `schreiben` die einzigen Aufrufe, die in Home Assistant etwas ändern (Erlaubnisliste)
- `planer`    Wahl des Pulses aus der Vorhersage des aktiven Modells (rein rechnerisch)
- `abbruch`   Abbruch-Kriterien, nach denen ein Raum an den Blueprint zurückgeht
- `dienst`    die Schleife: Daten holen, planen, Puls auslösen, prüfen, protokollieren
- `probe`     der Planer im geschlossenen Kreis auf den bisherigen Tagen (ohne Home Assistant)

Home Assistant bleibt Herr über das Ventil: Geöffnet und geschlossen wird nur vom Puls-Skript
dort; bleibt das Lebenszeichen des Dienstes aus, übernimmt der Blueprint.
"""

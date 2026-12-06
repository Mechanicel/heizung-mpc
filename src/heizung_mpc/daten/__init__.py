"""Daten holen und aufbereiten.

- `ha`: Nur-Lese-Client für die REST-API von Home Assistant
- `export`: Verlauf aus HA inkrementell in die Tabelle `rohwerte`
- `archiv`: optionales Parquet-Archiv der Rohdaten (schreiben, importieren, prüfen)
- `aufbereitung`: Rohwerte → 1-Minuten-Raster je Raum mit Markierungen (Tabelle `minuten`)
- `sonne`: Sonnenhöhe aus Zeit und Standort
- `bericht`: Plausibilitätsbericht über die Rohdaten
"""

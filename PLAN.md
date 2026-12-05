# Plan

Jeder Schritt endet mit einem Ergebnis, das der Nutzer ansehen kann. Nach jedem Schritt kurz berichten und auf sein OK warten, bevor der nächste beginnt. Schritte 6 und 7 nur nach ausdrücklicher Freigabe.

## 0. Einrichten
- Python-Projekt anlegen (Vorschlag: `uv`, Python 3.12, Paket `heizung_mpc` unter `src/`, Tests mit pytest). Virtuelle Umgebung außerhalb des Projektordners (siehe CLAUDE.md).
- `.claude/settings.json` anlegen, damit der Token nicht in den Kontext gerät (der Nutzer bestätigt die Abfrage):
  ```json
  { "permissions": { "deny": ["Read(./.env)", "Edit(./.env)"] } }
  ```
- Prüfen, ob `.env` mit `HA_URL` und `HA_TOKEN` vorhanden ist (Inhalt nicht anzeigen); kurzer Verbindungstest gegen `GET /api/` (Antwort „API running.“).
- `git init`, `.gitignore` prüfen (`.env`, `data/`, `privat/` müssen drinstehen), erster Commit.
- **Öffentliches GitHub-Repo** anlegen, Name ohne Wohnort oder Straße, z. B. `heizung-mpc` (bei `gh repo create` den Namen ausdrücklich angeben, nicht den Ordnernamen übernehmen): `gh repo create heizung-mpc --public --source . --push` – erst nach dem Check unten und dem OK des Nutzers.
- **Check vor jedem Push:** `git ls-files` darf nichts aus `privat/`, keine `.env` und keine Daten enthalten; die versionierten Dateien und die Commit-Nachrichten nach persönlichen Angaben durchsuchen (HA-Domain, IP-Adressen `192.168.`, Personennamen, `person.`, `notify.`, `device_tracker.`). Die konkreten Suchbegriffe stehen in `privat/KONTEXT.md`. Treffer dem Nutzer zeigen und entfernen, bevor gepusht wird.
- **Ergebnis:** Projekt läuft, öffentliches Repo ohne persönliche Daten, Verbindung zu HA steht.

## 1. Export
- Skript, das den Verlauf aller Entitäten aus `privat/reference/ENTITAETEN.md` ab 26.11.2026 tageweise holt und unverändert als Parquet nach `privat/data/raw/<datum>/` schreibt. Erneuter Lauf holt nur fehlende Tage (und den laufenden Tag neu). Die Entitätenliste im Code als Konfiguration ablegen (nur Raum-Entitäten der Heizung, Fenster, Außentemperatur, Wetter, Sonne).
- Plausibilität: Werte je Entität und Tag, größte Lücken, Einheiten.
- **Ergebnis:** vollständige Rohdaten, kurzer Bericht (Tabelle: Entität × Tag).

## 2. Aufbereiten
- Je Raum eine Tabelle im 1-Minuten-Raster: Fühler (letzter Wert + Zeit seit Meldung), Soll, Ventilöffnung, `hvac_action`, an das Thermostat gesendeter externer Wert, Fenster, Feuchte, Außentemperatur, Sonnenhöhe, Hausheizungspause, Restwärme und erwartete Nachwärme des heutigen Modells.
- Störungen markieren (Lüften, Kochen, Sonne) statt sie zu löschen; harte Ausschlüsse (CLAUDE.md) in einer Konfigurationsdatei, damit der Nutzer sie sieht und ändern kann.
- Kalibrierwechsel KU/AZ am 05.12. berücksichtigen.
- **Ergebnis:** aufbereitete Daten + Übersichtsplot je Raum und Tag, beides unter `privat/data/` (nicht committen).

## 3. Raummodell schätzen
- Graues Modell (grey box) mit drei Wärmespeichern je Raum:
  - Heizkörper: lädt bei `hvac_action` = heating mit Ventilöffnung × (Vorlauf − Heizkörper), gibt an die Luft ab.
  - Luft (= Fühler): Wärme vom Heizkörper, Austausch mit Wänden und außen, Störgrößen.
  - Wände/Möbel: großer, träger Speicher.
- Vorlauf der Hausheizung unbekannt → mitschätzen (aus 23–4 Uhr, Anlauf morgens, tagsüber), AZ zusätzlich Fremdwärme-Term für die Steigleitung.
- Zustandsschätzung mit Kalman-Filter, Parameter per Maximum-Likelihood oder kleinsten Quadraten; Fühler als 0,2-K-Band behandeln.
- Training etwa 28.11.–03.12., Test auf späteren Tagen, die das Modell nicht gesehen hat.
- Plausibilität der Parameter prüfen (Heizkörper Minuten, Luft Minuten bis eine Stunde, Wände Stunden).
- **Ergebnis:** Parameter je Raum mit Unsicherheit, Kurven Simulation gegen Fühler.

## 4. Vorhersage-Test und Entscheidung
- Für viele Zeitpunkte: aktuellen Zustand schätzen, dann 30/60/120 min vorhersagen mit den tatsächlich gefahrenen Ventilbefehlen.
- Kennzahl: Trefferquote auf die richtige 0,2-Stufe (dazu mittlerer Fehler); getrennt nach Halten, Aufheizen, nach Lüften, Nacht.
- Gleiche Rechnung für das heutige Modell (Restwärme × Faktor, Verlustkurve, Schätzung te).
- **Ergebnis:** Vergleichstabelle und klare Empfehlung: MPC lohnt sich oder nicht. Der Nutzer entscheidet.

## 5. Oberfläche
- Vorschlag: NiceGUI (läuft auf FastAPI, Live-Kurven möglich, dieselbe App kann später als Dienst laufen). Alternativen kurz abwägen und dem Nutzer vorschlagen.
- Ansichten: Daten je Raum und Tag, Modellparameter, Vorhersage-Test, Vergleich mit dem heutigen Modell; später Live-Zustand und geplante Pulse.
- Kern (Daten, Modell, Schätzung, Test, später MPC) ohne Abhängigkeit von der Oberfläche.
- Oberfläche nur im Heimnetz bzw. lokal erreichbar, kein öffentliches Hosting.

## 6. Schattenbetrieb (nur nach Freigabe des Nutzers)
- Dienst liest alle 2–5 min den Zustand aus HA, schätzt den Raumzustand, plant Pulse über die nächsten Stunden (zunächst durch Simulieren von Kandidaten-Pulsfolgen, Ziel: Fühler bleibt auf Soll, nie darüber), schreibt nichts nach HA, protokolliert nur.
- Vergleich mit dem, was der Blueprint tatsächlich tut.
- Betrieb später in einem LXC auf dem Heimserver des Nutzers.

## 7. Übernahme Wohnzimmer (nur nach Freigabe des Nutzers)
- Schreiben nur mit Schalter pro Raum; Wächter: bleibt das Lebenszeichen des Dienstes aus, regelt der Blueprint wieder.
- Danach Raum für Raum.

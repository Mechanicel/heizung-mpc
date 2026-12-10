#!/usr/bin/env bash
# Nächtliche Kandidaten-Bewertung im Labor (PLAN.md „Bausteine je Raum“, Schritt 4):
# nach der Datenkopie Prod → Labor den Walk-Forward der Kandidaten gegen das aktive Modell
# rechnen und die je Raum gewählte Kombination im Labor aktiv schalten; danach den Baustein
# „Störprofil“ (PLAN.md „Störprofil“) auf denselben Testtagen neu bewerten. Der Lauf selbst ist
# ein gewöhnlicher Lab-Lauf (`heizung-lab run`): niedrigste Priorität, begrenzter Speicher.
# An Prod ändert er nichts: Das Labor wählt frei, Prod folgt nicht automatisch. Protokoll und
# Bericht nennen je Raum in einer Zeile, ob und wie weit die Wahl vom Rezept in Prod abweicht.
set -euo pipefail
ZIEL="${LAB_KANDIDATEN_ZIEL:-main}"
LAB_BEFEHL="${LAB_BEFEHL:-/usr/local/bin/heizung-lab}"

belegt() {
  systemctl is-active --quiet heizung-lab-daten.service && return 0
  [ -n "$(systemctl list-units --no-legend --state=running 'heizung-lab-lauf-*' 2>/dev/null | head -n 1)" ]
}

# warten, bis die Datenkopie fertig ist und kein anderer Lab-Lauf läuft (höchstens 3 h)
for _ in $(seq 1 360); do
  if ! belegt; then
    exec "$LAB_BEFEHL" run "$ZIEL" kette kandidaten --schritte nacht aktivieren bericht \
      + stoerprofil --schritte walkforward profil bericht
  fi
  sleep 30
done
echo "Labor nach 3 h noch belegt – heute keine Kandidaten-Bewertung"
exit 1

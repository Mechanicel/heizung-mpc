#!/usr/bin/env bash
# Richtet die systemd-Units für den angemeldeten Benutzer ein (mit sudo ausführen lassen):
#   ./deploy/install.sh
# Setzt Benutzer, Projektordner und den Pfad zu uv in die Vorlagen ein und erlaubt dem
# Benutzer genau einen sudo-Befehl ohne Passwort: den Neustart der Oberfläche (für das Deploy).
set -euo pipefail

PROJEKT="$(cd "$(dirname "$0")/.." && pwd)"
BENUTZER="$(id -un)"
UV="$(command -v uv || echo "$HOME/.local/bin/uv")"
[ -x "$UV" ] || { echo "uv nicht gefunden"; exit 1; }

for vorlage in "$PROJEKT"/deploy/systemd/*; do
  name="$(basename "$vorlage")"
  sed -e "s#@BENUTZER@#$BENUTZER#g" -e "s#@PROJEKT@#$PROJEKT#g" -e "s#@UV@#$UV#g" "$vorlage" \
    | sudo tee "/etc/systemd/system/$name" >/dev/null
done
# Labor-Units, falls das Labor eingerichtet ist (deploy/lab/einrichten.sh)
LAB="${LAB_ORDNER:-$HOME/heizung-lab}"
if [ -f "$LAB/.env" ]; then
  for vorlage in "$PROJEKT"/deploy/lab/systemd/*; do
    name="$(basename "$vorlage")"
    sed -e "s#@BENUTZER@#$BENUTZER#g" -e "s#@PROJEKT@#$PROJEKT#g" -e "s#@LAB@#$LAB#g" \
        -e "s#@UV@#$UV#g" "$vorlage" | sudo tee "/etc/systemd/system/$name" >/dev/null
  done
  sudo install -m 755 "$PROJEKT/deploy/lab/heizung-lab" /usr/local/bin/heizung-lab
  LAB_EINGERICHTET=1
fi
echo "$BENUTZER ALL=(root) NOPASSWD: /usr/bin/systemctl restart heizung-ui.service" \
  | sudo tee /etc/sudoers.d/heizung-deploy >/dev/null
sudo chmod 440 /etc/sudoers.d/heizung-deploy
sudo visudo -cf /etc/sudoers.d/heizung-deploy
sudo systemctl daemon-reload
# laufende Timer übernehmen geänderte Zeiten erst nach einem Neustart des Timers
for t in heizung-taeglich.timer heizung-deploy.timer heizung-lab-daten.timer heizung-lab-kandidaten.timer; do
  systemctl is-enabled --quiet "$t" 2>/dev/null && sudo systemctl restart "$t"
done
# Labor: die nächtliche Kandidaten-Bewertung läuft, sobald das Labor eingerichtet ist
if [ -n "${LAB_EINGERICHTET:-}" ]; then
  sudo systemctl enable --now heizung-lab-kandidaten.timer >/dev/null 2>&1 || true
fi
echo "Units installiert. Aktivieren mit:"
echo "  sudo systemctl enable --now heizung-ui.service heizung-taeglich.timer heizung-deploy.timer"

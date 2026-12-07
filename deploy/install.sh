#!/usr/bin/env bash
# Richtet die systemd-Units für den angemeldeten Benutzer ein (mit sudo ausführen lassen):
#   ./deploy/install.sh
# Setzt Benutzer, Projektordner und den Pfad zu uv in die Vorlagen ein und erlaubt dem
# Benutzer genau einen sudo-Befehl ohne Passwort: den Neustart der Oberfläche (für das Deploy).
set -euo pipefail

PROJEKT="$(cd "$(dirname "$0")/.." && pwd)"
BENUTZER="$(id -un)"
UV="$(command -v uv)"
[ -n "$UV" ] || { echo "uv nicht gefunden"; exit 1; }

for vorlage in "$PROJEKT"/deploy/systemd/*; do
  name="$(basename "$vorlage")"
  sed -e "s#@BENUTZER@#$BENUTZER#g" -e "s#@PROJEKT@#$PROJEKT#g" -e "s#@UV@#$UV#g" "$vorlage" \
    | sudo tee "/etc/systemd/system/$name" >/dev/null
done
echo "$BENUTZER ALL=(root) NOPASSWD: /usr/bin/systemctl restart heizung-ui.service" \
  | sudo tee /etc/sudoers.d/heizung-deploy >/dev/null
sudo chmod 440 /etc/sudoers.d/heizung-deploy
sudo visudo -cf /etc/sudoers.d/heizung-deploy
sudo systemctl daemon-reload
echo "Units installiert. Aktivieren mit:"
echo "  sudo systemctl enable --now heizung-ui.service heizung-taeglich.timer heizung-deploy.timer"

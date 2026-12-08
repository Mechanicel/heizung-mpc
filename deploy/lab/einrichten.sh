#!/usr/bin/env bash
# Richtet die Labor-Instanz neben Prod ein (wiederholbar), als normaler Benutzer:
#   ~/heizung-mpc/deploy/lab/einrichten.sh
# - eigener Checkout ~/heizung-lab, eigene .env (APP_MODE=dev, Geheimnisse erzeugt, nicht gezeigt)
# - eigene Datenbank und Rolle im selben Postgres (kein Zugriff auf Prod und umgekehrt)
# - kein HA-Zugang: die Daten kommen per Kopie von Prod (deploy/lab/daten_kopieren.sh)
# - Oberfläche auf Port 8081, Befehl `heizung-lab` für Rechenläufe
set -euo pipefail
PROD="$(cd "$(dirname "$0")/../.." && pwd)"
LAB="${LAB_ORDNER:-$HOME/heizung-lab}"
BENUTZER="$(id -un)"
UV="$(command -v uv || echo "$HOME/.local/bin/uv")"

if [ ! -d "$LAB/.git" ]; then
  git clone -q "$(git -C "$PROD" remote get-url origin)" "$LAB"
fi
cd "$LAB"
git fetch -q origin '+refs/heads/*:refs/remotes/origin/*'
git checkout -q --detach origin/main

if [ ! -f .env ]; then
  umask 077
  {
    echo "APP_MODE=dev"
    echo "POSTGRES_HOST=127.0.0.1"
    echo "POSTGRES_PORT=5432"
    echo "POSTGRES_DB=heizung_lab"
    echo "POSTGRES_USER=heizung_lab"
    printf 'POSTGRES_PASSWORD=%s\n' "$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
    echo "UI_HOST=0.0.0.0"
    echo "UI_PORT=8081"
    printf 'UI_SESSION_SECRET=%s\n' "$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
    echo "UI_COOKIE_SECURE=true"
    echo "UI_HINTER_PROXY=true"
    echo "DATA_DIR=$LAB/privat/data"
    echo "PARQUET_ARCHIV=false"
    echo "KONFIG_DIR=${KONFIG_DIR:-$HOME/heizung-mpc-privat}"
    echo "TZ=Europe/Berlin"
  } > .env
  chmod 600 .env
  echo ".env des Labors angelegt (ohne HA-Zugang)"
fi
mkdir -p "$LAB/privat/data"

"$UV" sync --extra ui --no-dev --quiet
"$PROD/deploy/db/rolle_anlegen.sh" "$LAB/.env"
"$UV" run --no-sync heizung-mpc db-migrieren | tail -1

for vorlage in "$PROD"/deploy/lab/systemd/*; do
  name="$(basename "$vorlage")"
  sed -e "s#@BENUTZER@#$BENUTZER#g" -e "s#@PROJEKT@#$PROD#g" -e "s#@LAB@#$LAB#g" -e "s#@UV@#$UV#g" "$vorlage" \
    | sudo tee "/etc/systemd/system/$name" >/dev/null
done
sudo install -m 755 "$PROD/deploy/lab/heizung-lab" /usr/local/bin/heizung-lab
sudo systemctl daemon-reload
sudo systemctl enable --now heizung-lab-ui.service heizung-lab-daten.timer heizung-lab-kandidaten.timer >/dev/null 2>&1
echo "Labor eingerichtet: Oberfläche auf Port 8081, tägliche Datenkopie 05:15, Kandidaten-Bewertung 05:45, Befehl heizung-lab"

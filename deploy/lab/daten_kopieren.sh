#!/usr/bin/env bash
# Kopiert Rohdaten und bereinigte Daten von Prod ins Labor – nur in diese Richtung.
# Prod wird nur gelesen (pg_dump); im Labor werden genau diese vier Tabellen ersetzt.
# Modelle, Vorhersagen, Bewertungen und Läufe des Labors bleiben unberührt.
# Zugangsdaten werden nicht gebraucht: Die Kopie läuft im Datenbank-Container als Superuser
# über den lokalen Socket. Aus den .env-Dateien werden nur die Datenbanknamen gelesen.
set -euo pipefail
PROD="${PROD_ORDNER:-$HOME/heizung-mpc}"
LAB="${LAB_ORDNER:-$HOME/heizung-lab}"
CONTAINER="${PG_CONTAINER:-heizung-mpc-db-1}"
name_aus() { ( set -a; . "$1/.env"; set +a; printf '%s' "$POSTGRES_DB" ); }
P_DB="$(name_aus "$PROD")"
L_DB="$(name_aus "$LAB")"
[ -n "$P_DB" ] && [ -n "$L_DB" ] && [ "$P_DB" != "$L_DB" ] || { echo "Datenbanknamen fehlen oder sind gleich"; exit 1; }

# der tägliche Prod-Lauf hat Vorrang: warten, bis er fertig ist (höchstens 4 h)
for _ in $(seq 1 480); do
  systemctl is-active --quiet heizung-taeglich.service || break
  sleep 30
done

sudo docker exec -i -e P_DB="$P_DB" -e L_DB="$L_DB" "$CONTAINER" sh -s <<'IM_CONTAINER'
set -e
T="entitaeten rohwerte export_stand minuten"
ARGS=""; for t in $T; do ARGS="$ARGS -t $t"; done
pg_dump -U postgres -d "$P_DB" --data-only --no-owner $ARGS > /tmp/prod_nach_lab.sql
{
  echo "BEGIN;"
  echo "SET LOCAL session_replication_role = replica;"
  echo "TRUNCATE public.minuten, public.export_stand, public.rohwerte, public.entitaeten;"
  cat /tmp/prod_nach_lab.sql
  # der Dump leert den Suchpfad, deshalb mit Schema; Läufe von Prod gibt es im Labor nicht
  echo "UPDATE public.minuten SET lauf_id = NULL;"
  echo "COMMIT;"
} | psql -q -X -U postgres -d "$L_DB" -v ON_ERROR_STOP=1 >/dev/null
rm -f /tmp/prod_nach_lab.sql
psql -q -X -At -U postgres -d "$L_DB" -c "select 'Labor: ' || (select count(*) from rohwerte) || ' Rohwerte, ' || (select count(*) from minuten) || ' Minuten, Datenstand ' || to_char((select max(ts) from minuten), 'DD.MM. HH24:MI')"
IM_CONTAINER

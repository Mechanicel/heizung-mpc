#!/usr/bin/env bash
# Legt Rolle und Datenbank einer Instanz an (wiederholbar) und trennt die Rechte:
#   deploy/db/rolle_anlegen.sh /pfad/zur/.env
# Liest POSTGRES_DB, POSTGRES_USER, POSTGRES_PASSWORD aus der .env der Instanz und gibt sie
# nicht aus. Die Rolle ist kein Superuser; auf die Datenbank darf nur sie zugreifen
# (CONNECT ist für alle anderen entzogen). Läuft im Container als Superuser `postgres`
# über den lokalen Socket.
set -euo pipefail
ENV_DATEI="${1:?Pfad zur .env der Instanz angeben}"
CONTAINER="${PG_CONTAINER:-heizung-mpc-db-1}"
set -a; . "$ENV_DATEI"; set +a
: "${POSTGRES_DB:?}" "${POSTGRES_USER:?}" "${POSTGRES_PASSWORD:?}"

sudo docker exec -i -e ROLLE="$POSTGRES_USER" -e PASSWORT="$POSTGRES_PASSWORD" -e DATENBANK="$POSTGRES_DB" \
  "$CONTAINER" sh -c 'psql -q -X -U postgres -d postgres -v ON_ERROR_STOP=1 \
    -v rolle="$ROLLE" -v passwort="$PASSWORT" -v datenbank="$DATENBANK"' <<'SQL'
SELECT format('CREATE ROLE %I LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE', :'rolle')
 WHERE NOT EXISTS (SELECT FROM pg_roles WHERE rolname = :'rolle') \gexec
SELECT format('ALTER ROLE %I LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD %L', :'rolle', :'passwort') \gexec
SELECT format('CREATE DATABASE %I OWNER %I', :'datenbank', :'rolle')
 WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = :'datenbank') \gexec
SELECT format('ALTER DATABASE %I OWNER TO %I', :'datenbank', :'rolle') \gexec
SELECT format('REVOKE ALL ON DATABASE %I FROM PUBLIC', :'datenbank') \gexec
SQL
echo "Rolle und Datenbank angelegt, Zugriff nur für die eigene Rolle."

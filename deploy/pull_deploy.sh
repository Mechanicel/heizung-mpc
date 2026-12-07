#!/usr/bin/env bash
# Pull-Deploy: holt main des öffentlichen Repos (ohne Zugangsdaten) und spielt einen neuen
# Commit nur ein, wenn seine CI auf GitHub grün ist. Bei einem Fehler zurück auf den letzten
# funktionierenden Commit. Jeder Lauf mit Änderung wird protokolliert (JSON-Zeilen).
#
# Läuft als normaler Benutzer aus dem Projektordner. Braucht: git, curl, uv, python3 und das
# Recht, die Dienste neu zu starten (sudoers-Regel, siehe deploy/README.md).
set -uo pipefail

PROJEKT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJEKT"
ZUSTAND="${DEPLOY_ZUSTAND:-$HOME/.local/state/heizung-mpc}"
PROTOKOLL="${DEPLOY_PROTOKOLL:-$ZUSTAND/deploy.jsonl}"
PRIVAT="${KONFIG_DIR:-}"
# unter systemd steht ~/.local/bin nicht im PATH: Pfad aus der Unit (UV_BIN) oder Standardort
UV="${UV_BIN:-$(command -v uv || echo "$HOME/.local/bin/uv")}"
[ -x "$UV" ] || { echo "uv nicht gefunden ($UV)"; exit 1; }
mkdir -p "$ZUSTAND" "$(dirname "$PROTOKOLL")"

protokolliere() {  # commit, ergebnis, meldung
  python3 - "$PROTOKOLL" "$1" "$2" "$3" <<'PY'
import json, sys, datetime
datei, commit, ergebnis, meldung = sys.argv[1:5]
with open(datei, "a", encoding="utf-8") as f:
    f.write(json.dumps({"zeit": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                        "commit": commit, "ergebnis": ergebnis, "meldung": meldung[-800:]},
                       ensure_ascii=False) + "\n")
PY
}

# privates Repo (Ausschlüsse, Standort) bei jedem Lauf mitziehen
if [ -n "$PRIVAT" ] && [ -d "$PRIVAT/.git" ]; then
  git -C "$PRIVAT" pull --ff-only --quiet || echo "Hinweis: privates Repo nicht aktualisiert"
fi

# nicht mitten in den täglichen Rechenlauf deployen
if systemctl is-active --quiet heizung-taeglich.service; then
  exit 0
fi

git fetch --quiet origin main || { echo "git fetch fehlgeschlagen"; exit 0; }
NEU="$(git rev-parse origin/main)"
ALT="$(git rev-parse HEAD)"
[ "$NEU" = "$ALT" ] && exit 0

# schon geprüft und abgelehnt? (rote CI bleibt liegen, bis ein neuer Commit kommt)
if [ -f "$ZUSTAND/abgelehnt" ] && [ "$(cat "$ZUSTAND/abgelehnt")" = "$NEU" ]; then
  exit 0
fi

# CI-Status über die öffentliche GitHub-API (ohne Token: 60 Abfragen je Stunde; hier höchstens
# eine je Lauf, also 12 je Stunde, und nur solange ein neuer Commit wartet)
REPO="$(git remote get-url origin | sed -E 's#^https://github.com/##; s#\.git$##')"
ANTWORT="$(curl -fsS -m 20 -H 'Accept: application/vnd.github+json' \
  "https://api.github.com/repos/$REPO/commits/$NEU/check-runs" 2>/dev/null)" || {
  echo "GitHub-API nicht erreichbar oder Ratenlimit – nächster Versuch beim nächsten Lauf"; exit 0; }
STATUS="$(printf '%s' "$ANTWORT" | python3 -c '
import json, sys
runs = json.load(sys.stdin).get("check_runs", [])
if not runs:
    print("wartet")
elif any(r["status"] != "completed" for r in runs):
    print("wartet")
elif all(r["conclusion"] in ("success", "skipped", "neutral") for r in runs):
    print("gruen")
else:
    print("rot")
')"
case "$STATUS" in
  wartet) echo "CI für ${NEU:0:10} läuft noch"; exit 0 ;;
  rot)
    echo "$NEU" > "$ZUSTAND/abgelehnt"
    protokolliere "$NEU" "nicht deployt" "CI ist rot"
    exit 0 ;;
esac

einspielen() {  # Commit, vorheriger Commit
  git checkout --quiet --detach "$1" || return 1
  "$UV" sync --extra ui --no-dev --quiet || return 1
  "$UV" run --no-sync heizung-mpc db-migrieren || return 1
  # geänderte systemd-Units selbst installieren (Vorlagen in deploy/systemd, deploy/lab/systemd)
  if ! git diff --quiet "$2" "$1" -- deploy/systemd deploy/lab/systemd deploy/install.sh \
       deploy/lab/heizung-lab 2>/dev/null; then
    ./deploy/install.sh >/dev/null || return 1
    UNITS_INSTALLIERT=1
  fi
  sudo -n /usr/bin/systemctl restart heizung-ui.service || return 1
  return 0
}

rauchtest() {
  local i
  for i in $(seq 1 30); do
    if curl -fsS -m 5 "http://127.0.0.1:${UI_PORT:-8080}/healthz" >/dev/null 2>&1; then
      "$UV" run --no-sync heizung-mpc db-status >/dev/null 2>&1 && return 0
      return 1
    fi
    sleep 2
  done
  return 1
}

UNITS_INSTALLIERT=0
AUSGABE="$(einspielen "$NEU" "$ALT" 2>&1)"; OK=$?
if [ $OK -eq 0 ] && rauchtest; then
  echo "$NEU" > "$ZUSTAND/letzter_guter"
  HINWEIS="deployt"
  if ! git diff --quiet "$ALT" "$NEU" -- deploy/systemd deploy/lab/systemd deploy/install.sh \
       deploy/lab/heizung-lab 2>/dev/null; then
    HINWEIS="deployt, systemd-Units neu installiert"
  fi
  protokolliere "$NEU" "ok" "$HINWEIS"
  echo "deployt: ${NEU:0:10}"
  exit 0
fi

# zurück auf den letzten funktionierenden Commit. Ob der Rückweg gelungen ist, entscheidet
# allein der Zustand danach: richtiger Commit ausgecheckt und der Rauchtest besteht.
GUT="$(cat "$ZUSTAND/letzter_guter" 2>/dev/null || echo "$ALT")"
RUECK="$(einspielen "$GUT" "$NEU" 2>&1)"
echo "$NEU" > "$ZUSTAND/abgelehnt"
if [ "$(git rev-parse HEAD)" = "$GUT" ] && rauchtest; then
  protokolliere "$NEU" "fehlgeschlagen, zurück auf ${GUT:0:10} (läuft)" "$AUSGABE"
else
  protokolliere "$NEU" "fehlgeschlagen, Rückweg unvollständig – Dienst prüfen" "$AUSGABE | $RUECK"
fi
echo "Deploy von ${NEU:0:10} fehlgeschlagen: $AUSGABE"
exit 1

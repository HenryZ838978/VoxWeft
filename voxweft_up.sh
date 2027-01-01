#!/bin/bash
# Bring up VoxWeft's local backend: LM Studio on :1234, Hy-MT3 as identifier
# hy-mt3, and the interpreter (bridge :8133 + serve :3100) if they are down.
# Called by the VoxWeft desktop app on launch. Uses absolute paths so it
# works when launched from a GUI app with a minimal PATH.
# Compatible with macOS /bin/bash 3.2.
set -u

HOME_DIR="${HOME-}"
if [ -z "$HOME_DIR" ]; then
    HOME_DIR="$(/usr/bin/python3 -c 'import os,pwd; print(pwd.getpwuid(os.getuid()).pw_dir)')"
fi
LMS="${HOME_DIR}/.lmstudio/bin/lms"
VOX="${HOME_DIR}/VoxWeft"
START="${VOX}/start_interpreter.sh"
LOG="${VOX}/out/lifecycle.log"
MODEL_KEY="hy-mt3-30b-a3b"
WANT_ID="hy-mt3"

mkdir -p "${VOX}/out"

log() {
  local line
  line="$(/bin/date '+%Y-%m-%d %H:%M:%S') [up] $*"
  echo "$line" | /usr/bin/tee -a "$LOG"
}

port_open() {
  /usr/bin/nc -z -G 1 127.0.0.1 "$1" >/dev/null 2>&1
}

ps_json() {
  if [ -x "$LMS" ]; then
    "$LMS" ps --json 2>/dev/null || echo "[]"
  else
    echo "[]"
  fi
}

# Print identifiers of loaded copies of Hy-MT3.
# Output lines: "OK hy-mt3" or "OTHER hy-mt3-30b-a3b"
list_hymt() {
  /usr/bin/python3 -c '
import json, sys
raw = sys.stdin.read().strip() or "[]"
try:
    models = json.loads(raw)
except Exception:
    models = []
if not isinstance(models, list):
    models = []
want = sys.argv[1]
key = sys.argv[2].lower()
for m in models:
    if not isinstance(m, dict):
        continue
    ident = str(m.get("identifier") or "")
    blob = " ".join([
        ident,
        str(m.get("modelKey") or ""),
        str(m.get("path") or ""),
        str(m.get("indexedModelIdentifier") or ""),
    ]).lower()
    if ident == want or key in blob or "hy-mt3" in blob:
        kind = "OK" if ident == want else "OTHER"
        print("%s %s" % (kind, ident))
' "$WANT_ID" "$MODEL_KEY"
}

unload_ident() {
  local ident="$1"
  [ -n "$ident" ] || return 0
  log "unloading $ident"
  "$LMS" unload "$ident" >> "$LOG" 2>&1 || true
}

# --- LM Studio server ---
if port_open 1234; then
  log "LM Studio server already on 127.0.0.1:1234"
else
  if [ ! -x "$LMS" ]; then
    log "ERROR: LM Studio CLI not found at $LMS"
    exit 1
  fi
  log "starting LM Studio server on port 1234"
  /usr/bin/nohup "$LMS" server start --port 1234 >> "$LOG" 2>&1 &
  disown || true
  ok=0
  i=0
  while [ "$i" -lt 60 ]; do
    i=$((i + 1))
    if port_open 1234; then
      ok=1
      break
    fi
    /bin/sleep 1
  done
  if [ "$ok" -ne 1 ]; then
    log "ERROR: LM Studio server did not start on 127.0.0.1:1234"
    exit 1
  fi
  log "LM Studio server is up"
fi

# --- Hy-MT3, exactly one copy, identifier hy-mt3 ---
if [ ! -x "$LMS" ]; then
  log "ERROR: LM Studio CLI not found at $LMS"
  exit 1
fi

has_wanted=0
OTHERS_FILE="$(/usr/bin/mktemp -t voxweft-hymt)"
ps_json | list_hymt | while IFS= read -r line; do
  [ -n "$line" ] || continue
  kind="${line%% *}"
  ident="${line#* }"
  if [ "$kind" = "OK" ]; then
    echo "WANTED" >> "$OTHERS_FILE"
  elif [ -n "$ident" ]; then
    echo "$ident" >> "$OTHERS_FILE"
  fi
done

if [ -s "$OTHERS_FILE" ]; then
  if /usr/bin/grep -q "^WANTED$" "$OTHERS_FILE"; then
    has_wanted=1
  fi
  while IFS= read -r ident; do
    [ "$ident" = "WANTED" ] && continue
    [ -n "$ident" ] || continue
    unload_ident "$ident"
  done < "$OTHERS_FILE"
fi
/bin/rm -f "$OTHERS_FILE"

if [ "$has_wanted" -eq 1 ]; then
  log "hy-mt3 already loaded"
else
  log "loading hy-mt3 (this may take 10-30 seconds)"
  if ! "$LMS" load "$MODEL_KEY" --identifier "$WANT_ID" --context-length 8192 -y >> "$LOG" 2>&1; then
    log "ERROR: failed to load $MODEL_KEY as $WANT_ID"
    exit 1
  fi
  if ! ps_json | list_hymt | /usr/bin/grep -q "^OK $WANT_ID$"; then
    log "ERROR: $WANT_ID is not in lms ps after load"
    exit 1
  fi
  log "hy-mt3 loaded"
fi

# --- Interpreter (bridge + serve) ---
ready_code="$(/usr/bin/curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8133/ready || true)"
if port_open 8133 && port_open 3100 && [ "$ready_code" = "200" ]; then
  log "interpreter already running"
else
  if [ ! -f "$START" ]; then
    log "ERROR: missing $START"
    exit 1
  fi
  log "starting interpreter"
  /bin/bash "$START" "$WANT_ID" >> "$LOG" 2>&1
  ready_code="$(/usr/bin/curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8133/ready || true)"
  if ! port_open 8133 || ! port_open 3100 || [ "$ready_code" != "200" ]; then
    log "ERROR: interpreter failed to become ready (bridge :8133 / serve :3100)"
    exit 1
  fi
  log "interpreter is ready"
fi

log "ready"
exit 0

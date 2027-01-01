#!/bin/bash
# Tear down VoxWeft's local backend: stop bridge/serve and unload Hy-MT3 so
# its ~31 GB is released. Leaves the LM Studio app itself running.
# Called by the VoxWeft desktop app on quit; must finish quickly.
# Compatible with macOS /bin/bash 3.2.
set -u

HOME_DIR="${HOME-}"
if [ -z "$HOME_DIR" ]; then
    HOME_DIR="$(/usr/bin/python3 -c 'import os,pwd; print(pwd.getpwuid(os.getuid()).pw_dir)')"
fi
LMS="${HOME_DIR}/.lmstudio/bin/lms"
VOX="${HOME_DIR}/VoxWeft"
LOG="${VOX}/out/lifecycle.log"
WANT_ID="hy-mt3"
MODEL_KEY="hy-mt3-30b-a3b"

mkdir -p "${VOX}/out"

log() {
  local line
  line="$(/bin/date '+%Y-%m-%d %H:%M:%S') [down] $*"
  echo "$line" | /usr/bin/tee -a "$LOG"
}

log "stopping voxweft bridge/serve"
/usr/bin/pkill -f "voxweft bridge" 2>/dev/null || true
/usr/bin/pkill -f "voxweft serve" 2>/dev/null || true

i=0
while [ "$i" -lt 10 ]; do
  i=$((i + 1))
  if ! /usr/bin/pgrep -f "voxweft bridge" >/dev/null 2>&1 \
     && ! /usr/bin/pgrep -f "voxweft serve" >/dev/null 2>&1; then
    break
  fi
  /bin/sleep 0.2
done

# If they are still around, try a stronger signal.
if /usr/bin/pgrep -f "voxweft bridge" >/dev/null 2>&1 \
   || /usr/bin/pgrep -f "voxweft serve" >/dev/null 2>&1; then
  /usr/bin/pkill -9 -f "voxweft bridge" 2>/dev/null || true
  /usr/bin/pkill -9 -f "voxweft serve" 2>/dev/null || true
  /bin/sleep 0.2
fi

if [ -x "$LMS" ]; then
  json="$("$LMS" ps --json 2>/dev/null || echo "[]")"
  idents="$(printf '%s' "$json" | /usr/bin/python3 -c '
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
seen = set()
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
        if ident and ident not in seen:
            seen.add(ident)
            print(ident)
# Always try the preferred identifier even if ps was empty/stale.
if want not in seen:
    print(want)
' "$WANT_ID" "$MODEL_KEY")"
  printf '%s\n' "$idents" | while IFS= read -r ident; do
    [ -n "$ident" ] || continue
    log "unloading $ident"
    "$LMS" unload "$ident" >> "$LOG" 2>&1 || true
  done
else
  log "LM Studio CLI not found; skipped model unload"
fi

log "done"
exit 0

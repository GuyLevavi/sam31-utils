#!/usr/bin/env bash
# smoke_test.sh - start the web labeler on a spare port with a throw-away data dir, run one prompt +
# propagation over HTTP, check the mask is non-empty, export + download a valid zip, stop.
# The clip is added the way the UI does it: "Add from pod" (by pod path, nothing uploaded).  SAM_BACKEND=mock tests without a GPU.
#   bash scripts/smoke_test.sh [--video clip.mp4] [--text person]
set -euo pipefail
KIT="$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.." && pwd)"
. "$KIT/env/label_ui_local.sh"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/label_ui_smoke.XXXXXX")"
port="${SMOKE_PORT:-18011}"
mkdir -p "$tmp/media"; roots="$tmp/media"; prev=""
for arg in "$@"; do [[ $prev == --video ]] && roots="$roots:$(dirname "$(realpath "$arg")")"; prev="$arg"; done
export SMOKE_MEDIA="$tmp/media"
LABEL_UI_PORT=$port LABEL_UI_HOST=127.0.0.1 PROJECTS_DIR="$tmp/data" LABEL_UI_DATA="$tmp" LABEL_UI_MEDIA_ROOTS="$roots" \
  bash "$KIT/scripts/start_primary.sh" > "$tmp/server.log" 2>&1 &
srv=$!
trap 'kill $srv 2>/dev/null || true; sleep 1; kill -9 $srv 2>/dev/null || true; [[ ${KEEP:-} ]] || rm -rf "$tmp"' EXIT
for _ in $(seq 120); do
  (exec 3<>/dev/tcp/127.0.0.1/$port) 2>/dev/null && break
  kill -0 $srv 2>/dev/null || { cat "$tmp/server.log"; exit 1; }; sleep 1
done
rc=0; "$KIT/.venv/bin/python" "$KIT/scripts/smoke_test.py" --url "http://127.0.0.1:$port" "$@" || rc=$?
[[ $rc == 0 ]] || { echo "--- server log (last 40 lines)"; tail -40 "$tmp/server.log"; }
exit $rc

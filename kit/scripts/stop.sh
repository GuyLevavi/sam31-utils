#!/usr/bin/env bash
# stop.sh - stop the primary and/or fallback started from this kit:  bash scripts/stop.sh [primary|fallback]
KIT="$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.." && pwd)"
. "$KIT/env/label_ui_local.sh" 2>/dev/null || { echo "nothing installed"; exit 0; }
for w in ${1:-primary fallback}; do
  f="$LABEL_UI_DATA/run/$w.pid"; [[ -f "$f" ]] || continue
  p=$(cat "$f"); if kill -0 "$p" 2>/dev/null; then kill -TERM "$p"; echo "stopped $w (pid $p)"; fi; rm -f "$f"
done

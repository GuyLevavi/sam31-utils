#!/usr/bin/env bash
# check_frames.sh - did the labeler read the right frames of the clips already in your projects? Versions before v13 did not
# for most .ts, .mpg and .avi files, and for some .mp4 files made with `ffmpeg -c copy`. v13 checks every clip you add.
#
#   bash scripts/check_frames.sh          # only looks; a few seconds per clip
#   bash scripts/check_frames.sh --fix    # stop the labeler first: gives the wrong ones their right frames, as JPEG files
set -euo pipefail
KIT="$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.." && pwd)"
[[ -f "$KIT/env/label_ui_local.sh" ]] || { echo "run scripts/install.sh first" >&2; exit 1; }
. "$KIT/env/label_ui_local.sh"
if [[ "${1:-}" == --fix && -f "$LABEL_UI_DATA/run/primary.pid" ]] && kill -0 "$(cat "$LABEL_UI_DATA/run/primary.pid")" 2>/dev/null; then
  echo "stop the labeler first: bash $KIT/scripts/stop.sh" >&2; exit 1
fi
LD_LIBRARY_PATH="$(tr ':' '\n' <<<"${LD_LIBRARY_PATH:-}" | grep -v '^/nix/' | paste -sd: -)"; export LD_LIBRARY_PATH
export PROJECTS_DIR="${PROJECTS_DIR:-$LABEL_UI_DATA/vsl}"
exec env PYTHONPATH="$KIT/primary/vsl/backend" "$KIT/.venv/bin/python" "$KIT/scripts/check_frames.py" "$@"

#!/usr/bin/env bash
# performance.sh - speed and memory of the web labeler, from the record it keeps ($LABEL_UI_DATA/vsl/performance.csv).
#
#   bash scripts/performance.sh            # every propagation, and the last measurements before each crash
#   bash scripts/performance.sh --watch    # live
#   bash scripts/performance.sh --check    # the memory numbers beside those of nvidia-smi and the pod
set -euo pipefail
KIT="$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.." && pwd)"
[[ -f "$KIT/env/label_ui_local.sh" ]] || { echo "run scripts/install.sh first" >&2; exit 1; }
. "$KIT/env/label_ui_local.sh"
exec env -u PYTHONPATH "$KIT/.venv/bin/python" "$KIT/scripts/performance.py" "$@"

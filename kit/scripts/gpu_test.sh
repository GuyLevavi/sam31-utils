#!/usr/bin/env bash
# gpu_test.sh - does the labeler's own SAM 3.1 code work on this GPU? Clicks, corrections and tracking of 20 objects on a
# made-up clip whose right masks are known. Needs the GPU to itself: stop the labeler first (scripts/stop.sh).
#
#   bash scripts/gpu_test.sh [--log FILE]
#
# Run it after installing, after an update, and after any change of the SAM 3.1 environment. smoke_test.sh is the
# companion that goes through the web server instead. Touches no labels. Takes the environment variables of start_primary.sh.
set -euo pipefail
KIT="$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.." && pwd)"
[[ -f "$KIT/env/label_ui_local.sh" ]] || { echo "run scripts/install.sh first" >&2; exit 1; }
. "$KIT/env/label_ui_local.sh"
PY="$KIT/.venv/bin/python"
export SAM_BACKEND=sam3_multiplex_video SAM_GPU_POOL=false SAM_TRACK_FROM_MASKS=true
export SAM31_CHECKPOINT_PATH="${SAM31_CHECKPOINT_PATH:-$SAM_CKPT}"
export SAM_REPO_PATH="${SAM_REPO_PATH:-$KIT/primary/vsl/sam3-not-used}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
if [[ "${SAM_USE_FA3:-auto}" == auto ]]; then
  if env -u PYTHONPATH "$PY" -c 'import flash_attn_interface' 2>/dev/null; then SAM_USE_FA3=true; else SAM_USE_FA3=false; fi
fi
export SAM_USE_FA3
[[ -f "$SAM31_CHECKPOINT_PATH" ]] || { echo "checkpoint not found: $SAM31_CHECKPOINT_PATH (set SAM_CKPT)" >&2; exit 1; }
LD_LIBRARY_PATH="$(tr ':' '\n' <<<"${LD_LIBRARY_PATH:-}" | grep -v '^/nix/' | paste -sd: -)"; export LD_LIBRARY_PATH
PROJECTS_DIR="$(mktemp -d "${TMPDIR:-/tmp}/label_ui_gpu_test.XXXXXX")"; export PROJECTS_DIR
trap 'rm -rf "$PROJECTS_DIR"' EXIT
env PYTHONPATH="$KIT/primary/vsl/backend" "$PY" "$KIT/scripts/gpu_test.py" "$@"

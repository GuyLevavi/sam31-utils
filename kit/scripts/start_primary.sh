#!/usr/bin/env bash
# start_primary.sh - web labeler (VideoSegLabeling) on the pod's SAM 3.1. Foreground; Ctrl+C stops it.
#
#   bash scripts/start_primary.sh
#
# Env (defaults):  LABEL_UI_PORT=8010   LABEL_UI_HOST=127.0.0.1 (0.0.0.0 for a Run:ai tool / Service)
#                  SAM_BACKEND=sam3_multiplex_video (or sam3_video, mock)   SAM_DEVICE=cuda:0
#                  SAM_USE_FA3=auto   SAM_GPU_POOL=false   LABEL_UI_PREFIX (gateway path; auto under Run:ai)
#                  LABEL_UI_TRUSTED_PROXIES=127.0.0.1 (addresses or networks, comma-separated, whose X-Forwarded-For
#                    and X-Forwarded-Proto count; add the gateway's to get visitors' own addresses and https cookies)
#                  AUTH_COOKIE_SECURE=auto (true: send the login cookie over https only; breaks a plain port-forward)
#                  SAM3_ALLOW_UNTESTED=0 (1: start with a sam3 the labeler was not tested with)
# First visit: create the admin account in the browser; the admin creates the annotator accounts. Not through a
# port-forward but over the network, that asks for the setup code printed below when the labeler starts.
set -euo pipefail
KIT="$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.." && pwd)"
[[ -f "$KIT/env/label_ui_local.sh" ]] || { echo "run scripts/install.sh first" >&2; exit 1; }
. "$KIT/env/label_ui_local.sh"
PY="$KIT/.venv/bin/python"
PORT="${LABEL_UI_PORT:-8010}"; HOST="${LABEL_UI_HOST:-127.0.0.1}"
export SAM_BACKEND="${SAM_BACKEND:-sam3_multiplex_video}"
export SAM31_CHECKPOINT_PATH="${SAM31_CHECKPOINT_PATH:-$SAM_CKPT}"
export SAM_CHECKPOINT_PATH="${SAM_CHECKPOINT_PATH:-$SAM31_CHECKPOINT_PATH}"
export SAM_REPO_PATH="${SAM_REPO_PATH:-$KIT/primary/vsl/sam3-not-used}"   # sam3 comes from the SAM venv
export SAM_GPU_POOL="${SAM_GPU_POOL:-false}"
export PROJECTS_DIR="${PROJECTS_DIR:-$LABEL_UI_DATA/vsl}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
if [[ "${SAM_USE_FA3:-auto}" == auto ]]; then
  if env -u PYTHONPATH "$PY" -c 'import flash_attn_interface' 2>/dev/null; then SAM_USE_FA3=true; else SAM_USE_FA3=false; fi
fi
export SAM_USE_FA3
mkdir -p "$PROJECTS_DIR" "$LABEL_UI_DATA/run"
if [[ "$SAM_BACKEND" != mock && ! -f "$SAM31_CHECKPOINT_PATH" ]]; then
  echo "checkpoint not found: $SAM31_CHECKPOINT_PATH (set SAM_CKPT or SAM31_CHECKPOINT_PATH)" >&2; exit 1
fi
if (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then echo "port $PORT is in use (LABEL_UI_PORT=...)" >&2; exit 1; fi
echo "web labeler: http://$HOST:$PORT/   backend=$SAM_BACKEND fa3=$SAM_USE_FA3 data=$PROJECTS_DIR"
echo "             Windows: scripts/port_forward.ps1 -Port $PORT, then open http://127.0.0.1:$PORT/"
echo $$ > "$LABEL_UI_DATA/run/primary.pid"
# keep CUDA paths (e.g. /usr/local/nvidia/lib64), drop Nix ones that would shadow glibc/libstdc++
LD_LIBRARY_PATH="$(tr ':' '\n' <<<"${LD_LIBRARY_PATH:-}" | grep -v '^/nix/' | paste -sd: -)"; export LD_LIBRARY_PATH
cd "$KIT/primary/vsl/backend"
exec env -u PYTHONPATH "$PY" -m uvicorn app.main:app --host "$HOST" --port "$PORT" \
  --proxy-headers --forwarded-allow-ips="${LABEL_UI_TRUSTED_PROXIES:-127.0.0.1}" --timeout-keep-alive 75

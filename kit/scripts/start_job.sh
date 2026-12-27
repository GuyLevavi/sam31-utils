#!/usr/bin/env bash
# start_job.sh - run the web labeler as a Run:ai training job (full GPU, no VS Code). Use it as the job's command:
#
#   bash <kit>/scripts/start_job.sh
#
# Same image and the same mounted volumes as the workspace the kit was installed in; nothing is installed here.
# Stop the labeler in the workspace first: two servers must not write to the same labels.
# Then, on your PC:  runai training standard port-forward <job> --port 8010:8010   and open http://127.0.0.1:8010/
#
# It stays in the foreground, so the job runs until you delete it. If the labeler crashes it is started again; labels are
# saved as you go. The log, with memory use once a minute, is also kept in $LABEL_UI_DATA/run/job_<date>.log.
# Takes the same environment variables as start_primary.sh.
set -uo pipefail
KIT="$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.." && pwd)"
[[ -f "$KIT/env/label_ui_local.sh" ]] || { echo "[job] run scripts/install.sh in the workspace first" >&2; exit 1; }
. "$KIT/env/label_ui_local.sh"
[[ -d "$LABEL_UI_DATA" ]] || { echo "[job] labels folder not found: $LABEL_UI_DATA - mount the same volume as in the workspace, or set LABEL_UI_DATA" >&2; exit 1; }
"$KIT/.venv/bin/python" -c 'import torch' || { echo "[job] the labeler's Python does not run here - use the same image and volumes as the workspace" >&2; exit 1; }
mkdir -p "$LABEL_UI_DATA/run"
LOG="$LABEL_UI_DATA/run/job_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

memory() {  # GPU, and RAM the container cannot give back (file cache left out)
  local gpu ram limit
  gpu="$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null | paste -sd';' -)"
  local dir=/sys/fs/cgroup now
  now="$(cat $dir/memory.current $dir/memory/memory.usage_in_bytes 2>/dev/null | head -1)"
  [[ -f $dir/memory.current ]] || dir=$dir/memory
  ram="$(awk -v u="$now" '{sub(/^total_/, "", $1); v[$1]=$2} END{if (u) printf "%.1f GiB", (u-v["active_file"]-v["inactive_file"]-v["slab_reclaimable"])/2^30}' $dir/memory.stat 2>/dev/null)"
  limit="$(cat /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null | head -1)"
  [[ "$limit" =~ ^[0-9]+$ ]] && limit="$(awk -v b="$limit" 'BEGIN{if (b > 2^50) print "no limit"; else printf "%.0f GiB", b/2^30}')"
  echo "[job] $(date +%H:%M:%S) GPU ${gpu:-unknown}   RAM ${ram:-unknown} of ${limit:-unknown}"
}

server=""; stopping=0
trap 'stopping=1; [[ -n "$server" ]] && kill -TERM "$server" 2>/dev/null' TERM INT
echo "[job] log: $LOG"; memory
(while sleep 60; do memory; done) & monitor=$!
trap 'kill "$monitor" 2>/dev/null' EXIT

quick=0
while :; do
  began=$SECONDS
  bash "$KIT/scripts/start_primary.sh" & server=$!
  wait "$server"; code=$?
  if (( stopping )); then wait "$server" 2>/dev/null; echo "[job] stopped"; exit 0; fi
  (( SECONDS - began < 60 )) && quick=$((quick + 1)) || quick=0
  if (( quick >= 3 )); then echo "[job] the labeler ended 3 times within a minute of starting (exit code $code); giving up, see above" >&2; exit 1; fi
  echo "[job] the labeler ended (exit code $code$( ((code == 137)) && echo ', killed: usually out of RAM')); starting it again"
  sleep 3
done

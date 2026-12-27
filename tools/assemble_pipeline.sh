#!/usr/bin/env bash
# assemble_pipeline.sh - pack pipeline/ (+ docs/) into a transferable folder for the pod.
#   bash tools/assemble_pipeline.sh [OUT=out/sam31_pipeline]
#   WHEELS=<dir>    extra wheels for PE-Core/search (open_clip_torch, faiss-cpu, ...); copied to OUT/wheels
#   WEIGHTS=<dir>   folder holding PE-Core-L-14-336/open_clip_model.safetensors; copied to OUT/weights
# Code-only transfers are a few hundred KB: tar + base64 them with kit/build/make_shards.sh like the labeler kit.
# The SAM 3.1 runtime itself (torch, sam3, torchcodec, FA3, FFmpeg) is pipeline/envkit (build_kit.sh), built once.
set -euo pipefail
R="$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.." && pwd)"
OUT="$(realpath -m "${1:-$R/out/sam31_pipeline}")"
rm -rf "$OUT"; mkdir -p "$OUT"
rsync -a --exclude __pycache__ --exclude 'envkit/sam31_kit' --exclude '*.safetensors' "$R/pipeline/" "$OUT/"
rsync -a "$R/docs/" "$OUT/docs/"
[[ -n "${WHEELS:-}" ]] && rsync -a "$WHEELS/" "$OUT/wheels/"
[[ -n "${WEIGHTS:-}" ]] && rsync -a "$WEIGHTS/" "$OUT/weights/"
(cd "$OUT" && find . -type f ! -name SHA256SUMS.all -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.all)
echo "[assemble] pipeline at $OUT ($(du -sh "$OUT" | cut -f1))"
[[ -f "$OUT/weights/PE-Core-L-14-336/open_clip_model.safetensors" ]] || echo "[assemble] no PE-Core weights (set WEIGHTS) - pe_embed.py will not run" >&2

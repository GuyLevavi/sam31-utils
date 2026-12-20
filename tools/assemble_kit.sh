#!/usr/bin/env bash
# assemble_kit.sh - build the transferable label_ui_kit from this repo (online PC, needs node/npm + rsync).
#   bash tools/assemble_kit.sh [OUT=out/label_ui_kit]
#   WHEELHOUSE=<dir of .whl>          offline Python wheels for the labeler (see kit/build/BUILD.md); copied to OUT/wheelhouse
#   FALLBACK_PREFIX=<kasm-prefix dir> KasmVNC/openbox user-space prefix (kit/build/resolve.sh + closure.sh); copied to OUT/fallback/kasm-prefix
# Then: bash OUT/build/make_shards.sh OUT <shards_dir> 50   (full transfer)   or   tools/make_delta.sh   (update transfer)
set -euo pipefail
R="$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.." && pwd)"
OUT="$(realpath -m "${1:-$R/out/label_ui_kit}")"
rm -rf "$OUT"; mkdir -p "$OUT"
rsync -a "$R/kit/" "$OUT/"
V="$OUT/primary/vsl"; mkdir -p "$V/backend" "$V/frontend"
rsync -a --exclude __pycache__ --exclude tests "$R/labeler/backend/" "$V/backend/"
(cd "$R/labeler/frontend" && npm ci --ignore-scripts --no-audit --no-fund >/dev/null && npm run build >/dev/null)
rsync -a --delete "$R/labeler/frontend/dist/" "$V/frontend/dist/"
cp "$R/labeler/LICENSE" "$R/labeler/THIRD_PARTY_NOTICES.md" "$R/labeler/UPSTREAM.txt" "$V/"
if [[ -n "${WHEELHOUSE:-}" ]]; then rsync -a "$WHEELHOUSE/" "$OUT/wheelhouse/"; else echo "[assemble] WHEELHOUSE not set: OUT/wheelhouse missing (install.sh needs it)" >&2; fi
if [[ -n "${FALLBACK_PREFIX:-}" ]]; then rsync -a "$FALLBACK_PREFIX/" "$OUT/fallback/kasm-prefix/"; else echo "[assemble] FALLBACK_PREFIX not set: fallback (KasmVNC) will not run" >&2; fi
echo "[assemble] kit at $OUT"

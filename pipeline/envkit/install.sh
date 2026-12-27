#!/usr/bin/env bash
# install.sh - pip fallback installer for the SAM 3.1 offline kit (no uv needed).
#
#   source /path/to/env/bin/activate      # env that already has torch (cu128)
#   bash install.sh [PYTHON]               # default PYTHON: python
#
# Never installs torch/torchvision/triton. Preferred path is uv (see TRANSFER.md).
set -euo pipefail
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${1:-${PYTHON:-python}}"
WH="$KIT/wheelhouse"
PIP=("$PY" -m pip install --no-index --find-links "$WH" --no-build-isolation)

die() { echo "install.sh: $*" >&2; exit 1; }

# 1. Python 3.12 + torch present
"$PY" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' \
  || die "need Python 3.12, got $("$PY" -V 2>&1)"
TORCH_VER="$("$PY" -c 'import torch; print(torch.__version__)' 2>/dev/null)" \
  || die "torch is not importable with $PY - install the pod's torch (cu128) first"
TORCH_MM="$(echo "$TORCH_VER" | cut -d. -f1,2)"
echo "python: $("$PY" -V 2>&1)   torch: $TORCH_VER"

# 2. pinned runtime deps (exact versions, all from the wheelhouse)
"${PIP[@]}" -r "$KIT/requirements.txt"

# 3. sam3 without its deps (it pins numpy<2 / ftfy==6.1.1; we use the overrides)
"${PIP[@]}" --no-deps "$WH"/sam3-0.1.0-py3-none-any.whl

# 4. torchcodec matching torch (never >= 0.12: sam3 uses the removed _core API)
case "$TORCH_MM" in
  2.8)  TC=0.7.0 ;;
  2.9)  TC=0.9.1 ;;
  2.10) TC=0.10.0 ;;
  2.11) TC=0.11.1 ;;
  *) TC=""; echo "WARNING: no torchcodec for torch $TORCH_MM - skipping; use --loader cv2" ;;
esac
if [ -n "$TC" ]; then
  "${PIP[@]}" --no-deps "$WH"/torchcodec/torchcodec-"$TC"-cp312-cp312-manylinux_2_28_x86_64.whl
fi

# 5. FA3 (declares torch>=2.9; --no-deps so pip never touches torch)
case "$TORCH_MM" in 2.8) echo "WARNING: flash-attn-3 3.0.1 wants torch>=2.9 (have $TORCH_VER)";; esac
"${PIP[@]}" --no-deps "$WH"/fa3/flash_attn_3-3.0.1-cp310-abi3-manylinux_2_28_x86_64.whl

# 6. env file
cat > "$KIT/sam31_env.sh" <<ENV
# source this before running SAM 3.1 scripts
export SAM31_FFMPEG_DIR="$KIT/ffmpeg-7.1.1"
export PATH="$KIT/ffmpeg-7.1.1/bin:\$PATH"
ENV
echo "wrote $KIT/sam31_env.sh"

# 7. verify
# shellcheck disable=SC1091
source "$KIT/sam31_env.sh"
"$PY" "$KIT/check_env.py"

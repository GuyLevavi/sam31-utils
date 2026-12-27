#!/usr/bin/env bash
# Build the self-contained SAM 3.1 kit (torch 2.11.0+cu128 included) on a machine WITH internet.
# Needs: bash, uv, pip (any python), tar, sha256sum. No GPU needed.
#
#   OLD_KIT=~/Downloads/sam31_offline_py312.tar.gz \
#   FA3_WHL=~/Downloads/flash_attn_3-3.0.1-cp310-abi3-manylinux_2_28_x86_64.whl \
#   ./build_kit.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OLD_KIT="${OLD_KIT:?path to sam31_offline_py312.tar.gz (previous kit)}"
FA3_WHL="${FA3_WHL:?path to flash_attn_3-3.0.1-cp310-abi3-manylinux_2_28_x86_64.whl}"
OUT="${OUT:-$HERE/sam31_kit}"
FA3_SHA=ad5a4df356a786e817dd2ba2e63bb6406dc13d1695fae0b6ba090b8968832ad9

echo "== 1. start from the previous kit (scripts, ffmpeg, sam3/iopath wheels, check_env)"
rm -rf "$OUT" && mkdir -p "$OUT"
tar -xzf "$OLD_KIT" -C "$OUT" --strip-components=1
[[ -L "$OUT/ffmpeg-7.1.1/lib/libavutil.so.59" ]] || { echo "!! ffmpeg symlinks missing in old kit"; exit 1; }
mkdir -p "$OUT/wheelhouse/fa3"
echo "$FA3_SHA  $FA3_WHL" | sha256sum -c -
cp "$FA3_WHL" "$OUT/wheelhouse/fa3/"
# the pipeline scripts come from this repo (pipeline/*.py), not from the old kit
mkdir -p "$OUT/scripts" && cp "$HERE"/../*.py "$OUT/scripts/" && cp "$HERE/check_env.py" "$OUT/check_env.py"
rm -f "$OUT/pyproject.toml" "$OUT/uv.lock" "$OUT/sam31_env.sh" "$OUT/install.sh" "$OUT/fetch_online.sh"   # old pip-route helpers assume a global torch

echo "== 2. online lock (pytorch cu128 index for torch/torchvision, PyPI for the rest)"
cp "$HERE/pyproject.build.toml" "$OUT/pyproject.toml"
(cd "$OUT" && uv lock)
(cd "$OUT" && uv export --frozen --all-groups --no-hashes --no-header --no-annotate --no-emit-project \
   --format requirements-txt -o requirements-lock.txt)
grep -E '^(torch|torchvision|triton|numpy|torchcodec|flash-attn-3)==' "$OUT/requirements-lock.txt"

echo "== 3. download every locked wheel for cp312 / manylinux x86_64"
PLAT=(--only-binary=:all: --no-deps --python-version 3.12 --implementation cp
      --abi cp312 --abi abi3 --abi none
      --platform manylinux_2_28_x86_64 --platform manylinux_2_27_x86_64 --platform manylinux_2_26_x86_64 --platform manylinux_2_25_x86_64 --platform manylinux_2_24_x86_64 --platform manylinux_2_23_x86_64 --platform manylinux_2_22_x86_64 --platform manylinux_2_21_x86_64 --platform manylinux_2_20_x86_64 --platform manylinux_2_19_x86_64 --platform manylinux_2_18_x86_64 --platform manylinux_2_17_x86_64 --platform manylinux_2_16_x86_64 --platform manylinux_2_15_x86_64 --platform manylinux_2_14_x86_64 --platform manylinux_2_13_x86_64 --platform manylinux_2_12_x86_64 --platform manylinux_2_11_x86_64 --platform manylinux_2_10_x86_64 --platform manylinux_2_9_x86_64 --platform manylinux_2_8_x86_64 --platform manylinux_2_7_x86_64 --platform manylinux_2_6_x86_64 --platform manylinux_2_5_x86_64 --platform manylinux2014_x86_64 --platform manylinux2010_x86_64 --platform manylinux1_x86_64 --platform any)
# Local-only packages are NOT downloaded: PyPI has an unrelated sam3 0.1.0 (no BPE asset,
# numpy==1.26) and the cu128 index has torchcodec 0.11.1+cu128; pip would pick those.
# fvcore and antlr4-python3-runtime (hydra's) are sdist-only on PyPI: build their pure-Python wheels instead
SDIST_ONLY='fvcore|antlr4-python3-runtime'
grep -vE "^(sam3|torchcodec|flash-attn-3|iopath|$SDIST_ONLY)==" "$OUT/requirements-lock.txt" > "$OUT/.req-download.txt"
grep -E "^($SDIST_ONLY)==" "$OUT/requirements-lock.txt" | sed 's/ ;.*//' | while read -r req; do
  python3 -m pip wheel -q --no-deps "$req" -w "$OUT/wheelhouse"
done
python3 -m pip download "${PLAT[@]}" \
  --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu128 \
  -r "$OUT/.req-download.txt" -d "$OUT/wheelhouse"
rm -f "$OUT/.req-download.txt"
unzip -Z1 "$OUT/wheelhouse/sam3-0.1.0-py3-none-any.whl" | grep -c 'sam3/assets/bpe_simple_vocab_16e6.txt.gz' >/dev/null \
  || { echo "!! sam3 wheel is not the git build (missing BPE asset)"; exit 1; }
! ls "$OUT"/wheelhouse/torchcodec-*+cu*.whl 2>/dev/null || { echo "!! CUDA torchcodec wheel in wheelhouse"; exit 1; }
# don't duplicate wheels that live in subfolders
for f in "$OUT"/wheelhouse/torchcodec/*.whl "$OUT"/wheelhouse/fa3/*.whl; do rm -f "$OUT/wheelhouse/$(basename "$f")"; done
ls "$OUT"/wheelhouse/torch-2.11.0+cu128-*.whl "$OUT"/wheelhouse/torchvision-0.26.0+cu128-*.whl

echo "== 4. switch to the offline project + offline lock"
cp "$HERE/pyproject.offline.toml" "$OUT/pyproject.toml"
cp "$HERE/pyproject.artifactory.toml" "$OUT/pyproject.artifactory.toml"
cp "$HERE/TROUBLESHOOTING.md" "$OUT/TROUBLESHOOTING.md"
(cd "$OUT" && uv lock --offline)
grep -c '^name = ' "$OUT/uv.lock" | xargs echo "locked packages:"

echo "== 5. fish + bash env files"
cat > "$OUT/sam31_env.sh" <<'EOF'
# bash/zsh:  source sam31_env.sh
_k="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export SAM31_FFMPEG_DIR="$_k/ffmpeg-7.1.1" HF_HUB_OFFLINE=1 UV_LINK_MODE=copy
export PATH="$SAM31_FFMPEG_DIR/bin:$PATH"
EOF
cat > "$OUT/sam31_env.fish" <<'EOF'
# fish:  source sam31_env.fish
set -l _k (path dirname (status filename))
set -gx SAM31_FFMPEG_DIR (path resolve $_k)/ffmpeg-7.1.1
set -gx HF_HUB_OFFLINE 1
set -gx UV_LINK_MODE copy
fish_add_path --global --move --prepend $SAM31_FFMPEG_DIR/bin
EOF

echo "== 6. smoke test: clean venv, offline sync, imports (no GPU needed)"
T="$(mktemp -d)"
cp -r "$OUT/pyproject.toml" "$OUT/uv.lock" "$T/" && ln -s "$OUT/wheelhouse" "$T/wheelhouse"
(cd "$T" && uv venv -q --python 3.12 .venv && UV_LINK_MODE=copy uv sync --offline --frozen --all-groups -q)
"$T/.venv/bin/python" -c "import hydra, submitit, torchmetrics, fvcore.common.param_scheduler, torch.utils.tensorboard, open_clip, faiss; print('train + search groups import ok')"
SAM31_FFMPEG_DIR="$OUT/ffmpeg-7.1.1" "$T/.venv/bin/python" -c "
import sys; sys.path.insert(0, '$OUT/scripts'); import ffmpeg_preload; ffmpeg_preload.preload()
import torch, torchvision, numpy, sam3, torchcodec, cv2, pandas
print('torch', torch.__version__, 'cuda', torch.version.cuda, '| tv', torchvision.__version__,
      '| torchcodec', torchcodec.__version__, '| numpy', numpy.__version__, '| cv2', cv2.__version__)
assert torch.version.cuda.startswith('12.8'), torch.version.cuda"
(cd "$OUT" && SAM31_FFMPEG_DIR="$OUT/ffmpeg-7.1.1" PATH="$OUT/ffmpeg-7.1.1/bin:$PATH" \
   "$T/.venv/bin/python" check_env.py) || echo "(GPU/FA3/checkpoint lines are expected to fail/warn here)"
rm -rf "$T"
du -sh "$OUT" "$OUT/wheelhouse"
echo "done: $OUT   next: ./make_shards.sh"

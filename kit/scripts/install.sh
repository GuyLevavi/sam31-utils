#!/usr/bin/env bash
# install.sh - set up the label UI kit on the pod. Idempotent, no root.
#
#   cd <sam3.1 project>          # the folder with .venv/ and models/sam3.1_multiplex.pt
#   bash <kit>/scripts/install.sh
#
# What it does (and nothing else):
#   1. finds the SAM 3.1 venv (read-only use; it is never modified)
#   2. creates <kit>/.venv from that venv's own base python and installs ONLY the web packages
#      of pyproject.toml, from the package index uv is set up with (uv.toml or UV_DEFAULT_INDEX; pip.conf is not read)
#   3. adds one .pth file to <kit>/.venv that appends the SAM venv's site-packages (torch, numpy, cv2, sam3)
#   4. checks the fallback's native prefix (KasmVNC + openbox) and the XAL client binary
#   5. writes env/label_ui_local.sh with the paths it found (sourced by the start scripts)
#
# Settings (env):  SAM_VENV=<path to the SAM 3.1 venv>   (default: $VIRTUAL_ENV, else ./.venv)
#                  SAM_CKPT=<checkpoint>                 (default: ./models/sam3.1_multiplex.pt)
#                  LABEL_UI_DATA=<data dir on the PVC>    (default: ~/label_ui_data)
#                  XAL_BUNDLE=<xal_bundle dir>            (fallback only; default: auto-detect)
set -euo pipefail
KIT="$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.." && pwd)"
PROJ="$PWD"
say() { echo "[install] $*"; }
die() { echo "[install] ERROR: $*" >&2; exit 1; }
warn() { echo "[install] WARNING: $*" >&2; }

# ---- 1. SAM 3.1 venv --------------------------------------------------------------------------
SAM_VENV="${SAM_VENV:-${VIRTUAL_ENV:-$PROJ/.venv}}"
[[ "$SAM_VENV" == "$KIT/.venv" ]] && SAM_VENV="$PROJ/.venv"      # never mistake our own venv for it
[[ -x "$SAM_VENV/bin/python" ]] || die "no SAM 3.1 venv at $SAM_VENV - cd into the SAM 3.1 project or set SAM_VENV"
SAM_VENV="$(cd "$SAM_VENV" && pwd)"
SAM_PY="$SAM_VENV/bin/python"
read -r SAM_SITE SAM_VER < <(env -u PYTHONPATH -u LD_LIBRARY_PATH "$SAM_PY" -c \
  'import sysconfig,sys; print(sysconfig.get_paths()["purelib"], "%d.%d" % sys.version_info[:2])')
[[ "$SAM_VER" == "3.12" ]] || die "SAM venv is python $SAM_VER; this kit needs 3.12"
say "SAM venv:   $SAM_VENV  (site-packages $SAM_SITE)"
if env -u PYTHONPATH "$SAM_PY" -c 'import sam3, torch' 2>/dev/null; then
  say "SAM venv imports sam3 + torch: ok"
else
  warn "sam3/torch do not import from $SAM_PY - the labeler will only run with SAM_BACKEND=mock"
fi

# base interpreter of the SAM venv (same ABI); prefer /usr/bin/python3.12 when it is that one
home="$(sed -n 's/^home *= *//p' "$SAM_VENV/pyvenv.cfg" 2>/dev/null || true)"
BASE_PY=""
for c in "$home/python3.12" "$home/python3" /usr/bin/python3.12; do
  [[ -x "$c" ]] && { BASE_PY="$c"; break; }
done
[[ -n "$BASE_PY" ]] || die "cannot find the base python of $SAM_VENV (pyvenv.cfg home=$home)"
case "$(readlink -f "$BASE_PY")" in /nix/store/*) warn "base python $BASE_PY is a Nix python - prefer /usr/bin/python3.12";; esac

# ---- 2. add-on venv ---------------------------------------------------------------------------
command -v uv >/dev/null || die "uv not on PATH (the SAM 3.1 kit uses it; add it to PATH)"
cd "$KIT"
if [[ -x .venv/bin/python ]] && ! .venv/bin/python -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' 2>/dev/null; then
  say "removing stale .venv (wrong python)"; rm -rf .venv
fi
[[ -x .venv/bin/python ]] || uv venv -q --python "$BASE_PY" .venv
export UV_LINK_MODE=copy UV_NO_CACHE=1 UV_PYTHON_DOWNLOADS=never
env -u VIRTUAL_ENV -u UV_PROJECT_ENVIRONMENT uv sync -q --project "$KIT" --python "$KIT/.venv/bin/python" \
  || die "uv could not install the web packages. Is its index set (UV_DEFAULT_INDEX or uv.toml), and does it have the versions in pyproject.toml?"
say "add-on venv: $KIT/.venv  (web stack only)"

# ---- 3. link the SAM venv (read-only) ---------------------------------------------------------
ADDON_SITE="$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
cat > "$ADDON_SITE/zz_label_ui_sam_venv.pth" <<EOF
import site; site.addsitedir('$SAM_SITE')
EOF
env -u PYTHONPATH .venv/bin/python - "$SAM_SITE" <<'EOF' || die "the SAM venv link does not work (see above)"
import sys, importlib.util as u
sam_site = sys.argv[1]
for m in ("numpy", "cv2", "PIL"):
    s = u.find_spec(m)
    if s is None:
        sys.exit(f"  {m}: not importable")
    print(f"  {m:6s} -> {s.origin}")
    if not s.origin.startswith(sam_site):
        print(f"  WARNING: {m} does not come from the SAM venv")
EOF

# ---- 4. fallback pieces -----------------------------------------------------------------------
FB="$KIT/fallback"
if [[ -x "$FB/kasm-prefix/usr/bin/Xkasmvnc" ]]; then
  say "fallback: KasmVNC prefix ok ($(du -sh "$FB/kasm-prefix" | cut -f1))"
  find "$FB/kasm-prefix" -xtype l | head -1 | grep -q . && warn "broken symlinks in kasm-prefix (copied through SMB/NTFS?) - re-extract on a Linux disk"
else
  warn "fallback/kasm-prefix missing or not executable - start_fallback.sh will not work"
fi
XAL_BIN=""; XAL_BUNDLE="${XAL_BUNDLE:-}"
for d in "${XAL_BUNDLE:-}" "$KIT/../xal_bundle" "$HOME/xal_bundle" "$PROJ/xal_bundle" "$FB"; do
  [[ -n "$d" && -f "$d/browser/X-AnyLabeling-v4.3.4-Linux-CPU" ]] && { XAL_BIN="$(cd "$d/browser" && pwd)/X-AnyLabeling-v4.3.4-Linux-CPU"; XAL_BUNDLE="$(cd "$d" && pwd)"; break; }
done
[[ -n "$XAL_BIN" ]] && say "fallback: X-AnyLabeling client $XAL_BIN" \
  || warn "fallback: X-AnyLabeling client not found (set XAL_BUNDLE=<xal_bundle dir> and re-run)"

# ---- 5. local settings ------------------------------------------------------------------------
DATA="${LABEL_UI_DATA:-$HOME/label_ui_data}"
mkdir -p "$DATA"
CKPT="${SAM_CKPT:-$PROJ/models/sam3.1_multiplex.pt}"
[[ -f "$CKPT" ]] || warn "checkpoint not found: $CKPT (set SAM_CKPT and re-run, or export it before starting)"
mkdir -p "$KIT/env"
cat > "$KIT/env/label_ui_local.sh" <<EOF
# written by install.sh on $(date '+%F %T'); re-run install.sh to change
export LABEL_UI_KIT='$KIT'
export SAM_VENV='$SAM_VENV'
export SAM_CKPT="\${SAM_CKPT:-$CKPT}"
export LABEL_UI_DATA="\${LABEL_UI_DATA:-$DATA}"
export XAL_BUNDLE="\${XAL_BUNDLE:-$XAL_BUNDLE}"
export XAL_BIN="\${XAL_BIN:-$XAL_BIN}"
EOF
say "settings:   $KIT/env/label_ui_local.sh"
say "next:       .venv/bin/python scripts/check_env.py ; and bash scripts/smoke_test.sh"

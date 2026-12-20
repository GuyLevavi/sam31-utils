#!/usr/bin/env bash
# start_fallback.sh - X-AnyLabeling in the browser via KasmVNC (replaces the Qt-VNC + noVNC setup).
# Foreground; Ctrl+C stops everything it started.
#
#   bash scripts/start_fallback.sh
#
# One desktop per annotator: XAL_ANNOTATORS="a1 a2" -> display :11 on port 6901, :12 on 6902, ...
# Env (defaults):  KASM_HOST=127.0.0.1 (0.0.0.0 for a Run:ai tool)   KASM_BASE_PORT=6901
#                  LABEL_UI_PASSWORD  (set it: browser asks user = annotator name, this password;
#                                      unset = no password, only OK on 127.0.0.1 + port-forward)
#                  XAL_CLIPS_DIR=$PWD   KASM_FPS=30   XAL_START_SERVER=auto (starts xal_bundle server if 8000 is free)
set -euo pipefail
KIT="$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.." && pwd)"
[[ -f "$KIT/env/label_ui_local.sh" ]] || { echo "run scripts/install.sh first" >&2; exit 1; }
. "$KIT/env/label_ui_local.sh"
PFX="$KIT/fallback/kasm-prefix"
[[ -x "$PFX/usr/bin/Xkasmvnc" ]] || { echo "missing $PFX (re-run install.sh)" >&2; exit 1; }
[[ -n "${XAL_BIN:-}" && -f "$XAL_BIN" ]] || { echo "X-AnyLabeling client not found: set XAL_BUNDLE and re-run install.sh" >&2; exit 1; }
chmod +x "$XAL_BIN" 2>/dev/null || true
HOSTIF="${KASM_HOST:-127.0.0.1}"; BASE="${KASM_BASE_PORT:-6901}"; FPS="${KASM_FPS:-30}"
CLIPS="$(cd "${XAL_CLIPS_DIR:-$PWD}" && pwd)"
RUN="$LABEL_UI_DATA/run/fallback"; mkdir -p "$RUN"
LIB="$PFX/usr/lib/x86_64-linux-gnu:$PFX/lib/x86_64-linux-gnu"
pids=()
cleanup() { trap - EXIT; ((${#pids[@]})) && kill "${pids[@]}" 2>/dev/null; sleep 1; ((${#pids[@]})) && kill -9 "${pids[@]}" 2>/dev/null; return 0; }
trap cleanup EXIT; trap 'exit 143' INT TERM

# Xkasmvnc runs "/tmp/kxb/xkbcomp" (binary-patched from /usr/bin, which we cannot write to)
mkdir -p /tmp/kxb && ln -sfn "$PFX/usr/bin/xkbcomp" /tmp/kxb/xkbcomp

# fonts for Qt and openbox
cat > "$RUN/fonts.conf" <<EOF
<?xml version="1.0"?><!DOCTYPE fontconfig SYSTEM "fonts.dtd"><fontconfig>
<dir>$PFX/usr/share/fonts</dir><dir>/usr/share/fonts</dir><cachedir>$RUN/fc-cache</cachedir>
<alias><family>sans-serif</family><prefer><family>DejaVu Sans</family></prefer></alias>
</fontconfig>
EOF
# openbox: maximize main windows, dialogs stay movable
perl -0pe 's|<applications>.*?</applications>|<applications><application class="*" type="normal"><decor>yes</decor><maximized>true</maximized></application></applications>|s' \
  "$PFX/etc/xdg/openbox/rc.xml" > "$RUN/rc.xml"

# the SAM 3.1 server the client talks to (from the existing xal_bundle)
if [[ "${XAL_START_SERVER:-auto}" != no ]] && ! (exec 3<>/dev/tcp/127.0.0.1/8000) 2>/dev/null; then
  if [[ -f "$XAL_BUNDLE/server/start_server.sh" ]]; then
    echo "starting X-AnyLabeling-Server (log: $RUN/xal_server.log)"
    bash "$XAL_BUNDLE/server/start_server.sh" > "$RUN/xal_server.log" 2>&1 & pids+=($!)
  else
    echo "WARNING: nothing on 127.0.0.1:8000 and no xal_bundle server found - SAM will not respond" >&2
  fi
fi

i=0
for name in ${XAL_ANNOTATORS:-a1}; do
  [[ "$name" =~ ^[a-z0-9][a-z0-9_-]{0,31}$ ]] || { echo "bad annotator name '$name'" >&2; exit 1; }
  d=$((11 + i)); port=$((BASE + i)); i=$((i + 1))
  h="$RUN/homes/$name"; mkdir -p "$h"
  [[ -f "$h/.xanylabelingrc" ]] || printf 'remote_server_settings:\n  server_url: http://127.0.0.1:%s\n  api_key: ""\n  timeout: 180\n' "${XAL_PORT:-8000}" > "$h/.xanylabelingrc"
  auth=(-SecurityTypes None -DisableBasicAuth)
  if [[ -n "${LABEL_UI_PASSWORD:-}" ]]; then
    printf '%s\n%s\n' "$LABEL_UI_PASSWORD" "$LABEL_UI_PASSWORD" | env LD_LIBRARY_PATH="$LIB" "$PFX/usr/bin/kasmvncpasswd" -u "$name" -w "$h/.kasmpasswd" >/dev/null
    auth=(-SecurityTypes None -KasmPasswordFile "$h/.kasmpasswd")
  elif [[ "$HOSTIF" != 127.0.0.1 ]]; then
    echo "WARNING: $HOSTIF without LABEL_UI_PASSWORD: anyone who reaches port $port controls this desktop" >&2
  fi
  rm -f "/tmp/.X$d-lock" "/tmp/.X11-unix/X$d"
  env HOME="$h" LD_LIBRARY_PATH="$LIB" "$PFX/usr/bin/Xkasmvnc" ":$d" -interface "$HOSTIF" -websocketPort "$port" \
    -httpd "$PFX/usr/share/kasmvnc/www" "${auth[@]}" -publicIP 127.0.0.1 -xkbdir "$PFX/usr/share/X11/xkb" \
    -geometry 1920x1080 -depth 24 -FrameRate "$FPS" -RectThreads 4 \
    > "$h/xvnc.log" 2>&1 & pids+=($!)
  for _ in $(seq 50); do [[ -S /tmp/.X11-unix/X$d ]] && break; sleep 0.2; done
  [[ -S /tmp/.X11-unix/X$d ]] || { echo "Xkasmvnc :$d did not start, see $h/xvnc.log" >&2; tail -5 "$h/xvnc.log" >&2; exit 1; }
  env HOME="$h" DISPLAY=":$d" LD_LIBRARY_PATH="$LIB" XDG_DATA_DIRS="$PFX/usr/share" XDG_CONFIG_DIRS="$PFX/etc/xdg" \
    FONTCONFIG_FILE="$RUN/fonts.conf" "$PFX/usr/bin/openbox" --config-file "$RUN/rc.xml" > "$h/openbox.log" 2>&1 & pids+=($!)
  (
    cd "$CLIPS"
    while true; do           # restart the client if it is closed or crashes
      tmp="${TMPDIR:-/tmp}/xal_kasm_$name"; rm -rf "$tmp"; mkdir -p "$tmp"
      env HOME="$h" DISPLAY=":$d" QT_QPA_PLATFORM=xcb TMPDIR="$tmp" LANG=C.UTF-8 LC_ALL=C.UTF-8 \
        LD_LIBRARY_PATH="$LIB" FONTCONFIG_FILE="$RUN/fonts.conf" \
        "$XAL_BIN" --no-auto-update-check --work-dir "$h" ${XAL_CLIENT_ARGS:-} >> "$h/client.log" 2>&1 || true
      sleep 3
    done
  ) & pids+=($!)
  echo "  $name: http://$HOSTIF:$port/   (display :$d, logs $h)"
done
echo $$ > "$LABEL_UI_DATA/run/fallback.pid"
echo "fallback up. Windows: scripts/port_forward.ps1 -Port $BASE   Ctrl+C here stops it."
wait -n "${pids[@]}"; echo "a process exited; stopping" >&2

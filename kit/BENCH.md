# BENCH (PC, 2026-12-20)

Setup: pod stand-in (Ubuntu 24.04, uid 10001, no caps), real browser, every byte through `bench/linkemu.py`
emulating **20 Mbit/s + 40 ms RTT** (typical VPN/gateway). Clip: 30 s colour 1920×1080 (901 frames).

## Why the old setup is slow (measured)

| action | Qt-VNC + noVNC (old) | KasmVNC (fallback) | web labeler (primary) |
|---|---|---|---|
| connect / open clip | 9.2 MB, 4.7 s | 0.9–1.8 MB, ~1.1 s | 0.35 MB app + ~5.6 MB prefetch of 20 frames (background) |
| next frame | **6.9 MB, 2.9 s** | **150–340 kB, ~0.29 s** (+~20 kB lossless refine) | 285 kB JPEG, **0 ms when prefetched** |
| click on a panel | 6.4 MB (full repaint) | few kB | local |
| pan / zoom | full canvas each step → **~0.4 fps** (calc.) | ~7–16 fps at 20 Mbit, 30 fps cap above ~60 Mbit (calc.) | local, 60 fps |
| click → mask | SAM time + ~3 s repaint | SAM time + ~0.3 s | SAM time + RTT + mask PNG (few kB) |

KasmVNC screen was 1440×900 (it resizes to the browser), Qt-VNC 1920×1080: per megapixel the gap is ~17×.
"calc." = link bytes/s ÷ measured bytes per full-canvas update (the drag tool could not produce a continuous pan).
Qt's VNC plugin only speaks Raw/Hextile, so no setting fixes it.

## Not measured yet (needs the pod)
- Real tunnel: on the pod `python3 -m http.server 8099` in a dir with a 200 MB file; on Windows
  `curl -o NUL -w "%{speed_download}" http://127.0.0.1:8099/big.bin` through the same port-forward; and
  `curl -w "%{time_total}"` on a small file ×10 for RTT. ≥ 60 Mbit/s makes the fallback feel close to local.
- SAM 3.1 on the H100: `check_env.py --sam` prints prompt latency and propagation fps; `smoke_test.sh --video <30 s clip>` the same over HTTP.
- Concurrent annotators per GPU.

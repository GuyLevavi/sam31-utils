# Troubleshooting

## Reassembly
| symptom | fix |
|---|---|
| `expected N shards, found M` | a shard is missing: copy it again |
| `re-copy the FAILED shard(s)` | `sha256sum -c SHA256SUMS` names the bad one; copy only that one |
| `tar sha256 mismatch` | shards from two different builds are mixed: use one folder |
| `install.sh` warns "broken symlinks in kasm-prefix" | extracted on SMB/NTFS: re-run `reassemble.sh` onto a Linux disk (PVC/home) |

## Shell, Python, Nix
| symptom | fix |
|---|---|
| `set -gx`/`export` errors | env files: `source env/label_ui_env.fish` (fish) or `env/label_ui_env.sh` (bash). Scripts: always `bash script.sh` |
| wrong `uv`/`python` | `type -a uv python3.12`; Nix ones first in PATH → put `/usr/bin` first or set `SAM_VENV` |
| check_env: numpy/cv2/torch "ELSEWHERE" | the SAM venv link is wrong: `SAM_VENV=<proj>/.venv bash scripts/install.sh` again |
| `GLIBC`/`libstdc++` errors | stray `LD_LIBRARY_PATH`: test with `env -u LD_LIBRARY_PATH bash scripts/start_primary.sh` (the scripts already drop `/nix/` entries) |

## Port-forward / access
| symptom | fix |
|---|---|
| `port is in use` | `LABEL_UI_PORT=8020` (or `KASM_BASE_PORT`), forward that port |
| forward dies when idle | `port_forward.ps1` pings every 20 s and restarts the forward |
| page loads, API 404 behind a Run:ai tool | the gateway path differs: `set -gx LABEL_UI_PREFIX <project>/<job>` (or `""` to disable) |
| POST → 403 "Cross-site modification not allowed" | gateway rewrites Host without X-Forwarded-Host: report the gateway URL; quick test via port-forward works |
| slow frames | measure the tunnel (BENCH.md "pod run"); ask admins for a host-routed Ingress (path-based routing breaks websockets for the fallback) |

## Primary (web labeler)
| symptom | fix |
|---|---|
| "SAM did not load" at the first click | nothing is labelled by a stand-in any more. Check the checkpoint path (`SAM_CKPT`), `check_env.py --sam`; restart after fixing (a CUDA error poisons the process) |
| "The labeler does not start: The sam3 at … is not the one the labeler was tested with" | the SAM 3.1 environment has another sam3 than commit 31cb7e6. Install that one, or start with `SAM3_ALLOW_UNTESTED=1` and run `scripts/gpu_test.sh` before labeling with it |
| first visit asks for a setup code | you are not on a port-forward. The code is in the output of `start_primary.sh` (or the job's log) |
| "Too many wrong passwords" | wait the seconds it says; it counts per account and address |
| `sam3` error on 3.1 checkpoint | sam3 too old: needs `build_sam3_predictor` (pod's 31cb7e6 has it) |
| FA3 import error at load | `set -gx SAM_USE_FA3 false` |
| GPU OOM with several users | one model is shared; sessions keep state per user. Fewer concurrent sessions, shorter clips, or a bigger GPU portion. Idle sessions close after `SAM_SESSION_IDLE_SECONDS` (600) |
| GPU OOM partway through a long Propagate | Since v7 the app drops SAM's per-frame mask copy after saving each frame (`SAM_EVICT_FRAME_OUTPUTS`, default on). If it still runs out: fewer objects or shorter ranges; **Release SAM** in the SAM menu (top right) frees everything; objects carry on from their saved masks |
| Add dialog says "converted to JPEG frames" | torchcodec is missing from the SAM venv or cannot load FFmpeg 4-8 (`libavcodec.so.58-62`, and `libpython3.12.so`). Check: `.venv/bin/python -c "from torchcodec.decoders import VideoDecoder"`. JPEG frames still work; they just use disk |
| a clip in the Videos list says "stored as JPEG frames" | point at it for the reason. Usually torchcodec returned wrong frames for that file (most `.ts`, `.mpg`, `.avi`), so the labeler keeps its own copies of the frames. Nothing to do; it uses more disk |
| masks and picture do not match in a clip added before v13 | `bash scripts/check_frames.sh` (see README) |
| Frame shows "Source video not found" | A torchcodec clip reads its source file on every view. Put the file back at the path shown under the clip name |
| First view of a far frame is slow (0.5-2 s) | The decoder starts from the previous keyframe; long keyframe spacing makes far jumps slow. Since v14 the whole clip is read into RAM in the background after it is opened (`LABEL_UI_FRAME_CACHE_MB`, default 400 for all clips together; `LABEL_UI_DECODE_THREADS`, default 2), so this only happens in the first seconds. Raise the limit for long clips if the pod has RAM to spare |
| GPU or RAM numbers on the page look wrong | `bash scripts/performance.sh --check` prints them beside those of `nvidia-smi` and the pod. If only a share of a GPU is yours and nothing in the pod says so, set `LABEL_UI_GPU_LIMIT_GB` to it |
| first open of a clip is slow | frames are fetched as JPEGs and prefetched 20 ahead; 1080p ≈ 285 KB/frame. Re-visited frames come from browser cache |
| Add from pod: "Not under an allowed folder" / folder missing | `set -gx LABEL_UI_MEDIA_ROOTS /your/data:/other` and restart `start_primary.sh` |
| video shows "Failed: OpenCV cannot open" | codec not in OpenCV's ffmpeg: convert on the pod (`ffmpeg -i in.mkv -c:v libx264 out.mp4`) or add a folder of JPEG frames instead |
| video shows "Failed: Server restarted during import" | remove it (trash icon) and add it again |
| "Cannot remove the video now" | a propagation is running on that clip: press Stop first |
| Propagate saved only the first frame, worked on the 2nd try (old version) | fixed in v4: SAM 3.1 multiplex dropped new masks on frames it had not cached yet |
| masks missing on frames you looked at during a run; progress bar stuck at 0 until the end | the gateway buffers the stream. v5 re-checks each frame when you open it and sends `X-Accel-Buffering: no`; if the bar still does not move, use port-forward instead of the Run:ai URL |
| server log full of GET lines (old version) | v6 hides routine frame/annotation/status polls; `set -gx LABEL_UI_DEBUG 1` before `start_primary.sh` shows them again |
| "None of these objects is tracked now" / grey dots | the objects were unlinked or have no mask: click each once, then propagate. Since v10 objects with masks stay tracked after a restart |
| `NoneType object has no attribute 'get'` after the 16th object (v9 and older) | SAM's session takes 16 objects; v10 has no such limit |
| click on a tracked frame removes the mask or does nothing (v9 and older) | fixed in v10: clicks correct the mask that is there |
| Stop stayed stuck, then "SAM is busy" (v7 and older) | fixed in v8: the server waited on a browser/gateway that had stopped reading. If it ever returns, note what the `start_primary.sh` terminal prints around the Stop |
| pod RAM grows during Propagate / pod killed | v10 keeps only the last 16 frames of tracking. If it still happens, run `scripts/start_job.sh` and send its memory lines; `SAM_TRACK_FROM_MASKS` must not be `false` |
| object vanishes after an RGB/IR switch | click it on the first frame where you see it again and Propagate: v9 restarts its tracker there and fills the gap back to where it was lost |
| YOLO export: "No clip is marked Done" / "Give these objects a class first" | set finished clips to Done in the Videos list / give the named objects a class (`Shift+1`..`Shift+6`) |
| Propagate says there is nothing to do | every frame in the range already has an up-to-date mask. Tick **Redo** to track it again |
| second text prompt overwrote the first class (old version) | fixed in v4: each text/box prompt gets new object ids |
| slow frame stepping | `set -gx LABEL_UI_FRAME_JPEG_QUALITY 75` (default 90) before `start_primary.sh` makes the pictures smaller; for clips stored as JPEG frames set `LABEL_UI_JPEG_QUALITY` (default 95) before adding them |
| downloaded export zip is invalid (old version) | fixed: the link was absolute and broke behind the Run:ai path prefix. The zip is also on the pod (path shown under the progress bar) |

## Fallback (KasmVNC + X-AnyLabeling)
| symptom | fix |
|---|---|
| black page / `Xkasmvnc did not start` | see `~/label_ui_data/run/fallback/homes/<name>/xvnc.log`. Stale lock: `rm /tmp/.X11-lock /tmp/.X11-unix/X11` (display 11 = first annotator) |
| `XKB: Failed to compile keymap` | `/tmp/kxb/xkbcomp` symlink missing (start script creates it); `/tmp` must be writable |
| window not maximized / no title bar | openbox log in the same folder |
| wrong keyboard layout | KasmVNC sends keysyms; US layout on the server is fine for any client layout. Odd keys: use KasmVNC's side panel keyboard |
| clipboard | KasmVNC side panel → clipboard (text only) |
| high CPU | `set -gx KASM_FPS 15`; fewer annotators per pod |
| NVENC | not used; KasmVNC encodes JPEG/WebP on the CPU. `NVIDIA_DRIVER_CAPABILITIES` needs no `video` |
| SAM not responding | the client needs X-AnyLabeling-Server on 8000 (`~/label_ui_data/run/fallback/xal_server.log`) |

## SAM 3.1
`check_env.py --sam` prints the predictor class; it should be the multiplex one for `version="sam3.1"`.
If it's not, the checkpoint isn't the 3.1 multiplex file.

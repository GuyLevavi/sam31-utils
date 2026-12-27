# HANDOFF: replace the slow noVNC labeling setup, and ship it as an air-gapped b64 kit

You are a coding agent on the user's online PC. The work is for an **air-gapped Run:ai cluster** with
an H100 pod that **already runs SAM 3.1** (a working venv/wheelhouse: torch+cu128, FA3, Meta `sam3` with 3.1
multiplex checkpoints). Annotators use **Windows laptops, where corporate antivirus breaks local installs**
(the X-AnyLabeling desktop client would not launch). A previous coding session worked around this by running
X-AnyLabeling (XAL) **on the pod behind noVNC**. It works but is far too slow. Your job:

1. Find out from the previous session what was built, and why it is slow.
2. Compare a better remote-desktop transport against browser-native labelers that talk to SAM 3.1 directly.
   Measure; don't guess.
3. Build the winner (plus a fallback) as a **self-contained offline kit**, shard it as **base64** like the
   SAM 3.1 kit, test the round trip, and write the pod-side instructions and troubleshooting docs.

Don't paste large files into chat. Build everything on disk and report the paths, sizes and sha256s.

---

## 0. Ground rules (carried over from earlier kits)

- **Never modify the working SAM 3.1 environment on the pod.** Add-ons go into a separate venv that is locked
  to the pod's existing versions (torch, numpy, opencv, sam3). If you must share the venv, install with
  `--no-deps` from pinned wheels only, and say so in the docs.
- Pod shell is **fish**. Ship `*_env.fish` (using `set -gx` / `fish_add_path`) plus `*_env.sh`. Kit scripts are
  bash: run them as `bash script.sh`.
- Pod may have **Nix** paths leaking in. Prefer `/usr/bin/python3.12` as the base interpreter, and check that
  `torch.__file__` and `cv2.__file__` resolve inside the venv.
- Use **uv** for Python (`uv lock`, `uv sync --offline --frozen`, `UV_LINK_MODE=copy`).
- Every service binds to **127.0.0.1** on the pod and is reached through `runai workspace port-forward` (or an
  admin-provided Service/Ingress). Turn on auth (API key or password) anyway.
- Licenses: record each component's license in `LICENSES.md`. XAL and XAL-Server are AGPL-3.0, SAM 3.1 is under the
  SAM License. **Exclude** anything non-commercial-only (e.g. Lableit).

## 1. Recover the previous session (do this first; ask nothing until done)

- Find the Claude Code transcript: `ls -t ~/.claude/projects/*/*.jsonl | head`, then grep for
  `novnc|websockify|x11vnc|Xvfb|X-AnyLabeling|xanylabeling`. Also search the user's repos and Downloads for the
  previous bundle (`*novnc*`, `xal_bundle_*`, `reassemble.sh`, `make_shards.sh`, `SHA256SUMS`).
- Write `NOTES_prev_session.md` covering:
  - **Pod facts:** OS and glibc version, root or not, `apt` available or not, base image, custom images allowed in
    Run:ai or not, internal registry, Artifactory repos (PyPI, generic, docker?), and
    `NVIDIA_DRIVER_CAPABILITIES` (does it include `video`? that decides whether NVENC works).
  - **What runs where:** XAL version, XAL-Server version, how SAM 3.1 is wired in (stock plugin or custom),
    the Xvfb resolution and depth, the window manager, the x11vnc flags, and the websockify/noVNC ports.
  - **How it is reached:** `runai workspace port-forward`? Ingress (host- or path-based)? NodePort?
  - **Symptoms:** what exactly is slow (panning/zooming, drawing polygons, click→mask, video playback, propagation).
- Reuse the previous kit's `make_shards.sh` / `reassemble.sh` if you find them. If not, use the ones in §6.

## 2. Diagnose before replacing

Measure on the pod, or with the user's help, and log the numbers in `BENCH.md`:

1. **Tunnel:** bandwidth and RTT through the same port-forward path. Serve a 200 MB file with `python -m http.server`
   on the pod, then time `curl` from Windows, and time small requests. `runai`/`kubectl port-forward` goes through the
   API server and is often only a few MB/s with extra latency. If it is the bottleneck, every option suffers, so
   draft a short request to the cluster admins for a host-routed Ingress or Service with WebSocket support
   (path-based routing breaks websockets).
2. **Encoder:** check x11vnc CPU usage, encoding (Raw/Tight/ZRLE), the JPEG quality setting, and the frame rate cap.
3. **Rendering:** Xvfb has no GPU, so Qt falls back to software rendering. Check whether XAL's canvas repaint is CPU-bound at the
   chosen resolution. A 1920×1080 screen with a 1280×720 view is often enough.

Note any quick noVNC fixes (lower resolution, `-ncache`, quality and compression settings), but expect to replace it.

## 3. Candidates

### R — keep XAL, replace the transport (pixels still cross the wire)
| id | transport | notes to verify |
|---|---|---|
| R1 | **Xpra HTML5 client** (seamless or desktop mode), H.264 via x264 or NVENC over one WebSocket port | Usually the best fit for a single TCP port-forward. Packaging without root is the hard part. |
| R2 | **KasmVNC** (WebSocket, JPEG/WebP, adaptive quality, built-in web client) | Easier to set up than Xpra and much better than noVNC. Ships as .deb packages. |
| R3 | **Selkies** (GStreamer, WebRTC, NVENC) | Best frame rate, but WebRTC needs UDP or a TURN-over-TCP relay. Check whether current builds offer a WebSocket transport. Only try it if the tunnel and ingress allow. |

Packaging paths, in order of preference: (a) a custom OCI image (podman build → `podman save` → shard → push to the
internal registry), if Run:ai allows custom images; (b) user-space extraction (`dpkg -x` of matching-distro .debs into
a prefix, plus a wrapper that sets `LD_LIBRARY_PATH`/`PATH`); (c) a conda-forge env. Match the pod's distro and glibc.

### W — browser-native labeler on the pod (only frames, prompts and masks cross the wire; UI drawing is local)
| id | project | claimed features (verify in the code) |
|---|---|---|
| W1 | `github.com/Alioth5670/VideoSegLabeling` | React+TS frontend with a FastAPI backend; point, box, polygon and text prompts; SAM3/SAM3.1; mask propagation; SQLite per video; export |
| W2 | `github.com/OSU-SAI-Lab/Welding_sam3` | Separate GPU API and UI; upload → chunk → click points → preview → track → export MP4/COCO/YOLO. Points only? |
| W3 | `github.com/lhao0301/sam3` (app/) | Box and point prompts, propagation forward and backward, `facebook/sam3.1` checkpoint option, frames over REST and masks over WebSocket. 0 stars and AI-written, so treat it as a code donor. |

For each W candidate: build the frontend **online** (ship `dist/` only, no node on the pod), point the backend at the
pod's existing SAM 3.1 predictor and checkpoint (write a thin adapter if needed, without forking the sam3 code), and
check how frames reach the browser. Fetching JPEG frames once per frame by index and caching them is fine. Base64 frames
inside JSON on every request is not. Check exports against the toolkit's formats (COCO RLE, YOLO-seg, and
`frames.jsonl` via a converter like the previous `xal_to_frames.py`).

### N — native XAL on Windows (reference only)
Draft a one-paragraph IT request for an antivirus exclusion or a signed build. Don't build anything for it.

## 4. Shoot-out and decision

Run each candidate end to end on one 30 s IR clip and one 30 s colour clip. Use the real pod if possible; otherwise
run on the PC with a CPU or mock SAM backend for UI and transport numbers, then confirm on the pod. Record in `BENCH.md`:

- **Responsiveness:** pan and zoom frame rate as the annotator sees it, time from click to visible mask, and time
  from polygon vertex to visible point.
- **Throughput:** propagation speed (frames/s) and time to load a 30 s clip.
- **Feature coverage:** SAM 3.1 text prompts, point and box prompts, multi-object tracking, propagation direction,
  correcting a track mid-video, and export formats.
- **Cost:** kit size, root needed or not, number of native libraries, and how many annotators can work at once.
- **Health:** last commit date, stars, open issues, license.

Then pick a **primary and a fallback**. Default rule (override it if the measurements say otherwise): if R1 or R2
reaches roughly 25+ fps panning and under 200 ms click→mask through the real tunnel, ship it as primary, because it
keeps XAL's mature UI. Otherwise ship the best W as primary. Ship the other as fallback in the same kit. W kits are
small, so including one costs little. Write the reasoning in `DECISION.md` as a short tradeoff table.

## 5. Kit layout (`label_ui_kit/`)

```
label_ui_kit/
  README_POD.md            # step-by-step on the pod (fish syntax), from reassemble to first label
  TROUBLESHOOTING.md       # symptom → fix tables (see §7)
  DECISION.md  BENCH.md  LICENSES.md  NOTES_prev_session.md
  wheelhouse/              # only the add-on wheels, cp312 manylinux x86_64, pinned to pod versions
  pyproject.toml uv.lock   # add-on venv; resolves offline from ./wheelhouse
  primary/                 # e.g. xpra-prefix/ or kasmvnc-prefix/ or web/dist + backend/
  fallback/
  image/ (optional)        # <name>.oci.tar if the custom-image route is used
  scripts/
    install.sh             # idempotent; creates the add-on venv, unpacks prefixes, no root unless verified
    start_primary.sh  start_fallback.sh  stop.sh
    check_env.py           # imports, versions, ports free, SAM 3.1 loads, one image + one 30-frame propagate
    smoke_test.sh          # starts the service, runs one prompt over HTTP, checks mask non-empty, stops
    port_forward.ps1       # Windows: runai workspace port-forward + opens the browser URL
    runai_workspace.yaml   # fractional GPU, ports, env (NVIDIA_DRIVER_CAPABILITIES incl. video if NVENC)
  env/ label_ui_env.fish  label_ui_env.sh
```

## 6. b64 shards (same contract as the SAM 3.1 kit; tested round trip, corruption and missing-shard cases)

`make_shards.sh`:
```bash
#!/usr/bin/env bash
# usage: bash make_shards.sh <SRC_DIR> <OUT_DIR> [SHARD_MB=50]
set -euo pipefail
me=$(dirname "$(realpath "${BASH_SOURCE[0]}")"); src=$(realpath "$1"); out=$(realpath -m "$2"); mb=${3:-50}
name=$(basename "$src"); parent=$(dirname "$src")
mkdir -p "$out"; rm -f "$out/$name".tar.b64.* "$out"/SHA256SUMS
tar -C "$parent" -cf - "$name" | base64 -w0 | split -b "${mb}M" -d -a 4 - "$out/$name.tar.b64."
cd "$out"
ls "$name".tar.b64.* | wc -l | tr -d ' ' > SHARDCOUNT
sha256sum "$name".tar.b64.* > SHA256SUMS
cat "$name".tar.b64.* | base64 -d | sha256sum | awk -v n="$name.tar" '{print $1"  "n}' > "$name.tar.sha256"
echo "$name" > KITNAME
cp "$me/reassemble.sh" .
echo "[shards] $(cat SHARDCOUNT) x ${mb}MB -> $out"
```

`reassemble.sh` (keep it next to `make_shards.sh`; it gets copied into the shard folder):
```bash
#!/usr/bin/env bash
# usage: bash reassemble.sh <DEST_DIR>   (run from anywhere; shards sit next to this script)
set -euo pipefail
here=$(dirname "$(realpath "${BASH_SOURCE[0]}")"); dest=$(realpath -m "$1"); cd "$here"
name=$(cat KITNAME); want=$(cat SHARDCOUNT); have=$(ls "$name".tar.b64.* | wc -l | tr -d ' ')
[ "$want" = "$have" ] || { echo "expected $want shards, found $have"; exit 1; }
sha256sum --quiet -c SHA256SUMS || { echo "re-copy the FAILED shard(s)"; exit 1; }
got=$(cat "$name".tar.b64.* | base64 -d | sha256sum | awk '{print $1}')
[ "$got" = "$(awk '{print $1}' "$name.tar.sha256")" ] || { echo "tar sha256 mismatch"; exit 1; }
mkdir -p "$dest"; cat "$name".tar.b64.* | base64 -d | tar -C "$dest" -xpf -
echo "[ok] $dest/$name"
```

Steps:
1. `bash make_shards.sh ./label_ui_kit ./label_ui_shards 50` (raise the shard size if the transfer channel allows).
2. Verify locally: `bash label_ui_shards/reassemble.sh /tmp/verify`. Check that symlinks in native prefixes survived
   (`find /tmp/verify -type l | head`), run `scripts/check_env.py` in a pod-like container if you can
   (matching distro, no network: `podman run --network none`), then delete `/tmp/verify`.
3. Deliver as `~/Downloads/label_ui_shards_<date>/` plus a top-level `SHA256SUMS`, and report the shard count and total size.

On the pod:
```fish
bash reassemble.sh ~/label_ui
cd ~/label_ui/label_ui_kit; bash scripts/install.sh; source env/label_ui_env.fish
.venv/bin/python scripts/check_env.py; and bash scripts/smoke_test.sh
bash scripts/start_primary.sh        # Windows: run scripts/port_forward.ps1, open the printed URL
```

## 7. TROUBLESHOOTING.md must cover at least

- **Reassembly:** FAILED shard → re-copy that one shard; missing shard; symlinks lost on SMB/NTFS → extract onto a Linux disk.
- **fish vs bash:** env syntax, PATH order (`type -a`), running scripts with `bash`.
- **Nix leakage:** wrong python, torch or cv2; stray `LD_LIBRARY_PATH` (test with `env -u LD_LIBRARY_PATH`).
- **Port-forward:** port already in use, the forward dying when idle (add a keepalive loop in `port_forward.ps1`),
  websocket blocked by path-based ingress, low throughput (point to the admin request in `BENCH.md`).
- **Remote desktop:** black screen (Xvfb or window manager not started), keyboard layout, clipboard, NVENC missing
  (fall back to x264 and say how to tell which one is in use), high CPU (lower resolution or frame rate).
- **Web labeler:** CORS, a huge first load (frame cache), GPU OOM with several sessions (limit concurrent sessions),
  checkpoint path, sam3 version mismatch with 3.1 checkpoints.
- **SAM 3.1:** the checkpoint needs the latest `sam3` code; confirm the multiplex tracker is actually used.

## 8. After the pod run passes: Artifactory

- Wheels → the PyPI repo with `uv publish --publish-url …/api/pypi/<repo> --check-url …/simple <wheels>`.
- Native prefixes, web `dist/` and the OCI tar → the generic repo (or `podman push` to the docker repo if it exists).
- Add `pyproject.artifactory.toml` and a `install_from_artifactory.sh` that recreates the setup with no shards,
  and test it on the pod. After that, the shards can be deleted.

## Done when

- `NOTES_prev_session.md`, `BENCH.md` (with real tunnel numbers) and `DECISION.md` exist.
- The shards pass reassembly, including the corruption test, and `check_env.py` plus `smoke_test.sh` pass on the pod.
- An annotator on Windows labels one 30 s clip end to end in the browser with the primary, and the fallback starts.
- The Artifactory install path is tested.
- Final report to the user: chosen primary and fallback with the measured numbers, kit paths, sizes and sha256s,
  and anything that still needs an admin (Ingress, custom image, NVENC capability).

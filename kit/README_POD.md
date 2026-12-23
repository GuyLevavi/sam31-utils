# label_ui_kit — browser labeling on the pod's SAM 3.1

- **Primary**: VideoSegLabeling, a web labeler (React page + FastAPI) on the pod's SAM 3.1. Only
  JPEG frames, clicks and mask PNGs cross the tunnel. Pan/zoom/drawing happen in your browser.
- **Fallback**: the same X-AnyLabeling as before, but on **KasmVNC** instead of Qt-VNC + noVNC
  (~20× fewer bytes per frame step, see BENCH.md).

Nothing touches the SAM 3.1 venv: the kit makes its own `.venv` (web wheels only) and reads torch/sam3 from yours.

## 1. Reassemble and install (fish)

```fish
bash reassemble.sh ~/label_ui                       # in the shard folder
cd <sam3.1 project>                                 # has .venv/ and models/sam3.1_multiplex.pt
bash ~/label_ui/label_ui_kit/scripts/install.sh     # SAM_VENV=… SAM_CKPT=… XAL_BUNDLE=… if not default
source ~/label_ui/label_ui_kit/env/label_ui_env.fish
cd ~/label_ui/label_ui_kit
.venv/bin/python scripts/check_env.py --sam; and bash scripts/smoke_test.sh
```

`smoke_test.sh` starts the labeler on a spare port with a throw-away data dir, makes a box prompt,
checks the mask isn't empty and propagates 30 frames. `SAM_BACKEND=mock` tests without a GPU.

## 2. Primary

```fish
bash scripts/start_primary.sh          # http://127.0.0.1:8010/ ; data in ~/label_ui_data/vsl
```
Windows: `powershell -ExecutionPolicy Bypass -File port_forward.ps1 -Workspace <ws> -Port 8010`
(opens the browser and restarts the forward if it drops). Run:ai tool instead: `set -gx LABEL_UI_HOST 0.0.0.0`,
then add a tool on port 8010 (works with or without the `/<project>/<job>/` path).

First visit: create the **admin** account. Accounts → add one account per annotator.
Per clip: New project → **Add from pod** (browse the pod, tick video files or frame folders; nothing is uploaded,
the pod decodes in the background with a progress bar) → Start Session → point/box/text prompt → Segment Frame →
Propagate (forward/backward/bidirectional) → fix with more points on any frame → Export.
Pseudo-labels from the batch pipeline (`pipeline/sam31_video.py` runs, see `docs/PIPELINE.md` in the repo):
open the video, **Import pseudo-labels**, tick the run folder; tracks arrive as objects named by class to correct.
How SAM 3.1 prompts work:
- **Text** ("person") or **box** finds *every* matching instance in one go (several people = several objects,
  each its own colour and track). It also **restarts SAM tracking**: objects added before it keep their saved labels
  but won't propagate again. So for several classes: text "person" → Propagate → text "car" → Propagate.
- **Points** add one object (click "Add Object" first) or refine the selected one.
  Points added after a text prompt are tracked together with its objects.
- **Several objects in one go:** mark one, press `B` (Add to batch), mark the next, … then `Enter` segments them all.
  Or tick **Each positive point = new object** and click once per instance. **Class for new objects** names them
  (SAM ignores it; it is the class in exports). A session starts by itself when a video opens (**Auto**) or on Segment.
- **Video status:** each clip shows To do / In progress / Done with labelled frames and objects; set Done in its
  dropdown. The Projects screen shows done/total per project. The last project reopens after a page reload.
- **Help in the app:** the small `?` next to Tools, Actions, Objects, Project and Auto explains each part (prompt rules,
  propagation, tracking, sessions). Objects tracked by the current session carry a **tracked** badge.
- **No frame copies (torchcodec):** with torchcodec in the SAM venv, Add from pod only scans a video (about a second);
  the browser and SAM decode frames from the file when needed, so keep the source video in place. Without torchcodec
  (or FFmpeg 4-8 libraries) videos are converted to JPEG frames as before; the Add dialog says which, and the clip row
  shows "JPEG frames". Clips added before v7 keep their JPEG frames. `LABEL_UI_FRAME_SOURCE=jpeg` forces JPEG frames.
- **Long propagations:** SAM keeps a full-size mask per tracked object for every propagated frame (about 2 MB each at
  1080p). The app now drops SAM's copy as each frame is saved, so GPU memory no longer grows with the range
  (`SAM_EVICT_FRAME_OUTPUTS=false` turns this off). Propagate a few hundred frames at a time anyway, to catch drift early.
Keys (press `?` in the app for the full list; button tooltips show them too): `a`/`d` or arrows frame (Shift = 10),
`[` `]` prev/next labelled frame, `Enter` segment, `G` propagate/stop, `N` new object, `1`-`9` select object, `T` text prompt,
`Q W E` box / + point / - point, `B` add to batch, `Esc` clear prompts, `PageUp`/`PageDown` prev/next video, `Space` play. The UI is translated to English (`build/translate_w1.py`).

Pod folders shown in "Add from pod": `$HOME`, `/data`, `/datasets`, `/mnt`, `/workspace`, `/scratch` (those that exist).
Other places: `set -gx LABEL_UI_MEDIA_ROOTS /path/a:/path/b` before `start_primary.sh`. Exports are written on the pod
(the panel shows the path) and can also be downloaded.
Remove a clip: trash icon on it in the Videos list. The pod file is never touched; the clip's labels, masks and
exports are kept in `<project>/removed_videos/` (decoded frames are dropped to save disk).

## 3. Fallback

```fish
set -gx LABEL_UI_PASSWORD <pick one>           # browser login: user = annotator name
set -gx XAL_ANNOTATORS "alice bob"; set -gx XAL_CLIPS_DIR /data/clips
bash scripts/start_fallback.sh                 # alice → port 6901, bob → 6902
```
It starts the old X-AnyLabeling-Server from `xal_bundle` if nothing listens on 8000. Then the same
workflow as before (File → Open Dir → one clip folder → Remote-Server → SAM 3.1 Video).
Stop either one: Ctrl+C, or `bash scripts/stop.sh`.

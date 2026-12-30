# label_ui_kit — browser labeling on the pod's SAM 3.1

- **Primary**: VideoSegLabeling, a web labeler (React page + FastAPI) on the pod's SAM 3.1. Only
  JPEG frames, clicks and mask PNGs cross the tunnel. Pan/zoom/drawing happen in your browser.
- **Fallback**: the same X-AnyLabeling as before, but on **KasmVNC** instead of Qt-VNC + noVNC
  (~20× fewer bytes per frame step, see BENCH.md).

Nothing touches the SAM 3.1 venv: the kit makes its own `.venv` (web wheels only) and reads torch/sam3 from yours.

## 0. SAM 3.1 environment (once)

Skip this if the pod already has a venv with sam3 and torch, and the checkpoint. If the wheels are in a package index the pod
can reach, install from there (`pipeline/envkit/BUILD.md` in the repo, part D, step 3). Otherwise build the runtime kit on a PC
(`pipeline/envkit/BUILD.md` in the repo), copy its shards over, and on the pod:

```fish
bash reassemble.sh ~/sam31; cd ~/sam31/sam31_kit      # in the shard folder; checks every shard
uv venv --python /usr/bin/python3.12 .venv            # isolated: no --system-site-packages, not a Nix python
env UV_LINK_MODE=copy uv sync --offline --frozen --all-groups
source sam31_env.fish                                 # bash: source sam31_env.sh
.venv/bin/python check_env.py
```
`--all-groups` adds the packages for SAM fine-tuning (`train`) and PE-Core search (`search`). Put the checkpoint at
`models/sam3.1_multiplex.pt` in this folder; a warning about the Hugging Face cache is harmless. Everything else in `check_env.py`
should pass. If not: `TROUBLESHOOTING.md` in the same folder.

## 1. Reassemble and install (fish)

`install.sh` gets the few web packages from the index uv is set up with (`uv.toml` or `UV_DEFAULT_INDEX`; uv does not read `pip.conf`).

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

First visit: create the **admin** account (over the network instead of a port-forward it asks for the setup code that `start_primary.sh` printed). Accounts → add one account per annotator.
Per clip: New project → **Add from pod** (browse the pod, tick video files or frame folders; nothing is uploaded) →
click on things → `G` to propagate → fix with more clicks on any frame → Export (right panel, `F3`).

**Mouse** (`?` or **Help** in the app opens the full instructions)

| on the video | does |
|---|---|
| left click | add a point to the selected object |
| right click | cut away from the selected object |
| Shift+left click | new object |
| click a point / `Ctrl+Z` | remove that point / undo the last click |
| press the wheel on a mask | select that object (again: the next one where masks overlap) |
| type a number | select that object; for 12 type `1` and `2` quickly |
| scroll | previous / next object |
| `Alt+←` / `Alt+→` | previous / next frame where the selected object was clicked on, drawn or found (also `[` `]`) |
| Shift+scroll, Ctrl+scroll, middle-drag | step frames, zoom at the cursor, move the picture |

Every click runs SAM at once; there is no Segment button and no batch mode any more. The session starts by itself.
**Looks:** the last digit of an object's number is its color and the tens are its line style (#3 yellow solid, #13 yellow
dashed, #23 yellow dotted). The selected one has a white outline and corner marks. `L` hides the other numbers.

**Gaps in the numbers:** after deleting objects, **Renumber** at the top of the objects bar moves the higher numbers down.
Masks, classes, clicks and start/end stay with their object; color and line style follow the new number. Mask files keep their
folder name, and exports use the new numbers. Reload other tabs that show the clip. Not available with `SAM_TRACK_FROM_MASKS=false`.

**Classes:** pick the class of the next objects in **New objects** (top). `Shift+1` to `Shift+6` or the list in the
timeline row change the selected object. Default list: person, car, truck, bus, two_wheeler, other_vehicle. To change it:
`set -gx LABEL_UI_CLASSES person,car,...` before `start_primary.sh`; the order is the class number in YOLO.

**Timeline:** one row per object. Solid = mask, striped = out of date since a later click, empty = not tracked,
black marks = frames you clicked on. Drag the top edge to give it more room; "4 more ↓" next to **Objects** means rows are hidden below; `F2` / `F3` hide the side panels.

**While it runs**, rows being tracked are green with a marker at the current frame; a ring means waiting, a check mark finished,
a faded row is not part of the run. Dragging the red line shows picture and masks as you go.

**Propagate (`G`, again to stop)** only tracks what is missing or striped:
- A new object is tracked on its own; the others are not run again. After Stop it continues where it stopped.
- Click on a bad frame to correct its mask: left click adds, right click cuts away, also as the first click there. The masks
  after it turn striped; Propagate redoes those, up to the next frame you clicked on. `Ctrl+Z` brings the old mask back.
- **Lost object** (for example after an RGB/IR switch): go to a frame where you see it, keep it selected and left click it.
  It keeps its number, its tracker starts again from that click, and Propagate fills forward and also back to where it was
  lost. A click on an object that still has a mask corrects the mask as before.
- Frames you clicked on, drew or locked are never overwritten. Masks cleared with Batch Delete
  (right panel) count as missing and are filled again.
- **Redo** tracks the range again even where masks exist. `Shift+G` runs the selected object only.
- After a break or restart just propagate: every object with masks carries on from them. **Unlink** leaves one out.

**Start and end of an object:** `I` on its first frame and `O` on its last one (or **Start here** / **End here** above the picture).
Propagate never tracks it outside them, also with Redo. `Delete` removes it from the current frame for good. The same key on the
same frame takes it back, and hidden masks return. Left click the object on a later frame if it comes back into the picture.

**Undo and redo (v14):** `Ctrl+Z` and `Ctrl+Y`, or the arrows above the picture, for every change on the clip since the page was
loaded: clicks, drawn masks, deleted objects, classes, start and end, skips, finished marks. Propagate itself is not undone.

**Finished (v14):** `C` says the out-of-date masks around this frame are good as they are, `Shift+C` all of the object's. `F` marks the
whole object as finished: Propagate and clicks leave it alone until `F` opens it again. The YOLO export is not changed by it.

**Skip frames (`X`):** press it on the first bad frame and again on the last one (`Esc` cancels); on a skipped frame it
removes that range. Masks stay and tracking still runs through; only the YOLO export leaves these frames out.

**Text / box** (`T` / `Q`) finds *every* match on this frame. Each becomes a new object, also one you had already labeled.

**Finding clips (v14):** the three lists above the clips show only RGB, IR or mixed clips, one status, or one side of train and val.
Clips without tags from `explore/prepare.py` are looked at one after the other in the background, so the list fills up by itself.

**YOLO dataset (v14):** **Train / val...** above the clips opens a window with the classes, the split and its balance.
Click a class to leave it out of the export; its labels stay in the project, and the class ids in the export run on without a gap
(`data.yaml` lists them). **Suggest a split** gives val your share of the images, of RGB and IR, and of the objects of each class, and
never parts clips of one flight. The flight is the source video in the clip's `.json`, else the clip's name; correct it in the list.

**Many objects and memory (v10):** propagation starts from the saved masks and follows all objects together, so there is no
limit of 16 and 16 objects cost little more than one. It goes fastest when the objects were clicked on the same frame. SAM
keeps only the last 16 frames, so memory does not grow with the length of the clip. `SAM_TRACK_FROM_MASKS=false` goes back to
SAM's own session tracking (at most 16 objects, all lost when the session ends).

**RGB and IR (v13):** the strip under the frame numbers shows which frames are RGB and which IR. `S` jumps to the next switch,
`Shift+S` back: check the masks there first. A red outline marks a switch that flips back and forth; `Shift+X` there leaves it out of
the export. Click the strip to correct a stretch. Clips made with `explore/prepare.py` bring the tags in a `.json` beside the video;
other clips are judged by color (gray = IR), which dark RGB or color-palette IR can fool. The YOLO export writes the tag of every
image to `frames.csv`, and `data_rgb.yaml` / `data_ir.yaml` to score a model on the RGB or IR val images only.

**Clips added before v13:** run `bash scripts/check_frames.sh` once. Older versions read wrong frames from most `.ts`, `.mpg` and
`.avi` files and from some `.mp4` files made with `ffmpeg -c copy`. `--fix` (labeler stopped) repairs the clips it finds; their
labels need checking.

**Marking during a run (v12):** keep clicking on the clip while Propagate works on it: new objects, corrections, undo, start and
end, drawing, deleting. A click waits for the frame SAM is on. The run then tracks what you touched again from there. Find all
and closing number gaps need a stop first. This needs `SAM_TRACK_FROM_MASKS` on and `SAM_GPU_POOL=false`, the kit's defaults.

**Queue (v12):** during a run, **Queue** (or `Shift+G` for the selected object) lines up more runs, also for another clip once you
open it. They run one after the other while the page stays open. Stop empties the queue.

**What is in memory (v12):** the SAM button at the top right names the clip SAM has loaded, also while another one is open, and that
clip is marked **in SAM** in the list. Click the button for the model, the frames tracking looks back on (also the purple line under
the frame numbers), pictures kept for viewing, GPU and RAM. SAM holds one clip at a time and stays loaded until **Release SAM**, which
also unloads the model and so frees the GPU for other programs. The next click or run loads it again.

**Speed and memory (v12):** while Propagate runs, the bar shows frames per second, GPU memory and RAM. The terminal prints the
same twice a minute, and `vsl/performance.csv` in the data folder gets a line every 5 s (once a minute when idle). Each line is on
disk before the next, so the last ones survive a crash. To read it:
```bash
bash scripts/performance.sh            # every run with fps and highest memory use, and the last measurements before each crash
bash scripts/performance.sh --watch    # live
```
RAM is that of the pod, from its cgroup, without what the kernel can give back (file cache); `labeler` is the labeler's own
share. GPU memory is what the driver and `nvidia-smi` report, the higher of the two, other programs included. `bash scripts/performance.sh
--check` prints all of them side by side; if the total is not your share of the GPU, set `LABEL_UI_GPU_LIMIT_GB`. `save%` is the share of time spent writing masks.

**High memory:** the page shows a warning from 85% of the pod's RAM limit, or 90% of the GPU. At 92% (GPU 97%) Propagate stops by
itself, before the pod is killed; all finished frames are saved and the next run continues from there. Memory that SAM holds but
can reuse does not count. `LABEL_UI_RAM_STOP` and `LABEL_UI_GPU_STOP` change the percentages, 0 turns one off. Without a RAM limit
on the pod there is no RAM warning.

To compare settings, run the same objects and range with **Redo** and compare the lines.

**As a Run:ai training job (full GPU, no VS Code):** stop the labeler in the workspace, then submit a job with the same image
and volumes and this command (`<kit>` as an absolute path):
```bash
bash <kit>/scripts/start_job.sh
```
It checks the mounts, runs the labeler until you delete the job, starts it again if it crashes, and logs GPU and RAM use once
a minute to `run/` in the data folder. From your PC: `runai training standard port-forward <job> --port 8010:8010`. Ask for a
non-preemptible job if you can, or the cluster may stop it while you label.

**No frame copies (torchcodec):** with torchcodec in the SAM venv, frames are decoded from the source video when needed,
so keep the file in place. Otherwise videos are converted to JPEG frames (`LABEL_UI_FRAME_SOURCE=jpeg` forces that).
**Pseudo-labels** from the batch pipeline (`pipeline/sam31_video.py` runs, see `docs/PIPELINE.md` in the repo):
open the video, **Import pseudo-labels**, tick the run folder; tracks arrive as objects named by class to correct.
**Video status:** To do / In progress / Done with labelled frames and objects; set Done in its dropdown. The list next to
it puts the clip in **train** or **val**; keep all clips of one flight on the same side.

**YOLO dataset:** right panel (`F3`) → **Export YOLO dataset**. It takes every clip marked Done, every 5th frame by default,
and writes `images/`, `labels/`, `data.yaml` and `report.json` to `<project>/exports/yolo_<date>_<time>/` on the pod.
- Boxes come from the masks; small loose specks are ignored. Frames without objects get an empty label file.
- Left out, with counts in the panel: skipped frames, out-of-date frames, frames an object was not tracked on. Before its
  first mask an object counts as not there yet, so click objects where they first appear or propagate **Both ways**.
- Where SAM reports an object as gone, the frame is exported without it. Check such gaps before you set Done.
- It stops if a labelled object has no class from the list.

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

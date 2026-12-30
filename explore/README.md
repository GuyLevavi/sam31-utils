# explore

Shows how several YOLO models behave on raw, unlabeled clips, side by side in [FiftyOne](https://docs.voxel51.com). It is for
looking, not for scoring. The code here only connects packages:

| job | done by |
|---|---|
| browsing, filtering, maps, similarity and text search | FiftyOne |
| detection | Ultralytics |
| embeddings of frames and detection crops | PE-Core, through FiftyOne's OpenCLIP model |
| settings | [Hydra](https://hydra.cc) (`conf/config.yaml`) |
| crop to B, IR/RGB tag, class names, equal box counts | `explore.py` |

## Use

First fill in A (the full video frame) and B (the box that IR fills) in `conf/config.yaml`. Every frame is cropped to B. To
find B from an IR clip, let FFmpeg look for the black border; it prints `crop=width:height:left:top`:

```bash
ffmpeg -i ir_clip.mp4 -t 20 -vf cropdetect=limit=24:round=2 -f null - 2>&1 | grep -o 'crop=.*' | sort | uniq -c | sort -n | tail -3
```

On-screen text outside B makes that box too large, so check it by eye. Then:

```bash
export FIFTYONE_DO_NOT_TRACK=true HF_HUB_OFFLINE=1        # fish: set -gx FIFTYONE_DO_NOT_TRACK true; set -gx HF_HUB_OFFLINE 1
python explore.py videos=/data/clips                      # without embeddings
python explore.py videos=/data/clips pe=/path/to/PE-Core-L-14-336
fiftyone app launch uav --remote --wait -1      # port-forward 5151, then http://localhost:5151/datasets/uav?view=shuffled
```

Run it again after adding clips or models: frames and predictions that exist are kept. Another crop or `fps` needs another
`name=`. Restart the App after a run, because an open one keeps the old colors. FiftyOne keeps its database in `~/.fiftyone`; if that does not survive a restart of the pod, set
`FIFTYONE_DATABASE_DIR` to a folder that does, on a local or block disk if possible.

## Prepare raw videos

`prepare.py` turns raw videos into clips that the labeler and the explorer both read, so that they see the same frames. For each
video it tags every frame RGB or IR while the border is still there, crops to B, keeps every Nth frame, and compresses lightly.
Your originals are only read.

It needs just the SAM environment (torch, torchcodec, numpy, and the kit's `ffmpeg`), not the rest of this folder:

```bash
source /path/to/sam31_kit/sam31_env.sh          # fish: sam31_env.fish
python prepare.py /data/raw /data/clips --frame-a 1920 1080 --crop-b 360 140 1200 800     # your own A and B: left top width height
python prepare.py ... --cuts cuts.csv           # only these pieces; lines of video,start,end such as flight3.mp4,2:00,3:30
python explore.py videos=/data/clips            # A and B are not needed for prepared clips
```

- **Speed:** one worker per usable CPU. All of it runs on the CPU: the kit's torchcodec has no GPU decoding, and an H100 has no
  video encoder. Use `--workers` to leave CPUs for the labeler.
- **Frame rate:** 30 fps keeps every 3rd frame (10 fps), 25 fps every 2nd (12.5 fps). Exactly 10 from 25 would alternate between
  gaps of 2 and 3 frames.
- **Running again** keeps finished clips. It never replaces a clip made with other settings, because you may have labeled it;
  use another output folder. Only `--min-black` and `--max-color` can change afterwards: they update the tags in the `.json`.
- **Right frames from any file:** whole videos are decoded in order. For `--cuts`, torchcodec jumps to the piece, and every
  frame's time stamp is checked, because torchcodec 0.11 returns wrong frames from some files (`.ts`, `.mpg`, `.avi`, and `.mp4`
  cut without re-encoding). Those are decoded from the start instead, which takes longer for a piece late in a long video.

Next to `flight3.mp4` comes `flight3.json`. The lists have one entry per frame of the clip:

| field | meaning |
|---|---|
| `version` | 1 |
| `source`, `source_fps`, `step`, `crop_b` | the original video, its frame rate, every how many frames one was kept, and [left, top, width, height] |
| `fps`, `frames` | of the clip |
| `source_frame`, `source_seconds` | which frame of the original this is, from 0, and that number divided by its frame rate |
| `modality` | `rgb`, `ir` or `unsure` |
| `outside_black`, `color` | what the tag was decided on |
| `settings` | to recognize a clip made with other settings |

## Look

The menu at the top left ("Unsaved view") has the saved views:

- **shuffled**: random frames, so that you do not only see the striking ones. Start here.
- **most disagreement**: frames where the models differ most, by the number of boxes that only one of them has. Also a good
  list of what to label next.
- **clips**: each clip in order.

In these views every model shows about the same number of boxes per frame (`boxes_per_frame`), separately for IR and RGB,
because 0.4 from one model does not mean the same as 0.4 from another. The weaker boxes are in the full dataset.

- **One field per model**: switch them on and off in the sidebar. `original_class` on a box is the model's own class name.
- **Only one model has it**: filter a box attribute such as `visdrone_s_vs_coco_s` on `fp` (only the second model) or `fn` (only
  the first). Classes that one of the two never learned are left out.
- **Embeddings panel**: `frames_map` for whole frames, `<model>_map` for the crops around its boxes. Color by `modality`,
  `clip` or label. A tight group of crops that are all wrong is a repeated false alarm.
- **Search**: the image icon finds frames or crops similar to the selected ones; the magnifier takes text.

## Know before you judge

- **IR tag**: `ir` = black outside B and no color inside it; `unsure` = black outside but colored inside, such as a color palette.
  A dark night scene in gray RGB can pass as IR. Sort by `outside_black` and `color` to check, and change `ir:` if needed.
- **The thermal models need white-hot IR.** The [thermal YOLO26s-P2 card](https://github.com/Devguru-codes/thermal-uav-detection)
  reports that inverted images drop it to zero. For black-hot footage set `invert_ir: true` on that model.
- **Classes differ.** The thermal model has no truck, bus or motorcycle; NightEye only finds people. A missing label there is
  not a miss.
- **Equal counts are not equal quality.** A model with nothing to find still shows its best guesses.

## Install

Python 3.12, in an environment of its own that can see the SAM one, which stays unchanged:

```bash
uv venv --python 3.12 ~/explore_env
echo /path/to/sam31_kit/.venv/lib/python3.12/site-packages > ~/explore_env/lib/python3.12/site-packages/sam_env.pth
uv pip install --python ~/explore_env/bin/python --no-deps -r requirements.txt
source ~/explore_env/bin/activate        # fish: activate.fish
```

Keep `--no-deps`; the reason is in `requirements.txt`. `fiftyone-db` holds the MongoDB server and has no Linux wheel on PyPI,
and its installer downloads MongoDB. Offline, use the wheel that came with the transfer.

Test: `pytest explore/tests`. `test_prepare.py` alone needs only torchcodec, OpenCV and the `ffmpeg` command.

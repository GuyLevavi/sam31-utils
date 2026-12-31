# explore

For looking at what models do on your drone videos, in [FiftyOne](https://docs.voxel51.com). Two questions, two commands:

| question | command | dataset in FiftyOne |
|---|---|---|
| How do several models behave on clips without labels? | `explore.py` | `uav`: videos that play with every model's boxes. `uav_frames`: single frames for embedding maps |
| Where are my finetunes right and wrong? | `finetunes.py` | `finetunes_<export>`: val images with your labels and every run's boxes |

`qwen.py` adds captions, tags and search by sentence to the clips; see [QWEN.md](QWEN.md). `app.py` opens it all.

## Use

```bash
export HF_HUB_OFFLINE=1                                    # fish: set -gx HF_HUB_OFFLINE 1
python prepare.py /data/raw /data/clips --frame-a ... --crop-b ...      # once per raw video, see below
python qwen.py videos=/data/clips                          # optional; before or after explore.py
python explore.py videos=/data/clips                       # add pe=/path/to/PE-Core-L-14-336 for embedding maps
python finetunes.py runs=/path/to/finetune/runs            # the folder that finetune.py writes
python app.py                                              # prints the addresses; forward port 5151
```

Run any of them again after adding clips, models, descriptions or trainings: only what is missing is done. Models and settings are
in `conf/config.yaml` and `conf/finetunes.yaml`. Restart `app.py` after a run, because an open App keeps old colors and menus.

FiftyOne keeps its database in `~/.fiftyone`. If that does not survive a restart of the pod, set `FIFTYONE_DATABASE_DIR` to a folder
that does, on a local or block disk if possible.

## Look

The addresses that `app.py` prints open the **Look** panel beside the grid (or press `+` next to "Samples"). Everything starts there:

- **Show, First, Camera**: whole clips or pieces of them, infrared or color, what the models disagree on first.
- **All models**: one confidence slider for every model. Weaker boxes disappear while you look, also in the videos. Below it is one
  slider per model, because 0.4 from one model does not mean the same as 0.4 from another.
- **Start again** puts everything back.

The menu at the top left has the same views ready-made. A view that you filter yourself can be saved there too. All tabs on one App
share one view; for two at once, run a second one with `python app.py 5152`.

**Clips.** Open a tile to play it. `camera` (RGB, IR), `switches` and `pieces` are on the timeline when they are ticked. A piece is
about 10 seconds, or Qwen's segment, and has `objects` (boxes per frame, average of the models), `disagree` (boxes that only one of two
models has) and Qwen's caption and tags. Filter on them under `pieces` in the sidebar; put the mouse on a label to read them.

**Qwen.** The orange magnifier finds pieces by a sentence, best match first. The score is `match`; it only ranks, so the best match for
something that is not there is still a match. The speech bubble asks a question about the tiles you ticked (8 at most; of a video it
sees 8 frames).

**Frames** (`uav_frames`). The Embeddings panel has `frames_map` for whole frames and `<model>_map` for the crops around boxes. Color
by `camera`, `clip` or label. A tight group of crops that are all wrong is a repeated false alarm. The gray magnifier searches by
image or text with PE. To play a clip's frames, open it, then gear > "Dynamic Groups Navigation" > "video", once.

**Finetunes.** The table under the slider has all runs, best first. Every run starts at its own best cut, the confidence that balances
misses and false alarms best. In "Show":

| | |
|---|---|
| missed, false alarms | of the run chosen under "Of run", most first; they follow the slider |
| missed by every run | too small, too rare in training, or labeled wrongly |
| runs differ | what one training learned and another did not |
| maybe not labeled | false alarms that other runs have too: often a real object. Correct those labels before the next training |

The layout menu at the top right has **compare**, with FiftyOne's own Model Evaluation: open a run, then "Compare against" another.
The name in the table links to MLflow if the run knows its address.

## Know before you judge

- **"found" and "right" are at one confidence** and an overlap of 0.3 (`match_iou`), which suits tiny boxes. mAP50-95 comes from
  Ultralytics and is stricter. Use mAP to rank and the pictures to understand.
- **Labels corrected after a training?** Export them to the same folder and run `finetunes.py` again: all runs are matched with the
  new labels. Their mAP still belongs to the old ones.
- **The thermal models need white-hot IR.** The [thermal YOLO26s-P2 card](https://github.com/Devguru-codes/thermal-uav-detection)
  reports that inverted images drop it to zero. For black-hot footage set `invert_ir: true` on that model.
- **Classes differ.** The thermal model has no truck, bus or motorcycle; NightEye only finds people. A missing label there is not a
  miss, and does not count as disagreement.
- **IR tag**: it comes from `prepare.py`. A dark night scene in gray RGB can pass as IR.
- **Boxes below 0.1 are not saved** (`predict.conf`), nor boxes of finetunes below 0.05 (`min_conf`).

## Prepare raw videos

`prepare.py` turns raw videos into clips that the labeler and the explorer both read, so that they see the same frames. For each
video it tags every frame RGB or IR while the border is still there, crops to B, keeps every Nth frame, and compresses lightly.
Your originals are only read.

It needs just the SAM environment (torch, torchcodec, numpy, and the kit's `ffmpeg`), not the rest of this folder:

```bash
source /path/to/sam31_kit/sam31_env.sh          # fish: sam31_env.fish
python prepare.py /data/raw /data/clips --frame-a 1920 1080 --crop-b 360 140 1200 800     # your own A and B: left top width height
python prepare.py ... --cuts cuts.csv           # only these pieces; lines of video,start,end such as flight3.mp4,2:00,3:30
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

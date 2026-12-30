# sam31-utils

Label objects in long drone and surveillance video (RGB and infrared) with SAM 3.1: click an object, press `G`, and it is
tracked through the clip. Around the labeler are batch tools for pseudo-labels, evaluation, and training a small YOLO detector
on the result.

![Three parked cars clicked one after the other, then propagated through the clip](.github/images/click-propagate.gif)

*The quickstart below, recorded with the stand-in for SAM. It paints a disc where you click and repeats it on every frame, which is
why only parked cars are clicked here. With SAM 3.1 the mask follows the object's outline and movement.*

## Quickstart (no GPU, no SAM)

You need Linux, macOS or WSL, and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/GuyLevavi/sam31-utils
cd sam31-utils/labeler
uv run demo.py
```

It builds the page, draws a short clip, and prints an address and a login. Open the **demo** project, click a parked car,
Shift+click another one, press `G`. `?` opens the help. Labels are deleted when you stop it; `--data ~/labels` keeps them, and
`--videos ~/clips` offers your own videos under **Add from pod**.

## With SAM 3.1

You need an NVIDIA GPU with CUDA, Linux and Python 3.12, and the `sam3.1_multiplex.pt` checkpoint from
[facebook/sam3.1](https://huggingface.co/facebook/sam3.1), where you accept Meta's SAM License.

- **Machine with internet:** in `labeler/`, after the quickstart has built the page. These are the versions the offline kit uses,
  but this short route has **not been tried yet**:
  ```bash
  uv venv --python 3.12 ~/sam_env
  uv pip install --python ~/sam_env torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
  uv pip install --python ~/sam_env "sam3 @ git+https://github.com/facebookresearch/sam3@31cb7e6" torchcodec==0.11.1 \
      einops scipy psutil scikit-image matplotlib pandas pycocotools "opencv-python-headless<4.12" pillow \
      fastapi==0.168.1 starlette==1.10.0 uvicorn==0.57.0 pydantic==2.14.4 python-multipart==0.0.34
  cd backend
  SAM_BACKEND=sam3_multiplex_video SAM_GPU_POOL=false SAM31_CHECKPOINT_PATH=/path/to/sam3.1_multiplex.pt \
      PROJECTS_DIR=~/labels ~/sam_env/bin/python -m uvicorn app.main:app --port 8010
  ```
- **Offline pod without root** (what this was built for): [`kit/README_POD.md`](kit/README_POD.md), the one guide from install to export.

If SAM cannot load, the labeler stops with the reason instead of making up masks. **mock** in the top bar means `SAM_BACKEND` is not set.

## What is proven and what is not

State of December 2026. "Pod" is one offline H100 machine used by the author. No speed, memory or accuracy numbers from it have been
recorded, so nothing here is a benchmark.

| part | on the pod's GPU | otherwise tested | open |
|---|---|---|---|
| SAM 3.1 runtime kit | runs | clean offline install on a PC | cannot be rebuilt from this repo alone, see [`BUILD.md`](pipeline/envkit/BUILD.md) |
| Labeler up to v11: click, propagate, correct | in use on real clips | browser tests with the stand-in | speed, memory on long clips, several annotators at once |
| Labeler v14: undo and redo, finished objects, whole clip kept in RAM, corrected GPU and RAM readings, RGB/IR filter, balanced train/val split | not yet | browser and backend tests with the stand-in | GPU readings on a shared or split GPU |
| Labeler v13: RGB/IR strip, check for wrong video frames | not yet | browser and backend tests on made-up clips | tags on real footage |
| Labeler v12: marking during a run, queue, renumbering, memory guard | not yet | browser tests with the stand-in; 4 frames with real SAM 3.1 code and fine-tuned weights on a CPU | everything on a GPU |
| Batch runner `sam31_video.py` | has run | plumbing on a CPU with random weights | quality and speed |
| Several text classes in one session (`sam31_multitext.py`) | no record | CPU, random weights | quality and speed with real weights |
| RGB / infrared shot splitting | no | made-up clip: finds RGB and grayscale IR, **misses color-palette IR** | thresholds for real footage |
| Evaluation, SAM fine-tune preparation, checkpoint merge | no | CPU tests, also against the real sam3 code with random weights | a real training run, and whether it helps |
| YOLO training and studies (`finetune/`) | no record | made-up data | results on real labels |
| Preparing raw videos (`explore/prepare.py`) | no | CPU, made-up videos: every kept frame checked against the original | RGB/IR limits on your footage, and speed on the pod |
| Comparing YOLO models by eye in FiftyOne (`explore/`) | no | CPU, short clips made from public drone photos | your footage, and speed on many clips |
| Distilling SAM 3.1 into a small detector | no | no | the whole experiment, see the [research plan](docs/RESEARCH_PLAN_sam31_ir_pseudolabels.md) |

The labeler relies on internal parts of `sam3` at commit 31cb7e6. It refuses to load any other version unless you set
`SAM3_ALLOW_UNTESTED=1`.

**Not for:** the open internet. The labeler is made for a trusted network.

## What the labeler does

- **Click first.** Left click adds to the object, right click cuts away, Shift+click starts a new one. Text or a box finds every match.
- **Propagate only what is missing.** Forward, backward or both; stop and continue at any time, and correct any frame.
- **One timeline row per object:** what is tracked, what a later click made out of date, and the frames you clicked on.
- **No 16-object limit.** Tracking starts from the saved masks instead of SAM's session (`sam_tracker.py`).
- **Lost objects** keep their number: click them where they reappear, and the gap is filled backwards.
- **Videos stay on the server.** The browser gets frames and masks, which keeps it usable over a slow tunnel ([measurements](kit/BENCH.md)).
- **Exports:** YOLO dataset with train/val per clip, COCO video, mask PNGs. It also imports pseudo-labels from the batch runner to correct.

## Where things are

| path | what |
|---|---|
| [`kit/README_POD.md`](kit/README_POD.md) | **the pod guide:** install, start, label, export |
| [`docs/PIPELINE.md`](docs/PIPELINE.md) | **the pipeline guide:** label, pseudo-label, review, evaluate, fine-tune, distill |
| `labeler/` | web labeler: `backend/` (FastAPI), `frontend/` (React), `demo.py`. Fork of VideoSegLabeling, changes in `UPSTREAM.txt` |
| `pipeline/` | batch tools around SAM 3.1 ([script reference](pipeline/README.md)) |
| `pipeline/envkit/` | builds the offline SAM 3.1 runtime ([`BUILD.md`](pipeline/envkit/BUILD.md)) |
| `finetune/` | YOLO training on a labeler export ([README](finetune/README.md)) |
| `explore/` | `prepare.py`: raw videos to cropped, RGB/IR-tagged clips; `explore.py`: YOLO models side by side in FiftyOne ([README](explore/README.md)) |
| `kit/` | offline labeler kit: scripts, [troubleshooting](kit/TROUBLESHOOTING.md), [why this design](kit/DECISION.md) |
| `docs/` | also: [research plan](docs/RESEARCH_PLAN_sam31_ir_pseudolabels.md), [survey and license flags](docs/ADAPTATION.md), [SAM 3.1 on long video](docs/sam31_long_video_notes.md) |
| `tools/` | pack the kits for transfer |

<details><summary>Packing a transfer for an offline pod (PC with internet)</summary>

```bash
# SAM 3.1 runtime (once): see pipeline/envkit/BUILD.md
OLD_KIT=... FA3_WHL=... bash pipeline/envkit/build_kit.sh
# pipeline code (+ PE-Core wheels/weights when they change)
WHEELS=/path/to/pe_wheels WEIGHTS=/path/to/pe_weights bash tools/assemble_pipeline.sh out/sam31_pipeline
# labeler
FALLBACK_PREFIX=/path/to/kasm-prefix bash tools/assemble_kit.sh out/label_ui_kit
bash out/label_ui_kit/build/make_shards.sh out/label_ui_kit out/shards 50        # full transfer (base64 shards)
bash tools/make_delta.sh out/label_ui_kit out/apply_delta.sh v5 <earlier kit dirs>   # small update transfer
```

The SAM runtime's wheels, PE-Core weights and the KasmVNC prefix are binaries and not in git; `kit/build/BUILD.md` and
`pipeline/envkit/BUILD.md` say how to make them.
</details>

## Tests (CPU)

GitHub Actions runs these on every pull request (`.github/workflows/tests.yml`), with CPU torch and the SAM 3 source. Without those two, the
tests that need them are skipped.

```bash
(cd labeler/backend && uv run --group dev python -m pytest -q tests)
(cd labeler/frontend && npm ci --ignore-scripts && npm test)
uv run --no-project --with pytest,numpy,opencv-python-headless,torch python -m pytest -q pipeline/tests/test_adapt_tools.py   # needs ffmpeg
```

## Licenses

[Apache-2.0](LICENSE), with one exception: `pipeline/sam31_multitext.py` contains functions adapted from Meta's SAM 3, which stay under
the [SAM License](LICENSES/SAM_LICENSE.txt). `labeler/` is a modified copy of
[VideoSegLabeling](https://github.com/Alioth5670/VideoSegLabeling), also Apache-2.0. See [`NOTICE`](NOTICE).

What you run with it has its own terms: SAM 3.1 and anything trained from it (SAM License, no military use), Ultralytics YOLO
(AGPL-3.0), and the [parts of the offline kit](kit/LICENSES.md). [`docs/ADAPTATION.md`](docs/ADAPTATION.md) covers what this means for a product.

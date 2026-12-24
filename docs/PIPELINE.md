# End-to-end: label → pseudo-label → review → evaluate → fine-tune → distill

One pod (H100, Run:ai, offline, no root, fish), one SAM 3.1 venv, three parts of this repo:

| part | what | runs in |
|---|---|---|
| `pipeline/envkit/` | builds the SAM 3.1 runtime: torch 2.11+cu128, sam3, torchcodec 0.11, FA3, FFmpeg 7.1 libs, uv lock | the **SAM venv** (`.venv`, isolated) |
| `pipeline/` | batch tools: shot split, long-video SAM 3.1 runner, mask cleanup, PE-Core search, YOLO export, eval, fine-tune prep | the SAM venv (+ `open_clip_torch`, `faiss-cpu` for PE-Core) |
| `labeler/` + `kit/` | browser labeler on the pod's SAM 3.1 (click/box/text, propagate, export) | its own small venv that reads torch/sam3 from the SAM venv |

The research questions and gates (RQ1–RQ6, G1/G2) are in [`RESEARCH_PLAN_sam31_ir_pseudolabels.md`](RESEARCH_PLAN_sam31_ir_pseudolabels.md).
The tool survey and license red flags are in the [adaptation and distillation survey](https://claude.ai/artifact/ACoLD3geCY5vmzbvyCERZW)
(summary in [`ADAPTATION.md`](ADAPTATION.md)).

## 0. Install once

```fish
# SAM venv (offline kit built on the PC with pipeline/envkit/build_kit.sh, sharded, reassembled on the pod)
bash reassemble.sh ~/sam31; cd ~/sam31/sam31_kit
uv venv --python /usr/bin/python3.12 .venv; and env UV_LINK_MODE=copy uv sync --offline --frozen --all-groups
source sam31_env.fish; .venv/bin/python check_env.py
# --all-groups adds the optional groups: train (sam3 fine-tuning) and search (PE-Core open_clip + faiss).
# A kit built before these groups existed: use the PE-Core wheels instead,
#   uv pip install --python .venv/bin/python --no-index --find-links ~/sam31_pipeline/wheels open_clip_torch faiss-cpu
# pipeline code (tools/assemble_pipeline.sh on the PC) goes next to it
# labeler (tools/assemble_kit.sh on the PC): see kit/README_POD.md
bash ~/label_ui/label_ui_kit/scripts/install.sh; and bash ~/label_ui/label_ui_kit/scripts/start_primary.sh
```

Details and failure modes: `pipeline/envkit/TRANSFER.md`, `pipeline/envkit/TROUBLESHOOTING.md`,
[`sam31_pod_troubleshooting.md`](sam31_pod_troubleshooting.md), `kit/TROUBLESHOOTING.md`.

## 1. Ground truth first (week 1)

1. Split the colleagues' IR videos **by video and camera** into `eval_ir` (locked), `dev_ir`, `train_ir`.
2. Bring their labels in as a CSV `video,frame,cls,x1,y1,x2,y2` (pixels; a row with empty `cls` marks a labeled
   frame with no objects). That is the format `eval_pseudo.py` and `sam3_ft_prep.py` read besides labeler exports.
3. Label `eval_rgb` (300–500 frames from the switching cameras) in the **labeler**: Add from pod → click/box/text →
   Propagate → fix → Export *COCO video JSON*. Exports now carry each object's class (`category`) and `source`,
   and `bbox` is `[x1, y1, x2, y2]` pixels.

## 2. Map the archive and pseudo-label it

```fish
python pipeline/shot_split.py --video v.mp4 --debug-csv v.feats.csv            # v.shots.json (rgb/ir/ir_palette)
python pipeline/sam31_video.py --video v.mp4 --shots v.shots.json --modality ir,ir_palette \
    --text person --text car --clean-min-frac 0.05 --loader torchcodec --compile --out runs/v
python pipeline/pe_embed.py frames --videos '/data/*.mp4' --fps 1 --index idx    # search / clusters / hard negatives
```

`runs/v/frames.jsonl` has one line per frame: global frame `f`, track `ids`, `cls`, scores `p`, normalized `box`,
mask `rle`, jump-guard `suspect`, `shot`, `mod`.

## 3. Review pseudo-labels in the labeler

Open the same video in the labeler (Add from pod), then **Import pseudo-labels** (left panel) and tick the run
folder. Each run track becomes an object named by its class with `source = sam31_pseudo`; options: min score,
classes, every n-th frame, frame offset (when the labeler clip starts later than the run's video), and whether to keep
suspect boxes. Fix or delete, propagate from a corrected frame, then Export. The same import from a shell:

```fish
cd ~/label_ui/label_ui_kit
.venv/bin/python primary/vsl/backend/import_run.py --data ~/label_ui_data/vsl \
    --project <project_id> --run ~/sam31/runs/v --min-score 0.5 --stride 5
```
(API: `POST /api/projects/{id}/import_run?video_id=…` with `{"run": "/pod/path/runs/v", "min_score": 0.5, …}`;
the run must sit under `LABEL_UI_MEDIA_ROOTS`.)

Reviewed exports are human labels: use them for `dev_ir`/`train_ir`, `eval_rgb`, or Phase 5 targeted batches.

## 4. Evaluate the teacher (Phase 1–2, RQ1/RQ2, gate G1)

```fish
python pipeline/eval_pseudo.py --gt labels/eval_ir.csv --runs runs/cam3_* --map pedestrian:person \
    --min-track-len 10 --skip-suspect --op-score 0.5 --json results/eval_ir_zeroshot.json
```

Prints AP50, recall at precision 0.9 (and the score that reaches it), and P/R at the operating point, per class,
per size bucket (tiny < 16², small < 32², medium < 96²) and per modality. Only frames present in the GT are
scored; shot ignore zones are dropped. Sweep prompts, `--clean-min-frac`, and the filters here on `dev_ir`
only; run `eval_ir` once per decision.

## 5. Adapt the teacher if G1/G2 say so (Phase 4, RQ6)

```fish
python pipeline/sam3_ft_prep.py --gt labels/train_ir.csv exports/train_review.zip --root /data/sam3_ft \
    --name ir_v1 --classes person,car --stride 5 --val-videos 'cam3_*' --video-dir /data/videos \
    --config --checkpoint models/sam3.1_multiplex.pt --freeze-backbone
python -m sam3.train.train -c configs/custom/sam3_ft_ir_v1.yaml --use-cluster 0 --num-gpus 1
python pipeline/merge_detector_ckpt.py --base models/sam3.1_multiplex.pt \
    --trained /data/sam3_ft/logs/ir_v1/checkpoints/checkpoint.pt --out models/sam3.1_ir_v1.pt
python pipeline/sam31_video.py ... --checkpoint models/sam3.1_ir_v1.pt --out runs_ft/v   # then step 4 again
```

- Meta's training code fine-tunes the SAM 3 **image** detector on COCO folders; the 3.1 video model reuses the same
  detector under `detector.*`, so the merged checkpoint keeps the 3.1 tracker untouched. `--freeze-backbone` keeps the
  features the tracker sees unchanged. Training needs the kit's `train` group (`uv sync ... --group train`:
  hydra-core, submitit, torchmetrics, fvcore, tensorboard), which kits built from this repo include.
- Checked on CPU against sam3 @ 31cb7e6 with random weights (`pipeline/tests/test_sam3_integration.py`): the
  generated config composes in sam3's hydra setup and its dataset loads our COCO folder; the image model initialised
  from a 3.1 checkpoint misses only one neck level (`convs.3`, starts random and is dropped again by the merge);
  the merged checkpoint loads into the 3.1 predictor with the trained detector and the original tracker.
- Not run on a GPU yet: an actual training run, and whether the fine-tuned detector improves step 4.
- If the base checkpoint uses the old internal key names (`sam3_model.*`), the image model loads nothing from it:
  `merge_detector_ckpt.py --base old.pt --remap-only --out init.pt` and pass `--checkpoint init.pt`.
- The labeler can use the merged checkpoint too: `SAM_CKPT=models/sam3.1_ir_v1.pt bash scripts/start_primary.sh`.

## 6. Distill (Phase 3, RQ4/RQ5, gate G2)

```fish
python pipeline/export_yolo.py --runs runs/* --out ds --classes person,car --thresh person=0.5,car=0.6 \
    --uncertain-lo 0.25 --min-track-len 10 --skip-suspect --val-videos 'cam3_*'
```

Train variants (a)–(d) from the research plan on that dataset plus human labels; evaluate the student on the locked
`eval_ir` / `eval_rgb` with the same metrics. **License:** Ultralytics YOLO is AGPL-3.0; for a shipped commercial
student, check with legal or use an Apache-2.0 detector (e.g. RT-DETR implementations under Apache-2.0). Mask students
from the survey: EfficientTAM / EdgeTAM (Apache-2.0). Anything derived from SAM 3 inherits the SAM License
(no military/ITAR end use).

## 7. Iterate (Phase 5)

Mine frames with `pe_embed.py search/cluster`, student–teacher disagreement and low-score tracks; label 200–500 frames
per batch in the labeler (import the teacher's run first so annotators only correct), export, retrain, re-run step 4.
Log every run in the research plan's §10 table.

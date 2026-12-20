# pipeline (formerly sam31_tools)

Offline helpers around SAM 3.1 for long surveillance/drone video that switches between RGB and IR,
plus PE-Core embeddings, evaluation against human labels and teacher fine-tuning prep.
End-to-end walk-through: [`../docs/PIPELINE.md`](../docs/PIPELINE.md). Research plan:
[`../docs/RESEARCH_PLAN_sam31_ir_pseudolabels.md`](../docs/RESEARCH_PLAN_sam31_ir_pseudolabels.md).
SAM 3.1 runtime kit (torch, sam3, torchcodec, FA3, FFmpeg): [`envkit/`](envkit/) (`build_kit.sh`, `TRANSFER.md`).

## Scripts
| script | purpose |
|---|---|
| `shot_split.py` | split a video into rgb / ir / ir_palette shots → `<video>.shots.json` (`--debug-csv` for tuning) |
| `sam31_video.py` | SAM 3.1 runner; `--shots` runs one session per shot (IDs never cross a switch), `--modality ir,ir_palette` |
| `sam31_multitext.py` | several `--text` classes in one session (imported by `sam31_video.py`) |
| `mask_clean.py` | drop stray mask blobs, recompute boxes, `BoxJumpGuard` |
| `clean_frames.py` | post-clean an existing `frames.jsonl` → `frames.clean.jsonl` (+`suspect`, `box_raw`) |
| `export_yolo.py` | runs → YOLO dataset (per-class thresholds, uncertain-frame skip, shot ignore zones, split by video) |
| `pe_core.py` | offline PE-Core-L-14-336 loader (open_clip), `embed_images` / `embed_texts` |
| `pe_embed.py` | `check / frames / tracks / search / cluster` + contact sheets |
| `vidio.py` | ffprobe / ffmpeg pipe / cv2 seek helpers |
| `ffmpeg_preload.py` | loads the kit's FFmpeg libs for torchcodec when `SAM31_FFMPEG_DIR` is set |
| `gt_io.py` | read labeler exports (.json/.zip) and CSV labels (`video,frame,cls,x1,y1,x2,y2`) and runs into one box format |
| `eval_pseudo.py` | runs vs human GT: AP50, recall@P0.9, operating-point P/R per class, size bucket, modality |
| `sam3_ft_prep.py` | human labels → Roboflow-style COCO folders split by video + a sam3 training config (offline ckpt) |
| `merge_detector_ckpt.py` | put the fine-tuned image detector back into the SAM 3.1 multiplex checkpoint |

Review a run in the web labeler: **Import pseudo-labels** there (or `labeler/backend/import_run.py`).

## Install on the pod (fish, into the existing v2 venv; torch/timm already there)
```fish
uv pip install --python .venv/bin/python --no-index --find-links wheels open_clip_torch faiss-cpu
set -gx PE_CORE_WEIGHTS /path/to/PE-Core-L-14-336   # only if weights/ is not next to the scripts (folder or .safetensors)
sha256sum -c weights/SHA256SUMS                       # run inside weights/ (the .safetensors is not in git: ~2.7 GB)
```

## Typical pipeline
```fish
python shot_split.py --video v.mp4 --debug-csv v.feats.csv          # -> v.shots.json
python sam31_video.py --video v.mp4 --shots v.shots.json --modality ir,ir_palette \
    --text person --text car --clean-min-frac 0.05 --out runs/v
python clean_frames.py runs/v/frames.jsonl                           # optional
python export_yolo.py --runs runs/* --out ds --classes person,car \
    --thresh person=0.5,car=0.6 --min-track-len 10 --skip-suspect
```

## PE-Core recipes
```fish
python pe_embed.py check  --video v.mp4 --at 30 --texts "a thermal infrared image,a color photograph"
python pe_embed.py frames --videos '/data/*.mp4' --fps 1 --index idx
python pe_embed.py tracks --runs runs/v --index idx        # video path is read from run.json: must exist here
python pe_embed.py search --index idx --text "person climbing a fence at night" --k 24 --sheet hits.jpg
python pe_embed.py search --index idx --kind tracks --like 1234 --modality ir --sheet more.jpg
python pe_embed.py cluster --index idx --kind frames --k 40 --out clusters
```

## Thresholds to calibrate on real footage
- `shot_split.py --chroma-ir` (15): grayscale IR has chroma ≈ 0, colour video ≫ 15. Check `--debug-csv`.
- `shot_split.py --occ-palette` (60): palette-IR detection by colour-cell occupancy. **Does not work on
  the synthetic turbo clip** (turbo ≈ 80 cells, same as the test pattern); calibrate on real clips,
  `0` disables. If palette IR is misread as rgb, use `--modality rgb,ir,ir_palette` and filter later.
- `sam31_video.py --clean-min-frac` (0.05): ~0.01 if objects get split by occluders.
- `export_yolo.py --thresh cls=..`, `--uncertain-lo`, `--min-track-len`.

## Notes
- `--shots` chunks are cut by one sequential decode with frame counting (no `-ss` seeking; seeking was
  off by a frame / empty on MPEG-TS). Verified frame-exact on h264/HEVC MP4, 29.97 fps, long GOP, TS.
- `vidio.probe` uses `ffprobe -count_packets` (reads the whole file: exact but slow on multi-hour video).
- Box/click prompts apply only to the chunk containing `--prompt-frame`; with `--shots`, click tracks end at the next shot.
- `tests/test_sam3_integration.py`: opt-in (`SAM3_INTEGRATION=1`) CPU check against the real sam3 code: training config
  composes, dataset loads, checkpoint init + merge roundtrip.
- `tests/test_adapt_tools.py`: CPU tests for gt_io / eval_pseudo / sam3_ft_prep / merge_detector_ckpt (needs numpy, opencv, ffmpeg).
- `tests/`: `make_testdata.sh` (synthetic RGB/IR/palette clip), `run_cli_cpu.py` + `cpu_shim.py`
  (SAM 3.1 plumbing on CPU, random weights), `test_multitext_cpu.py`. CPU testing needs `triton` and
  `scikit-image` installed (sam3 imports them).

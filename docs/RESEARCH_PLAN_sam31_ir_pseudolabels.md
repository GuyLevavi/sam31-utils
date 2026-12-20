# Research plan: SAM 3.1 pseudo-labels → small detector on IR / mixed-modality surveillance video

## 1. Goal
Turn a large amount of unlabeled long video (surveillance + drone, mostly IR/thermal, small
aerial objects, cameras that switch RGB↔IR mid-video) into a **fast student detector**
(YOLO-class) whose accuracy on *our* data beats what we can get from the existing human labels
alone. SAM 3.1 is the offline teacher. PE-Core embeddings are used to search, mine and verify.

Constraints: air-gapped H100 80 GB pod; offline wheels/weights; limited human labeling.

## 2. What we already know (from the discussion)
- **Zero-shot SAM 3/3.1 gets weaker as the data moves away from its training images.**
  Surveillance, drone, thermal and small objects are all far from it, so zero-shot quality on
  our data has to be measured, not assumed.
- **Small objects in aerial views are the weakest case.** On VisDrone, adapting SAM 3 barely
  helped. The limit looks like input resolution (1008 px, 14 px patches → 72×72 tokens), so
  **tiling / higher effective resolution comes before any fine-tuning**.
- **There is little published evidence for thermal/IR**, so we have to measure it ourselves.
  It is also the bulk of our data, so it gets priority.
- **The modality switches within a video** break trackers: memory and IDs carry over
  through the switch. Handle it by splitting into shots, never carrying IDs across a switch,
  using per-modality thresholds, and leaving ignore zones around each switch.
- **SAM 3.1 boxes are computed from the masks**, so stray mask pixels make boxes balloon.
  Connected-component cleanup plus a jump guard fixes most of the flicker.
- **The standard approach is Adapt → Label → Distill**: (optionally) adapt the teacher,
  pseudo-label at scale with strict filters, then train the student on human + pseudo
  labels, and iterate with targeted human labeling.
- **Colleagues' labels cover IR only**, and some come from IR-only cameras. They are our only
  ground truth, so the **first job is turning them into a trustworthy eval set**.

## 3. Research questions
- **RQ1.** How good is zero-shot SAM 3.1 on our IR footage, per object-size bucket, for text
  prompts vs exemplar-box prompts?
- **RQ2.** Which filters give high pseudo-label *precision* without killing recall? Candidates:
  score, track length, mask cleanup, jump guard, track-level score aggregation, PE-Core
  verification, flip-TTA agreement.
- **RQ3.** How much does tiling or higher resolution recover for small objects, and at what
  compute cost?
- **RQ4.** Does a student trained on human + pseudo labels beat one trained on human labels
  only, on *held-out* IR videos? How does that change with pseudo-label volume?
- **RQ5.** Does one mixed-modality student work, or do we need per-modality heads or models?
  What does it do on RGB, where we have almost no labels?
- **RQ6 (gated).** Does adapting SAM 3.1 on the colleagues' IR labels improve the
  pseudo-labels enough to justify the effort?

## 4. Data and evaluation set-up (week 1, everything else depends on it)
1. **Audit the colleagues' labels**: class list, box convention, every frame vs sparse frames,
   per-camera counts, label quality. Spot-check ~200 frames by eye.
2. **Split by video and camera, never by frame.**
   - `eval_ir`: about 20–30 % of the labeled videos, from cameras that also appear unlabeled
     in the archive. Locked: never used for prompts, prototypes, fine-tuning or training.
   - `dev_ir`: a small set for choosing thresholds and prompts.
   - `train_ir`: the rest.
3. **Build a small `eval_rgb` set**: label about 300–500 frames from the switching cameras' RGB
   segments. Without it, RGB quality can't be measured at all.
4. **Tag every eval frame** with modality (gray IR / palette IR / RGB), object size bucket
   (tiny < 16², small < 32², medium, large, in pixels at native resolution), day/night,
   platform (fixed / drone) and camera.
5. **Metrics**:
   - Detection: mAP50, AP50 per size bucket, recall at fixed precision (P = 0.9).
   - Pseudo-label quality: precision and recall against ground truth at the export operating
     point. Precision matters more.
   - Cost: video-hours per GPU-hour, from `stats.jsonl`.
   - Tracking metrics (HOTA/IDF1) are optional; IDs matter only for filtering.

## 5. Phases

### Phase 0: Infrastructure and understanding the archive (week 1, in parallel with §4)
- Install the toolkit on the pod (`sam31_tools`). Run `shot_split.py` over a sample of the
  archive. Calibrate `--chroma-ir` and `--occ-palette` from `--debug-csv` against about 50
  hand-checked switches. **Deliverable:** shot/modality accuracy table.
- Run `pe_embed.py frames` at 1 fps on the archive sample, then `cluster` with k = 40–100.
  **Deliverables:** a map of what the data contains (scenes, platforms, weather, palettes) and
  how much of each, plus a list of rare clusters to sample for eval and labeling.
- Run text search for the target classes and for known confusers (animals, hot exhaust,
  reflections, birds) to estimate prevalence and build a hard-negative pool.

### Phase 1: Zero-shot teacher baseline on `eval_ir` (weeks 2–3) → RQ1, RQ3
- **Prompt sweep**: class names, synonyms and thermal-specific wording ("person", "pedestrian",
  "white human silhouette", "hot vehicle"...). Also test exemplar boxes taken from `train_ir`
  (positive plus a few negative boxes). Pick the prompt set on `dev_ir` only.
- **Resolution sweep**: full frame vs 2×2 vs 3×3 overlapping tiles, applied at detection
  keyframes. Tiles seed box prompts into the full-frame tracker, or run as per-tile sessions.
  Measure AP per size bucket and cost per frame.
- **Threshold sweep**: plot precision/recall per class and per modality.
- **Ablations**: `--clean-min-frac` 0 / 0.01 / 0.05; with vs without the jump guard.
- **Decision gate G1**:
  - If IR recall at P = 0.9 on small+ objects is usable, go to Phase 2 as-is.
  - If it fails only on tiny objects, keep tiling in the pipeline.
  - If it fails across the board, plan RQ6 (Phase 4) early.

### Phase 2: Pseudo-label filtering (weeks 3–4) → RQ2
Generate labels on `train_ir` videos and a slice of the archive, then score each filter
against ground truth:
- per-class score threshold, plus skipping *uncertain* frames (not turning them into negatives)
- minimum track length, and track-level mean or max score instead of per-frame score
- mask cleanup and the suspect (jump) flag
- **PE-Core verification**: crop embedding vs class text and vs prototypes built from
  `train_ir` ground-truth crops; reject outliers
- agreement between two prompts, or between original and flipped frames (TTA)
- shot ignore zones around switches

**Deliverable:** a precision/recall/volume table per filter combination. Choose the
operating point at precision ≥ 0.9 that keeps the most volume.

### Phase 3: Student distillation (weeks 4–6) → RQ4, RQ5
- **Model**: YOLO (m or l). For small objects use `imgsz` 1280–1536 or tiled training, and
  consider a P2 head.
- **Training-set variants**, all evaluated on locked `eval_ir` and `eval_rgb`:
  - (a) human `train_ir` only
  - (b) pseudo only
  - (c) human + pseudo
  - (d) (c) with pseudo labels down-weighted or with ignore regions
- **Pseudo-label volume curve**: 10 % / 30 % / 100 % of the pseudo labels.
- **Modality augmentations**:
  - random grayscale for RGB
  - random colormap on gray IR (covers palette mode)
  - polarity flip (white-hot ↔ black-hot)
  - blur and noise matched to the sensor
- **Single mixed model vs per-modality models**; report results per modality.
- **Decision gate G2**: if (c) beats (a) on `eval_ir` with a margin outside the run-to-run
  spread (train 2–3 seeds), scale up pseudo-labeling. If not, inspect whether errors come
  from the teacher's recall (go to Phase 4) or its precision (back to Phase 2).

### Phase 4 (gated by G1/G2): Adapt the teacher → RQ6
- Convert IR boxes to masks with SAM 3.1, prompted by the ground-truth boxes. Fine-tune the
  detector side (head, or LoRA on the fusion/decoder); keep the tracker frozen.
- Compare pseudo-label precision/recall and the downstream student against the zero-shot
  teacher. Stop if the gain is within noise; the VisDrone result suggests it may be small for
  tiny objects.

### Phase 5: Iterate with targeted labeling (week 6 onward)
Mine frames for human labeling with PE-Core and the student/teacher outputs:
- student–teacher disagreement
- low-confidence tracks
- rare clusters
- frames right after a switch
- hard-negative clusters

Label in small batches (200–500 frames), then retrain. Track the eval gain per labeled frame.

## 6. RGB↔IR switching: specific rules
- Shot split first: one SAM session per shot chunk, no ID or memory carry-over, ignore zones
  of ±0.5 s around each switch.
- Thresholds per modality. Store `mod` and `shot` with every record.
- Evaluate students separately on frames right after a switch.
- If palette IR is common, check whether to convert palette → gray before SAM (A/B test on `dev_ir`).

## 7. Risks and mitigations
| Risk | Mitigation |
|---|---|
| Eval set leaks into prompts, prototypes or training | lock the split by video/camera in week 1; keep a manifest |
| Colleagues' IR-only cameras differ from the switching cameras | stratify eval by camera; add `eval_rgb` and switching-camera IR frames |
| Pseudo-label noise teaches the student false positives | prioritise precision; skip uncertain frames; hard negatives; PE verification |
| Tiny objects stay missing (bounded by resolution) | tiling; high-res student; targeted human labels for tiny objects |
| Teacher compute too slow for the archive | measure in Phase 1; use the frame stride for labels; tile only at keyframes |
| Palette-IR misclassified as RGB | calibrate with `--debug-csv`; optional PE zero-shot tiebreak |

## 8. Timeline (rough)
| Week | Work | Output |
|---|---|---|
| 1 | label audit, splits, `eval_rgb` labeling starts, Phase 0 | eval manifest, shot accuracy, archive cluster map |
| 2–3 | Phase 1 | zero-shot PR tables per size/modality; prompt set; tiling decision (G1) |
| 3–4 | Phase 2 | filter table; export operating point |
| 4–6 | Phase 3 | student comparison (a)–(d); volume curve; G2 |
| 6+ | Phase 4 if gated; Phase 5 loop | improved teacher and/or student; labeling-ROI curve |

## 9. Toolkit mapping
| Step | Script |
|---|---|
| shot/modality split | `shot_split.py` → `<video>.shots.json` |
| teacher run | `sam31_video.py --shots ... --modality ... --clean-min-frac 0.05 --text ...` |
| extra cleanup / flags | `clean_frames.py` |
| search, clusters, crop verification | `pe_embed.py frames / tracks / search / cluster`, `pe_core.py` |
| student dataset | `export_yolo.py` (per-class thresh, uncertain skip, min track length, ignore zones, split by video) |

| human labels / review | the web labeler (`labeler/`): label `eval_ir`/`eval_rgb`, **Import pseudo-labels** to review a run |
| GT vs pseudo evaluation (RQ1/RQ2) | `eval_pseudo.py` (AP50, recall@P, operating point; per class, size bucket, modality) |
| teacher fine-tune (RQ6) | `sam3_ft_prep.py` (COCO folders + sam3 train config) → `sam3.train.train` → `merge_detector_ckpt.py` |

Not built yet: the tiling driver and the PE-verification filter inside `export_yolo`.
Scripts live in `pipeline/`; the end-to-end walk-through is `docs/PIPELINE.md`.

## 10. Experiment log (one row per run)
`id | date | data (videos, modality) | teacher cfg (prompts, tiles, thresh, clean) | filters | student cfg | eval_ir mAP50 / AP_small / R@P0.9 | eval_rgb | pseudo P/R | cost | notes`

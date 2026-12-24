# SAM 3.1 on long HD video: notes

Summary of a working session. Code facts come from reading `facebookresearch/sam3` (main, Nov 2026). The runner script `sam31_video.py` has not been run on a GPU yet. Only its helpers (argument parsing, ID linking, mask→point) were unit-tested.

---

## 1. What SAM 3.1 is

- A drop-in update to SAM 3 (released 27 Mar 2026). SAM 3 is a single model that detects, segments and tracks objects from **text, exemplar boxes or clicks**.
- New in 3.1: **Object Multiplex**. Tracked objects are packed into buckets of 16 slots, and each bucket shares one memory and one memory-attention pass. In SAM 3, each object had its own pass.
- Meta reports about **7x faster at 128 objects on one H100** than the Nov 2025 SAM 3, with similar or better accuracy. `compile=True` adds roughly another 2x.
- **No Hugging Face `transformers` integration for 3.1.** Use the `sam3` repo. (SAM 3 does have `Sam3VideoModel` in transformers, with a per-frame streaming mode.)
- Weights: checkpoint ~3.5 GB (`facebook/sam3.1`, gated, needs `hf auth login`). Params stay fp32 on the GPU and the predictor runs under bf16 autocast.

## 2. Install

```bash
git clone https://github.com/facebookresearch/sam3 && cd sam3
pip install -e ".[notebooks]"            # opencv, matplotlib for visualization_utils
pip install pycocotools torchcodec       # torchcodec must match your torch build
# H100 only (FA3 is Hopper-only); on A100/L40S pass use_fa3=False
pip install einops ninja && pip install flash-attn-3 --no-deps --index-url https://download.pytorch.org/whl/cu128
```

## 3. Minimal API (official)

```python
from sam3.model_builder import build_sam3_predictor   # or build_sam3_multiplex_video_predictor
pred = build_sam3_predictor(version="sam3.1", compile=True)   # max_num_objects=16 by default

sid = pred.handle_request(dict(type="start_session", resource_path="clip.mp4"))["session_id"]
pred.handle_request(dict(type="add_prompt", session_id=sid, frame_index=0, text="person"))
for r in pred.handle_stream_request(dict(type="propagate_in_video", session_id=sid,
        propagation_direction="forward", evict_cached_frame_outputs=True)):
    o = r["outputs"]   # numpy: out_obj_ids (N,), out_probs (N,), out_boxes_xywh (N,4) normalized,
                       #        out_binary_masks (N,H,W) bool at original resolution
pred.handle_request(dict(type="close_session", session_id=sid))
```

Request types: `start_session`, `add_prompt`, `propagate_in_video` (stream), `remove_object`, `reset_session`, `cancel_propagation`, `close_session`.

**There is no CLI.** `pyproject.toml` defines no entry points. Reference notebook: `examples/sam3.1_video_predictor_example.ipynb`.

## 4. Prompts

| Prompt | Fields | Meaning |
|---|---|---|
| Text | `text="red car"` | Concept: **all instances**, applies to every frame |
| Exemplar boxes | `bounding_boxes=[[x,y,w,h]]` (normalized 0–1), `bounding_box_labels=[1/0]` | Positive/negative examples of the concept, with or without text. Finds similar objects; **not** "track this box" |
| Points | `points=[[x,y]]` (normalized), `point_labels=[1/0]`, `obj_id=k` | SAM2-style **single instance**. New id adds an object, existing id refines it. Can't be combined with text/boxes in one call |
| Mask | `add_mask` | Not supported by the 3.1 multiplex model (raises NotImplementedError) |

- Text and box prompts **reset the session**, so add them first and points after.
- To track one specific box, click its centre instead.
- Pure SAM2-style tasks on SAM 3: `examples/sam3_for_sam2_video_task_example.ipynb`.

## 5. Per-frame tensors and memory (1080p input)

| Stage | Shape | Where | Size |
|---|---|---|---|
| Decoded chunk (all frames) | (T, 3, 1008, 1008) | VRAM, or RAM with `offload_video_to_cpu` | fp16 6.1 MB/frame (torchcodec, JPEG folder); **fp32 12.2 MB/frame (default cv2 MP4 loader)** |
| Current frame | (1, 3, 1008, 1008) | GPU | 6–12 MB |
| ViT tokens (patch 14) | 72×72 = 5,184 tokens | GPU, transient | attention peaks |
| Neck features | 256 ch at 288², 144², 72² | GPU | ~55 MB |
| Detector (~200 queries) | mask logits (1, 200, 288, 288) | GPU, transient | ~33 MB |
| Tracker input | (buckets, 16, 288, 288) | GPU | small |
| Memory per bucket per frame | (buckets, 256, 72, 72) + obj pointers; 7 memory frames attended | GPU | 2.65 MB/bucket (≈0.17 MB/object when full); SAM 3 used 0.66 MB **per object** |
| Output masks | (N, 1080, 1920) bool | made on GPU, returned as CPU numpy | 2 MB/object/frame |

Input frames are squashed (not letterboxed) to 1008×1008, and output masks are upsampled back to the source resolution.

## 6. Long-video gotchas

1. **The whole file is decoded at session start.** There's no per-frame streaming API in 3.1, and an hour at 30 fps is 108k frames. You must **chunk the video** (e.g. `ffmpeg -c copy -f segment -segment_time 60`).
2. **The default cv2 loader has a RAM spike.** It keeps a list of uint8 frames, stacks them, then converts to float32. Peak is about **18 MB of RAM per frame**: ~33 GB for a 60 s chunk. Use the **torchcodec** loader (lazy, fp16, preallocated on the GPU).
3. **Tracker history grows.** `trim_past_non_cond_mem_for_eval=False`, so every frame's memory stays in the session: about 2.7 MB per bucket per frame, ~5 GB per bucket per 60 s chunk. Closing the session frees it.
4. **Output cache grows.** Full-resolution masks are cached per frame unless you pass `evict_cached_frame_outputs=True`.
5. **Don't keep results in RAM.** At 2 MB per object per frame, write RLE to disk as you go.
6. **Chunk boundaries reset IDs and memory.** Text re-detects objects; link IDs by mask IoU. Clicked objects must be re-seeded with a point from their last mask.
7. **Stock `start_session` likely breaks on 3.1.** It forwards `offload_state_to_cpu`, which the 3.1 `init_state` doesn't accept, and it can't select torchcodec. Call `pred.model.init_state(...)` with filtered kwargs and register the session (done in the script).
8. **`max_num_objects` defaults to 16.** Raise it for crowds.

## 7. Pod sizing: 80 GB VRAM, CPU 8 req / 20 limit, RAM 16 GB req / 64 GB limit

- **RAM is the risk.**
  - cv2 loader with 60 s chunks: ~33 GB peak plus a few GB baseline. That's over the 16 GB request (evictable under node pressure).
  - 2-minute chunks with cv2 would hit the 64 GB limit and get OOM-killed.
  - **Use torchcodec**, which keeps RAM at a few GB.
- **VRAM is plentiful.** A 60 s chunk with torchcodec is ≈ 11 GB frames + ~3.5 GB weights + ~5 GB per bucket of history + activations, so **~25–40 GB**. 2–3 minute chunks fit, and fewer boundaries means fewer ID breaks.
- **GPU type:** H100 → FA3 + `--compile`. A100 → `--no-fa3`.
- **CPU:** the container sees all of the node's cores, so cap threads at the request (`--threads 8`, or OMP/MKL env vars) to avoid CFS throttling. Check `nr_throttled` in `/sys/fs/cgroup/cpu.stat`. Decoding is not the bottleneck.

## 8. Profiling, simplest first

1. `nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -l 1`. Low utilization means you're CPU- or I/O-bound.
2. In-script stats: fps, `torch.cuda.memory_allocated / max_memory_allocated / memory_reserved`, RSS, and **cgroup memory** (`/sys/fs/cgroup/memory.current`, which is what the k8s limit counts).
3. `torch.profiler` over a short frame window, exported as a Chrome trace and opened in ui.perfetto.dev. The repo already has `record_function` labels.
4. CUDA memory snapshot: `torch.cuda.memory._record_memory_history()` then `_dump_snapshot()`, viewed at pytorch.org/memory_viz.
5. CPU-side Python: `py-spy top -- python script.py ...`.

## 9. Built-in visualization (`sam3.visualization_utils`)

- `render_masklet_frame(img, outputs, frame_idx, alpha)`: one frame at a time, fine for streaming. Needs the `out_*` keys, including `out_probs`.
- `save_masklet_video(...)`: holds all frames and outputs in memory and writes `temp.mp4` into the working directory, so avoid it for long videos.
- `visualize_formatted_frame_output`, `prepare_masks_for_visualization`: matplotlib, for notebooks.

## 10. `sam31_video.py` (starter CLI)

```bash
python sam31_video.py --video in.mp4 --text person --loader torchcodec --threads 8 \
  --chunk-sec 120 --max-frames 900 --vis --profile 300:340 --mem-snapshot --out runs/try1

# exemplar boxes (pixels; :0 = negative)
python sam31_video.py --video in.mp4 --text car --box 100,200,80,60 --box 900,300,90,70:0
# single instance by clicks
python sam31_video.py --video in.mp4 --point 812,440 --point 812,520:0 --obj-id 1000
```

| Flag group | Flags |
|---|---|
| Multi-class | `--text` (repeatable) `--text-mode {multi,sessions}` `--det-frames` |
| I/O | `--video --out --chunk-sec --max-frames --loader {torchcodec,cv2} --offload-video --no-masks --vis --vis-scale` |
| Prompts | `--text --box X,Y,W,H[:L] --point X,Y[:L] --obj-id --prompt-frame` |
| Model | `--checkpoint --max-objects --thresh --compile --no-fa3 --threads` |
| Diagnostics | `--stats-every --profile START:END --mem-snapshot --link-iou` |

**Outputs:**
- `frames.jsonl`: per frame, global IDs, probs, normalized xywh boxes, mask RLE
- `stats.jsonl`
- `run.json`
- `overlay.mp4`, `trace.json`, `mem_snapshot.pickle` (optional)

**Limitations:**
- Not yet run on a GPU.
- Forward-only from the prompt frame.
- Relies on the private `_all_inference_states`.
- An object that is both clicked and matches the text can get two IDs.
- Cross-chunk ID linking is IoU-based (first ~1 s of the new chunk) and can fail on fast motion.

## 11. Multiple text classes in one session (`sam31_multitext.py`)

Upstream SAM 3.1 holds one text concept per session. Its image detector already supports several prompts per frame, but the video loop asserts a batch of 1. `sam31_multitext.py` patches one predictor instance at runtime (no fork, same weights and heuristics):

| Step | Upstream (one session per class) | Multi-text |
|---|---|---|
| Decode / store chunk | P times | once |
| Image backbone per frame | P times | **once** (unique image ids) |
| Detector | P passes of 200 queries | one batched pass, P×200 queries, NMS per prompt |
| Tracker | P separate multiplex trackers | **one** multiplex tracker, all classes share 16-slot buckets |
| Det↔track matching, hotstart duplicates, reconditioning, confirmation | per session | class-aware (cross-class IoU forced to 0) |
| Area-shrinkage and occlusion suppression | per session | per class (nested objects like person/backpack don't suppress each other) |

```python
import sam31_multitext as mt
pred = build_sam3_multiplex_video_predictor(max_num_objects=64)
mt.enable_multitext(pred)                         # once
mt.set_text_prompts(pred, sid, ["person", "dog", "bicycle"])   # instead of add_prompt(text=...)
... propagate ...
mt.object_classes(pred, sid)                      # {obj_id: prompt_index}
```

CLI: several `--text` flags use this by default (`--text-mode multi`). `--text-mode sessions` gives the old one-session-per-class behavior for A/B comparison. Each line of `frames.jsonl` has a `cls` list aligned with `ids`.

**Verified on CPU with random weights (no GPU or checkpoint available here):**
- Batched multi-prompt detections match running each prompt separately (logits, boxes, masks), with 1 backbone call instead of 3.
- Class-aware association matches upstream when all classes are equal, and never matches across classes.
- A 3-prompt session runs end to end, and objects get valid classes.
- The CLI writes per-object class names.

**Not yet verified:** speed and quality with real weights on a GPU.

**Limits:**
- Text prompts only.
- `max_num_objects` is shared across all classes.
- Detector activations grow with P; frames per detector batch default to `16 // P` (`--det-frames`).
- Prompts that overlap in meaning ("car" / "vehicle") will create duplicate tracks, one per class.

---

## Sources

- SAM 3 repo and release notes: https://github.com/facebookresearch/sam3 (`RELEASE_SAM3p1.md`, `sam3/model_builder.py`, `sam3/model/io_utils.py`, `sam3/model/sam3_base_predictor.py`, `sam3/model/sam3_multiplex_tracking.py`, `sam3/visualization_utils.py`)
- Meta blog (SAM 3 / 3.1): https://ai.meta.com/blog/segment-anything-model-3/
- SAM 3.1 checkpoints: https://huggingface.co/facebook/sam3.1
- HF transformers SAM3 Video docs (SAM 3 only): https://huggingface.co/docs/transformers/model_doc/sam3_video

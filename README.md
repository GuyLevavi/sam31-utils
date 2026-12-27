# sam31-utils

SAM 3.1 on aerial / IR / RGB out-of-distribution video, on an offline GPU pod with no root and only a narrow tunnel to
the annotator's PC (built for Run:ai; works on any Linux box). Three parts share one SAM 3.1 venv:

- **Pipeline** (`pipeline/`): long-video SAM 3.1 runner with shot/modality splitting and multi-text, mask cleanup,
  PE-Core search, YOLO export, evaluation against human labels, and teacher fine-tune prep. Plus `pipeline/envkit/`,
  the offline SAM 3.1 runtime kit.
- **Labeler** (`labeler/` + `kit/`): a web labeler (fork of [VideoSegLabeling](https://github.com/Alioth5670/VideoSegLabeling),
  Apache-2.0) running next to the pod's SAM 3.1. The browser only sends prompts and shows frames; videos stay on the pod.
  It imports pipeline runs as pseudo-labels for review, and its exports feed the evaluation and fine-tuning tools.
  Fallback: X-AnyLabeling on KasmVNC.
- **Plan** (`docs/`): the end-to-end walk-through [`docs/PIPELINE.md`](docs/PIPELINE.md) (label → pseudo-label → review →
  evaluate → fine-tune → distill), the [research plan](docs/RESEARCH_PLAN_sam31_ir_pseudolabels.md), the
  [survey summary and license flags](docs/ADAPTATION.md), and long-video / pod notes.

## Layout

| path | what |
|---|---|
| `pipeline/` | batch tools around SAM 3.1 (see `pipeline/README.md`); `pipeline/tests/` CPU tests |
| `pipeline/envkit/` | the offline SAM 3.1 runtime kit: `build_kit.sh`, uv pyprojects (build/offline/Artifactory), `check_env.py`, transfer + troubleshooting docs |
| `finetune/` | fine-tune YOLO on a labeler export, with label-count and model-size studies in MLflow (see `finetune/README.md`) |
| `docs/` | `PIPELINE.md` (start here), research plan, survey summary, long-video notes, pod troubleshooting, the labeler agent brief |
| `labeler/` | the patched web labeler source: `backend/` (FastAPI) and `frontend/` (React/Vite). See `labeler/UPSTREAM.txt` |
| `kit/` | the offline kit: install/start/stop/smoke-test scripts, env files (fish + sh), docs, `pyproject.toml` + `uv.lock` |
| `kit/build/` | how the kit is built: upstream patch + translation scripts, `.patch` files vs upstream, shard tools, deb resolver |
| `kit/bench/` | `linkemu.py`, a bandwidth/RTT link emulator used for the tunnel benchmarks (`kit/BENCH.md`) |
| `tools/` | `assemble_kit.sh` (repo → labeler kit), `make_delta.sh` (one-file labeler update), `assemble_pipeline.sh` (repo → pipeline transfer) |

## Use on the pod

Read [`kit/README_POD.md`](kit/README_POD.md): install once, `bash scripts/start_primary.sh`, open the page through a
port-forward or a Run:ai tool, **Add from pod**, prompt, Propagate, Export. Problems: [`kit/TROUBLESHOOTING.md`](kit/TROUBLESHOOTING.md).
Why this design: [`kit/DECISION.md`](kit/DECISION.md), measurements: [`kit/BENCH.md`](kit/BENCH.md).

Labeler highlights:

- **Add from pod.** Videos and frame folders on the pod filesystem are decoded in the background; nothing is uploaded.
- **Click-first.** Left click adds to the current object, right click makes a new one, Shift+click cuts away, the wheel switches objects. Text or a box finds every instance.
- **Propagation.** Forward, backward or both. Only missing or out-of-date frames are tracked; stop and continue at any time.
- **Timeline per object.** Shows what is tracked, what a later click made out of date, and the frames you clicked on.
- **Lost objects.** Click an object again after a modality switch: same ID, fresh tracker, and the gap is filled backwards.
- **YOLO dataset.** Every clip marked Done in one export, with train/val per clip, a fixed class list and skipped ranges.
- **Export.** COCO-video, mask PNGs or project JSON, saved on the pod and downloadable.
- **Video status.** To do / In progress / Done per clip, labelled-frame counts, progress per project.
- **Keyboard shortcuts.** Press `?` in the app.
- **Import pseudo-labels.** Load a `pipeline/sam31_video.py` run into the open video: each track becomes an object named
  by its class (`source = sam31_pseudo`) to correct. Exports carry each object's class.
- **SAM 3.1 multiplex fix.** Without it, masks on frames the tracker had not cached yet were dropped (`labeler/backend/app/services/sam_state.py`).

## Build a transfer (online PC)

```bash
# SAM 3.1 runtime (once): see pipeline/envkit/AGENT_INSTRUCTIONS.md
OLD_KIT=... FA3_WHL=... bash pipeline/envkit/build_kit.sh
# pipeline code (+ PE-Core wheels/weights when they change)
WHEELS=/path/to/pe_wheels WEIGHTS=/path/to/pe_weights bash tools/assemble_pipeline.sh out/sam31_pipeline
# labeler
WHEELHOUSE=/path/to/wheelhouse FALLBACK_PREFIX=/path/to/kasm-prefix bash tools/assemble_kit.sh out/label_ui_kit
bash out/label_ui_kit/build/make_shards.sh out/label_ui_kit out/shards 50        # full transfer (base64 shards)
bash tools/make_delta.sh out/label_ui_kit out/apply_delta.sh v5 <earlier kit dirs>   # small update transfer
```

The Python wheelhouses, PE-Core weights and the KasmVNC prefix are binaries and are not in git; `kit/build/BUILD.md`
and `pipeline/envkit/` show how to produce them. The SAM 3.1 checkpoint is not part of this repo; the labeler kit uses
the SAM 3.1 venv built by `pipeline/envkit` and never modifies it.

## Tests (CPU)

```bash
cd labeler/backend && python -m pytest -q tests/test_run_import.py      # pseudo-label import + export class
python -m pytest -q pipeline/tests/test_adapt_tools.py                  # eval, fine-tune prep, checkpoint merge
```

## Licenses

`labeler/` is Apache-2.0 (upstream `LICENSE` and `THIRD_PARTY_NOTICES.md` kept). Third-party components of the kit and
their licenses are listed in [`kit/LICENSES.md`](kit/LICENSES.md); non-commercial components are excluded.
SAM 3 / 3.1 (SAM License: no military/ITAR end use), Ultralytics YOLO (AGPL-3.0) and the dataset licenses are
discussed in [`docs/ADAPTATION.md`](docs/ADAPTATION.md).

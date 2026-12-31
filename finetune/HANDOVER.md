# Handover notes: fine-tuning update of 2026-12-31

For whoever merges this into a copy that was changed locally. Nothing here has seen those local changes, and the
unpack script never touches an existing folder. Keep the local behaviour where the two disagree, and ask the owner if it is unclear.

## What is in the unpacked folder

- `new/`: the complete updated `finetune/` folder. It runs on its own, so it can be tried before merging.
- `base/`: the last version that was delivered, which the local changes were made on.

## How to merge

1. See what was changed locally: `diff -ru base <local folder>`. If that shows nothing for a file, take the file from `new/`.
2. Copy the files that are only in `new/` (listed below). If a local file already has that name, compare first.
   `speed_log.py` may already have been added by hand, together with an import and an `add_speed_log(yolo)` call. Keep one of each.
3. Merge each file changed on both sides, on a copy: `git merge-file -p <local file> base/<file> new/<file> > merged`.
   Conflicts are marked in the output. It works without a repository.
4. Check: `python -m pytest tests`, then a one-epoch run (below).

## What changed, by file

| File | Change | If merging by hand |
|---|---|---|
| `finetune.py` | uses the new modules, scores RGB and IR separately, leaves classes out of those scores too | see the list below |
| `tracking.py` (new) | run log, upload of every file, model registry, `run.json` | copy |
| `views.py` (new) | the ready-made MLflow views | copy |
| `ignore.py` (new) | leaves classes out of training without teaching them as background | copy |
| `infrared.py` (new) | inverts IR frames while loading, never on disk | copy |
| `speed_log.py` (new) | images per second and the share of time spent waiting for data | copy |
| `report.py` | RGB and IR columns, groups by classes and IR handling | replace unless changed locally |
| `conf/config.yaml` | three new keys: `ir: as_is`, `ignore: []` and `registered_model: yolo-finetune` | add the three lines |
| `conf/study/labels.yaml` | fixes the optimizer, see below | replace unless changed locally |
| `conf/study/pretrain.yaml`, `conf/study/ir.yaml` (new) | two studies | copy; check the weight file names |
| `tests/` | new tests and test images | copy |

In `finetune.py`, five things matter:

- The `mlflow.start_run(...)` line also enters `recorded(out)`. That wrapper uploads the log and files, also when a run fails.
- `yolo.train(...)` and the later `.val(...)` calls get `trainer=` / `validator=` only when `ir` is not `as_is`.
- `.val(...)` must get `classes=classes`. Ultralytics does not remember the training classes, so a left-out class
  would otherwise count as missed in the RGB and IR scores.
- `register(...)` comes after the `with` block, so that only finished runs reach the registry.
- The `key` tag decides whether a run was already trained. `ir` and `ignore` are only part of it when used,
  so earlier finished runs still count, except those of the labels study (below). A local change to what goes into `key` makes finished runs train again.

## The labels study trains again

`conf/study/labels.yaml` now fixes the optimizer. Before, Ultralytics chose it from the number of images: at 100 epochs, AdamW up
to 6400 images and MuSGD above. The study could therefore change optimizer between two label counts. Finished runs of this
study count as different settings and train again if it is restarted. To keep them instead, keep the old file.
Look for `optimizer:` in the logs of the old runs: if all used the same one, they are still a fair comparison.
`report.py` would average old and new runs of one label count, so delete the old ones in MLflow or keep the old file.

## Things other tools rely on

- `runs/<time>/` for one run, `runs/<time>/<number>/` in a study. Each finished run has `run.json` (settings, scores, MLflow run id
  and page), `train/weights/best.pt` and `last.pt`, and `val_rgb/predictions.json` and `val_ir/predictions.json`.
- In `predictions.json`, `category_id` is the class number plus 1. Boxes are x, y, width, height in pixels of the original image.
- `run.json` is only written by this version; older run folders do not have it.
- `val_rgb` and `val_ir` need the `data_rgb.yaml` and `data_ir.yaml` that the labeler exports from v13 on. `ir=inverted` needs its `frames.csv`.

## Needs

No new packages. The MLflow address comes from `MLFLOW_TRACKING_URI`, as before; put logins in MLflow's own environment variables.
Uploads, views and registration are best-effort: if the server refuses one, the run prints it and goes on.

## Try it

    cd new
    python finetune.py dataset=<export> model=yolo26s.pt weights=<folder with weights> clips=2 train.epochs=1 registered_model=null

This makes one real run in the MLflow experiment named after the export folder. Delete it afterwards, because `report.py` would count it.

## Tested and not tested

Tested on CPU with made-up images: all studies, MLflow 3.19 and 2.22 servers, a failing run, leaving a class out, and running without internet.
Not tested: a GPU, 1280 px, real labels, the hosted MLflow server, or any locally changed copy.

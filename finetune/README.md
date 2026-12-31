# finetune

Fine-tunes YOLO on a labeler export (**Export YOLO**) and answers four questions: would more labels help, which model
size is enough, which starting weights are best, and whether inverting IR helps. The code here only picks clips and connects packages:

| job | done by |
|---|---|
| settings, sweeps | [Hydra](https://hydra.cc) (`conf/`) |
| training, curves, confusion matrix, small/medium/large mAP | Ultralytics |
| run history, comparison page, weights | MLflow, through Ultralytics' own MLflow callback |
| whole-clip subsets, RGB and IR scores, skipping finished runs | `finetune.py` |
| console log, remaining files and model registry in MLflow | `tracking.py` |
| ready-made MLflow views | `views.py` |
| inverted IR frames | `infrared.py` |
| leaving a class out | `ignore.py` |
| images/s, time waiting for data, peak VRAM in MLflow | `speed_log.py` |
| decoding images ahead of training | `cache_npy.py` |
| one table and two charts over all seeds | `report.py` |

## Use

Run everything from one folder, because the default MLflow store (`mlflow.db`, `mlruns/`) is created there.

```bash
python finetune.py dataset=/data/yolo_export                          # one run, every train clip
python finetune.py dataset=/data/yolo_export +study=labels            # 5, 10, 20 clips x 2 seeds
python finetune.py dataset=/data/yolo_export +study=size              # n, s, m x 2 seeds
python finetune.py dataset=/data/yolo_export +study=pretrain          # COCO, VisDrone, NightEye, thermal x 2 seeds
python finetune.py dataset=/data/yolo_export +study=ir                # IR as it is, inverted, random x 2 seeds
python finetune.py dataset=/data/yolo_export +study=speed             # batch, deterministic, half precision
python report.py yolo_export                                          # table + report.csv + report.png
mlflow ui --backend-store-uri sqlite:///mlflow.db                     # http://127.0.0.1:5000, no login
```

- Change any setting on the command line: `model=visdrone_yolo26s_p2.pt`, `train.imgsz=960`, `+train.workers=4`,
  or edit `conf/`. `+` adds a setting that `conf/` does not list.
- Put the weight files in the current folder, or pass `weights=/path/to/folder`.
- A shared MLflow server: set `MLFLOW_TRACKING_URI` before running either script.
- The studies share runs: a finished run with the same settings and the same labels is skipped. After you correct labels and
  export to the same folder, the affected runs train again, and `report.py` uses the newest run of each setting. Restart an interrupted study with the same
  command; the run that was cut off starts over.
- `report.py` averages runs that differ only in seed or `train.epochs`, so delete quick test runs in MLflow first.
- The MLflow experiment is named after the dataset folder.

## Faster training

[PERFORMANCE.md](PERFORMANCE.md) says what to watch during training, what each reading means and what to change.

`+study=speed` runs eight short trainings in their own MLflow experiment, `speed`. Compare `speed/images_per_s` of the last epoch,
then put the winner on the command line or in `conf/config.yaml`. Look at `batch_used` too: Ultralytics halves the batch when the
GPU runs out of memory. Settings are part of what makes a run "the same", so choose before a study, not halfway.
`speed/val_pct` is the share of an epoch spent on validation, `speed/data_wait_pct` the share spent waiting for images.

To run a study two runs at a time, install `hydra-joblib-launcher` and add `hydra/launcher=joblib hydra.launcher.n_jobs=2`.
It needs an MLflow server (`MLFLOW_TRACKING_URI`), not `mlflow.db`. The peak VRAM of both runs together must fit on the GPU, and the
P2 models need clearly more than the plain ones. It only helps when one run leaves the GPU partly idle.

## Black-hot IR

`ir=inverted` turns every IR frame into its negative, in training and in scoring, so black-hot looks white-hot. That suits
starting weights trained on white-hot IR, such as the thermal model. `ir=random` inverts half of the IR frames in training
only; its runs also get `mAP_ir_inverted`, the score on inverted IR, to see if one model handles both. RGB frames never
change. Which frames are IR comes from `frames.csv` (labeler v13 or later). It combines with any study, for example
`+study=pretrain ir=inverted`. Check `train_batch0.jpg` to see what the model gets.

A model trained with `ir=inverted` needs inverted IR frames when you use it, too.

## Leave a class out

`ignore=[person]` leaves person out of training and of every score, with the same export and class numbers. Use it when a
class has too few labels. People are not taught as background either, so unlabeled people do no harm. It combines with any study.
The model still has an untrained person output, so pass the other classes when you use it: `YOLO("best.pt").predict(..., classes=[1,2,3,4,5])`.
`report.py` keeps such runs apart from runs on all classes. Their mAP is over fewer classes, so compare them per class.

## In MLflow

- **Views:** the links at the top of the experiment open its runs as Best runs, Models, More labels, Training curves or Speed.
  They are written again at every run. MLflow has no official call for this, so check them after an MLflow upgrade.
- **Log of a run:** open the run, Artifacts, `console.log`. It is refreshed after every epoch, and also kept when a run fails.
- **Files:** everything Ultralytics wrote, with the RGB and IR plots in `val_rgb/` and `val_ir/`, and the settings in `settings/`.
- **Models:** each finished run becomes a version of `yolo-finetune`, tagged with its model, clips, IR setting and scores.
  Runs that finished before this existed are added when you start their study again; they are not trained again.
  Change the name with `registered_model=...`, or turn it off with `registered_model=null`. To load a version:
  `YOLO(mlflow.artifacts.download_artifacts("models:/yolo-finetune/3") + "/best.pt")`.
- `run.json` in each run folder has the run's settings, scores and MLflow page, for tools that read `runs/`.
- If the server refuses an upload or the registry, training goes on and prints a line starting with `MLflow: could not`.

## Read the result

`spread` is the standard deviation over seeds. A seed changes the training and, below the full count, which clips are used.

- **More labels:** mAP still rising from 10 to 20 clips by clearly more than the spread means label more. Flat means more
  of the same will not help much; look at the per-class curves and `mAP_small` in MLflow and label what is weak.
  Above 6400 training images (at 100 epochs) Ultralytics switches optimizer by itself. If a labels study crosses that, fix it with
  `+train.optimizer=AdamW +train.lr0=0.001 +train.momentum=0.9 +train.warmup_bias_lr=0`, so that only the labels differ.
- **Model size:** take the smallest model within the spread of the best one. `ms` is measured on the training machine, so
  time the chosen model on the real hardware.
- **Starting weights:** `+study=pretrain` trains `yolo26s.pt`, `visdrone_yolo26s_p2.pt`, `nighteye_v2.pt` and
  `thermal_yolo26s_p2.pt` the same way. Compare them on `mAP_rgb` and `mAP_ir`, then run `+study=labels model=<winner>.pt`.
  The VisDrone and thermal models have an extra layer for tiny objects (P2), so a win can come from that layer and not
  from the pretraining. The thermal model was trained on white-hot IR.
- **RGB and IR:** every run is also scored on the RGB and the IR val images alone, when the export has `data_rgb.yaml` and
  `data_ir.yaml` (labeler v13 or later). Images tagged unsure count only in `mAP`. The best epoch is picked on all val images.
- With two seeds the spread is itself a rough number. For a close call add seeds: `'hydra.sweeper.params.seed="0,1,2,3"'`.
- Fewer clips also means fewer training steps at the same number of epochs. If the small sets have not levelled off in
  `results.csv`, raise `train.epochs`.
- "Small" is under 32 x 32 px. Targets under 16 px are not reported separately. Empty in the table, or -1 in MLflow, means the val clips have none.
- The val clips also pick the best epoch, so the scores are slightly optimistic. Compare runs with them; do not quote them.

## Install on the pod (offline)

A separate environment that can see the SAM one, which stays unchanged. The wheel zip leaves out what the SAM kit already
has (torch, numpy, pandas, scipy, matplotlib, pillow, OpenCV, PyYAML).

```bash
uv venv --python 3.12 ~/yolo_env
echo /path/to/sam31_kit/.venv/lib/python3.12/site-packages > ~/yolo_env/lib/python3.12/site-packages/sam_env.pth
uv pip install --python ~/yolo_env/bin/python --offline --no-index --no-deps wheels/*.whl
source ~/yolo_env/bin/activate        # fish: activate.fish
```

With a package index (PyPI, or your own with these packages): `pip install ultralytics==8.4.262 mlflow==3.19.0 hydra-core==1.3.8 faster-coco-eval==1.8.1`.

Test: `pytest finetune/tests`. End to end on made-up data: `python tests/make_testdata.py ds`, then
`python finetune.py dataset=ds train.epochs=1 train.imgsz=320`.

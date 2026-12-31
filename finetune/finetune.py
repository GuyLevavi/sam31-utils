"""Fine-tune YOLO on a labeler export: one run, or a whole study. Settings are in conf/, results go to MLflow.

    python finetune.py dataset=/data/yolo_export                  # one run on every train clip
    python finetune.py dataset=/data/yolo_export +study=labels    # would more labels help?
    python finetune.py dataset=/data/yolo_export +study=size      # which model size?
    python finetune.py dataset=/data/yolo_export +study=pretrain  # which starting weights?

Hydra reads the settings and runs the sweeps, Ultralytics trains and logs to MLflow, report.py summarises.
"""
import hashlib
import json
import random
import re
from pathlib import Path

import hydra
import mlflow
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from ultralytics import YOLO, settings
from ultralytics.utils import YAML
from ultralytics.utils.torch_utils import model_info_for_loggers


def pick_clips(dataset: Path, count: int | None, seed: int, out: Path) -> tuple[Path, int]:
    """Write a data.yaml that trains on `count` whole clips. With one seed, a larger count contains the smaller ones."""
    clips: dict[str, list[str]] = {}
    for image in sorted((dataset / "images/train").glob("*.jpg")):
        clips.setdefault(re.sub(r"_f?\d+$", "", image.stem), []).append(str(image))
    count = len(clips) if count is None else count
    if not 0 < count <= len(clips):
        raise ValueError(f"clips={count}, but {dataset}/images/train has {len(clips)} clips")
    chosen = random.Random(seed).sample(sorted(clips), len(clips))[:count]
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.txt").write_text("\n".join(image for clip in sorted(chosen) for image in clips[clip]) + "\n")
    names = YAML.load(dataset / "data.yaml")["names"]
    YAML.save(out / "data.yaml", {"path": str(dataset), "train": str(out / "train.txt"), "val": "images/val", "names": names})
    return out / "data.yaml", count


def val_splits(dataset: Path, out: Path) -> dict[str, Path]:
    """The export's RGB-only and IR-only val sets (data_rgb.yaml, data_ir.yaml), usable after the folder was moved."""
    splits = {tag: dataset / f"data_{tag}.yaml" for tag in ("rgb", "ir") if (dataset / f"data_{tag}.yaml").exists()}
    out.mkdir(parents=True, exist_ok=True)
    for tag, source in splits.items():
        splits[tag] = out / source.name
        YAML.save(splits[tag], {**YAML.load(source), "path": str(dataset)})
    return splits


@hydra.main(version_base="1.3", config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    out = Path(HydraConfig.get().runtime.output_dir)
    dataset = Path(cfg.dataset).resolve()
    data, clips = pick_clips(dataset, cfg.clips, cfg.seed, out)
    splits = val_splits(dataset, out)
    train = OmegaConf.to_container(cfg.train, resolve=True)
    settings.update({"mlflow": True, "weights_dir": str(Path(cfg.weights).resolve())})
    mlflow.set_tracking_uri(cfg.tracking_uri)
    mlflow.set_experiment(dataset.name)

    # A finished run with the same settings is not trained again, so an interrupted study can simply be restarted.
    settings_used = [str(dataset), clips, cfg.seed, cfg.model, train, *splits]
    key = hashlib.sha1(json.dumps(settings_used, sort_keys=True).encode()).hexdigest()
    if len(mlflow.search_runs(filter_string=f"tags.key = '{key}' and attributes.status = 'FINISHED'")):
        print(f"Already trained: {cfg.model}, {clips} clips, seed {cfg.seed}")
        return

    with mlflow.start_run(run_name=f"{Path(cfg.model).stem}_{clips}clips_s{cfg.seed}", tags={"key": key}):
        mlflow.log_params({"clips": clips, "dataset": str(dataset)})
        yolo = YOLO(cfg.model)
        yolo.train(data=str(data), seed=cfg.seed, project=str(out), name="train", **train)  # Ultralytics logs the rest
        mlflow.log_metrics({k.replace("(ms)", "_ms"): v for k, v in model_info_for_loggers(yolo.trainer).items()})
        for tag, split in splits.items():
            scores = YOLO(yolo.trainer.best).val(data=str(split), imgsz=cfg.train.imgsz, batch=cfg.train.batch, plots=False,
                                                 save_json=True, project=str(out), name=f"val_{tag}").results_dict
            mlflow.log_metrics({f"{tag}/{k.removeprefix('metrics/').replace('(B)', '')}": v for k, v in scores.items()})


if __name__ == "__main__":
    main()

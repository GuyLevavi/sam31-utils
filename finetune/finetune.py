"""Fine-tune YOLO on a labeler export: one run, or a whole study. Settings are in conf/, results go to MLflow.

    python finetune.py dataset=/data/yolo_export                  # one run on every train clip
    python finetune.py dataset=/data/yolo_export +study=labels    # would more labels help?
    python finetune.py dataset=/data/yolo_export +study=size      # which model size?
    python finetune.py dataset=/data/yolo_export +study=pretrain  # which starting weights?
    python finetune.py dataset=/data/yolo_export +study=ir        # IR as it is, or inverted?

Hydra reads the settings and runs the sweeps, Ultralytics trains and logs to MLflow (tracking.py adds
the console log, the remaining files and the model registry), report.py summarises.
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
from ultralytics import YOLO
from ultralytics.utils import YAML
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.utils.torch_utils import model_info_for_loggers

import views
from ignore import class_ids, ignore_classes
from infrared import ir_frames, with_ir
from speed_log import add_speed_log
from tracking import attempt, recorded, register, write_summary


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


def labels_version(dataset: Path, out: Path) -> str:
    """Changes when a frame or a label of the chosen train clips or of the val clips changes."""
    digest = hashlib.sha1()
    for image in [Path(line) for line in (out / "train.txt").read_text().split("\n") if line] + sorted((dataset / "images/val").glob("*.jpg")):
        label = dataset / "labels" / image.parent.name / f"{image.stem}.txt"
        digest.update(image.name.encode() + (label.read_bytes() if label.exists() else b"none"))
    return digest.hexdigest()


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
    from ultralytics import settings  # not at the top: it holds a lock, which hydra/launcher=joblib cannot send to its workers
    out = Path(HydraConfig.get().runtime.output_dir)
    dataset = Path(cfg.dataset).resolve()
    data, clips = pick_clips(dataset, cfg.clips, cfg.seed, out)
    splits = val_splits(dataset, out)
    train = OmegaConf.to_container(cfg.train, resolve=True)
    if cfg.ir not in ("as_is", "inverted", "random"):
        raise ValueError(f"ir={cfg.ir}, expected as_is, inverted or random")
    infrared = set() if cfg.ir == "as_is" else ir_frames(dataset)
    if cfg.ignore and train.get("classes") is not None:
        raise ValueError("Use either ignore or train.classes, not both")
    ignored, others = class_ids(dataset, cfg.ignore or [])
    if ignored:
        train["classes"] = others
    settings.update({"mlflow": True, "weights_dir": str(Path(cfg.weights).resolve())})
    mlflow.set_tracking_uri(cfg.tracking_uri)
    mlflow.set_experiment(cfg.experiment or dataset.name)

    # A finished run with the same settings is not trained again, so an interrupted study can simply be restarted.
    settings_used = [str(dataset), clips, cfg.seed, cfg.model, train, *splits] + ([] if cfg.ir == "as_is" else [cfg.ir])
    settings_used += [{"ignore": ignored}] if ignored else []
    key = hashlib.sha1(json.dumps(settings_used, sort_keys=True).encode()).hexdigest()
    finished = mlflow.search_runs(filter_string=f"tags.key = '{key}' and attributes.status = 'FINISHED'")
    labels = labels_version(dataset, out)
    if len(finished):
        saved = finished["tags.labels"] if "tags.labels" in finished else finished["run_id"].map(lambda _: None)
        finished = finished[saved.isna() | (saved == labels)]
        if len(finished) and saved.loc[finished.index].isna().all():
            print("This run is from before labels were tracked. If you changed labels since, delete it in MLflow to train again.")
    if len(finished):
        print(f"Already trained: {cfg.model}, {clips} clips, ir {cfg.ir}, seed {cfg.seed}")
        register(finished.run_id.iloc[0], cfg.registered_model)
        return

    classes = train.get("classes")  # class ids to train on, None = all
    left_out = "_no-" + "-".join(cfg.ignore) if ignored else "" if classes is None else "_classes-" + "-".join(map(str, classes))
    name = (f"{Path(cfg.model).stem}_{clips}clips{'' if cfg.ir == 'as_is' else f'_ir-{cfg.ir}'}"
            f"{left_out}_s{cfg.seed}")
    tags = {"key": key, "labels": labels, "study": HydraConfig.get().runtime.choices.get("study") or "none"}
    with mlflow.start_run(run_name=name, tags=tags) as run, recorded(out) as upload_log:
        mlflow.log_params({"clips": clips, "dataset": str(dataset), "ir": cfg.ir, "ignore": ",".join(cfg.ignore or []) or "none"})
        attempt("write the views", views.write, run.info.experiment_id)
        yolo = YOLO(cfg.model)
        add_speed_log(yolo)
        if ignored:
            yolo.add_callback("on_pretrain_routine_end", ignore_classes(ignored))
        yolo.add_callback("on_train_start", upload_log)
        yolo.add_callback("on_fit_epoch_end", upload_log)
        yolo.train(data=str(data), seed=cfg.seed, project=str(out), name="train", **train,  # Ultralytics logs the rest
                   trainer=with_ir(DetectionTrainer, infrared, cfg.ir) if infrared else None)
        mlflow.set_tag("batch_used", yolo.trainer.batch_size)  # Ultralytics halves the batch when the GPU runs out of memory
        mlflow.log_metrics({k.replace("(ms)", "_ms"): v for k, v in model_info_for_loggers(yolo.trainer).items()})

        scored = {tag: (split, cfg.ir) for tag, split in splits.items()}
        if cfg.ir == "random" and "ir" in splits:
            scored["ir_inverted"] = (splits["ir"], "inverted")  # does it handle both kinds of IR?
        for tag, (split, ir) in scored.items():
            scores = YOLO(yolo.trainer.best).val(
                data=str(split), imgsz=cfg.train.imgsz, batch=cfg.train.batch, classes=classes, save_json=True,
                project=str(out), name=f"val_{tag}",
                validator=with_ir(DetectionValidator, infrared, ir) if infrared else None).results_dict
            mlflow.log_metrics({f"{tag}/{k.removeprefix('metrics/').replace('(B)', '')}": v for k, v in scores.items()})
        attempt("write run.json", write_summary, run.info.run_id, out)
    register(run.info.run_id, cfg.registered_model)


if __name__ == "__main__":
    main()

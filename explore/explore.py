"""Look at how YOLO models behave on raw clips, in FiftyOne. Settings are in conf/config.yaml.

    python explore.py videos=/data/clips      # sample, crop to B, tag IR/RGB, run every model, compare, embed
    fiftyone app launch uav --remote --wait -1  # look

Run it again after adding clips or models: only the missing frames and predictions are computed.
"""
import hashlib
import json
import os
from itertools import combinations, cycle
from pathlib import Path

os.environ.setdefault("FIFTYONE_DO_NOT_TRACK", "true")

import cv2
import fiftyone as fo
import fiftyone.brain as fob
import hydra
import numpy as np
import torch
from fiftyone import ViewField as F
from omegaconf import DictConfig, OmegaConf
from torchvision.ops import batched_nms
from ultralytics import YOLO

from prepare import VIDEO_TYPES, measure, modality

COLORS = ["#00e5ff", "#ff9100", "#ff40ff", "#76ff03", "#ffea00", "#ff1744"]     # one per model; readable on gray IR


def crop_and_tag(frame: np.ndarray, cfg: DictConfig) -> tuple[np.ndarray, dict]:
    """Crop a full BGR frame to B, and tag it from what lies outside B and the color inside it."""
    x, y, w, h = cfg.crop_b_left, cfg.crop_b_top, cfg.crop_b_width, cfg.crop_b_height
    black, color = (float(v[0]) for v in measure(frame[None], (x, y, w, h), cfg.ir.black_level))
    return frame[y:y + h, x:x + w], {"modality": modality(black, color, cfg.ir.min_black, cfg.ir.max_color),
                                     "outside_black": black, "color": color}


def prepared(video: Path) -> dict | None:
    """What prepare.py wrote next to a clip: it is cropped and tagged already."""
    about = video.with_suffix(".json")
    info = json.loads(about.read_text()) if about.exists() else {}
    return info if "source_frame" in info else None


def check_boxes(cfg: DictConfig) -> None:
    left, top, width, height = cfg.crop_b_left, cfg.crop_b_top, cfg.crop_b_width, cfg.crop_b_height
    a_width, a_height = cfg.frame_a_width, cfg.frame_a_height
    if min(left, top) < 0 or min(width, height) <= 0 or left + width > a_width or top + height > a_height:
        raise ValueError(f"crop_b ({width}x{height} at {left},{top}) does not fit in frame_a ({a_width}x{a_height})")
    if (width, height) == (a_width, a_height):
        raise ValueError("crop_b is all of frame_a, so nothing is left outside it to recognize IR by")


def find_videos(cfg: DictConfig) -> list[Path]:
    root = Path(cfg.videos).resolve()
    videos = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_TYPES)
    if not videos:
        raise FileNotFoundError(f"No videos in {root}")
    return videos


def add_clips(dataset: fo.Dataset, videos: list[Path], cfg: DictConfig) -> None:
    """Sample every clip that is not in the dataset yet."""
    done = set(dataset.distinct("video") if dataset.has_sample_field("video") else [])
    for video in (v for v in videos if str(v) not in done):
        capture = cv2.VideoCapture(str(video))
        size = [int(capture.get(p)) for p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
        info = prepared(video)
        if not info and size != [cfg.frame_a_width, cfg.frame_a_height]:
            raise ValueError(f"{video} is {size[0]}x{size[1]}, but frame_a is {cfg.frame_a_width}x{cfg.frame_a_height}")
        rate = capture.get(cv2.CAP_PROP_FPS)
        step = max(1, round(rate / cfg.fps))
        # The hash keeps two clips with the same file name apart
        folder = Path(cfg.out).resolve() / cfg.name / f"{video.stem}_{hashlib.sha1(str(video).encode()).hexdigest()[:6]}"
        folder.mkdir(parents=True, exist_ok=True)
        samples, number = [], 0
        while capture.grab():
            if number % step == 0:
                ok, frame = capture.retrieve()
                if ok:
                    if info:
                        crop, tags = frame, {k: info[k][number] for k in ("modality", "outside_black", "color")}
                        tags |= {"source": info["source"], "source_frame": info["source_frame"][number]}
                    else:
                        crop, tags = crop_and_tag(frame, cfg)
                    path = folder / f"{number:06d}.jpg"
                    cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    samples.append(fo.Sample(filepath=str(path), video=str(video), clip=folder.name, frame=number,
                                             seconds=number / rate, **tags))
            number += 1
        capture.release()
        if not samples:
            raise ValueError(f"{video} has no readable frames")
        dataset.add_samples(samples, progress=False)
        print(f"{video.name}: {len(samples)} frames")


def to_detections(result, classes: dict[str, str]) -> fo.Detections:
    """Ultralytics boxes with your class names. Merging car and van can leave two boxes on one object, hence the NMS."""
    boxes = result.boxes.cpu()
    names = [result.names[int(c)] for c in boxes.cls]
    known = [i for i, name in enumerate(names) if name.lower() in classes]
    labels = [classes[names[i].lower()] for i in known]
    order = {label: i for i, label in enumerate(classes.values())}
    keep = batched_nms(boxes.xyxy[known].float(), boxes.conf[known].float(),
                       torch.tensor([order[label] for label in labels], dtype=torch.long), 0.7).tolist()
    detections = []
    for k in keep:
        x1, y1, x2, y2 = boxes.xyxyn[known[k]].tolist()
        detections.append(fo.Detection(label=labels[k], bounding_box=[x1, y1, x2 - x1, y2 - y1],
                                       confidence=float(boxes.conf[known[k]]), original_class=names[known[k]]))
    return fo.Detections(detections=detections)


def model_settings(name: str, cfg: DictConfig) -> tuple[str, bool, dict]:
    """A model's weights, whether IR is inverted for it, and its Ultralytics predict settings."""
    spec = cfg.models[name]
    options = {"weights": spec} if isinstance(spec, str) else dict(spec)
    weights, invert_ir = options.pop("weights"), options.pop("invert_ir", False)
    if not Path(weights).is_file():
        raise FileNotFoundError(f"models.{name}: {weights} not found")
    return weights, invert_ir, {**OmegaConf.to_container(cfg.predict), **options}


def run_model(dataset: fo.Dataset, name: str, cfg: DictConfig) -> None:
    """Fill field `name` on the frames that lack it, or on all of them if the weights or settings changed."""
    weights, invert_ir, predict = model_settings(name, cfg)
    batch = predict.pop("batch")
    classes = {original: mine for mine, originals in cfg.classes.items() for original in originals}
    run = {"sha256": hashlib.sha256(Path(weights).read_bytes()).hexdigest(), "predict": predict, "classes": classes,
           "invert_ir": invert_ir}
    if dataset.has_sample_field(name) and dataset.info["runs"].get(name) != run:
        dataset.delete_sample_field(name)
    if not dataset.has_sample_field(name):
        dataset.add_sample_field(name, fo.EmbeddedDocumentField, embedded_doc_type=fo.Detections)
    todo = dataset.exists(name, False)
    frames = list(zip(*todo.values(["filepath", "modality"])))
    if not frames:
        return
    yolo = YOLO(weights)
    covers = sorted({classes[n.lower()] for n in yolo.names.values() if n.lower() in classes})
    if not covers:
        raise ValueError(f"models.{name}: no class of {weights} is listed under classes: {list(yolo.names.values())}")
    dataset.info["runs"] = {**dataset.info["runs"], name: run}
    dataset.info["covers"] = {**dataset.info["covers"], name: covers}
    dataset.save()

    found = []
    with fo.ProgressBar(total=len(frames)) as progress:
        for i in range(0, len(frames), batch):
            images = [255 - cv2.imread(path) if invert_ir and modality == "ir" else cv2.imread(path)
                      for path, modality in frames[i:i + batch]]
            results = yolo.predict(images, verbose=False, **predict)
            found += [to_detections(r, classes) for r in results]
            progress.update(len(results))
    todo.set_values(name, found)
    print(f"{name}: {len(frames)} frames, knows {', '.join(covers)}")


def cut(confidences: list[float], frames: int, boxes_per_frame: float) -> float:
    """The confidence that leaves `boxes_per_frame` boxes on average."""
    ranked = sorted(confidences, reverse=True)
    wanted = round(frames * boxes_per_frame)
    return ranked[min(wanted, len(ranked)) - 1] if ranked and wanted else 1.0


def compare(dataset: fo.Dataset, cfg: DictConfig) -> fo.DatasetView:
    """Cut every model to the same number of boxes, mark the boxes only one model has, and save the views."""
    names, shown = list(cfg.models), dataset.view()
    for name in names:
        # Separately for IR and RGB: confidence is usually lower on IR, and one shared cut would hide its boxes
        for modality in dataset.distinct("modality"):
            frames = dataset.match(F("modality") == modality)
            confidences = [c or [] for c in frames.values(f"{name}.detections.confidence")]
            threshold = cut([c for frame in confidences for c in frame], len(frames), cfg.boxes_per_frame)
            kept = [[c >= threshold for c in frame] for frame in confidences]
            frames.set_values(f"{name}.detections.shown", kept)
            average = sum(map(sum, kept)) / len(frames)
            short = "" if average > 0.9 * cfg.boxes_per_frame else "  (too few boxes; lower predict.conf for more)"
            print(f"{name}, {modality}: confidence >= {threshold:.2f} shows {average:.1f} boxes per frame{short}")
        shown = shown.filter_labels(name, F("shown") == True, only_matches=False)

    for key in dataset.list_evaluations():
        if "_vs_" in key:                               # leave the ones you made yourself
            dataset.delete_evaluation(key)
    covers, pairs = dataset.info["covers"], []
    for a, b in combinations(names, 2):
        both = sorted(set(covers[a]) & set(covers[b]))      # a class one of them never learned is not a disagreement
        if both:
            pairs.append(f"{a}_vs_{b}")
            pair = shown
            for name in (a, b):
                pair = pair.filter_labels(name, F("label").is_in(both), only_matches=False)
            pair.evaluate_detections(b, gt_field=a, eval_key=pairs[-1], iou=cfg.match_iou, progress=False)
    if pairs:
        only_one = [np.add(dataset.values(f"{key}_fp"), dataset.values(f"{key}_fn")) for key in pairs]
        dataset.set_values("disagree", np.mean(only_one, axis=0).tolist())

    dataset.app_config.color_scheme = fo.ColorScheme(color_by="field", fields=[
        {"path": name, "fieldColor": color} for name, color in zip(names, cycle(COLORS))])
    dataset.save()
    views = {"shuffled": shown.shuffle(seed=0), "clips": shown.group_by("clip", order_by="frame")}
    if pairs:
        views["most disagreement"] = shown.sort_by("disagree", reverse=True)
    for name, view in views.items():
        dataset.save_view(name, view, overwrite=True)
    return shown


def embed(dataset: fo.Dataset, shown: fo.DatasetView, cfg: DictConfig) -> None:
    """PE-Core on whole frames and on crops around the shown boxes: a map and a similarity/text search for each."""
    for key in dataset.list_brain_runs():
        # The shown boxes changed, whole frames did not. Leave the runs you made yourself.
        if key.endswith(("_search", "_map")) and (cfg.pe or not key.startswith("frames_")):
            dataset.delete_brain_run(key)
    if not cfg.pe:
        return
    # Given by name, not as a loaded model, so that the App can load it again for text search
    model = {"model": "open-clip-torch", "batch_size": cfg.pe_batch, "model_kwargs": {
        "clip_model": f"local-dir:{Path(cfg.pe).resolve()}", "pretrained": "", "text_prompt": ""}}
    for field in [None, *cfg.models]:
        if field and not shown.count(f"{field}.detections"):
            continue
        crops = {"patches_field": field, "alpha": cfg.crop_margin, "force_square": True} if field else {}
        key = field or "frames"
        index = fob.compute_similarity(shown, brain_key=f"{key}_search", backend="sklearn", **crops, **model)
        if index.total_index_size > 3:       # UMAP cannot place fewer
            fob.compute_visualization(shown, patches_field=field, similarity_index=index, brain_key=f"{key}_map",
                                      method="umap", seed=0, verbose=False)


@hydra.main(version_base="1.3", config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    videos = find_videos(cfg)
    if not all(prepared(v) for v in videos):
        check_boxes(cfg)                # A and B may stay ??? when every clip comes from prepare.py
    source = {k: None if OmegaConf.is_missing(cfg, k) else cfg[k]
              for k in cfg if k == "fps" or k.startswith(("frame_a_", "crop_b_"))}
    for name in cfg.models:
        model_settings(name, cfg)       # a missing file should stop here, not after an hour
    dataset = fo.load_dataset(cfg.name, create_if_necessary=True)
    dataset.persistent = True
    if dataset.info.setdefault("source", source) != source:
        raise ValueError(f"Dataset {cfg.name} was made with {dataset.info['source']}; choose another name=")
    dataset.info.setdefault("runs", {})
    dataset.info.setdefault("covers", {})
    dataset.save()

    add_clips(dataset, videos, cfg)
    print("Frames:", dataset.count_values("modality"))
    for name in cfg.models:
        run_model(dataset, name, cfg)
    embed(dataset, compare(dataset, cfg), cfg)
    print(f"Ready: fiftyone app launch {cfg.name} --remote --wait -1, then open "
          f"http://localhost:5151/datasets/{cfg.name}?view=shuffled")


if __name__ == "__main__":
    main()

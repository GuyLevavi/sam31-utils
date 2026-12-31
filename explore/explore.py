"""Look at how YOLO models behave on your clips, in FiftyOne: videos that play with every model's boxes.

    python explore.py videos=/data/clips      # clips from prepare.py; runs every model and compares them
    python app.py                             # look

Settings are in conf/config.yaml. Run it again after adding clips, models or Qwen's descriptions: only what is missing is done.
Two datasets come out: <name> has the videos, <name>_frames has about one frame per second for embedding maps and image search.
"""
import hashlib
import json
import os
from itertools import combinations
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

from layout import color_per_model, remember, save_views, tidy
from looks import clip_view, frame_view, same_object
from prepare import VIDEO_TYPES


def find_videos(cfg: DictConfig) -> list[Path]:
    root = Path(cfg.videos).resolve()
    videos = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_TYPES)
    if not videos:
        raise FileNotFoundError(f"No videos in {root}")
    return videos


def stretches(tags: list[str]) -> list[tuple[str, int, int]]:
    """Runs of the same tag as (tag, first frame, last frame), counted from 1 as FiftyOne does."""
    edges = [0, *(i for i in range(1, len(tags)) if tags[i] != tags[i - 1]), len(tags)]
    return [(tags[a], a + 1, b) for a, b in zip(edges, edges[1:]) if b > a]


def add_clips(dataset: fo.Dataset, videos: list[Path]) -> None:
    """One sample per video, with what prepare.py knows about it: RGB and IR stretches, and the switches between them."""
    done = set(dataset.values("filepath"))
    names, samples = set(dataset.values("clip")) if len(dataset) else set(), []
    for video in (v for v in videos if str(v) not in done):
        capture = cv2.VideoCapture(str(video))
        width, height, count = (int(capture.get(p)) for p in (
            cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not (fps and count):
            raise ValueError(f"{video} cannot be read")
        about = video.with_suffix(".json")
        tags = (json.loads(about.read_text()) if about.exists() else {}).get("modality") or ["unsure"] * count
        parts = stretches(tags)
        around = round(1.5 * fps)
        switches = [fo.TemporalDetection(label=f"{a[0]} to {b[0]}", support=[max(1, b[1] - around), min(count, b[1] + around)])
                    for a, b in zip(parts, parts[1:])]
        name = video.stem if video.stem not in names else f"{video.stem}_{hashlib.sha1(str(video).encode()).hexdigest()[:6]}"
        names.add(name)
        samples.append(fo.Sample(
            filepath=str(video), clip=name, seconds=round(count / fps, 1), share_ir=round(tags.count("ir") / len(tags), 2),
            camera=fo.TemporalDetections(detections=[fo.TemporalDetection(label=t, support=[a, b]) for t, a, b in parts]),
            switches=fo.TemporalDetections(detections=switches), done=[],
            metadata=fo.VideoMetadata(size_bytes=video.stat().st_size, mime_type="video/mp4", frame_width=width,
                                      frame_height=height, frame_rate=fps, total_frame_count=count, duration=count / fps)))
        if not about.exists():
            print(f"{video.name}: no {about.name} from prepare.py, so RGB and IR are not known")
    if samples:
        dataset.add_samples(samples, progress=False)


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


def load_models(dataset: fo.Dataset, cfg: DictConfig) -> dict:
    """The models that some clip still needs. Boxes made with other weights or settings are dropped first."""
    classes = {original: mine for mine, originals in cfg.classes.items() for original in originals}
    runs, covers = dict(dataset.info.get("runs", {})), dict(dataset.info.get("covers", {}))
    fields, models = dataset.get_frame_field_schema() or {}, {}
    for name in [*cfg.models, *(set(runs) - set(cfg.models))]:
        run = None
        if name in cfg.models:
            weights, invert_ir, predict = model_settings(name, cfg)
            batch = predict.pop("batch")
            run = {"sha256": hashlib.sha256(Path(weights).read_bytes()).hexdigest(), "predict": predict, "classes": classes,
                   "invert_ir": invert_ir}
        if runs.get(name) != run:
            if name in fields:
                dataset.delete_frame_field(name)
            dataset.set_values("done", [[m for m in done if m != name] for done in dataset.values("done")])
            runs.pop(name, None)
        if run and any(name not in done for done in dataset.values("done")):
            yolo = YOLO(weights)
            covers[name] = sorted({classes[n.lower()] for n in yolo.names.values() if n.lower() in classes})
            if not covers[name]:
                raise ValueError(f"models.{name}: no class of {weights} is listed under classes: {list(yolo.names.values())}")
            models[name] = (yolo, invert_ir, batch, predict, classes)
            runs[name] = run
            if name not in (dataset.get_frame_field_schema() or {}):
                dataset.add_frame_field(name, fo.EmbeddedDocumentField, embedded_doc_type=fo.Detections)
    remember(dataset, runs=runs, covers={n: covers[n] for n in runs}, models=list(cfg.models))
    return models


def frames_folder(cfg: DictConfig, sample: fo.Sample) -> Path:
    return Path(cfg.out).resolve() / cfg.name / f"{sample.clip}_{cfg.frames_per_second:g}fps"


def run_clip(dataset: fo.Dataset, sample: fo.Sample, models: dict, cfg: DictConfig) -> None:
    """Read a clip once, in order: every missing model on every frame, and a JPEG about once per second."""
    models = {name: model for name, model in models.items() if name not in sample.done}
    folder = frames_folder(cfg, sample)
    ready = (folder / "done").exists()
    if not models and ready:
        return
    folder.mkdir(parents=True, exist_ok=True)
    step = max(1, round(sample.metadata.frame_rate / cfg.frames_per_second))
    infrared = np.zeros(sample.metadata.total_frame_count + 1, bool)
    for part in sample.camera.detections:
        infrared[part.support[0]:part.support[1] + 1] = part.label == "ir"
    capture, number, found = cv2.VideoCapture(sample.filepath), 0, {name: [] for name in models}
    size, batch = max([m[2] for m in models.values()], default=16), []
    while True:
        ok, frame = capture.read()
        if ok:
            number += 1
            batch.append((number, frame))
            if not ready and (number - 1) % step == 0:
                cv2.imwrite(str(folder / f"{number:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if batch and (len(batch) == size or not ok):
            for name, (yolo, invert_ir, at_once, predict, classes) in models.items():
                images = [255 - f if invert_ir and n < len(infrared) and infrared[n] else f for n, f in batch]
                for i in range(0, len(images), at_once):
                    found[name] += [to_detections(r, classes) for r in yolo.predict(images[i:i + at_once], verbose=False, **predict)]
            batch = []
        if not ok:
            break
    capture.release()
    if not number:
        raise ValueError(f"{sample.filepath} has no readable frames")
    (folder / "done").touch()
    if models:
        sample.metadata.total_frame_count = number
        sample.save()
        view = dataset.select(sample.id)
        view.ensure_frames()
        for name in models:
            view.set_values(f"frames.{name}", [found[name]])
        sample.done = [*sample.done, *models]
        sample.save()


def disagreement(boxes: dict[str, list], covers: dict[str, list[str]], iou: float) -> list[float]:
    """Per frame, how many boxes only one of two models has, averaged over the pairs of models."""
    pairs = [(a, b, set(covers[a]) & set(covers[b])) for a, b in combinations(boxes, 2)]
    pairs = [p for p in pairs if p[2]]                  # a class one of them never learned is not a disagreement
    result = []
    for frame in zip(*boxes.values()):
        frame, alone = dict(zip(boxes, frame)), 0
        for a, b, both in pairs:
            first, second = ([d for d in frame[m] if d[0] in both] for m in (a, b))
            same = same_object(first, second, iou)
            alone += (~same.any(1)).sum() + (~same.any(0)).sum()
        result.append(float(alone) / max(1, len(pairs)))
    return result


def boxes_shown(sample_view: fo.DatasetView, names: list[str], confidence: float) -> dict[str, list]:
    """{model: per frame [(label, [x, y, w, h]), ...]} for one clip, only boxes at least this sure."""
    result = {}
    for name in names:
        labels, places, sure = (sample_view.values(f"frames.{name}.detections.{part}")[0]
                                for part in ("label", "bounding_box", "confidence"))
        result[name] = [[(a, b) for a, b, c in zip(*(x or [] for x in frame)) if c >= confidence]
                        for frame in zip(labels, places, sure)]
    return result


def cut_pieces(sample: fo.Sample, seconds: float) -> list[dict]:
    """Qwen's segments if qwen.py described this clip, otherwise equal pieces."""
    path, length = Path(sample.filepath).with_suffix(".qwen.json"), sample.metadata.total_frame_count / sample.metadata.frame_rate
    if path.exists():
        return [{"start": s["start"], "end": s["end"], "caption": s.get("caption"), "row": i,
                 **{k: v for k, v in s.get("tags", {}).items() if k != "modality"}}
                for i, s in enumerate(json.loads(path.read_text())["segments"])]
    edges = np.linspace(0, length, max(1, round(length / seconds)) + 1)
    return [{"start": float(a), "end": float(b)} for a, b in zip(edges, edges[1:])]


def add_pieces(dataset: fo.Dataset, sample: fo.Sample, cfg: DictConfig) -> None:
    """Cut a clip into pieces and count on each what you may want to sort by. Skipped if nothing it depends on changed."""
    names, described = list(cfg.models), Path(sample.filepath).with_suffix(".qwen.json")
    made_from = json.dumps([{n: dataset.info["runs"][n]["sha256"] for n in names}, cfg.start_conf, cfg.match_iou, cfg.piece_seconds,
                            described.stat().st_mtime if described.exists() else None])
    if sample.has_field("made_from") and sample.made_from == made_from:
        return
    boxes = boxes_shown(dataset.select(sample.id), names, cfg.start_conf)
    apart = np.array(disagreement(boxes, dataset.info["covers"], cfg.match_iou))
    count = {name: np.array([len(frame) for frame in frames]) for name, frames in boxes.items()}
    fps, total, pieces = sample.metadata.frame_rate, sample.metadata.total_frame_count, []
    for number, piece in enumerate(cut_pieces(sample, cfg.piece_seconds), 1):
        first = min(total, round(piece["start"] * fps) + 1)
        last = min(total, max(first, round(piece["end"] * fps)))
        part = slice(first - 1, last)
        cameras = sorted({c.label for c in sample.camera.detections if c.support[0] <= last and c.support[1] >= first})
        about = {k: v for k, v in piece.items() if k not in ("start", "end", "label", "support", "id", "tags", "confidence") and v is not None}
        counts = {f"by_{name}": round(float(c[part].mean()), 1) for name, c in count.items()}
        pieces.append(fo.TemporalDetection(label="+".join(cameras), support=[first, last], **{      # Qwen's tags never replace ours
            **about, **counts, "number": number, "objects": round(float(np.mean(list(counts.values()))), 1),
            "disagree": round(float(apart[part].mean()), 1)}))
    sample["pieces"] = fo.TemporalDetections(detections=pieces)
    sample["objects"] = round(float(np.mean([c.mean() for c in count.values()])), 1)
    sample["disagree"] = round(float(apart.mean()), 1)
    if described.exists():
        sample["summary"] = json.loads(described.read_text()).get("summary")
    dataset.select(sample.id).set_values("frames.disagree", [apart.tolist()])
    sample["made_from"] = made_from
    sample.save()


def add_frames(dataset: fo.Dataset, cfg: DictConfig) -> fo.Dataset:
    """The single frames with the same boxes, grouped by clip."""
    single = fo.load_dataset(f"{cfg.name}_frames", create_if_necessary=True)
    single.persistent = True
    made = {} if not len(single) else dict(zip(single.values("clip"), single.values("made_from")))
    for sample in dataset:
        state = f"{sample.made_from} {cfg.frames_per_second}"
        if made.get(sample.clip) == state:
            continue
        if sample.clip in made:
            single.delete_samples(single.match(F("clip") == sample.clip))
        kind = {n: c.label for c in sample.camera.detections for n in range(c.support[0], c.support[1] + 1)}
        samples = []
        for path in sorted(frames_folder(cfg, sample).glob("*.jpg")):
            number = int(path.stem)
            frame = sample.frames[number]
            samples.append(fo.Sample(
                filepath=str(path), clip=sample.clip, frame=number, seconds=round((number - 1) / sample.metadata.frame_rate, 1),
                camera=kind.get(number, "unsure"), disagree=frame.disagree, made_from=state,
                metadata=fo.ImageMetadata(width=sample.metadata.frame_width, height=sample.metadata.frame_height),
                **{name: frame[name].copy() for name in cfg.models}))
        single.add_samples(samples, progress=False)
    single.app_config.dynamic_groups_target_frame_rate = max(1, round(cfg.frames_per_second * 4))      # played 4 times as fast
    single.create_index([("clip", 1), ("frame", 1)])        # lets the App play a clip's frames in order
    remember(single, kind="frames", models=list(cfg.models), start_conf=cfg.start_conf)
    return single


def embed(single: fo.Dataset, cfg: DictConfig) -> None:
    """PE-Core on whole frames and on crops around the boxes: a map and a similarity/text search for each."""
    if not cfg.pe:
        return
    state = json.dumps([sorted(set(single.values("made_from"))), str(cfg.pe), cfg.crop_margin])
    if single.info.get("embedded") == state:
        return
    # Given by name, not as a loaded model, so that the App can load it again for text search
    model = {"model": "open-clip-torch", "batch_size": cfg.pe_batch, "model_kwargs": {
        "clip_model": f"local-dir:{Path(cfg.pe).resolve()}", "pretrained": "", "text_prompt": ""}}
    for field in [None, *cfg.models]:
        view = single.filter_labels(field, F("confidence") >= cfg.start_conf) if field else single
        key = field or "frames"
        for old in (f"{key}_search", f"{key}_map"):
            if single.has_brain_run(old):
                single.delete_brain_run(old)
        if field and not view.count(f"{field}.detections"):
            continue
        crops = {"patches_field": field, "alpha": cfg.crop_margin, "force_square": True} if field else {}
        index = fob.compute_similarity(view, brain_key=f"{key}_search", backend="sklearn", **crops, **model)
        if index.total_index_size > 3:       # UMAP cannot place fewer
            fob.compute_visualization(view, patches_field=field, similarity_index=index, brain_key=f"{key}_map",
                                      method="umap", seed=0, verbose=False)
    remember(single, embedded=state)


def arrange(dataset: fo.Dataset, single: fo.Dataset, cfg: DictConfig) -> None:
    """Saved views, sidebar and colors of both datasets."""
    names = list(cfg.models)
    sure = dict.fromkeys(names, cfg.start_conf)
    save_views(dataset, {
        "1 clips": (clip_view(dataset, sure), "Every clip as one video"),
        "2 pieces where models disagree": (clip_view(dataset, sure, "pieces", first="disagree"),
                                           "Pieces of clips, most boxes that only one model has first: a good list to label next"),
        "3 busiest pieces": (clip_view(dataset, sure, "pieces", first="objects"), "Pieces with the most boxes first"),
        "4 only infrared": (clip_view(dataset, sure, "camera", "ir"), "Each infrared stretch as one video"),
        "5 only color": (clip_view(dataset, sure, "camera", "rgb"), "Each color stretch as one video"),
        "6 camera switches": (clip_view(dataset, sure, "switches"), "The 3 seconds around each change between color and infrared")})
    colors = color_per_model(names)
    tidy(dataset, {"models": [f"frames.{n}" for n in names], "clip": ["clip", "seconds", "share_ir", "objects", "disagree", "summary"],
                   "on the timeline": ["camera", "pieces", "switches"]},
         shown=[*(f"frames.{n}" for n in names), "clip", "camera"], colors={f"frames.{n}": c for n, c in colors.items()})
    save_views(single, {
        "1 frames by clip": (frame_view(single, sure, "clips"), "One tile per clip; open it to go through its frames"),
        "2 random frames": (frame_view(single, sure, "random"), "So that you do not only see the striking ones"),
        "3 models disagree": (frame_view(single, sure, "disagree"), "Frames with the most boxes that only one model has")})
    tidy(single, {"models": names, "frame": ["camera", "clip", "seconds", "disagree"]}, shown=[*names, "camera"], colors=colors)


@hydra.main(version_base="1.3", config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    videos = find_videos(cfg)
    for name in cfg.models:
        model_settings(name, cfg)       # a missing file should stop here, not after an hour
    dataset = fo.load_dataset(cfg.name) if fo.dataset_exists(cfg.name) else fo.Dataset(cfg.name, persistent=True)
    if len(dataset) and dataset.info.get("kind") != "clips":
        raise SystemExit(f"Dataset {cfg.name} was made by the earlier explorer. It is left as it is; choose another name=")
    dataset.media_type = "video"
    remember(dataset, kind="clips", start_conf=cfg.start_conf)

    add_clips(dataset, videos)
    models = load_models(dataset, cfg)
    for i, sample in enumerate(dataset, 1):
        print(f"[{i}/{len(dataset)}] {sample.clip}", flush=True)
        run_clip(dataset, sample, models, cfg)
        add_pieces(dataset, sample, cfg)
    single = add_frames(dataset, cfg)
    embed(single, cfg)
    arrange(dataset, single, cfg)
    print(f"Ready: python app.py, then open http://localhost:5151/datasets/{cfg.name}")


if __name__ == "__main__":
    main()

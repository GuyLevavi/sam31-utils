"""Import a pipeline run (``pipeline/sam31_video.py`` output) into a labeler video as pseudo-labels.

A run directory holds ``frames.jsonl`` (or ``frames.clean.jsonl`` after ``clean_frames.py``): one line per frame with
``f`` (global frame index), ``ids``, ``cls``, ``p`` (scores), ``box`` (normalized xywh), optional ``rle`` (COCO RLE at
video resolution), ``suspect``, ``shot`` and ``mod``. Each run object becomes a labeler object whose category is its
class name; every frame becomes an annotation with ``source="sam31_pseudo"`` that annotators review and fix like any
propagated mask. Existing objects are never touched: imported objects get fresh ids after the current maximum.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from app.services.annotation_store import AnnotationStore
from app.utils.mask import area_from_mask, bbox_from_mask, polygons_from_mask, save_mask_png
from app.utils.paths import mask_path, project_dir, rel_to_project
from app.utils.rle import decode_rle

SOURCE = "sam31_pseudo"


@dataclass
class ImportOptions:
    classes: list[str] | None = None     # keep only these class names (None = all)
    min_score: float = 0.0               # drop detections below this score
    skip_suspect: bool = True            # drop boxes the jump guard flagged
    stride: int = 1                      # import every n-th frame (pseudo frames in between are skipped)
    frame_offset: int = 0                # labeler frame = run frame - frame_offset (labeler video is a clip)
    start_frame: int | None = None       # run frame range, inclusive
    end_frame: int | None = None
    modalities: list[str] | None = None  # keep only these shot modalities (rgb / ir / ir_palette)


@dataclass
class ImportResult:
    frames: int = 0
    annotations: int = 0
    objects: dict[str, dict[str, Any]] = field(default_factory=dict)   # run id -> {object_id, category, frames}
    skipped: dict[str, int] = field(default_factory=lambda: {"score": 0, "suspect": 0, "class": 0, "modality": 0,
                                                             "out_of_range": 0, "empty_mask": 0})
    frames_file: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"frames": self.frames, "annotations": self.annotations, "objects": self.objects,
                "skipped": self.skipped, "frames_file": self.frames_file}


def find_frames_file(run: Path) -> Path:
    """A run dir (prefers frames.clean.jsonl) or a .jsonl file."""
    run = Path(run)
    if run.is_file():
        return run
    for name in ("frames.clean.jsonl", "frames.jsonl"):
        if (run / name).is_file():
            return run / name
    raise FileNotFoundError(f"No frames.jsonl or frames.clean.jsonl in {run}")


def _video_meta(projects_dir: Path, project_id: str, video_id: str | None) -> tuple[str | None, int, int, int]:
    project = json.loads((project_dir(projects_dir, project_id) / "project.json").read_text(encoding="utf-8"))
    videos = project.get("videos") or []
    if video_id is None:
        video_id = project.get("active_video_id") or (videos[0].get("video_id") if videos else None)
    video = next((v for v in videos if v.get("video_id") == video_id), None) if video_id else project
    if video is None:
        raise KeyError(f"video {video_id} not in project {project_id}")
    return video_id, int(video.get("width") or 0), int(video.get("height") or 0), int(video.get("frame_count") or 0)


def _mask_for(rec: dict, i: int, width: int, height: int) -> np.ndarray:
    rles = rec.get("rle")
    if rles and i < len(rles) and rles[i]:
        mask = decode_rle(rles[i])
        if mask.shape != (height, width) and width and height:
            mask = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
        return mask
    # no RLE (run made without pycocotools): fall back to a filled box
    x, y, w, h = rec["box"][i]
    mask = np.zeros((height, width), dtype=bool)
    x1, y1 = int(round(x * width)), int(round(y * height))
    x2, y2 = int(round((x + w) * width)), int(round((y + h) * height))
    mask[max(0, y1):min(height, y2), max(0, x1):min(width, x2)] = True
    return mask


def import_run(projects_dir: Path, store: AnnotationStore, project_id: str, run: Path,
               video_id: str | None = None, options: ImportOptions | None = None,
               progress: Callable[[int, int], None] | None = None) -> ImportResult:
    opts = options or ImportOptions()
    frames_file = find_frames_file(run)
    video_id, width, height, frame_count = _video_meta(projects_dir, project_id, video_id)
    if not width or not height:
        raise ValueError("The labeler video has no size yet (still importing?)")
    root = project_dir(projects_dir, project_id)
    classes = set(opts.classes) if opts.classes else None
    modalities = set(opts.modalities) if opts.modalities else None
    stride = max(1, int(opts.stride))

    base = max((int(k) for k in store.object_records(project_id, video_id)), default=0)
    result = ImportResult(frames_file=str(frames_file))
    id_map: dict[str, int] = {}

    lines = frames_file.read_text(encoding="utf-8").splitlines()
    for n, line in enumerate(lines):
        if progress and n % 50 == 0:
            progress(n, len(lines))
        if not line.strip():
            continue
        rec = json.loads(line)
        f = int(rec["f"])
        if (opts.start_frame is not None and f < opts.start_frame) or (opts.end_frame is not None and f > opts.end_frame):
            continue
        if f % stride:
            continue
        frame = f - opts.frame_offset
        if frame < 0 or (frame_count and frame >= frame_count):
            result.skipped["out_of_range"] += len(rec.get("ids", []))
            continue
        if modalities is not None and rec.get("mod") is not None and rec["mod"] not in modalities:
            result.skipped["modality"] += len(rec.get("ids", []))
            continue
        ids, names = rec.get("ids", []), rec.get("cls") or []
        scores, suspect = rec.get("p") or [], rec.get("suspect") or []
        annotations = []
        for i, rid in enumerate(ids):
            name = names[i] if isinstance(names, list) and i < len(names) else (names or "object")
            score = float(scores[i]) if i < len(scores) else 1.0
            if classes is not None and name not in classes:
                result.skipped["class"] += 1
                continue
            if score < opts.min_score:
                result.skipped["score"] += 1
                continue
            if opts.skip_suspect and i < len(suspect) and suspect[i]:
                result.skipped["suspect"] += 1
                continue
            mask = _mask_for(rec, i, width, height)
            if not mask.any():
                result.skipped["empty_mask"] += 1
                continue
            key = f"{name}:{rid}"
            if key not in id_map:
                id_map[key] = base + len(id_map) + 1
                store.ensure_object(project_id, id_map[key], name, frame, video_id)
                result.objects[key] = {"object_id": id_map[key], "category": name, "frames": 0}
            oid = id_map[key]
            path = mask_path(projects_dir, project_id, oid, frame, video_id)
            save_mask_png(mask, path)
            annotations.append({
                "object_id": oid, "track_id": oid, "frame_index": frame,
                "mask_path": rel_to_project(path, root), "polygons": polygons_from_mask(mask),
                "bbox": bbox_from_mask(mask), "area": area_from_mask(mask), "score": round(score, 4),
                "source": SOURCE, "is_keyframe": False,
                **({"shot": rec["shot"], "mod": rec["mod"]} if "shot" in rec else {}),
            })
            result.objects[key]["frames"] += 1
        if annotations:
            store.save_frame_objects(project_id, frame, annotations, is_keyframe=False, video_id=video_id)
            result.frames += 1
            result.annotations += len(annotations)
    store.add_prompt(project_id, {"type": "pseudo_import", "source": SOURCE, "frames_file": str(frames_file),
                                  "options": opts.__dict__, "objects": len(id_map)}, video_id)
    if progress:
        progress(len(lines), len(lines))
    return result

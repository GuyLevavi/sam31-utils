"""gt_io.py - load human ground truth (and pipeline runs) into one flat box format.

Box records are dicts: video (stem used to match runs), frame, cls, box [x1, y1, x2, y2] in pixels, plus
score/track/suspect/mod for predictions. Sources:

  * labeler export: coco_video.json, coco_all_videos.json, or the export .zip that holds one of them
    (Export -> "COCO video JSON" / "All videos zip"). Annotations carry category (older exports do not:
    pass default_cls) and bbox [x1, y1, x2, y2] in pixels.
  * CSV with a header: video,frame,cls,x1,y1,x2,y2  (video = file path or stem; extra columns ignored).
    Use this for colleagues' labels converted from their own format.
  * pipeline run dirs (sam31_video.py output): frames.clean.jsonl if present, else frames.jsonl.

Which frames were labeled matters for evaluation: `labeled_frames()` returns the frames present in the GT, and
evaluation only scores predictions on those frames. A frame that was looked at and holds no object only counts
if it is listed: in the CSV as a row with an empty cls, in the labeler as any annotated frame.
"""
import csv
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path


def stem(video):
    return Path(str(video)).stem if video else "video"


# ---------------------------------------------------------------- ground truth
def _coco_records(doc, default_cls):
    videos = {v.get("id"): v for v in doc.get("videos", [])}
    out, meta = [], {}
    for v in videos.values():
        key = stem(v.get("file_name") or v.get("name") or v.get("id"))
        meta[key] = dict(path=v.get("file_name"), width=v.get("width"), height=v.get("height"),
                         fps=v.get("fps"), frame_count=v.get("frame_count"))
    for a in doc.get("annotations", []):
        v = videos.get(a.get("video_id"), {})
        key = stem(v.get("file_name") or v.get("name") or a.get("video_id"))
        x1, y1, x2, y2 = a["bbox"]
        if a.get("bbox_format", "xyxy") == "xywh":
            x2, y2 = x1 + x2, y1 + y2
        out.append(dict(video=key, frame=int(a["frame_index"]), cls=a.get("category") or default_cls,
                        box=[float(x1), float(y1), float(x2), float(y2)], track=a.get("track_id"),
                        source=a.get("source")))
    return out, meta


def load_gt(path, default_cls="object"):
    """-> (records, meta{video: dict(path, width, height, fps, frame_count)}, labeled{video: set(frames)})."""
    path = Path(path)
    meta, recs, labeled = {}, [], defaultdict(set)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.endswith(("coco_all_videos.json", "coco_video.json"))]
            pick = next((n for n in names if n.endswith("coco_all_videos.json")), names[0] if names else None)
            if pick is None:
                raise ValueError(f"{path}: no coco_video.json / coco_all_videos.json inside")
            recs, meta = _coco_records(json.loads(z.read(pick)), default_cls)
    elif path.suffix == ".json":
        recs, meta = _coco_records(json.loads(path.read_text()), default_cls)
    elif path.suffix in (".csv", ".tsv"):
        text = path.read_text()
        dialect = "excel-tab" if path.suffix == ".tsv" else "excel"
        for row in csv.DictReader(io.StringIO(text), dialect=dialect):
            key = stem(row["video"])
            meta.setdefault(key, dict(path=row["video"] if "/" in row["video"] else None))
            labeled[key].add(int(row["frame"]))
            if not (row.get("cls") or "").strip():
                continue                                   # a labeled frame with no objects
            recs.append(dict(video=key, frame=int(row["frame"]), cls=row["cls"].strip(),
                             box=[float(row[k]) for k in ("x1", "y1", "x2", "y2")]))
    else:
        raise ValueError(f"{path}: expected .json, .zip, .csv or .tsv")
    for r in recs:
        labeled[r["video"]].add(r["frame"])
    return recs, meta, labeled


# ---------------------------------------------------------------- pipeline runs
def run_frames_file(run):
    run = Path(run)
    for name in ("frames.clean.jsonl", "frames.jsonl"):
        if (run / name).exists():
            return run / name
    raise FileNotFoundError(f"{run}: no frames.jsonl")


def run_video(run):
    rj = Path(run) / "run.json"
    if rj.exists():
        return json.loads(rj.read_text()).get("args", {}).get("video")
    return None


def load_run(run, size=None, rename=None):
    """-> (records, modality{frame: mod}). Boxes are converted from normalized xywh to pixel xyxy.

    size=(width, height) overrides; otherwise it comes from the RLE size, then from ffprobe on run.json's video.
    """
    rename = rename or {}
    video = run_video(run)
    key = stem(video) if video else Path(run).name
    lines = [json.loads(ln) for ln in open(run_frames_file(run)) if ln.strip()]
    if size is None:
        rle = next((r["rle"][0] for r in lines if r.get("rle") and r["rle"][0]), None)
        if rle:
            size = (rle["size"][1], rle["size"][0])
        elif video and Path(video).exists():
            import vidio
            p = vidio.probe(video)
            size = (p["width"], p["height"])
        else:
            raise ValueError(f"{run}: cannot tell the frame size; pass --size WxH")
    W, H = size
    recs, mods = [], {}
    for r in lines:
        f = int(r["f"])
        if r.get("mod") is not None:
            mods[f] = r["mod"]
        cls = r.get("cls")
        cls = cls if isinstance(cls, list) else [cls] * len(r["ids"])
        sus = r.get("suspect") or [False] * len(r["ids"])
        for c, g, sc, (x, y, w, h), bad in zip(cls, r["ids"], r["p"], r["box"], sus):
            recs.append(dict(video=key, frame=f, cls=rename.get(c, c), score=float(sc), track=(c, g),
                             suspect=bool(bad), mod=r.get("mod"),
                             box=[x * W, y * H, (x + w) * W, (y + h) * H]))
    return recs, mods

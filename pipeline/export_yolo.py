#!/usr/bin/env python3
"""
export_yolo.py - turn sam31_video.py runs into a YOLO detection dataset.

Filters that matter for pseudo-labels:
  --thresh          per-class score threshold for a box to become a label
  --uncertain-lo    frames holding an object scored in [lo, thresh) are SKIPPED, so an
                    uncertain real object never becomes a background negative
  --min-track-len   drop short (flickering) tracks
  --skip-suspect    drop boxes flagged by clean_frames.py's jump guard
  --modality        keep only rgb / ir / ir_palette frames (needs <video>.shots.json)
  shot ignore zones around colour<->IR switches are always skipped when shots exist
Split is by VIDEO (never by frame): --val-videos globs, else a stable hash of the name.

  python export_yolo.py --runs runs/* --out ds/ --classes person,car --stride 15 \
      --thresh person=0.5,car=0.6 --uncertain-lo 0.25 --min-track-len 10 --skip-suspect
  yolo detect train data=ds/data.yaml model=yolo11m.pt imgsz=1280
"""
import argparse
import fnmatch
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vidio  # noqa: E402


def parse_kv(s, cast=float):
    out = {}
    for part in filter(None, (s or "").split(",")):
        k, v = part.split("=" if "=" in part else ":")
        out[k.strip()] = cast(v.strip())
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="sam31_video.py output dirs")
    p.add_argument("--out", required=True)
    p.add_argument("--classes", required=True, help="ordered class names, e.g. person,car")
    p.add_argument("--map", default="", help="rename prompt->class, e.g. 'white van:car,pedestrian:person'")
    p.add_argument("--thresh", default="", help="per-class score threshold, e.g. person=0.5,car=0.6")
    p.add_argument("--min-score", type=float, default=0.5, help="threshold for classes not in --thresh")
    p.add_argument("--uncertain-lo", type=float, default=0.25)
    p.add_argument("--min-track-len", type=int, default=10)
    p.add_argument("--min-box-px", type=int, default=4, help="drop boxes thinner than this")
    p.add_argument("--skip-suspect", action="store_true")
    p.add_argument("--stride", type=int, default=15, help="use every Nth frame")
    p.add_argument("--neg-frac", type=float, default=0.05, help="fraction of empty frames to keep")
    p.add_argument("--modality", choices=["rgb", "ir", "ir_palette"])
    p.add_argument("--val-videos", default="", help="comma globs of video names that go to val")
    p.add_argument("--val-frac", type=float, default=0.2, help="hash split when --val-videos unset")
    p.add_argument("--jpg-quality", type=int, default=92)
    a = p.parse_args()
    import cv2

    names = [c.strip() for c in a.classes.split(",")]
    cid = {n: i for i, n in enumerate(names)}
    rename = parse_kv(a.map, str)
    thr = parse_kv(a.thresh)
    val_globs = [g for g in a.val_videos.split(",") if g]
    out = Path(a.out)
    for sp in ("train", "val"):
        (out / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    stats = Counter()

    for run in map(Path, a.runs):
        ff = run / "frames.clean.jsonl"
        ff = ff if ff.exists() else run / "frames.jsonl"
        video = json.loads((run / "run.json").read_text())["args"]["video"]
        stem = Path(video).stem
        split = ("val" if any(fnmatch.fnmatch(stem, g) for g in val_globs) else "train") if val_globs else \
            ("val" if int(hashlib.md5(stem.encode()).hexdigest(), 16) % 1000 < a.val_frac * 1000 else "train")
        shots = vidio.load_shots(video)
        ignore = [r for s in (shots or {}).get("shots", []) for r in s["ignore"]]
        recs = [json.loads(line) for line in open(ff)]
        track_len = Counter()
        for r in recs:
            cls = r.get("cls")
            for c, g in zip(cls if isinstance(cls, list) else [cls] * len(r["ids"]), r["ids"]):
                track_len[(c, g)] += 1
        jobs = {}                                       # frame -> label lines
        for r in recs:
            f = r["f"]
            if f % a.stride or any(lo <= f < hi for lo, hi in ignore):
                continue
            if a.modality and vidio.modality_at(shots, f) != a.modality:
                continue
            cls = r.get("cls")
            cls = cls if isinstance(cls, list) else [cls] * len(r["ids"])
            sus = r.get("suspect") or [False] * len(r["ids"])
            lines, uncertain = [], False
            for c, g, sc, (x, y, w, h), bad in zip(cls, r["ids"], r["p"], r["box"], sus):
                name = rename.get(c, c)
                if name not in cid:
                    continue
                t = thr.get(name, a.min_score)
                if sc < t:
                    uncertain |= sc >= a.uncertain_lo
                    continue
                if track_len[(c, g)] < a.min_track_len or (a.skip_suspect and bad):
                    stats["dropped_track_or_suspect"] += 1
                    continue
                lines.append(f"{cid[name]} {x + w / 2:.6f} {y + h / 2:.6f} {w:.6f} {h:.6f}")
                stats[f"box_{name}"] += 1
            if uncertain:
                stats["skipped_uncertain_frames"] += 1
                continue
            if not lines and rng.random() > a.neg_frac:
                continue
            jobs[f] = lines
        frames_sorted = sorted(jobs)
        for i in range(0, len(frames_sorted), 200):     # bounded memory
            chunk = frames_sorted[i:i + 200]
            imgs = vidio.read_frames_at(video, chunk)
            for f in chunk:
                if f not in imgs:
                    continue
                img = imgs[f]
                H, W = img.shape[:2]
                keep = [ln for ln in jobs[f]
                        if float(ln.split()[3]) * W >= a.min_box_px and float(ln.split()[4]) * H >= a.min_box_px]
                name = f"{stem}_f{f:07d}"
                cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, a.jpg_quality])
                (out / "labels" / split / f"{name}.txt").write_text("\n".join(keep) + ("\n" if keep else ""))
                stats[f"images_{split}"] += 1
                stats["negatives"] += not keep
        print(f"{run}: {len(jobs)} frames -> {split}")

    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    print("summary:", dict(sorted(stats.items())))
    if not stats.get("images_val"):
        print("!! val split is empty: pass --val-videos or more runs")


if __name__ == "__main__":
    main()

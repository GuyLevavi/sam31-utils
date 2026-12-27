#!/usr/bin/env python3
"""
clean_frames.py - post-process an existing sam31_video.py run (frames.jsonl).

Decodes each RLE mask, removes stray blobs, recomputes the box from the cleaned mask,
flags sudden box jumps per track, and writes frames.clean.jsonl next to the input.

    python clean_frames.py runs/try1/frames.jsonl --min-frac 0.05
    python clean_frames.py runs/try1/frames.jsonl --min-frac 0.01 --fill-holes 64 --area-ratio 3

Output record = input record with "box" replaced, "rle" replaced, plus
"suspect": [bool per object] and "box_raw": original boxes.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mask_clean import BoxJumpGuard, box_xywh_norm, clean_mask  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("frames", help="frames.jsonl from sam31_video.py")
    p.add_argument("--out", help="default: <input dir>/frames.clean.jsonl")
    p.add_argument("--min-frac", type=float, default=0.05, help="drop blobs < frac * largest blob")
    p.add_argument("--min-px", type=int, default=0, help="also drop blobs smaller than this")
    p.add_argument("--fill-holes", type=int, default=0, help="fill enclosed holes < N px")
    p.add_argument("--area-ratio", type=float, default=4.0, help="jump guard: area change factor")
    p.add_argument("--center-jump", type=float, default=1.5, help="jump guard: center shift / sqrt(area)")
    a = p.parse_args()

    from pycocotools import mask as mu

    src = Path(a.frames)
    out = Path(a.out) if a.out else src.with_name("frames.clean.jsonl")
    guards = {}                      # one guard per class space (ids are per class in sessions mode)
    n_rec = n_obj = n_changed = n_suspect = 0
    with open(src) as fi, open(out, "w") as fo:
        for line in fi:
            r = json.loads(line)
            n_rec += 1
            if not r.get("rle"):
                r["suspect"] = []
                fo.write(json.dumps(r) + "\n")
                continue
            boxes, rles = [], []
            for rle, b0 in zip(r["rle"], r["box"]):
                m = mu.decode({"size": rle["size"], "counts": rle["counts"].encode()}).astype(bool)
                cm = clean_mask(m, a.min_frac, a.min_px, a.fill_holes)
                b = box_xywh_norm(cm)
                if np.abs(np.array(b) - np.array(b0)).max() > 1e-3:
                    n_changed += 1
                enc = mu.encode(np.asfortranarray(cm.astype(np.uint8)))
                rles.append({"size": enc["size"], "counts": enc["counts"].decode()})
                boxes.append([round(float(v), 5) for v in b])
                n_obj += 1
            cls = r.get("cls")
            key_cls = cls if isinstance(cls, str) else None
            g = guards.setdefault(key_cls, BoxJumpGuard(area_ratio=a.area_ratio, center_jump=a.center_jump))
            keys = [(c if isinstance(cls, list) else key_cls, i) for c, i in
                    zip(cls if isinstance(cls, list) else [cls] * len(r["ids"]), r["ids"])]
            flags = g.update(keys, boxes)
            n_suspect += sum(flags)
            r.update(box_raw=r["box"], box=boxes, rle=rles, suspect=flags)
            fo.write(json.dumps(r) + "\n")
    print(f"{n_rec} frames, {n_obj} objects: {n_changed} boxes changed by cleanup, "
          f"{n_suspect} flagged as jumps -> {out}")


if __name__ == "__main__":
    main()

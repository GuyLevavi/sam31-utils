"""Tiny stand-in for a labeler export: python make_testdata.py OUT [train clips] [frames per clip]"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

out, clips, frames = Path(sys.argv[1]), int((sys.argv[2:] or [4])[0]), int((sys.argv[3:] or [6])[0])
rng = np.random.default_rng(0)
for split, count in (("train", clips), ("val", 2)):
    for kind in ("images", "labels"):
        (out / kind / split).mkdir(parents=True, exist_ok=True)
    for clip in range(count):
        for frame in range(0, frames * 5, 5):
            image = rng.integers(60, 90, (200, 300, 3), np.uint8)
            lines = []
            for cls, (w, h) in enumerate([(10, 20), (50, 25)]):
                x, y = int(rng.integers(0, 300 - w)), int(rng.integers(0, 200 - h))
                cv2.rectangle(image, (x, y), (x + w, y + h), (255, 255 * cls, 0), -1)
                lines.append(f"{cls} {(x + w / 2) / 300:.6f} {(y + h / 2) / 200:.6f} {w / 300:.6f} {h / 200:.6f}\n")
            name = f"{split}{clip}_ab12cd_f{frame:06d}"
            cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), image)
            (out / "labels" / split / f"{name}.txt").write_text("".join(lines))
for name, val in (("data", "images/val"), ("data_rgb", "val_rgb.txt"), ("data_ir", "val_ir.txt")):
    (out / f"{name}.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: {val}\nnames:\n  0: person\n  1: car\n")
rows = [(p.relative_to(out).as_posix(), p.parent.name, p.stem.rsplit("_f", 1)[0], int(p.stem.rsplit("_f", 1)[1]),
         "rgb" if p.stem[len(p.parent.name)] in "02" else "ir") for p in sorted((out / "images").rglob("*.jpg"))]
with (out / "frames.csv").open("w", newline="") as file:
    csv.writer(file).writerows([("image", "split", "clip", "frame", "modality"), *rows])
for tag, clip in (("rgb", "val0"), ("ir", "val1")):
    images = sorted((out / "images/val").glob(f"{clip}_*.jpg"))
    (out / f"val_{tag}.txt").write_text("".join(f"./images/val/{image.name}\n" for image in images))

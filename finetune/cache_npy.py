"""Decode a dataset's images once, so that training loads them faster: python cache_npy.py <dataset>/images

Ultralytics uses the .npy files next to the images by itself. They take about 12 times the space of the images.
Delete them with: find <dataset>/images -name '*.npy' -delete
"""
import sys
from pathlib import Path

import cv2
import numpy as np

if len(sys.argv) < 2:
    sys.exit(__doc__)
for jpg in Path(sys.argv[1]).rglob("*.jpg"):
    npy = jpg.with_suffix(".npy")
    if not npy.exists() or npy.stat().st_mtime < jpg.stat().st_mtime:
        np.save(npy, cv2.imread(str(jpg)))

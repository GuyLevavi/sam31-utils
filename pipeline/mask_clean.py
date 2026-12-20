"""
mask_clean.py - denoise SAM 3.1 masks and recompute boxes.

Why: SAM 3.1 boxes are computed from the binary masks (masks_to_boxes). A few stray
pixels far from the object stretch the box across the frame, while the overlay still
looks fine. The 3.1 builder sets sprinkle_removal_area=0 and only applies it to click
prompts, never during propagation, so the cleanup is done here.

    from mask_clean import clean_outputs, BoxJumpGuard
    o = clean_outputs(o, min_frac=0.05)            # per frame, right after propagation
    guard = BoxJumpGuard();  flags = guard.update(ids, o["out_boxes_xywh"])
"""
from collections import defaultdict, deque

import cv2
import numpy as np


def clean_mask(mask, min_frac=0.05, min_px=0, fill_holes_px=0):
    """Keep connected components with area >= max(min_frac * largest, min_px).

    min_frac=0.05 suits one compact object; use ~0.01 when an object can be split by an
    occluder (person behind a pole). fill_holes_px > 0 also fills enclosed holes smaller
    than that many pixels.
    """
    m = np.ascontiguousarray(mask, dtype=np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return m.astype(bool)
    areas = st[1:, cv2.CC_STAT_AREA]
    thr = max(float(areas.max()) * min_frac, float(min_px))
    keep = 1 + np.flatnonzero(areas >= thr)
    out = np.isin(lab, keep) if len(keep) < n - 1 else m.astype(bool)
    if fill_holes_px > 0:
        inv = (~out).astype(np.uint8)
        hn, hlab, hst, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
        H, W = out.shape
        for i in range(1, hn):
            x, y, w, h, a = hst[i]
            touches = x == 0 or y == 0 or x + w == W or y + h == H
            if not touches and a < fill_holes_px:
                out[hlab == i] = True
    return out


def box_xywh_norm(mask):
    """Tight box of a binary mask as normalized [x, y, w, h] (top-left origin)."""
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    return [x0 / W, y0 / H, (x1 - x0 + 1) / W, (y1 - y0 + 1) / H]


def clean_masks(masks, min_frac=0.05, min_px=0, fill_holes_px=0):
    """(N, H, W) bool -> cleaned masks (N, H, W) and boxes (N, 4) normalized xywh."""
    if len(masks) == 0:
        return masks, np.zeros((0, 4), np.float32)
    cm = np.stack([clean_mask(m, min_frac, min_px, fill_holes_px) for m in masks])
    boxes = np.array([box_xywh_norm(m) for m in cm], np.float32)
    return cm, boxes


def clean_outputs(o, min_frac=0.05, min_px=0, fill_holes_px=0):
    """Return a copy of a SAM 3.1 per-frame output dict with cleaned masks and boxes."""
    masks = o["out_binary_masks"]
    if min_frac <= 0 and min_px <= 0 and fill_holes_px <= 0:
        return o
    cm, boxes = clean_masks(masks, min_frac, min_px, fill_holes_px)
    return dict(o, out_binary_masks=cm, out_boxes_xywh=boxes)


class BoxJumpGuard:
    """Flag boxes whose area or center jumps vs the track's recent history.

    A flagged box is usually a residual mask artifact or an ID swap. Keep it in the
    output but mark it (e.g. "suspect") so exports can skip or down-weight it.
    """

    def __init__(self, window=15, area_ratio=4.0, center_jump=1.5, min_history=3):
        self.hist = defaultdict(lambda: deque(maxlen=window))
        self.area_ratio, self.center_jump, self.min_history = area_ratio, center_jump, min_history

    def update(self, ids, boxes):
        flags = []
        for gid, (x, y, w, h) in zip(ids, np.asarray(boxes, dtype=np.float64)):
            area, cx, cy = w * h, x + w / 2, y + h / 2
            hst = self.hist[gid]
            bad = False
            if len(hst) >= self.min_history and area > 0:
                med_a = float(np.median([a for a, _, _ in hst]))
                med_cx = float(np.median([c for _, c, _ in hst]))
                med_cy = float(np.median([c for _, _, c in hst]))
                scale = max(np.sqrt(med_a), 1e-6)
                ratio = max(area / max(med_a, 1e-12), med_a / max(area, 1e-12))
                jump = np.hypot(cx - med_cx, cy - med_cy) / scale
                bad = ratio > self.area_ratio or jump > self.center_jump
            if not bad and area > 0:
                hst.append((area, cx, cy))
            flags.append(bool(bad))
        return flags

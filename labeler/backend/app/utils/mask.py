import base64
import os
import threading
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def save_mask_png(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    binary = (mask > 0).astype(np.uint8) * 255
    # label_ui_kit: masks are tiny anyway, so little compression, which is much quicker. A new file each time: no one reads
    # half a mask, and copies kept for undo (services/undo.py) stay as they are
    part = path.with_name(f".{path.name}.{threading.get_ident()}.part")
    Image.fromarray(binary, mode="L").save(part, format="PNG", compress_level=1)
    os.replace(part, path)


def read_mask_png(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("L")) > 0


def bbox_from_mask(mask: np.ndarray) -> list[float]:
    filled = mask > 0
    ys = np.flatnonzero(filled.any(axis=1))
    if ys.size == 0:
        return [0, 0, 0, 0]
    xs = np.flatnonzero(filled[ys[0]:ys[-1] + 1].any(axis=0))
    return [float(xs[0]), float(ys[0]), float(xs[-1] + 1), float(ys[-1] + 1)]


def main_bbox(mask: np.ndarray, min_share: float = 0.05) -> list[float] | None:
    """label_ui_kit: box of the object without stray specks. SAM now and then leaves a few pixels far from the object, and
    one of them is enough to stretch the box across the picture. Parts stay when they have at least min_share of the
    largest part's area and lie within one object length of it (an object cut in two by a pole keeps both halves)."""
    x1, y1, x2, y2 = (int(v) for v in bbox_from_mask(mask))
    if x2 <= x1 or y2 <= y1:
        return None
    count, _, stats, _ = cv2.connectedComponentsWithStats((mask[y1:y2, x1:x2] > 0).astype(np.uint8), connectivity=8)
    parts = stats[1:count]
    left, top, width, height, area = parts[int(np.argmax(parts[:, cv2.CC_STAT_AREA]))]
    reach = max(width, height)
    kept = [p for p in parts if p[4] >= min_share * area
            and max(p[0] - (left + width), left - (p[0] + p[2]), p[1] - (top + height), top - (p[1] + p[3])) <= reach]
    return [float(x1 + min(p[0] for p in kept)), float(y1 + min(p[1] for p in kept)),
            float(x1 + max(p[0] + p[2] for p in kept)), float(y1 + max(p[1] + p[3] for p in kept))]


def area_from_mask(mask: np.ndarray) -> int:
    return int(np.count_nonzero(mask))


def mask_from_base64_png(data: str) -> np.ndarray:
    if "," in data:
        data = data.split(",", 1)[1]
    image = Image.open(BytesIO(base64.b64decode(data))).convert("L")
    return np.array(image) > 0


def polygons_from_mask(mask: np.ndarray, epsilon_ratio: float = 0.003) -> list[list[list[float]]]:
    binary = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[list[list[float]]] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 4:
            continue
        epsilon = max(1.0, epsilon_ratio * cv2.arcLength(contour, True))
        approx = cv2.approxPolyDP(contour, epsilon, True)
        if len(approx) < 3:
            continue
        points = [[float(point[0][0]), float(point[0][1])] for point in approx]
        polygons.append(points)
    polygons.sort(key=lambda polygon: cv2.contourArea(np.array(polygon, dtype=np.float32).reshape(-1, 1, 2)), reverse=True)
    return polygons


def mask_from_polygons(polygons: list[list[list[float]]], width: int, height: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    for polygon in polygons:
        if len(polygon) < 3:
            continue
        points = np.array(
            [[
                [int(round(max(0, min(width - 1, point[0])))), int(round(max(0, min(height - 1, point[1]))))]
                for point in polygon
            ]],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, points, 255)
    return mask > 0


def overlay_masks(image_path: Path | bytes, masks: list[tuple[np.ndarray, tuple[int, int, int], list[float] | None]], out_path: Path) -> None:
    if isinstance(image_path, bytes):  # label_ui_kit: frame decoded from the video (JPEG bytes)
        image = cv2.imdecode(np.frombuffer(image_path, np.uint8), cv2.IMREAD_COLOR)
    else:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError("frame image")
    overlay = image.copy()
    alpha = 0.45
    for mask, color_rgb, bbox in masks:
        color_bgr = (int(color_rgb[2]), int(color_rgb[1]), int(color_rgb[0]))
        color_layer = np.zeros_like(image)
        color_layer[:] = color_bgr
        overlay = np.where(mask[..., None], (overlay * (1 - alpha) + color_layer * alpha).astype(np.uint8), overlay)
        if bbox and bbox != [0, 0, 0, 0]:
            x1, y1, x2, y2 = [int(round(v)) for v in bbox]
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color_bgr, 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), overlay)

"""label_ui_kit: which frames of a clip are RGB and which are infrared (IR).

A clip made by explore/prepare.py has a .json beside it with a tag per frame, decided on the uncropped video. That file is
only read. For any other clip the frames are looked at here: gray is IR, colored is RGB, in between is unsure. That is weaker,
because a dark or washed-out RGB scene is gray too. The measurement is kept in <clip folder>/modality.json.
Corrections by hand are kept with the labels (AnnotationStore.modality_fixes) and win over both.
"""
import json
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from app.services import video_source
from app.utils.project_registry import project_root

logger = logging.getLogger(__name__)
GRAY, COLORED = 4, 8   # mean of (max - min of R, G, B), 0-255: IR up to GRAY, RGB from COLORED
SHORT = 0.5            # seconds: a stretch shorter than this is part of a switch, not a stretch of its own
LONGEST_SKIP = 3       # seconds: nothing longer is suggested for skipping
Run = tuple[int, int, str]


def runs(tags: list[str]) -> list[Run]:
    out, start = [], 0
    for frame in range(1, len(tags) + 1):
        if frame == len(tags) or tags[frame] != tags[start]:
            out.append((start, frame - 1, tags[start]))
            start = frame
    return out


def tags_from_color(color: list[float], fps: float) -> list[str]:
    tags = ["ir" if value <= GRAY else "rgb" if value >= COLORED else "unsure" for value in color]
    found = runs(tags)
    for before, (low, high, tag), after in zip(found, found[1:], found[2:]):
        if tag == "unsure" and before[2] == after[2] and high - low + 1 < SHORT * fps:  # hovering around a limit is not a switch
            tags[low:high + 1] = [before[2]] * (high - low + 1)
    return tags


def switches(found: list[Run], fps: float) -> tuple[list[int], list[list[int]]]:
    """The first frame of every switch, and the messy stretches between two settled ones: [first, last] frame."""
    settled = [run for i, run in enumerate(found) if i in (0, len(found) - 1) or run[1] - run[0] + 1 >= SHORT * fps]
    first, messy = [], []
    for before, after in zip(settled, settled[1:]):
        first.append(before[1] + 1)
        length = after[0] - before[1] - 1
        if 0 < length <= LONGEST_SKIP * fps:
            messy.append([before[1] + 1, after[0] - 1])
    return first, messy


class ModalityService:
    def __init__(self, projects_dir: Path, store) -> None:
        self.projects_dir, self.store = projects_dir, store
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="modality")
        self._lock = threading.Lock()
        self._looking: dict[Path, object] = {}  # clip folder -> Future

    def view(self, project_id: str, video: dict) -> dict:
        """For the timeline. state: ready, looking (ask again) or failed."""
        if video.get("import_state") not in (None, "ready") or not int(video.get("frame_count") or 0):
            return {"state": "failed", "origin": None, "runs": [], "fixed": [], "fixes": [], "switches": [], "messy": []}
        folder, future = self._start(project_id, video)
        error = future.exception() if future is not None and future.done() else None
        if error is not None:
            logger.warning("RGB/IR of %s not found: %s", video.get("name"), error)
        elif future is not None:
            return {"state": "looking", "origin": None, "runs": [], "fixed": [], "fixes": [], "switches": [], "messy": []}
        tags, origin = self._automatic(folder, video) or (["unsure"] * int(video["frame_count"]), None)
        fixes = self.store.modality_fixes(project_id, video.get("video_id"))
        found, fps = runs(_corrected(tags, fixes)), float(video.get("fps") or 0) or 10
        first, messy = switches(found, fps)
        return {"state": "ready" if origin else "failed", "origin": origin, "runs": found, "fixed": [fix[:2] for fix in fixes], "fixes": fixes, "switches": first, "messy": messy}

    def tags(self, project_id: str, video: dict) -> list[str]:
        """One tag per frame, for the exports. Waits for the frames to be looked at; what cannot be read is unsure."""
        folder, future = self._start(project_id, video)
        if future is not None:
            try:
                future.result()
            except Exception:  # noqa: BLE001 - the tag is an extra; the labels are exported without it
                logger.warning("RGB/IR of %s not found", video.get("name"), exc_info=True)
        found = self._automatic(folder, video)
        tags = found[0] if found else ["unsure"] * int(video.get("frame_count") or 0)
        return _corrected(tags, self.store.modality_fixes(project_id, video.get("video_id")))

    def known_tags(self, project_id: str, video: dict) -> list[str] | None:
        """As tags(), without waiting: None while the frames are looked at. That starts here if nothing else is looked at,
        so that a clip that gets opened never waits for a whole project."""
        folder = self._folder(project_id, video)
        found = self._automatic(folder, video)
        if found is None:
            with self._lock:
                future = self._looking.get(folder)
                busy = any(not other.done() for other in self._looking.values())
            if future is None or not future.done():
                if future is None and not busy:
                    self._start(project_id, video)
                return None
            if future.exception() is None:
                found = self._automatic(folder, video)
        tags = found[0] if found else ["unsure"] * int(video.get("frame_count") or 0)
        return _corrected(tags, self.store.modality_fixes(project_id, video.get("video_id")))

    def _folder(self, project_id: str, video: dict) -> Path:
        root = project_root(self.projects_dir, project_id)
        return root / (video.get("storage_dir") or f"videos/{video['video_id']}") if video.get("video_id") else root

    def _start(self, project_id: str, video: dict):
        """The clip's folder, and the running (or failed) look at its frames if it needs one."""
        root = project_root(self.projects_dir, project_id)
        folder = self._folder(project_id, video)
        with self._lock:
            future = self._looking.get(folder)
            if future is not None and future.done() and future.exception() is None:
                del self._looking[folder]
                future = None
            if future is None and self._automatic(folder, video) is None:
                frames_dir = root / video["frames_dir"] if video.get("frames_dir") else folder / "frames"
                source = root / video["video_path"] if video.get("video_path") else None
                future = self._looking[folder] = self._pool.submit(_look, source, frames_dir, folder, int(video.get("frame_count") or 0))
        return folder, future

    @staticmethod
    def _automatic(folder: Path, video: dict) -> tuple[list[str], str] | None:
        count = int(video.get("frame_count") or 0)
        source = Path(video["source_path"]) if video.get("source_path") else None
        if source and video.get("source_kind", "video") == "video":
            about = read_json(source.with_suffix(".json"))
            tags = about.get("modality")
            if about.get("version") == 1 and isinstance(tags, list) and len(tags) == count and set(tags) <= {"rgb", "ir", "unsure"}:
                return tags, "clip.json"
        color = read_json(folder / "modality.json").get("color")
        if isinstance(color, list) and len(color) == count:
            return tags_from_color(color, float(video.get("fps") or 0) or 10), "gray"
        return None


def _corrected(tags: list[str], fixes: list[list]) -> list[str]:
    tags = list(tags)
    for low, high, tag in fixes:
        tags[low:high + 1] = [tag] * len(tags[low:high + 1])
    return tags


def read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _look(source: Path | None, frames_dir: Path, folder: Path, count: int) -> None:
    """Measure how colored every frame is; every 4th pixel each way is plenty for an average."""
    import cv2
    color = []
    if video_source.has_frame_images(frames_dir):
        for index in range(count):
            image = cv2.imread(str(frames_dir / f"{index:06d}.jpg"), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"frame {index} cannot be read")
            color.append(_colorfulness(image))
    else:
        decoder = video_source.open_decoder(source)
        color = [_colorfulness(video_source.rgb_frame(decoder, index)) for index in range(count)]
    part = folder / ".modality.json.part"
    part.write_text(json.dumps({"version": 1, "color": color}), encoding="utf-8")
    os.replace(part, folder / "modality.json")


def _colorfulness(image: np.ndarray) -> float:
    some = image[::4, ::4]
    return round(float((some.max(axis=2) - some.min(axis=2)).mean()), 2)

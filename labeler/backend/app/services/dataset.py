"""label_ui_kit: what a YOLO export would hold, clip by clip, and a train/val split that is alike on both sides.

Kept in project.json: `split` (train, val) and `flight` per clip, and `export`: {"leave_out": [class, ...], "stride": n}.
Clips of one flight show the same place and the same vehicles, so a suggested split never parts them.
"""
import itertools
import random
import re
import threading
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from app.classes import yolo_classes
from app.services.modality import SHORT, ModalityService, read_json, runs

SPLITS = ("train", "val")
TAGS = ("rgb", "ir", "unsure")


def split_of(video: dict) -> str:
    return "val" if video.get("split") == "val" else "train"


def ready(video: dict) -> bool:
    return video.get("import_state") in (None, "ready")


def flight_of(video: dict) -> str:
    """Set by hand, else the video that explore/prepare.py cut the clip from, else the clip's own name."""
    if video.get("flight"):
        return str(video["flight"])
    source = Path(video["source_path"]) if video.get("source_path") else None
    cut_from = read_json(source.with_suffix(".json")).get("source") if source and video.get("source_kind", "video") == "video" else None
    return re.sub(r"_[\d.]+-[\d.]+s$", "", Path(cut_from if isinstance(cut_from, str) and cut_from else video.get("name") or "clip").stem)


def settings_of(project: dict) -> dict:
    kept = project.get("export") if isinstance(project.get("export"), dict) else {}
    names = yolo_classes()
    return {"leave_out": [name for name in kept.get("leave_out") or [] if name in names], "stride": int(kept.get("stride") or 5)}


def frames_in(ranges: list) -> set[int]:
    return {frame for low, high in ranges for frame in range(low, high + 1)}


def usable_frames(tracks: dict[str, dict], skip: list[list[int]], frame_count: int, stride: int) -> tuple[list[int], Counter]:
    """Every stride-th frame whose labels are complete, and why the others were left out."""
    skipped = frames_in(skip)
    out_of_date, untracked = set(), set()
    for track in tracks.values():
        masks = frames_in(track['masks'])
        if not masks:
            continue
        out_of_date |= frames_in(track['stale'])
        untracked |= set(range(min(masks), frame_count)) - masks - frames_in(track['empty']) - frames_in(track.get('absent', []))
    frames, left_out = [], Counter()
    for frame in range(0, frame_count, stride):
        reason = 'skipped' if frame in skipped else 'out_of_date' if frame in out_of_date else 'not_tracked' if frame in untracked else None
        if reason:
            left_out[reason] += 1
        else:
            frames.append(frame)
    return frames, left_out


def clip_plan(store, project_id: str, video: dict, stride: int, leave_out: Iterable[str]) -> dict:
    """The frames of a clip that go into the export, the class of each object there, and the objects without a class.
    Objects of a class that is left out count for nothing: a frame is not held back for their masks either."""
    video_id, names = video['video_id'], yolo_classes()
    objects = store.object_records(project_id, video_id)
    tracks = {k: t for k, t in store.tracks(project_id, video_id).items() if t['masks'] and objects[k]['category'] not in leave_out}
    frames, held_back = usable_frames(tracks, store.skip_ranges(project_id, video_id), int(video.get('frame_count') or 0), stride)
    return {'frames': frames, 'left_out': held_back, 'tracks': tracks,
            'class_of': {k: objects[k]['category'] for k in tracks if objects[k]['category'] in names},
            'unclassed': [f"#{k} ({objects[k]['category']})" for k in tracks if objects[k]['category'] not in names]}


class DatasetPlanner:
    def __init__(self, store, modality: ModalityService) -> None:
        self.store, self.modality = store, modality
        self._lock = threading.Lock()
        self._known: dict[tuple, tuple] = {}  # (project, clip) -> (what it follows from, the numbers)

    def overview(self, project: dict, stride: int, leave_out: list[str]) -> list[dict]:
        """Numbers of every clip that can be opened. modality is None while its frames are still being looked at."""
        project_id, out = project["project_id"], []
        for video in project.get("videos", []):
            if not ready(video) or not video.get("video_id"):
                continue
            out.append({"video_id": video["video_id"], "name": video.get("name") or "", "split": split_of(video), "flight": flight_of(video),
                        "done": video.get("label_status") == "done", **self._numbers(project_id, video, stride, leave_out)})
        return out

    def _numbers(self, project_id: str, video: dict, stride: int, leave_out: list[str]) -> dict:
        key = (project_id, video["video_id"])
        tags = self.modality.known_tags(project_id, video)
        follows = (self.store.revision(*key), video.get("frame_count"), stride, tuple(leave_out), tuple(yolo_classes()), None if tags is None else hash(tuple(tags)))
        with self._lock:
            if key in self._known and self._known[key][0] == follows:
                return self._known[key][1]
        plan = clip_plan(self.store, project_id, video, stride, leave_out)
        usable, labelled = set(plan["frames"]), set()
        objects, boxes = Counter(), Counter()
        for object_id, track in plan["tracks"].items():
            here = frames_in(track["masks"]) & usable
            labelled |= here
            if here and object_id in plan["class_of"]:
                objects[plan["class_of"][object_id]] += 1
                boxes[plan["class_of"][object_id]] += len(here)
        found = {"images": len(usable), "without_objects": len(usable - labelled), "left_out": dict(plan["left_out"]), "unclassed": plan["unclassed"],
                 "objects": dict(objects), "boxes": dict(boxes), "modality": None if tags is None else dict(Counter(tags[frame] for frame in plan["frames"]))}
        with self._lock:
            self._known[key] = (follows, found)
        return found


def modality_summary(tags: list[str], fps: float) -> dict:
    """Frames of each kind, and whether the clip has RGB and IR: at least one settled stretch, not a flicker."""
    long = max(1, min(len(tags), round(SHORT * (fps or 10))))
    settled = {tag for low, high, tag in runs(tags) if high - low + 1 >= long}
    return {**{tag: tags.count(tag) for tag in TAGS}, "has": [tag for tag in ("rgb", "ir") if tag in settled]}


def suggest_split(clips: list[dict], share: float, keep_val: bool = False) -> dict[str, str]:
    """The side of each clip, so that val holds about `share` of the images, of RGB and IR, and of the objects of each class.
    keep_val: flights that are in val stay there, so that scores can be compared with those of earlier exports."""
    flights: dict[str, list[dict]] = {}
    for clip in clips:
        flights.setdefault(clip["flight"], []).append(clip)
    names = list(flights)
    if len(names) < 2:
        raise ValueError("All clips are of one flight, so there is nothing to split. Give clips of other flights another flight name.")
    classes = sorted({name for clip in clips for name in clip["objects"]})
    parts = [(3.0, lambda c: c["images"]), (1.0, lambda c: 1),
             (2.0, lambda c: (c["modality"] or {}).get("rgb", 0)), (2.0, lambda c: (c["modality"] or {}).get("ir", 0)),
             (1.0, lambda c: c["without_objects"] if c["done"] else 0)]
    for name in classes:
        parts += [(2.0, lambda c, name=name: c["objects"].get(name, 0)), (1.0, lambda c, name=name: c["boxes"].get(name, 0))]
    amount = np.array([[sum(value(clip) for clip in flights[name]) for _, value in parts] for name in names], float)
    there = amount.sum(axis=0) > 0
    weight, amount = np.array([w for w, _ in parts])[there], amount[:, there]
    many = (amount > 0).sum(axis=0) > 1  # in more than one flight, so both sides can have it
    amount /= amount.sum(axis=0)

    def cost(val: np.ndarray) -> np.ndarray:
        """Of several choices at once; one row each, True for a flight in val."""
        got = val @ amount
        missing = many & ((got < 1e-9) | (got > 1 - 1e-9))
        one_sided = ~val.any(axis=1) | val.all(axis=1)
        return (weight * ((got - share) ** 2 + missing)).sum(axis=1) + 1e6 * one_sided

    fixed = np.array([keep_val and any(clip["split"] == "val" for clip in flights[name]) for name in names])
    free = np.flatnonzero(~fixed)
    if not len(free):
        raise ValueError("Every flight is in val already. Untick the box that keeps them there.")
    if len(free) <= 14:
        choices = np.tile(fixed, (2 ** len(free), 1))
        choices[:, free] = np.array(list(itertools.product((False, True), repeat=len(free))))
        best = choices[int(cost(choices).argmin())]
    else:
        rng, best, lowest = random.Random(0), fixed, np.inf
        flips = [[a] for a in free] + [[a, b] for a, b in itertools.combinations(free, 2)] if len(free) <= 80 else [[a] for a in free]
        steps = np.zeros((len(flips), len(names)), bool)
        for row, flip in enumerate(flips):
            steps[row, flip] = True
        for _ in range(12):
            now = fixed.copy()
            now[free] = [rng.random() < share for _ in free]
            current = cost(now[None])[0]
            while True:  # move one flight, or two at once, as long as that helps
                around = cost(now ^ steps)
                step = int(around.argmin())
                if around[step] >= current - 1e-12:
                    break
                now, current = now ^ steps[step], around[step]
            if current < lowest:
                best, lowest = now, current
    return {clip["video_id"]: SPLITS[int(val)] for name, val in zip(names, best) for clip in flights[name]}

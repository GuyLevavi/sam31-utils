"""label_ui_kit: work out which frames of which objects still need propagating.

A pass is one SAM propagation: a fixed set of objects over a contiguous frame range. Objects made with
points have their own tracker state, so leaving an object out of a pass really skips its compute and memory.
"""
from dataclasses import dataclass
from typing import Iterable

MERGE_GAP = 4  # holes this short are tracked through (and not saved) instead of starting another pass


@dataclass(frozen=True)
class Pass:
    objects: tuple[int, ...]
    start: int      # first frame tracked; start > end for a backward pass
    end: int
    direction: str  # forward | backward

    def __len__(self) -> int:
        return abs(self.end - self.start) + 1


def runs(frames: Iterable[int], gap: int = 0) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for frame in sorted(frames):
        if out and frame - out[-1][1] <= gap + 1:
            out[-1] = (out[-1][0], frame)
        else:
            out.append((frame, frame))
    return out


def _sweep(need: dict[int, set[int]]) -> list[tuple[tuple[int, ...], int, int]]:
    intervals = {object_id: runs(frames, MERGE_GAP) for object_id, frames in need.items() if frames}
    edges = sorted({edge for spans in intervals.values() for a, b in spans for edge in (a, b + 1)})
    out: list[tuple[tuple[int, ...], int, int]] = []
    for left, right in zip(edges, edges[1:]):
        active = tuple(sorted(o for o, spans in intervals.items() if any(a <= left <= b for a, b in spans)))
        if not active:
            continue
        if out and out[-1][0] == active and out[-1][2] + 1 == left:
            out[-1] = (active, out[-1][1], right - 1)
        else:
            out.append((active, left, right - 1))
    return out


def build_plan(need: dict[int, set[int]], seeds: dict[int, Iterable[int]], direction: str,
               refill: dict[int, set[int]] | None = None) -> list[Pass]:
    """need: frames without a usable mask, per object. seeds: frames the object was prompted on in this session.

    forward fills frames after an object's first prompt, backward those before its last one, bidirectional both
    (backward only up to the first prompt, so no frame is tracked twice).
    refill: needed frames on which SAM had lost the object before it was clicked again. Whatever the direction, they are
    tracked back from that click: going forward from the earlier prompt would only lose it again.
    """
    forward: dict[int, set[int]] = {}
    backward: dict[int, set[int]] = {}
    for object_id, frames in need.items():
        prompted = list(seeds.get(object_id, ()))
        if not prompted:
            continue
        first, last = min(prompted), max(prompted)
        lost = {f for f in (refill or {}).get(object_id, ()) if f in frames and f < last}
        frames = frames - lost
        if direction in ('forward', 'bidirectional'):
            forward[object_id] = {f for f in frames if f >= first}
        if direction == 'backward':
            backward[object_id] = {f for f in frames if f <= last}
        elif direction == 'bidirectional':
            backward[object_id] = {f for f in frames if f < first}
        if lost:
            backward[object_id] = backward.get(object_id, set()) | lost
    plan = [Pass(objects, a, b, 'forward') for objects, a, b in _sweep(forward)]
    plan += [Pass(objects, b, a, 'backward') for objects, a, b in reversed(_sweep(backward))]
    return plan

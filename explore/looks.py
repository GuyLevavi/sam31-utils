"""Which clips, frames and boxes to show. The saved views and the panel in the App are both made of these."""
import fiftyone as fo
import numpy as np
import torch
from fiftyone import ViewField as F
from torchvision.ops import box_convert, box_iou


def same_object(a: list[tuple], b: list[tuple], iou: float, amount: bool = False) -> np.ndarray:
    """A table of which box in a and which in b, both (label, [x, y, w, h]), are the same object, or how much those overlap."""
    corners = lambda boxes: box_convert(torch.tensor([p for _, p in boxes], dtype=torch.float).reshape(-1, 4), "xywh", "xyxy")  # noqa: E731
    label = torch.tensor([[x == y for y, _ in b] for x, _ in a], dtype=torch.bool).reshape(len(a), len(b))
    overlap = box_iou(corners(a), corners(b))
    same = (overlap >= iou) & label
    return (overlap * same if amount else same).numpy()


def match(boxes: list[tuple], sure: list[float], labels: list[tuple], iou: float) -> tuple[list[bool], list[float]]:
    """COCO matching for one image: the surest box picks first, and takes the free label of its class that it overlaps most.

    Returns for each box whether it matches a label, and for each label the confidence of its box, 0 if it has none.
    A weaker box never changes the match of a surer one, so the result holds for every confidence you may cut at.
    """
    right, found = [False] * len(boxes), [0.0] * len(labels)
    if boxes and labels:
        overlap = same_object(boxes, labels, iou, amount=True)
        for i in np.argsort(-np.array(sure), kind="stable"):
            j = int(overlap[i].argmax())
            if overlap[i, j] > 0:
                right[i], found[j] = True, float(sure[i])
                overlap[:, j] = 0
    return right, found


def at_least(view: fo.DatasetView, sure: dict[str, float], frames: bool = False) -> fo.DatasetView:
    """Hide every model's boxes below its confidence. Clips and images without boxes stay."""
    for name, confidence in sure.items():
        view = view.filter_labels(f"frames.{name}" if frames else name, F("confidence") >= confidence, only_matches=False)
    return view


def clip_view(dataset: fo.Dataset, sure: dict[str, float], show: str = "clips", camera: str = "all", first: str = "order") -> fo.DatasetView:
    """show: clips, or the parts in a field: pieces, camera or switches. camera: all, ir, rgb. first: order, disagree, objects."""
    if show == "clips":
        view = dataset.view()
        if camera != "all":
            view = view.match(F("camera.detections.label").contains(camera))
        view = view.sort_by("clip") if first == "order" else view.sort_by(first, reverse=True)
    else:
        if not dataset.count(f"{show}.detections"):
            return dataset.limit(0)
        view = dataset.view()
        if camera != "all":
            view = view.filter_labels(show, F("label").contains_str(camera))
        view = view.to_clips(show, other_fields=["clip"])
        if first != "order" and show == "pieces":
            view = view.sort_by(f"pieces.{first}", reverse=True)
    return at_least(view, sure, frames=True)


def frame_view(dataset: fo.Dataset, sure: dict[str, float], show: str = "clips", camera: str = "all") -> fo.DatasetView:
    """show: clips (grouped, playable), random or disagree."""
    view = dataset.view() if camera == "all" else dataset.match(F("camera") == camera)
    view = at_least(view, sure)
    if show == "clips":
        return view.group_by("clip", order_by="frame")
    return view.shuffle(seed=0) if show == "random" else view.sort_by("disagree", reverse=True)


FINETUNE_LOOKS = {      # what to show of a run: name in the menus, explanation
    "all": ("all val images", "Your labels and the runs' boxes, each run at its own best confidence"),
    "missed": ("missed", "Only the labels that {run} misses, images with the most first"),
    "false": ("false alarms", "Only the boxes of {run} that match no label, images with the most first"),
    "nobody": ("missed by every run", "Labels no run finds: too small, too rare in training, or labeled wrongly"),
    "differ": ("runs differ", "Labels that some runs find and others miss"),
    "unlabeled": ("maybe not labeled", "False alarms of {run} that at least half of the other runs have too: often a real object")}


def finetune_view(dataset: fo.Dataset, sure: dict[str, float], show: str, run: str, camera: str = "all", size: str = "all") -> fo.DatasetView:
    """show: a key of FINETUNE_LOOKS. Labels and boxes are judged at the confidences in sure."""
    view = dataset.view() if camera == "all" else dataset.match(F("modality") == camera)
    if size != "all":
        for field in ["labels", *sure]:
            view = view.filter_labels(field, F("size") == size, only_matches=False)
    missed = {name: (F(f"sure_{name}") != None) & (F(f"sure_{name}") < c) for name, c in sure.items()}  # noqa: E711
    found = {name: F(f"sure_{name}") >= c for name, c in sure.items()}
    field, keep = {
        "all": (None, None),
        "missed": ("labels", missed[run]),
        "false": (run, F("right") == False),  # noqa: E712
        "nobody": ("labels", F.all(list(missed.values()))),
        "differ": ("labels", F.any(list(missed.values())) & F.any(list(found.values()))),
        "unlabeled": (run, (F("right") == False) & (F("other_runs") >= max(1, len(sure) // 2)))}[show]  # noqa: E712
    if show in ("nobody", "differ", "unlabeled") and len(sure) < 2:
        return dataset.limit(0)
    view = at_least(view, sure)
    if field:
        view = view.filter_labels(field, keep).sort_by(F(f"{field}.detections").length(), reverse=True)
    return view

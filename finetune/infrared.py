"""Train on infrared frames as they are, inverted, or both. RGB frames are never changed, and nothing is written to disk.

    as_is     what the export has
    inverted  every IR frame becomes 255 - frame, so black-hot becomes white-hot (and the other way round)
    random    in training each IR frame is inverted half of the time; scoring uses the frames as they are
"""
import csv
import random
from functools import partial
from pathlib import Path


def ir_frames(dataset: Path) -> set[str]:
    """File names of the frames the labeler tagged as IR (frames.csv, labeler v13 or later)."""
    table = dataset / "frames.csv"
    if not table.exists():
        raise FileNotFoundError(f"{table} is missing, so the IR frames are unknown. Export again with labeler v13 or later, or use ir=as_is.")
    with table.open(newline="", encoding="utf-8") as file:
        names = {Path(row["image"]).name for row in csv.DictReader(file) if row["modality"] == "ir"}
    if not names:
        raise ValueError(f"{table} has no IR frames. Use ir=as_is.")
    return names


def with_ir(base: type, names: set[str], mode: str) -> type:
    """An Ultralytics trainer or validator class whose datasets invert the IR frames."""
    class Infrared(base):
        def build_dataset(self, *args, **kwargs):
            dataset = super().build_dataset(*args, **kwargs)
            chance = 1.0 if mode == "inverted" else 0.5 if dataset.augment else 0.0
            dataset.load_image = partial(_load, dataset.load_image, [Path(f).name in names for f in dataset.im_files], chance)
            return dataset

    Infrared.__name__ = f"Infrared{base.__name__}"  # Ultralytics adds its MLflow callback only to classes named ...Trainer
    return Infrared


def _load(load_image, is_ir: list[bool], chance: float, i: int, *args, **kwargs):
    image, *shapes = load_image(i, *args, **kwargs)
    return (255 - image if is_ir[i] and random.random() < chance else image, *shapes)  # a new array: the original stays cached

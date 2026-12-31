"""Leave classes out of training without calling their objects background.

Dropping the labels alone teaches the model that those objects are background. A class weight of zero also takes
their class output out of the loss, so it is neither rewarded nor punished. The output is untrained: hide it with `classes=`.
"""
from pathlib import Path

import torch
from ultralytics.utils import YAML


def class_ids(dataset: Path, names: list[str]) -> tuple[list[int], list[int]]:
    """The ids of the classes called `names`, and the ids of all others."""
    listed = YAML.load(dataset / "data.yaml")["names"]
    ids = {name: int(i) for i, name in (listed.items() if isinstance(listed, dict) else enumerate(listed))}
    if unknown := set(names) - set(ids):
        raise ValueError(f"ignore={list(names)}: no class {sorted(unknown)} in {list(ids)}")
    return sorted(ids[name] for name in set(names)), sorted(i for name, i in ids.items() if name not in names)


def ignore_classes(ids: list[int]):
    """Callback for on_pretrain_routine_end: Ultralytics' class loss multiplies by `class_weights`."""
    def callback(trainer) -> None:
        for model in (trainer.model, trainer.ema.ema):
            weights = getattr(model, "class_weights", None)
            weights = torch.ones(trainer.data["nc"], device=trainer.device) if weights is None else weights.clone()
            weights[ids] = 0
            model.class_weights = weights
    return callback

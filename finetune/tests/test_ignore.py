import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel

sys.path.insert(0, str(Path(__file__).parents[1]))
from ignore import class_ids, ignore_classes  # noqa: E402


def test_names_become_ids(tmp_path):
    (tmp_path / "data.yaml").write_text("names: {0: person, 1: car, 2: bus}\n")
    assert class_ids(tmp_path, ["person"]) == ([0], [1, 2])
    assert class_ids(tmp_path, []) == ([], [0, 1, 2])
    with pytest.raises(ValueError, match="persn"):
        class_ids(tmp_path, ["persn"])


def test_ignored_class_gets_no_gradient():
    model = DetectionModel("yolo26n.yaml", nc=3, verbose=False)
    model.args = get_cfg()
    ignore_classes([0])(SimpleNamespace(model=model, ema=SimpleNamespace(ema=model), data={"nc": 3}, device="cpu"))
    batch = {"img": torch.rand(1, 3, 64, 64), "batch_idx": torch.zeros(1), "cls": torch.ones(1, 1),
             "bboxes": torch.tensor([[0.5, 0.5, 0.5, 0.5]])}
    model.loss(batch)[0].sum().backward()
    outputs = [branch[-1].bias.grad for head in (model.model[-1].cv3, model.model[-1].one2one_cv3) for branch in head]
    assert all(grad[0] == 0 for grad in outputs) and any(grad[1] != 0 for grad in outputs)

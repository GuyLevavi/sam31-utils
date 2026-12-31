import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from ultralytics.engine.results import Results

HERE = Path(__file__).parents[1]
sys.path.insert(0, str(HERE))
from explore import disagreement, stretches, to_detections  # noqa: E402
from finetunes import best_cut, find_runs, size_group  # noqa: E402
from looks import match  # noqa: E402

A, B = [0.1, 0.1, 0.2, 0.2], [0.6, 0.6, 0.2, 0.2]


def config(*overrides):
    with initialize_config_dir(str(HERE / "conf"), version_base="1.3"):
        return compose("config", overrides=list(overrides))


def test_stretches_count_from_one():
    assert stretches(["rgb", "rgb", "ir", "rgb"]) == [("rgb", 1, 2), ("ir", 3, 3), ("rgb", 4, 4)]


def test_disagreement_leaves_out_classes_one_model_never_learned():
    boxes = {"a": [[("car", A), ("bus", B)]], "b": [[("car", A)]]}
    assert disagreement(boxes, {"a": ["car", "bus"], "b": ["car"]}, 0.3) == [0]
    assert disagreement(boxes, {"a": ["car", "bus"], "b": ["car", "bus"]}, 0.3) == [1]
    assert disagreement({"a": boxes["a"]}, {"a": ["car"]}, 0.3) == [0]


def test_the_surest_box_gets_the_label():
    right, found = match([("car", A), ("car", A), ("bus", B)], [0.4, 0.9, 0.8], [("car", A), ("car", B)], 0.3)
    assert right == [False, True, False]        # the second box on one car is a false alarm, and so is the wrong class
    assert found == [0.9, 0.0]
    assert match([], [], [("car", A)], 0.3) == ([], [0.0])


def test_best_cut():
    assert best_cut(np.array([True, True, False]), np.array([0.9, 0.6, 0.3]), objects=2) == 0.6
    assert best_cut(np.array([False]), np.array([0.9]), objects=2) == 1.0


def test_size_groups_sort_by_size():
    assert [size_group(s, s, [16, 32, 96]) for s in (8, 16, 200)] == ["a <16 px", "b 16-32 px", "d >96 px"]


def test_runs_with_and_without_run_json(tmp_path):
    for name in ("old", "new"):
        (tmp_path / name / "train").mkdir(parents=True)
        (tmp_path / name / "train/predictions.json").write_text("[]")
        (tmp_path / name / "train.txt").write_text("/x/flight1_f000001.jpg\n/x/flight1_f000006.jpg\n/x/flight2_f000001.jpg\n")
        (tmp_path / name / "data.yaml").write_text("path: /x\nnames: [person, car]\n")
    (tmp_path / "new/run.json").write_text('{"name": "s-P2 20 clips", "classes": [1], "mlflow_url": null, "scores": {"metrics/mAP50-95(B)": 0.5}}')
    runs = {r["name"]: r for r in find_runs(tmp_path, None)}
    assert runs["model_2clips_s0"]["classes"] is None
    assert runs["s_p2_20_clips"]["classes"] == [1]
    assert [r["name"] for r in find_runs(tmp_path, "s_p2")] == ["s_p2_20_clips"]


def test_classes_are_mapped_and_merged():
    names = {0: "car", 1: "van", 2: "pedestrian", 3: "kite"}
    rows = [[10, 10, 50, 30, 0.9, 0], [11, 10, 50, 30, 0.6, 1],     # one vehicle, seen as car and as van
            [10, 10, 50, 30, 0.5, 2], [60, 60, 80, 80, 0.8, 3]]
    result = Results(np.zeros((100, 100, 3), np.uint8), path="x.jpg", names=names, boxes=torch.tensor(rows))
    mine = {original: label for label, originals in OmegaConf.to_container(config().classes).items() for original in originals}
    found = to_detections(result, mine).detections
    assert [(d.label, d.original_class) for d in found] == [("car", "car"), ("person", "pedestrian")]
    assert found[0].bounding_box == pytest.approx([0.1, 0.1, 0.4, 0.2])

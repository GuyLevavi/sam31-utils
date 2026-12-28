import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from omegaconf.errors import MissingMandatoryValue
from ultralytics.engine.results import Results

HERE = Path(__file__).parents[1]
sys.path.insert(0, str(HERE))
from explore import check_boxes, crop_and_tag, cut, to_detections  # noqa: E402

BOXES = ["frame_a_width=200", "frame_a_height=100", "crop_b_left=50", "crop_b_top=20", "crop_b_width=100",
         "crop_b_height=60"]


def config(*overrides):
    with initialize_config_dir(str(HERE / "conf"), version_base="1.3"):
        return compose("config", overrides=list(overrides))


def full_frame(outside, inside):
    frame = np.full((100, 200, 3), outside, np.uint8)
    frame[20:80, 50:150] = inside
    return frame


@pytest.mark.parametrize("outside, inside, modality", [
    (0, 120, "ir"),
    (0, (30, 90, 200), "unsure"),       # black around a colored picture
    (90, (30, 90, 200), "rgb"),
    (90, 120, "rgb"),                   # gray picture that fills A
])
def test_modality(outside, inside, modality):
    crop, tags = crop_and_tag(full_frame(outside, inside), config(*BOXES))
    assert crop.shape == (60, 100, 3)
    assert tags["modality"] == modality


def test_on_screen_text_outside_b_does_not_hide_ir():
    frame = full_frame(0, 120)
    frame[:10, :60] = 255               # 600 of the 14,000 pixels outside B
    assert crop_and_tag(frame, config(*BOXES))[1]["modality"] == "ir"


def test_boxes_must_be_filled_in_and_fit():
    with pytest.raises(MissingMandatoryValue):
        check_boxes(config())
    check_boxes(config(*BOXES))
    with pytest.raises(ValueError, match="does not fit"):
        check_boxes(config(*BOXES, "crop_b_left=101"))
    with pytest.raises(ValueError, match="nothing is left outside"):
        check_boxes(config(*BOXES, "crop_b_left=0", "crop_b_top=0", "crop_b_width=200", "crop_b_height=100"))


def test_cut_leaves_the_same_number_of_boxes():
    assert cut([0.9, 0.1, 0.5, 0.3], frames=2, boxes_per_frame=1) == 0.5
    assert cut([0.9, 0.1], frames=2, boxes_per_frame=10) == 0.1     # not enough boxes: show all
    assert cut([], frames=2, boxes_per_frame=10) == 1.0


def test_classes_are_mapped_and_merged():
    names = {0: "car", 1: "van", 2: "pedestrian", 3: "kite"}
    rows = [[10, 10, 50, 30, 0.9, 0], [11, 10, 50, 30, 0.6, 1],     # one vehicle, seen as car and as van
            [10, 10, 50, 30, 0.5, 2], [60, 60, 80, 80, 0.8, 3]]
    result = Results(np.zeros((100, 100, 3), np.uint8), path="x.jpg", names=names, boxes=torch.tensor(rows))
    mine = {original: label for label, originals in OmegaConf.to_container(config().classes).items() for original in originals}
    found = to_detections(result, mine).detections
    assert [(d.label, d.original_class) for d in found] == [("car", "car"), ("person", "pedestrian")]
    assert found[0].bounding_box == pytest.approx([0.1, 0.1, 0.4, 0.2])

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from infrared import ir_frames, with_ir  # noqa: E402


class Dataset:
    im_files = ["/d/images/train/ir_f000000.jpg", "/d/images/train/rgb_f000000.jpg"]

    def __init__(self, augment):
        self.augment = augment
        self.image = np.full((2, 2, 3), 10, np.uint8)

    def load_image(self, i, rect_mode=True):
        return self.image, (2, 2), (2, 2)


class Trainer:
    def build_dataset(self, augment):
        return Dataset(augment)


def values(mode, augment, i, times=200):
    dataset = with_ir(Trainer, {"ir_f000000.jpg"}, mode)().build_dataset(augment)
    seen = {int(dataset.load_image(i, rect_mode=False)[0][0, 0, 0]) for _ in range(times)}
    assert dataset.image[0, 0, 0] == 10  # the cached image is not changed
    return seen


def test_only_ir_frames_are_inverted():
    assert values("inverted", True, 0) == values("inverted", False, 0) == {245}
    assert values("inverted", True, 1) == values("random", True, 1) == {10}


def test_name_keeps_the_mlflow_callback():
    assert "Trainer" in with_ir(Trainer, set(), "random").__name__


def test_random_changes_training_only():
    assert values("random", True, 0) == {10, 245}
    assert values("random", False, 0) == {10}


def test_reads_the_tags(tmp_path):
    with pytest.raises(FileNotFoundError):
        ir_frames(tmp_path)
    (tmp_path / "frames.csv").write_text("image,split,clip,frame,modality\nimages/train/a.jpg,train,a,0,ir\nimages/val/b.jpg,val,b,0,rgb\n")
    assert ir_frames(tmp_path) == {"a.jpg"}

import sys
from pathlib import Path

import pytest
from ultralytics.utils import YAML

sys.path.insert(0, str(Path(__file__).parents[1]))
from finetune import pick_clips, val_splits  # noqa: E402


@pytest.fixture
def dataset(tmp_path):
    images = tmp_path / "ds/images/train"
    images.mkdir(parents=True)
    for clip in ("cam_1_ab12cd", "cam_2_ab12cd", "cam_10_ab12cd"):
        for frame in (0, 5, 10):
            (images / f"{clip}_f{frame:06d}.jpg").touch()
    (tmp_path / "ds/data.yaml").write_text("train: images/train\nval: images/val\nnames:\n  0: person\n")
    return tmp_path / "ds"


def chosen(data: Path) -> list[str]:
    return (data.parent / "train.txt").read_text().split()


def test_takes_whole_clips_and_grows(dataset, tmp_path):
    picked = [chosen(pick_clips(dataset, n, 0, tmp_path / str(n))[0]) for n in (1, 2, 3)]
    assert [len(p) for p in picked] == [3, 6, 9]
    assert len({Path(i).name.rsplit("_f", 1)[0] for i in picked[0]}) == 1
    assert set(picked[0]) < set(picked[1]) < set(picked[2])


def test_default_is_every_clip(dataset, tmp_path):
    assert pick_clips(dataset, None, 0, tmp_path / "all")[1] == 3


@pytest.mark.parametrize("count", [0, 4])
def test_rejects_impossible_counts(dataset, tmp_path, count):
    with pytest.raises(ValueError):
        pick_clips(dataset, count, 0, tmp_path / "bad")


def test_rgb_and_ir_sets_follow_a_moved_export(dataset, tmp_path):
    assert val_splits(dataset, tmp_path / "none") == {}
    (dataset / "data_ir.yaml").write_text("path: /old/place\nval: val_ir.txt\nnames:\n  0: person\n")
    splits = val_splits(dataset, tmp_path / "ir")
    assert list(splits) == ["ir"]
    assert YAML.load(splits["ir"]) == {"path": str(dataset), "val": "val_ir.txt", "names": {0: "person"}}

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from finetune import labels_version, pick_clips  # noqa: E402


def test_changes_with_labels_only(tmp_path):
    ds = tmp_path / "ds"
    for split, clip in (("train", "a"), ("train", "b"), ("val", "c")):
        for kind, text in (("images", ""), ("labels", "0 .5 .5 .1 .1\n")):
            (ds / kind / split).mkdir(parents=True, exist_ok=True)
            (ds / kind / split / f"{clip}_f000000.{'jpg' if kind == 'images' else 'txt'}").write_text(text)
    (ds / "data.yaml").write_text("names:\n  0: person\n")
    pick_clips(ds, None, 0, tmp_path / "out")
    first = labels_version(ds, tmp_path / "out")
    assert labels_version(ds, tmp_path / "out") == first
    (ds / "labels/val/c_f000000.txt").write_text("")
    assert labels_version(ds, tmp_path / "out") != first

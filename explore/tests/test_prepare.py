"""prepare.py on small made-up videos. Needs torchcodec and the ffmpeg command."""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("torchcodec")
SCRIPT = Path(__file__).parents[1] / "prepare.py"
A, B = (320, 180), (60, 30, 200, 120)       # B: left, top, width, height


def make_video(path, rate, frames, ir=range(0)):
    """Every frame is a different random picture, so that a frame off by one is noticed. IR frames: gray, black outside B."""
    path.parent.mkdir(parents=True, exist_ok=True)
    encoder = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "%dx%d" % A,
                                "-r", str(rate), "-i", "-", "-c:v", "libx264", "-crf", "8", "-g", "50", "-pix_fmt", "yuv420p",
                                str(path)], stdin=subprocess.PIPE)
    x, y, w, h = B
    for i in range(frames):
        small = np.random.default_rng(i).integers(40, 220, (6, 8, 3), np.uint8)
        frame = cv2.resize(small, A, interpolation=cv2.INTER_LINEAR)
        if i in ir:
            gray = np.zeros_like(frame)
            gray[y:y + h, x:x + w] = frame[y:y + h, x:x + w, :1]
            frame = gray
        encoder.stdin.write(frame.tobytes())
    encoder.stdin.close()
    assert encoder.wait() == 0


def run(raw, out, *options, code=0):
    result = subprocess.run([sys.executable, SCRIPT, raw, out, "--frame-a", *map(str, A), "--crop-b", *map(str, B),
                             "--workers", "4", *map(str, options)], capture_output=True, text=True)
    assert result.returncode == code, result.stdout + result.stderr
    return result.stdout + result.stderr


def read(path):
    capture, frames = cv2.VideoCapture(str(path)), []
    while (got := capture.read())[0]:
        frames.append(got[1].astype(float))
    return frames


def about(clip):
    return json.loads(clip.with_suffix(".json").read_text())


@pytest.mark.parametrize("name, rate, step, fps", [("a.mp4", 30, 3, 10), ("a.mp4", 25, 2, 12.5), ("a.ts", 30, 3, 10), ("a.avi", 30, 3, 10),
                                                   ("a.mkv", 30, 3, 10),
                                                   ("a.mp4", "30000/1001", 3, 10000 / 1001), ("a.mp4", 8, 1, 8)])
def test_clip_holds_exactly_the_frames_its_json_names(tmp_path, name, rate, step, fps):
    make_video(tmp_path / "raw/day" / name, rate, 70, ir=range(31, 50))
    run(tmp_path / "raw", tmp_path / "out")
    clip = tmp_path / "out/day/a.mp4"
    info, source, frames = about(clip), read(tmp_path / "raw/day" / name), read(clip)
    assert info["source_frame"] == list(range(0, 70, step))
    assert info["fps"] == pytest.approx(fps, rel=1e-3) and info["frames"] == len(frames) == len(info["modality"])
    assert cv2.VideoCapture(str(clip)).get(cv2.CAP_PROP_FPS) == pytest.approx(fps, rel=1e-3)
    x, y, w, h = B
    for frame, number in zip(frames, info["source_frame"]):
        errors = [np.abs(frame - other[y:y + h, x:x + w]).mean() for other in source]
        assert np.argmin(errors) == number and errors[number] < 4
    assert info["modality"] == ["ir" if 31 <= n < 50 else "rgb" for n in info["source_frame"]]
    seconds = np.array(info["source_seconds"])
    assert np.allclose(seconds, np.array(info["source_frame"]) / info["source_fps"], atol=0.002)


def test_cuts(tmp_path):
    make_video(tmp_path / "raw/a.mp4", 30, 120)
    make_video(tmp_path / "raw/b.mp4", 30, 30)
    (tmp_path / "cuts.csv").write_text("video,start,end\na.mp4,1,2.5\na.mp4,0:03,0:04\n")
    run(tmp_path / "raw", tmp_path / "out", "--cuts", tmp_path / "cuts.csv")
    assert sorted(p.name for p in (tmp_path / "out").glob("*.mp4")) == ["a_1-2.5s.mp4", "a_3-4s.mp4"]
    assert about(tmp_path / "out/a_1-2.5s.mp4")["source_frame"] == list(range(30, 75, 3))
    (tmp_path / "cuts.csv").write_text("nope.mp4,1,2\n")
    assert "0 videos are called nope.mp4" in run(tmp_path / "raw", tmp_path / "out", "--cuts", tmp_path / "cuts.csv", code=1)


def test_run_again_and_bad_videos(tmp_path):
    make_video(tmp_path / "raw/a.mp4", 30, 30, ir=range(30))
    (tmp_path / "raw/broken.mp4").write_bytes(b"not a video")
    said = run(tmp_path / "raw", tmp_path / "out", code=1)      # the broken one is reported, the other is made
    clip = tmp_path / "out/a.mp4"
    assert "FAILED" in said and clip.exists() and not list((tmp_path / "out").glob(".*"))
    (tmp_path / "raw/broken.mp4").unlink()

    made = clip.stat().st_mtime_ns
    assert "a: kept" in run(tmp_path / "raw", tmp_path / "out")
    # other tag limits only change the tags; other pixels never replace a clip that may be labeled already
    assert "tags updated" in run(tmp_path / "raw", tmp_path / "out", "--min-black", "1.1")
    assert set(about(clip)["modality"]) == {"rgb"}
    assert "other settings" in run(tmp_path / "raw", tmp_path / "out", "--fps", "5", code=1)
    assert clip.stat().st_mtime_ns == made

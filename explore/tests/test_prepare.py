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
    """The frame number is written in B as 8 black or white blocks, over a sliding picture, so that x264 uses B-frames and a
    frame off by one is noticed. IR frames: gray, black outside B."""
    path.parent.mkdir(parents=True, exist_ok=True)
    encoder = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "%dx%d" % A,
                                "-r", str(rate), "-i", "-", "-c:v", "libx264", "-crf", "8", "-g", "50", "-pix_fmt", "yuv420p",
                                str(path)], stdin=subprocess.PIPE)
    x, y, w, h = B
    small = np.random.default_rng(0).integers(60, 200, (8, 40, 3), np.uint8)
    wide = cv2.resize(small, (A[0] + frames, A[1]), interpolation=cv2.INTER_CUBIC)
    for i in range(frames):
        frame = wide[:, i:i + A[0]].copy()
        for bit in range(8):
            frame[y:y + 24, x + 24 * bit:x + 24 * bit + 24] = 235 if i >> bit & 1 else 40
        if i in ir:
            gray = np.zeros_like(frame)
            gray[y:y + h, x:x + w] = frame[y:y + h, x:x + w, :1]
            frame = gray
        encoder.stdin.write(frame.tobytes())
    encoder.stdin.close()
    assert encoder.wait() == 0


def numbers(clip):
    """The frame numbers written in a prepared clip."""
    return [sum(1 << bit for bit in range(8) if f[8:16, 24 * bit + 8:24 * bit + 16].mean() > 128) for f in read(clip)]


def ffmpeg(*options):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, options)], check=True)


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


@pytest.mark.parametrize("rate, step, fps", [(30, 3, 10), (25, 2, 12.5), ("30000/1001", 3, 10000 / 1001), (8, 1, 8)])
def test_clip_and_json(tmp_path, rate, step, fps):
    make_video(tmp_path / "raw/day/a.mp4", rate, 70, ir=range(31, 50))
    run(tmp_path / "raw", tmp_path / "out")
    clip = tmp_path / "out/day/a.mp4"
    info = about(clip)
    assert numbers(clip) == info["source_frame"] == list(range(0, 70, step))
    assert info["fps"] == pytest.approx(fps) and info["frames"] == len(info["modality"]) == len(info["source_frame"])
    assert cv2.VideoCapture(str(clip)).get(cv2.CAP_PROP_FPS) == pytest.approx(fps, rel=1e-3)
    assert info["modality"] == ["ir" if 31 <= n < 50 else "rgb" for n in info["source_frame"]]
    # the picture itself: same colors, same place
    x, y, w, h = B
    source = read(tmp_path / "raw/day/a.mp4")[step]
    assert np.abs(read(clip)[1] - source[y:y + h, x:x + w]).mean() < 4


@pytest.mark.parametrize("kind", ["mp4", "mkv", "avi", "ts", "mpg", "cut.mp4"])
def test_right_frames_from_every_kind_of_file(tmp_path, kind):
    """torchcodec 0.11 alone gets .avi, .ts, .mpg and the cut .mp4 wrong."""
    plain, raw = tmp_path / "plain.mp4", tmp_path / f"raw/a.{kind}"
    make_video(plain, 30, 150)
    raw.parent.mkdir()
    if kind == "mpg":
        ffmpeg("-i", plain, "-c:v", "mpeg2video", "-bf", 2, "-q:v", 2, raw)
    elif kind == "cut.mp4":
        ffmpeg("-ss", 0.7, "-i", plain, "-c", "copy", raw)      # does not start at a keyframe
    else:
        ffmpeg("-i", plain, "-c", "copy", raw)
    (tmp_path / "cuts.csv").write_text(f"{raw.name},2,3\n")
    run(tmp_path / "raw", tmp_path / "out")
    run(tmp_path / "raw", tmp_path / "cuts", "--cuts", tmp_path / "cuts.csv")
    whole, cut = numbers(tmp_path / f"out/{raw.stem}.mp4"), numbers(tmp_path / f"cuts/{raw.stem}_2-3s.mp4")
    start = 21 if kind == "cut.mp4" else 0
    assert whole == list(range(start, 150, 3))
    assert cut == list(range(start + 60, start + 90, 3))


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

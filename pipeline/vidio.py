"""vidio.py - small video helpers shared by the tools (ffmpeg pipe + OpenCV seek)."""
import json
import subprocess

import numpy as np


def probe(video):
    """-> dict(fps, frames, width, height). Counts packets, so 'frames' is exact."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                          "-show_entries", "stream=r_frame_rate,nb_read_packets,width,height",
                          "-of", "json", video], capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    num, den = (int(v) for v in s["r_frame_rate"].split("/"))
    return dict(fps=num / den, frames=int(s.get("nb_read_packets") or 0),
                width=int(s["width"]), height=int(s["height"]))


def iter_frames(video, fps, width, height, start_sec=0.0, dur_sec=None, threads=0):
    """Yield (t_sec, frame RGB uint8 (height, width, 3)) sampled at `fps`, squash-resized."""
    cmd = ["ffmpeg", "-v", "error", "-threads", str(threads)]
    if start_sec:
        cmd += ["-ss", f"{start_sec:.3f}"]
    cmd += ["-i", video]
    if dur_sec:
        cmd += ["-t", f"{dur_sec:.3f}"]
    cmd += ["-vf", f"fps={fps},scale={width}:{height}:flags=bilinear", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size, i = width * height * 3, 0
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield start_sec + i / fps, np.frombuffer(buf, np.uint8).reshape(height, width, 3)
            i += 1
    finally:
        proc.stdout.close()
        proc.wait()


def read_frames_at(video, indices):
    """{frame_index: RGB uint8 full-res frame} for a set of indices (sorted sequential read,
    with seeks across big gaps)."""
    import cv2
    want = sorted(set(int(i) for i in indices))
    out = {}
    if not want:
        return out
    cap = cv2.VideoCapture(video)
    pos = 0
    for idx in want:
        if idx < pos or idx - pos > 120:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            pos = idx
        ok, bgr = False, None
        while pos <= idx:
            ok, bgr = cap.read()
            pos += 1
            if not ok:
                break
        if ok:
            out[idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    cap.release()
    return out


def load_shots(video, shots_path=None):
    """Shots for a video: explicit path, or <video>.shots.json next to it, else None."""
    import os
    path = shots_path or (video.rsplit(".", 1)[0] + ".shots.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def modality_at(shots, frame):
    if not shots:
        return None
    for s in shots["shots"]:
        if s["start"] <= frame < s["end"]:
            return s["modality"]
    return None

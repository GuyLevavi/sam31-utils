#!/usr/bin/env python3
"""
shot_split.py - split a video into colour / IR shots (and optional hard cuts).

Decodes a tiny copy of the video (default 2 fps, 160x90) through ffmpeg and labels
every sample:
  ir          grayscale thermal (R≈G≈B -> low chroma)
  ir_palette  false-colour thermal (few colours, all on one palette curve)
  rgb         normal colour video
Runs shorter than --min-shot-sec are merged into their neighbours. Large histogram jumps
inside one modality (zoom/camera switch) can also start a new shot (--cut-on-jump).

    python shot_split.py --video in.mp4 --out in.shots.json
    python shot_split.py --video in.mp4 --debug-csv feats.csv     # tune thresholds

shots.json: {"video", "fps", "num_frames", "shots": [{"id", "start", "end", "modality",
             "ignore": [[a, b], ...]}]}   frame indices in the source video, end exclusive.
Feed it to sam31_video.py --shots (one session per shot, never across a switch).
"""
import argparse
import json
import shutil
import subprocess
import sys

import numpy as np


def probe(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                          "-show_entries", "stream=r_frame_rate,nb_read_packets,width,height",
                          "-of", "json", video], capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    num, den = (int(v) for v in s["r_frame_rate"].split("/"))
    return num / den, int(s.get("nb_read_packets") or 0)


def features(frame):
    """frame: (h, w, 3) uint8 RGB -> chroma, colour occupancy, luminance histogram.

    chroma     mean |R-G|+|G-B|: ~0 for grayscale thermal
    occupancy  number of occupied 16x16x16 colour cells (>= 0.05% of pixels): a thermal
               palette maps brightness onto a 1-D colour curve and fills few cells,
               natural colour video fills many
    """
    f = frame.astype(np.float32)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    chroma = float((np.abs(r - g) + np.abs(g - b)).mean())
    q = (frame >> 4).astype(np.int32)
    cells = np.bincount((q[..., 0] * 256 + q[..., 1] * 16 + q[..., 2]).ravel(), minlength=4096)
    occupancy = int((cells >= max(3, int(0.0005 * cells.sum()))).sum())
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    hist = np.histogram(lum, bins=32, range=(0, 256))[0].astype(np.float32)
    hist /= max(hist.sum(), 1)
    return chroma, occupancy, hist


def classify(chroma, occupancy, chroma_ir, occ_palette):
    if chroma < chroma_ir:
        return "ir"
    if occupancy <= occ_palette:
        return "ir_palette"
    return "rgb"


def runs(labels):
    out, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            out.append([labels[start], start, i])
            start = i
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True)
    p.add_argument("--out", help="default: <video>.shots.json")
    p.add_argument("--fps", type=float, default=2.0, help="analysis sample rate")
    p.add_argument("--chroma-ir", type=float, default=15.0, help="mean |R-G|+|G-B| below = grayscale IR")
    p.add_argument("--occ-palette", type=int, default=60,
                   help="occupied colour cells <= this (and colourful) = false-colour IR palette")
    p.add_argument("--min-shot-sec", type=float, default=2.0, help="merge shorter runs into neighbours")
    p.add_argument("--cut-on-jump", type=float, default=0.0,
                   help="also cut inside a modality when histogram distance > this (0=off, try 0.5)")
    p.add_argument("--ignore-sec", type=float, default=0.5, help="mark +-N s around every cut as ignore")
    p.add_argument("--debug-csv", help="write per-sample features for threshold tuning")
    a = p.parse_args()

    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not on PATH (source sam31_env.sh / sam31_env.fish)")
    fps, nframes = probe(a.video)
    w, h = 160, 90
    cmd = ["ffmpeg", "-v", "error", "-i", a.video, "-vf", f"fps={a.fps},scale={w}:{h}",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = w * h * 3
    feats, prev = [], None
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        fr = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        c, pal, hist = features(fr)
        jump = 0.0 if prev is None else float(np.sqrt(max(0.0, 1 - np.sum(np.sqrt(hist * prev)))))
        feats.append((c, pal, jump))
        prev = hist
    proc.wait()
    if not feats:
        sys.exit("no frames decoded")

    labels = [classify(c, occ, a.chroma_ir, a.occ_palette) for c, occ, _ in feats]
    # merge short runs into the longer neighbour, repeat until stable
    min_len = max(1, int(round(a.min_shot_sec * a.fps)))
    changed = True
    while changed:
        changed = False
        rs = runs(labels)
        for i, (lab, s, e) in enumerate(rs):
            if e - s < min_len and len(rs) > 1:
                left = rs[i - 1] if i > 0 else None
                right = rs[i + 1] if i + 1 < len(rs) else None
                tgt = max([x for x in (left, right) if x], key=lambda x: x[2] - x[1])[0]
                labels[s:e] = [tgt] * (e - s)
                changed = True
                break
    # sample-level cut points: modality changes + optional histogram jumps
    cuts = {s for _, s, _ in runs(labels)[1:]}
    if a.cut_on_jump > 0:
        for i, (_, _, j) in enumerate(feats):
            if j > a.cut_on_jump and all(abs(i - c) >= min_len for c in cuts):
                cuts.add(i)
    bounds = [0] + sorted(cuts) + [len(labels)]
    to_frame = lambda i: min(int(round(i / a.fps * fps)), nframes) if nframes else int(round(i / a.fps * fps))
    total = nframes or to_frame(len(labels))
    ig = int(round(a.ignore_sec * fps))
    shots = []
    for k in range(len(bounds) - 1):
        s, e = bounds[k], bounds[k + 1]
        fs, fe = to_frame(s), (to_frame(e) if k + 1 < len(bounds) - 1 else total)
        mod = max(set(labels[s:e]), key=labels[s:e].count)
        ignore = []
        if k > 0:
            ignore.append([fs, min(fs + ig, fe)])
        if k + 1 < len(bounds) - 1:
            ignore.append([max(fe - ig, fs), fe])
        shots.append(dict(id=k, start=fs, end=fe, modality=mod, ignore=ignore))

    out = a.out or a.video.rsplit(".", 1)[0] + ".shots.json"
    with open(out, "w") as f:
        json.dump(dict(video=a.video, fps=fps, num_frames=total, shots=shots), f, indent=1)
    if a.debug_csv:
        with open(a.debug_csv, "w") as f:
            f.write("t_sec,chroma,occupancy,hist_jump,label\n")
            for i, ((c, pal, j), lab) in enumerate(zip(feats, labels)):
                f.write(f"{i / a.fps:.2f},{c:.2f},{pal},{j:.3f},{lab}\n")
    summ = {}
    for s in shots:
        summ[s["modality"]] = summ.get(s["modality"], 0) + (s["end"] - s["start"]) / fps
    print(f"{len(shots)} shots -> {out} | " + ", ".join(f"{k}: {v:.0f}s" for k, v in summ.items()))


if __name__ == "__main__":
    main()

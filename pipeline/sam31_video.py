#!/usr/bin/env python3
"""
sam31_video.py - SAM 3.1 (Object Multiplex) runner for long videos.

Splits the video into chunks, runs one session per chunk, carries object IDs
across chunk boundaries, streams results to disk, and has built-in
stats / profiler / CUDA-memory-snapshot / overlay options for experiments.

Examples
  # concept: every "person", 60 s chunks
  python sam31_video.py --video in.mp4 --text person --out runs/people

  # several classes in ONE session (default for >1 --text): backbone once per frame,
  # one batched detector pass for all prompts, one shared multiplex tracker
  python sam31_video.py --video in.mp4 --text person --text "white van" --text dog \
      --max-objects 64

  # same classes as separate sessions (cost ~ N x one class; for A/B comparison)
  python sam31_video.py --video in.mp4 --text person --text dog --text-mode sessions

  # concept from exemplar boxes (pixels, x,y,w,h), with one negative box
  python sam31_video.py --video in.mp4 --text car --box 100,200,80,60 --box 900,300,90,70:0

  # SAM2-style: one instance from clicks (1=positive, 0=negative)
  python sam31_video.py --video in.mp4 --point 812,440 --point 812,520:0 --obj-id 1000

  # quick experiment: 600 frames, profile frames 200-240, memory snapshot, overlay
  python sam31_video.py --video in.mp4 --text person --max-frames 600 \\
      --profile 200:240 --mem-snapshot --vis --out runs/dbg

Outputs (in --out)
  frames.jsonl       one line per frame (per class in sessions mode): ids, cls (per object),
                     probs, boxes (normalized xywh), RLE
  stats.jsonl        fps / GPU / RSS / cgroup memory every --stats-every frames
  run.json           config + summary
  overlay_<name>.mp4 with --vis (one file in multi mode, one per class in sessions mode)
  trace.json         with --profile  (open in https://ui.perfetto.dev)
  mem_snapshot.pickle with --mem-snapshot (open in https://pytorch.org/memory_viz)
"""
import os
import sys

# Thread caps must be set before numpy/torch import. In a k8s pod, nproc shows
# the *node's* cores, so unpinned libraries oversubscribe and get CFS-throttled.
_threads = next(
    (sys.argv[i + 1] for i, a in enumerate(sys.argv[:-1]) if a == "--threads"), "8"
)
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, _threads)

# Optional bundled FFmpeg (offline kit): preload its libs before anything imports torchcodec
if os.environ.get("SAM31_FFMPEG_DIR"):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import ffmpeg_preload

    ffmpeg_preload.preload()

import argparse
import inspect
import json
import subprocess
import time
import uuid
from pathlib import Path

import cv2
import numpy as np


# ----------------------------------------------------------------------------- cli
def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    io = p.add_argument_group("input / output")
    io.add_argument("--video", required=True)
    io.add_argument("--out", default="runs/latest")
    io.add_argument("--chunk-sec", type=float, default=60,
                    help="seconds per session; 0 = whole video in one session")
    io.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = all)")
    io.add_argument("--loader", choices=["torchcodec", "cv2"], default="torchcodec",
                    help="torchcodec: lazy, fp16, no CPU peak. cv2: eager, fp32, ~18 MB RAM/frame peak")
    io.add_argument("--offload-video", action="store_true",
                    help="keep decoded frames in CPU RAM instead of VRAM")
    io.add_argument("--no-masks", action="store_true", help="skip RLE masks (ids/boxes only)")
    io.add_argument("--vis", action="store_true", help="write overlay.mp4")
    io.add_argument("--vis-scale", type=float, default=0.5)

    pr = p.add_argument_group("prompts (text/boxes = all instances of a concept; points = one instance). "
                              "--box/--point attach to the first --text class")
    pr.add_argument("--text", action="append", default=[],
                    help='noun phrase, e.g. "person". Repeat for several classes; each class '
                         'is its own session per chunk (SAM 3.1 holds one concept per session)')
    pr.add_argument("--text-mode", choices=["multi", "sessions"], default="multi",
                    help="with several --text: multi = one session for all classes (needs "
                         "sam31_multitext.py next to this script); sessions = one per class")
    pr.add_argument("--det-frames", type=int, default=0,
                    help="multi mode: frames per batched detector pass (0 = max(1, 16 // #texts))")
    pr.add_argument("--box", action="append", default=[], metavar="X,Y,W,H[:L]",
                    help="exemplar box in pixels; L=1 positive (default), 0 negative. Repeatable")
    pr.add_argument("--point", action="append", default=[], metavar="X,Y[:L]",
                    help="click in pixels for --obj-id; L=1 positive (default), 0 negative. Repeatable")
    pr.add_argument("--obj-id", type=int, default=1000,
                    help="id for the clicked instance (keep it clear of detector ids)")
    pr.add_argument("--prompt-frame", type=int, default=0, help="global frame index of the prompts")

    m = p.add_argument_group("model")
    m.add_argument("--checkpoint", help="local .pt; default downloads facebook/sam3.1")
    m.add_argument("--max-objects", type=int, default=16, help="cap on tracked objects")
    m.add_argument("--thresh", type=float, default=0.5, help="output mask probability threshold")
    m.add_argument("--compile", action="store_true", help="torch.compile + warm-up (~2x, slow start)")
    m.add_argument("--no-fa3", action="store_true", help="required on non-Hopper GPUs (A100, L40S...)")
    m.add_argument("--threads", type=int, default=int(_threads), help="set to the pod's CPU *request*")

    d = p.add_argument_group("diagnostics")
    d.add_argument("--stats-every", type=int, default=100)
    d.add_argument("--profile", metavar="START:END", help="torch.profiler window (global frames)")
    d.add_argument("--mem-snapshot", action="store_true", help="CUDA allocator history, first chunk")
    d.add_argument("--link-iou", type=float, default=0.3, help="IoU to keep an ID across chunks")

    c = p.add_argument_group("cleanup / shots (see shot_split.py, mask_clean.py)")
    c.add_argument("--clean-min-frac", type=float, default=0.05,
                   help="drop mask blobs smaller than this fraction of the largest one before "
                        "boxes/RLE/overlay (fixes giant flicker boxes; 0 = off, ~0.01 if objects "
                        "get split by occluders)")
    c.add_argument("--clean-min-px", type=int, default=0, help="also drop blobs under N pixels")
    c.add_argument("--shots", help="shots.json from shot_split.py: cut chunks frame-exactly at "
                                   "shot boundaries, never carry IDs across shots")
    c.add_argument("--modality", default="", help="with --shots: only process these, e.g. ir,ir_palette")

    a = p.parse_args()
    if not (a.text or a.box or a.point):
        p.error("give at least one of --text / --box / --point")
    a.multi = len(a.text) > 1 and a.text_mode == "multi"
    if a.multi and (a.box or a.point):
        p.error("multi-text mode takes text prompts only; use --text-mode sessions for boxes/clicks")
    return a


def parse_xy_label(s, n):
    vals, _, lab = s.partition(":")
    nums = [float(v) for v in vals.split(",")]
    if len(nums) != n:
        raise ValueError(f"expected {n} numbers in {s!r}")
    return nums, int(lab or 1)


# ----------------------------------------------------------------------------- helpers
def probe(video):
    cap = cv2.VideoCapture(video)
    info = dict(
        fps=cap.get(cv2.CAP_PROP_FPS) or 30.0,
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    )
    cap.release()
    return info


def split_video(video, chunk_sec, out_dir):
    """Keyframe-aligned split without re-encoding (fast, chunk lengths are approximate)."""
    if chunk_sec <= 0:
        return [video]
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("c_*.mp4"):
        old.unlink()
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", video, "-map", "0:v:0",
         "-c", "copy", "-f", "segment", "-segment_time", str(chunk_sec),
         "-reset_timestamps", "1", str(out_dir / "c_%05d.mp4")],
        check=True,
    )
    return sorted(str(p) for p in out_dir.glob("c_*.mp4"))


def split_by_shots(video, shots, chunk_sec, out_dir, keep_mod, threads=4):
    """Frame-exact chunks inside shots (re-encoded). -> [(path, global_offset, shot)].

    One sequential decode of the source (no seeking: ffmpeg -ss is off by a frame or
    returns nothing on MPEG-TS / non-zero start_time sources); raw frames are counted
    and piped into one encoder per chunk, so chunk k holds exactly source frames
    [st, st+n) in decode order (same indexing as ffprobe -count_packets and cv2).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("s_*.mp4"):
        old.unlink()
    fps = float(shots["fps"])
    step = max(1, int(round(chunk_sec * fps))) if chunk_sec > 0 else 1 << 30
    jobs = []                                           # (start, n, shot, path)
    for sh in shots["shots"]:
        if keep_mod and sh["modality"] not in keep_mod:
            continue
        for st in range(sh["start"], sh["end"], step):
            n = min(step, sh["end"] - st)
            if n >= 2:
                jobs.append((st, n, sh, out_dir / f"s_{sh['id']:04d}_{st:08d}.mp4"))
    if not jobs:
        return []
    s = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate", "-of", "json", video],
        capture_output=True, text=True, check=True).stdout)["streams"][0]
    W, H, rate = int(s["width"]), int(s["height"]), s["r_frame_rate"]
    pix, fsize = ("yuv420p", W * H * 3 // 2) if W % 2 == 0 and H % 2 == 0 else ("rgb24", W * H * 3)
    dec = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-threads", str(threads), "-i", video,
         "-map", "0:v:0", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", pix, "-"],
        stdout=subprocess.PIPE, bufsize=fsize * 4)
    res, n_dec = [], 0
    try:
        for st, n, sh, path in jobs:
            while n_dec < st:                           # skip frames outside kept chunks
                if len(dec.stdout.read(fsize)) < fsize:
                    raise RuntimeError(f"{video}: decoded only {n_dec} frames, chunk wants {st}")
                n_dec += 1
            enc = subprocess.Popen(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                 "-pix_fmt", pix, "-s", f"{W}x{H}", "-framerate", rate, "-i", "-",
                 "-threads", str(threads), "-c:v", "libx264", "-preset", "veryfast",
                 "-crf", "16", "-pix_fmt", "yuv420p", "-an", str(path)],
                stdin=subprocess.PIPE)
            got = 0
            while got < n:
                buf = dec.stdout.read(fsize)
                if len(buf) < fsize:
                    break
                enc.stdin.write(buf)
                got += 1
            enc.stdin.close()
            if enc.wait() != 0:
                raise RuntimeError(f"encoding {path} failed")
            n_dec += got
            if got >= 2:
                res.append((str(path), st, sh))
            if got < n:
                print(f"[chunks] source ended at frame {n_dec} (shots.json expected {sh['end']})")
                break
    finally:
        dec.kill()                                      # we may stop before EOF
        dec.wait()
        dec.stdout.close()
    return res


def start_session(pred, path, loader, offload_video):
    """Open a session, passing only kwargs the SAM 3.1 init_state accepts.

    The stock start_session always forwards offload_state_to_cpu, which the 3.1
    init_state doesn't take, and it can't select the torchcodec loader. This
    goes one level down and registers the session the same way.
    """
    kw = dict(resource_path=path, offload_video_to_cpu=offload_video,
              async_loading_frames=True,
              use_torchcodec=loader == "torchcodec", use_cv2=loader == "cv2")
    params = inspect.signature(pred.model.init_state).parameters
    state = pred.model.init_state(**{k: v for k, v in kw.items() if k in params})
    sid, now = uuid.uuid4().hex, time.time()
    pred._all_inference_states[sid] = dict(
        state=state, session_id=sid, start_time=now, last_use_time=now)
    return sid, state


def mask_to_point(mask):
    """Most-interior pixel of a mask, normalized (x, y). Used to carry objects across chunks."""
    m = mask.astype(np.uint8)
    if m.sum() < 20:
        return None
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    y, x = np.unravel_index(int(dt.argmax()), dt.shape)
    return [float(x) / m.shape[1], float(y) / m.shape[0]]


class IdLinker:
    """Maps per-session ids to global ids. Objects that appear early in a new chunk are
    matched by IoU against the previous chunk's last frame."""

    def __init__(self, iou_thr, window):
        self.iou_thr, self.window, self.next_gid = iou_thr, window, 0
        self.map, self.prev, self.claimed, self.fixed = {}, {}, set(), set()

    def start_chunk(self, prev_last_small, fixed_ids):
        self.map, self.claimed = {}, set()
        self.prev, self.fixed = prev_last_small, set(fixed_ids)

    def resolve(self, lid, small, local_f, cls=None, gid_cls=None):
        if lid in self.fixed:          # point-prompted / carried objects keep their id
            return lid
        if lid in self.map:
            return self.map[lid]
        gid, best = None, self.iou_thr
        if local_f < self.window:
            for g, m in self.prev.items():
                if g in self.claimed or g in self.fixed:
                    continue
                if cls is not None and gid_cls is not None and gid_cls.get(g) != cls:
                    continue
                inter = np.logical_and(m, small).sum()
                if inter:
                    iou = inter / np.logical_or(m, small).sum()
                    if iou >= best:
                        gid, best = g, iou
        if gid is None:
            while self.next_gid in self.fixed:
                self.next_gid += 1
            gid, self.next_gid = self.next_gid, self.next_gid + 1
        else:
            self.claimed.add(gid)
        self.map[lid] = gid
        return gid


def read_mem_gb():
    rss = cg = None
    try:
        with open("/proc/self/status") as f:
            rss = next(int(l.split()[1]) for l in f if l.startswith("VmRSS")) / 1e6
    except Exception:
        pass
    for path in ("/sys/fs/cgroup/memory.current",                       # cgroup v2
                 "/sys/fs/cgroup/memory/memory.usage_in_bytes"):        # cgroup v1
        try:
            cg = int(open(path).read()) / 1e9   # what the k8s limit is enforced against
            break
        except Exception:
            pass
    return rss, cg


# ----------------------------------------------------------------------------- main
class Track:
    """One concept. SAM 3.1 keeps one text prompt per session (a new text prompt resets it),
    so every track gets its own session per chunk, its own id space and its own linker."""

    def __init__(self, name, text, boxes, box_labels, clicks, obj_id, link_iou, window, texts=None):
        self.name, self.text = name, text
        self.texts = texts                                 # multi mode: all prompts, one session
        self.gid_cls = {}                                  # global id -> class name
        self.boxes, self.box_labels = boxes, box_labels
        self.clicks, self.obj_id = clicks, obj_id          # clicks: (points, labels) or None
        self.linker = IdLinker(link_iou, window)
        self.prev_last, self.carried = {}, set()
        self.alive, self.done, self.writer = True, 0, None


def slug(s):
    return "".join(c if c.isalnum() else "_" for c in s)[:40]


def main():
    a = parse_args()
    if a.loader == "torchcodec":
        try:
            import torchcodec
        except ImportError:
            sys.exit("torchcodec is not installed: install it or run with --loader cv2")
        tc = tuple(int(x) for x in torchcodec.__version__.split("+")[0].split(".")[:2])
        if tc >= (0, 12):
            sys.exit(f"torchcodec {torchcodec.__version__} dropped the private API sam3 uses; "
                     "install torchcodec<=0.11 (torch<=2.11) or run with --loader cv2")
    import torch
    from sam3.model_builder import build_sam3_multiplex_video_predictor
    from sam3.visualization_utils import render_masklet_frame

    torch.set_num_threads(a.threads)
    cv2.setNumThreads(max(1, a.threads // 2))
    rle_encode = None
    if not a.no_masks:
        try:
            from pycocotools import mask as mask_utils
            rle_encode = mask_utils.encode
        except ImportError:
            sys.exit("pip install pycocotools  (or pass --no-masks)")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    src = probe(a.video)
    W, H, fps = src["width"], src["height"], src["fps"]
    print(f"[src] {W}x{H} @ {fps:.2f} fps, ~{src['frames']} frames")

    boxes = [parse_xy_label(s, 4) for s in a.box]
    boxes_norm = [[min(max(v, 0.0), 1.0) for v in (x / W, y / H, w / W, h / H)]
                  for (x, y, w, h), _ in boxes]
    box_labels = [lab for _, lab in boxes]
    clicks = [parse_xy_label(s, 2) for s in a.point]
    user_points = ([[x / W, y / H] for (x, y), _ in clicks], [lab for _, lab in clicks])

    window = max(30, int(fps))
    tracks = []
    if a.multi:
        import sam31_multitext as mt
        tracks.append(Track(name="multi", text=a.text[0], boxes=[], box_labels=[], clicks=None,
                            obj_id=a.obj_id, link_iou=a.link_iou, window=window, texts=a.text))
    for i, text in enumerate([] if a.multi else (a.text or [None])):
        first = i == 0
        tracks.append(Track(
            name=text or "visual", text=text,
            boxes=boxes_norm if first else [], box_labels=box_labels if first else [],
            clicks=user_points if first and clicks else None, obj_id=a.obj_id,
            link_iou=a.link_iou, window=window))
    print(f"[tracks] {[t.name for t in tracks]}  (one session per track per chunk)")

    t0 = time.time()
    pred = build_sam3_multiplex_video_predictor(
        checkpoint_path=a.checkpoint, max_num_objects=a.max_objects,
        use_fa3=not a.no_fa3, compile=a.compile, warm_up=a.compile,
        default_output_prob_thresh=a.thresh, async_loading_frames=True)
    if a.multi:
        mt.enable_multitext(pred, frames_per_det_batch=a.det_frames or None)
    print(f"[model] built in {time.time() - t0:.1f}s, "
          f"{torch.cuda.memory_allocated() / 1e9:.2f} GB allocated")

    from mask_clean import BoxJumpGuard, clean_outputs
    if a.shots:
        shots = json.loads(Path(a.shots).read_text())
        keep = {m.strip() for m in a.modality.split(",") if m.strip()}
        plan = split_by_shots(a.video, shots, a.chunk_sec, out / "chunks", keep)
        print(f"[chunks] {len(plan)} frame-exact chunks in "
              f"{len({sh['id'] for _, _, sh in plan})}/{len(shots['shots'])} shots")
    else:
        plan = [(cp, None, None) for cp in split_video(a.video, a.chunk_sec, out / "chunks")]
        print(f"[chunks] {len(plan)}")
    chunks = [cp for cp, _, _ in plan]
    guards = {tr.name: BoxJumpGuard() for tr in tracks}
    cur_shot = {"sh": None}

    f_frames = open(out / "frames.jsonl", "w")
    f_stats = open(out / "stats.jsonl", "w")
    vw, vh = int(W * a.vis_scale) // 2 * 2, int(H * a.vis_scale) // 2 * 2
    if a.vis:
        for tr in tracks:
            tr.writer = cv2.VideoWriter(str(out / f"overlay_{slug(tr.name)}.mp4"),
                                        cv2.VideoWriter_fourcc(*"mp4v"), fps, (vw, vh))

    prof_range = tuple(int(x) for x in a.profile.split(":")) if a.profile else None
    prof = {"p": None}
    if a.mem_snapshot:
        torch.cuda.memory._record_memory_history(max_entries=200_000)
    open_sid = {"sid": None}

    def run_chunk(tr, ci, chunk, offset, profile_this):
        """One session: open, prompt, propagate, close. Returns frames in chunk, or None to skip."""
        t = time.time()
        sid, state = start_session(pred, chunk, a.loader, a.offload_video)
        open_sid["sid"] = sid
        n_local = state["num_frames"]
        if offset + n_local <= a.prompt_frame:               # chunk is before the prompt
            pred.handle_request(dict(type="close_session", session_id=sid))
            open_sid["sid"] = None
            return n_local
        first = offset <= a.prompt_frame
        pf = a.prompt_frame - offset if first else 0
        torch.cuda.reset_peak_memory_stats()

        # prompts: text/boxes reset the session, so they go before any clicks
        fixed = set()
        if tr.texts:
            mt.set_text_prompts(pred, sid, tr.texts, frame_index=pf)
        elif tr.text or (first and tr.boxes):
            req = dict(type="add_prompt", session_id=sid, frame_index=pf)
            if tr.text:
                req["text"] = tr.text
            if first and tr.boxes:
                req["bounding_boxes"], req["bounding_box_labels"] = tr.boxes, tr.box_labels
            pred.handle_request(req)
        if first and tr.clicks:
            pts, labs = tr.clicks
            pred.handle_request(dict(type="add_prompt", session_id=sid, frame_index=pf,
                                     points=pts, point_labels=labs, obj_id=tr.obj_id))
            fixed.add(tr.obj_id)
        if not first:
            # carry objects text can't re-find: clicked ones, or everything if there's no text
            for g, m in tr.prev_last.items():
                if tr.text and g not in tr.carried:
                    continue
                pt = mask_to_point(m)
                if pt is not None:
                    pred.handle_request(dict(type="add_prompt", session_id=sid, frame_index=0,
                                             points=[pt], point_labels=[1], obj_id=int(g)))
                    fixed.add(int(g))
            if not tr.text and not fixed:
                print(f"[{tr.name}] nothing left to track, stopping this track")
                tr.alive = False
                pred.handle_request(dict(type="close_session", session_id=sid))
                open_sid["sid"] = None
                return n_local
        tr.carried = set(fixed)
        tr.linker.start_chunk({g: m[::4, ::4] for g, m in tr.prev_last.items()}, fixed)
        t_open = time.time() - t

        cap = cv2.VideoCapture(chunk) if tr.writer else None
        cursor, last, ok = 0, {}, False
        win_t, win_n = time.time(), 0
        for r in pred.handle_stream_request(dict(
                type="propagate_in_video", session_id=sid, start_frame_index=pf,
                propagation_direction="forward", evict_cached_frame_outputs=True)):
            lf, o = r["frame_index"], r["outputs"]
            g = offset + lf
            if a.clean_min_frac > 0 or a.clean_min_px > 0:
                o = clean_outputs(o, a.clean_min_frac, a.clean_min_px)
            masks = o["out_binary_masks"]
            if tr.texts:
                cmap = mt.object_classes(pred, sid)
                names = [tr.texts[cmap.get(int(lid), 0)] for lid in o["out_obj_ids"]]
            else:
                names = [tr.name] * len(o["out_obj_ids"])
            gids = [tr.linker.resolve(int(lid), masks[i][::4, ::4], lf, names[i], tr.gid_cls)
                    for i, lid in enumerate(o["out_obj_ids"])]
            tr.gid_cls.update(zip(gids, names))
            last = {gid: masks[i] for i, gid in enumerate(gids)}

            rec = dict(f=g, ids=gids, cls=names,
                       p=np.round(np.asarray(o["out_probs"], dtype=np.float64), 3).tolist(),
                       box=np.round(np.asarray(o["out_boxes_xywh"], dtype=np.float64), 5).tolist())
            rec["suspect"] = guards[tr.name].update(gids, rec["box"])
            if cur_shot["sh"] is not None:
                rec["shot"], rec["mod"] = cur_shot["sh"]["id"], cur_shot["sh"]["modality"]
            if rle_encode is not None and len(gids):
                rles = rle_encode(np.asfortranarray(masks.transpose(1, 2, 0).astype(np.uint8)))
                rec["rle"] = [dict(size=rr["size"], counts=rr["counts"].decode()) for rr in rles]
            f_frames.write(json.dumps(rec) + "\n")

            if tr.writer:
                while cursor <= lf:
                    ok, bgr = cap.read()
                    cursor += 1
                if ok:
                    img = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (vw, vh))
                    vis_o = dict(o, out_obj_ids=np.array(gids, dtype=np.int64))
                    tr.writer.write(cv2.cvtColor(
                        render_masklet_frame(img, vis_o, frame_idx=g), cv2.COLOR_RGB2BGR))

            if profile_this and prof_range and g == prof_range[0] and prof["p"] is None:
                from torch.profiler import ProfilerActivity, profile
                prof["p"] = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                                    profile_memory=True, record_shapes=True)
                prof["p"].__enter__()
            if prof["p"] is not None and g >= prof_range[1]:
                torch.cuda.synchronize()
                prof["p"].__exit__(None, None, None)
                prof["p"].export_chrome_trace(str(out / "trace.json"))
                for key in ("device_time_total", "cuda_time_total"):
                    try:
                        print(prof["p"].key_averages().table(sort_by=key, row_limit=25))
                        break
                    except Exception:
                        pass
                prof["p"] = None

            tr.done += 1
            win_n += 1
            if tr.done % a.stats_every == 0:
                rss, cg = read_mem_gb()
                s = dict(cls=tr.name, frame=g, chunk=ci,
                         fps=round(win_n / (time.time() - win_t), 2), n_obj=len(gids),
                         gpu_alloc_gb=round(torch.cuda.memory_allocated() / 1e9, 2),
                         gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                         gpu_reserved_gb=round(torch.cuda.memory_reserved() / 1e9, 2),
                         rss_gb=rss and round(rss, 2), cgroup_gb=cg and round(cg, 2))
                print("[stats]", s)
                f_stats.write(json.dumps(s) + "\n")
                f_stats.flush()
                win_t, win_n = time.time(), 0
            if a.max_frames and tr.done >= a.max_frames:
                tr.alive = False
                break

        if cap:
            cap.release()
        tr.prev_last = last
        pred.handle_request(dict(type="close_session", session_id=sid))
        open_sid["sid"] = None
        print(f"[chunk {ci} | {tr.name}] {n_local} frames, open+prompt {t_open:.1f}s, "
              f"peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        return n_local

    t_run, offset = time.time(), 0
    try:
        for ci, (chunk, start, shot) in enumerate(plan):
            n_local = None
            if start is not None:
                offset = start
                if cur_shot["sh"] is None or shot["id"] != cur_shot["sh"]["id"]:
                    for tr in tracks:          # new shot: nothing carries over, fresh IDs
                        tr.prev_last, tr.carried = {}, set()
                    guards.update({tr.name: BoxJumpGuard() for tr in tracks})
                cur_shot["sh"] = shot
            for ti, tr in enumerate(tracks):
                if tr.alive:
                    n_local = run_chunk(tr, ci, chunk, offset, profile_this=ti == 0)
            if ci == 0 and a.mem_snapshot:
                torch.cuda.memory._dump_snapshot(str(out / "mem_snapshot.pickle"))
                torch.cuda.memory._record_memory_history(enabled=None)
            if n_local is None or not any(t.alive for t in tracks):
                break
            if start is None:
                offset += n_local
    finally:
        if open_sid["sid"] is not None:
            pred.handle_request(dict(type="close_session", session_id=open_sid["sid"]))
        f_frames.close()
        f_stats.close()
        for tr in tracks:
            if tr.writer:
                tr.writer.release()
        elapsed = time.time() - t_run
        frames = max((t.done for t in tracks), default=0)
        summary = dict(args=vars(a), source=src, chunks=len(plan),
                       tracks={t.name: t.done for t in tracks},
                       seconds=round(elapsed, 1),
                       video_fps=round(frames / max(elapsed, 1e-9), 2))
        (out / "run.json").write_text(json.dumps(summary, indent=2))
        n_cls = len(a.text) if a.multi else len(tracks)
        print(f"[done] {frames} video frames x {n_cls} classes in {elapsed:.0f}s "
              f"({summary['video_fps']} video-fps) -> {out}")


if __name__ == "__main__":
    main()

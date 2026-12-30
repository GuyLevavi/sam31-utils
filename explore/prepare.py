"""Turn raw videos into clips for the labeler and FiftyOne: tag every frame RGB or IR, crop to B, thin to about 10 fps.

    python prepare.py /data/raw /data/clips --frame-a 1920 1080 --crop-b 360 140 1200 800
    python prepare.py ... --cuts cuts.csv       # only these pieces; lines of video,start,end (seconds or m:ss)

Every clip gets a .json of the same name, described in README.md. Run it again after adding videos: finished clips are kept.
"""
import argparse
import csv
import ctypes
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path

import numpy as np

VIDEO_TYPES = {".mp4", ".mov", ".avi", ".mkv", ".ts", ".m4v", ".mpg", ".mpeg"}
BATCH = 8       # frames held in memory per worker; a 4K frame is 25 MB


def measure(frames: np.ndarray, crop: tuple[int, int, int, int], black_level: int) -> tuple[np.ndarray, np.ndarray]:
    """For full frames (n, height, width, 3): the share of black pixels outside B, and the mean color inside it."""
    x, y, w, h = crop
    outside = np.ones(frames.shape[1:3], bool)
    outside[y:y + h, x:x + w] = False
    some = frames[:, ::4, ::4]      # every 4th pixel each way is plenty for two averages
    black = (some.max(axis=3) <= black_level)[:, outside[::4, ::4]].mean(axis=1)
    inside = frames[:, y:y + h:4, x:x + w:4]
    return black, (inside.max(axis=3) - inside.min(axis=3)).mean(axis=(1, 2))


def modality(black: float, color: float, min_black: float, max_color: float) -> str:
    """IR leaves A black outside B and has no color. Black outside but colored inside is unsure, e.g. a color palette."""
    return "rgb" if black < min_black else "ir" if color <= max_color else "unsure"


def usable_cpus() -> int:
    """CPUs this container may use. A pod sees all of the host's, but its cgroup allows fewer."""
    cpus = float(len(os.sched_getaffinity(0)))
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
    except OSError:
        try:
            quota, period = (Path(f"/sys/fs/cgroup/cpu/cpu.cfs_{k}_us").read_text() for k in ("quota", "period"))
        except OSError:
            quota, period = "max", "1"
    if quota != "max" and int(quota) > 0:
        cpus = min(cpus, int(quota) / int(period))
    return max(1, int(cpus))


def load_ffmpeg() -> None:
    """Use the SAM kit's FFmpeg if its environment is loaded, and stop early if anything is missing."""
    kit = os.environ.get("SAM31_FFMPEG_DIR")
    if kit:
        os.environ["PATH"] = f"{kit}/bin{os.pathsep}{os.environ['PATH']}"
        for name in ("avutil", "swresample", "swscale", "avcodec", "avformat", "avfilter", "avdevice"):
            for path in Path(kit, "lib").glob(f"lib{name}.so.??"):
                ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
    try:
        encoders = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        encoders = ""
    if "libx264 " not in encoders:
        sys.exit("No ffmpeg command with libx264 found. On the pod: source sam31_env.sh (or .fish) from the SAM kit first.")
    import torch
    import torchcodec.decoders  # noqa: F401 - fails here, not once per video
    torch.set_num_threads(1)    # the parallelism is one worker per video


def seconds(text: str) -> float:
    """90, 1:30 or 0:01:30."""
    total = 0.0
    for part in text.strip().split(":"):
        total = total * 60 + float(part)
    return total


def plan(raw: Path, out: Path, cuts: Path | None) -> list[tuple[Path, Path, float, float | None]]:
    """(video, clip to write, start, end) for everything to make, biggest video first so that none is left for last."""
    root = raw.parent if raw.is_file() else raw
    videos = [raw] if raw.is_file() else sorted(p for p in raw.rglob("*") if p.suffix.lower() in VIDEO_TYPES)
    if not videos:
        sys.exit(f"No videos in {raw}")
    pieces = [(video, 0.0, None) for video in videos]
    if cuts:
        pieces = []
        for number, row in enumerate(csv.reader(cuts.read_text(encoding="utf-8-sig").splitlines()), 1):
            if not row or row[0].strip() in ("video", ""):
                continue
            try:
                name, start, end = row[0].strip(), seconds(row[1]), seconds(row[2])
            except (IndexError, ValueError):
                sys.exit(f"{cuts} line {number}: expected video,start,end")
            found = [v for v in videos if name in (v.name, str(v.relative_to(root)))]
            if len(found) != 1 or end <= start:
                sys.exit(f"{cuts} line {number}: " + ("end is not after start" if found[1:] == [] and found else
                                                     f"{len(found)} videos are called {name}"))
            pieces.append((found[0], start, end))
    jobs = {}
    for video, start, end in pieces:
        name = video.stem if end is None else f"{video.stem}_{start:g}-{end:g}s"
        clip = out / video.relative_to(root).parent / f"{name}.mp4"
        if clip in jobs:
            sys.exit(f"{video} and {jobs[clip][0]} would both become {clip}")
        jobs[clip] = (video, clip, start, end)
    return sorted(jobs.values(), key=lambda job: -job[0].stat().st_size)


def prepare(video: Path, clip: Path, start: float, end: float | None, args: argparse.Namespace, threads: int) -> str:
    """Make one clip and its .json. Returns what happened, for the progress line."""
    settings = {"source": str(video), "start": start, "end": end, "frame_a": args.frame_a, "crop_b": args.crop_b,
                "target_fps": args.fps, "crf": args.crf, "black_level": args.black_level}
    tag = lambda black, color: [modality(b, c, args.min_black, args.max_color) for b, c in zip(black, color)]  # noqa: E731
    about = clip.with_suffix(".json")
    if clip.exists() or about.exists():
        info = json.loads(about.read_text()) if clip.exists() and about.exists() else {}
        if info.get("settings") != settings:
            raise ValueError(f"{clip} exists but was made with other settings; choose another output folder")
        tags = tag(info["outside_black"], info["color"])
        if tags == info["modality"]:
            return "kept"
        write_json(about, {**info, "modality": tags})
        return "kept, tags updated"

    stream, stamps = inspect(video)
    if [stream["width"], stream["height"]] != args.frame_a:
        raise ValueError(f"is {stream['width']}x{stream['height']}, but frame A is {args.frame_a[0]}x{args.frame_a[1]}")
    rate = stream["rate"]
    step = max(1, round(rate / Fraction(args.fps)))     # every Nth frame: even gaps, unlike exactly 10 fps from 25
    first, last = round(start * rate), round(end * rate) if end else None
    source = {"source": str(video), "source_fps": float(rate), "step": step, "fps": float(rate / step), "crop_b": args.crop_b}

    clip.parent.mkdir(parents=True, exist_ok=True)
    try:
        # Jumping to a piece saves decoding all that comes before it. A whole video is just as quick in order.
        if not first or not stamps:
            raise Unreliable
        batches = jump(video, stamps, range(first, min(last, len(stamps)), step), threads)
        black, color = encode(batches, clip, rate / step, args, threads)
    except Unreliable:
        batches = in_order(video, stream, first, last, step, threads)
        black, color = encode(batches, clip, rate / step, args, threads)

    tags, numbers = tag(black, color), range(first, first + step * len(black), step)
    write_json(about, {"version": 1, **source, "frames": len(tags), "source_frame": list(numbers),
                       "source_seconds": [round(float(n / rate), 3) for n in numbers], "modality": tags,
                       "outside_black": black, "color": color, "settings": settings})
    counts = ", ".join(f"{tags.count(t)} {t}" for t in ("rgb", "ir", "unsure") if t in tags)
    return f"{len(tags)} frames at {float(rate / step):g} fps ({counts})"


class Unreliable(Exception):
    """torchcodec would return, or has returned, other frames than asked for."""


def inspect(video: Path) -> tuple[dict, list[float]]:
    """The video stream's width, height and frame rate, and every frame's time stamp. No stamps if frames cannot be counted by them."""
    done = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                           "stream=width,height,avg_frame_rate,r_frame_rate:packet=pts_time,dts_time,flags", "-of", "json", str(video)],
                          capture_output=True, text=True)
    info = json.loads(done.stdout or "{}")
    if not info.get("streams"):
        raise ValueError(f"cannot be read: {done.stderr.strip()[-200:]}")
    stream, packets = info["streams"][0], info.get("packets", [])
    # Headers can be wrong (.avi with B-frames says 60 for 30 fps), so take the one that agrees with the frames themselves
    times = [float(p["dts_time"]) for p in packets if "dts_time" in p] or [0.0]
    measured = (len(packets) - 1) / (max(times) - min(times)) if max(times) > min(times) else 0
    rates = [Fraction(stream[k]) for k in ("avg_frame_rate", "r_frame_rate") if not stream[k].endswith("/0")]
    rate = min(rates, key=lambda r: abs(r - measured), default=0) if measured else max(rates[:1], default=0)
    if measured and abs(rate - measured) > 0.02 * measured:
        rate = Fraction(measured).limit_denominator(1001)
    if not rate:
        raise ValueError("has no frame rate")
    # A video cut without re-encoding can start with frames that no player shows
    counted = packets and "K" in packets[0]["flags"] and all("pts_time" in p and "D" not in p["flags"] for p in packets)
    return {**stream, "rate": rate}, sorted(float(p["pts_time"]) for p in packets) if counted else []


def jump(video: Path, stamps: list[float], numbers: range, threads: int):
    """Batches of the frames with these numbers, from torchcodec. Version 0.11 silently returns wrong frames from some files
    (seen in .ts, .mpg, .avi and cut .mp4, up to 49 frames off), so each frame's time stamp is checked."""
    from torchcodec.decoders import VideoDecoder
    if not numbers:
        raise ValueError("ends before this piece starts")
    try:
        decoder = VideoDecoder(str(video), dimension_order="NHWC", num_ffmpeg_threads=threads, seek_mode="exact")
        for i in range(0, len(numbers), BATCH):
            some = numbers[i:i + BATCH]
            batch = decoder.get_frames_in_range(some.start, some[-1] + 1, some.step)
            if not np.allclose(batch.pts_seconds.numpy(), [stamps[n] for n in some], rtol=0, atol=0.002):
                raise Unreliable
            yield batch.data.numpy()
    except (RuntimeError, IndexError) as error:
        raise Unreliable from error


def in_order(video: Path, stream: dict, first: int, last: int | None, step: int, threads: int):
    """Batches of every `step`-th frame, by letting ffmpeg decode from the start and count."""
    size = (stream["height"], stream["width"], 3)
    command = ["ffmpeg", "-v", "error", "-noautorotate", "-threads", str(threads), "-i", str(video), "-map", "0:v:0", "-vf",
               f"select='gte(n,{first})*not(mod(n-{first},{step}))'", "-fps_mode", "passthrough"]
    if last is not None:
        command += ["-frames:v", str(len(range(first, last, step)))]
    with tempfile.TemporaryFile("w+") as errors:
        decoder = subprocess.Popen([*command, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, stderr=errors)
        try:
            found = False
            while data := decoder.stdout.read(BATCH * int(np.prod(size))):
                found = True
                yield np.frombuffer(data, np.uint8).reshape(-1, *size)
            if decoder.wait() or not found:
                errors.seek(0)
                raise ValueError(f"has no readable frames here. {errors.read().strip()[-300:]}")
        finally:
            decoder.kill()
            decoder.wait()
            decoder.stdout.close()


def encode(batches, clip: Path, rate: Fraction, args: argparse.Namespace, threads: int) -> tuple[list, list]:
    """Measure, crop and compress full frames into `clip`. Returns the measurements for every frame."""
    x, y, w, h = args.crop_b
    part = clip.with_name(f".{clip.name}.part")         # hidden, so that no tool opens a half-written clip
    black, color = [], []
    with tempfile.TemporaryFile("w+") as errors:
        encoder = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(rate),
             "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-pix_fmt", "yuv420p", "-colorspace", "bt709",
             "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
             # ultrafast at a low crf: bigger files, but the quickest and the sharpest on small targets. A keyframe
             # every 10 frames makes jumping around in the labeler quick.
             "-c:v", "libx264", "-preset", "ultrafast", "-crf", str(args.crf), "-g", "10", "-threads", str(threads),
             "-movflags", "+faststart", "-f", "mp4", str(part)], stdin=subprocess.PIPE, stderr=errors)
        try:
            for frames in batches:
                b, c = measure(frames, args.crop_b, args.black_level)
                black += b.round(4).tolist()
                color += c.round(2).tolist()
                encoder.stdin.write(np.ascontiguousarray(frames[:, y:y + h, x:x + w]))
            encoder.stdin.close()
        except BrokenPipeError:
            pass                                        # ffmpeg stopped; its own message is below
        except BaseException:
            encoder.kill()
            encoder.wait()
            part.unlink(missing_ok=True)
            raise
        if encoder.wait():
            errors.seek(0)
            part.unlink(missing_ok=True)
            raise RuntimeError(f"ffmpeg: {errors.read().strip()[-300:]}")

    part.rename(clip)
    return black, color


def write_json(path: Path, content: dict) -> None:
    part = path.with_name(f".{path.name}.part")
    part.write_text(json.dumps(content))
    part.rename(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("raw", type=Path, help="a video, or a folder of videos (searched recursively)")
    parser.add_argument("out", type=Path, help="folder for the clips; subfolders are kept")
    parser.add_argument("--frame-a", type=int, nargs=2, required=True, metavar=("WIDTH", "HEIGHT"), help="full video frame")
    parser.add_argument("--crop-b", type=int, nargs=4, required=True, metavar=("LEFT", "TOP", "WIDTH", "HEIGHT"),
                        help="the box inside A that IR fills; even width and height")
    parser.add_argument("--fps", type=float, default=10, help="about this many frames per second (default 10)")
    parser.add_argument("--cuts", type=Path, help="CSV of video,start,end: make only these pieces")
    parser.add_argument("--workers", type=int, default=usable_cpus(), help="videos at a time (default: usable CPUs, %(default)s)")
    parser.add_argument("--crf", type=int, default=16, help="compression, lower is better and bigger (default 16)")
    parser.add_argument("--black-level", type=int, default=20, help="a pixel this dark (0-255) counts as black (default 20)")
    parser.add_argument("--min-black", type=float, default=0.9, help="share of black outside B that makes a frame IR (default 0.9)")
    parser.add_argument("--max-color", type=float, default=8, help="mean color (max - min of R, G, B) IR may have (default 8)")
    args = parser.parse_args()

    x, y, w, h = args.crop_b
    a_width, a_height = args.frame_a
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > a_width or y + h > a_height or w % 2 or h % 2:
        parser.error(f"--crop-b ({w}x{h} at {x},{y}) must lie inside {a_width}x{a_height}, with an even width and height")
    if (w, h) == (a_width, a_height):
        parser.error("--crop-b is all of A, so nothing is left outside it to recognize IR by")
    if args.fps <= 0 or args.workers < 1:
        parser.error("--fps and --workers must be above 0")
    load_ffmpeg()

    jobs = plan(args.raw.resolve(), args.out.resolve(), args.cuts)
    workers = min(args.workers, len(jobs))
    threads = max(1, args.workers // workers)           # fewer videos than CPUs: give each video more
    print(f"{len(jobs)} clips, {workers} at a time", flush=True)
    begin, failed = time.time(), 0
    with ThreadPoolExecutor(workers) as pool:           # threads are enough: decoding and encoding run outside Python
        running = {pool.submit(prepare, *job, args, threads): job for job in jobs}
        try:
            for done, future in enumerate(as_completed(running), 1):
                video, clip = running[future][:2]
                try:
                    text = future.result()
                except Exception as error:  # noqa: BLE001 - one bad video must not stop the others
                    failed += 1
                    text = f"FAILED: {video} {str(error).splitlines()[0] if str(error) else type(error).__name__}"
                print(f"[{done}/{len(jobs)}, {time.time() - begin:.0f} s] {clip.stem}: {text}", flush=True)
        except KeyboardInterrupt:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    print(f"Done in {time.time() - begin:.0f} s: {len(jobs) - failed} clips in {args.out}" + (f", {failed} FAILED" if failed else ""))
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()

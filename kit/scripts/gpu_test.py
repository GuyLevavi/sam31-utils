#!/usr/bin/env python3
"""gpu_test.py - the labeler's SAM service on the real model, checked against known masks (run via gpu_test.sh).

Twenty discs move over a noisy background. Every step below is one the labeler does; a step fails if it raises or if its
masks do not match the discs. The step before the last goes through SAM's own session (SAM_TRACK_FROM_MASKS=false), which is where
most of services/sam_patches.py matters.
"""
import argparse
import shutil
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch

from app.config import get_settings
from app.services.annotation_store import AnnotationStore
from app.services.sam_check import check_sam3
from app.services.sam_service import SAMService
from app.services.video_source import decoder_status
from app.utils.mask import save_mask_png

WIDTH, HEIGHT, FRAMES, RADIUS = 1280, 720, 48, 38
OBJECTS = range(1, 21)  # more than one bucket of 16
GOOD = 0.7              # overlap (IoU) with the disc that counts as found

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--log', help='also write the results to this file')
args = ap.parse_args()
work = Path(tempfile.mkdtemp(prefix='gpu_test_'))
lines: list[str] = []
failed: list[str] = []


def say(text: str) -> None:
    lines.append(text)
    print(text, flush=True)


def center(o: int, frame: int) -> tuple[int, int]:
    column, row = (o - 1) % 5, (o - 1) // 5
    return 130 + column * 230 + 2 * frame, 100 + row * 170 + (frame // 2 if o % 2 else -(frame // 2))


def disc(o: int, frame: int) -> np.ndarray:
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.circle(mask, center(o, frame), RADIUS, 1, -1)
    return mask.astype(bool)


def overlap(found: np.ndarray | None, truth: np.ndarray) -> float:
    return 0.0 if found is None else float((found & truth).sum() / (found | truth).sum())


def make_clip() -> tuple[Path, Path]:
    frames = work / 'frames'
    frames.mkdir()
    video = work / 'clip.mp4'
    noise = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 120, (HEIGHT, WIDTH), np.uint8), (0, 0), 3)
    as_video = decoder_status()['mode'] == 'video'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 10, (WIDTH, HEIGHT)) if as_video else None
    for frame in range(FRAMES):
        picture = noise.copy()
        for o in OBJECTS:
            cv2.circle(picture, center(o, frame), RADIUS, 200 + o * 2, -1)
        picture = cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR)
        if writer:
            writer.write(picture)
        else:
            cv2.imwrite(str(frames / f'{frame:06d}.jpg'), picture)
    if writer:
        writer.release()
    say(f'       clip read {"from the video with torchcodec" if as_video else "as JPEG frames: " + str(decoder_status()["reason"])}')
    return frames, video


def step(name: str):
    """Runs the function under it at once; it returns a line to show, and raises or asserts if the step failed."""
    def run(function):
        began = time.time()
        try:
            detail, good = function(), True
        except Exception as exc:
            if not isinstance(exc, AssertionError):
                traceback.print_exc()
            detail, good = f'{type(exc).__name__}: {exc}', False
            failed.append(name)
        say(f'{"ok    " if good else "FAIL  "} {name}: {detail}  ({time.time() - began:.1f} s)')
        return good
    return run


def click(frame: int, o: int, points: list[tuple[int, int, int]], prior: np.ndarray | None = None, **extra) -> np.ndarray | None:
    found = service.segment_frame('p', session, frame, '', o, points=[{'x': x, 'y': y, 'label': label} for x, y, label in points],
                                  image_size=[HEIGHT, WIDTH], **({} if prior is None else {'prior': prior}), **extra)
    return found[0]['mask'] if found else None


def seeds(frame: int, objects) -> tuple[int, dict[int, str]]:
    paths = {}
    for o in objects:
        paths[o] = str(work / f'seed_{o}_{frame}.png')
        save_mask_png(disc(o, frame), Path(paths[o]))
    return frame, paths


def judge(tracked: dict[int, dict[int, np.ndarray]], frames, objects) -> str:
    """tracked: frame -> object -> mask"""
    scores = {(f, o): overlap(tracked.get(f, {}).get(o), disc(o, f)) for f in frames for o in objects}
    worst = min(scores, key=scores.get)
    text = f'{len(scores)} masks, mean overlap {np.mean(list(scores.values())):.2f}, worst {scores[worst]:.2f} (object {worst[1]}, frame {worst[0]})'
    bad = sum(score < GOOD for score in scores.values())
    assert bad <= 0.02 * len(scores), f'{bad} masks do not match; {text}'
    return text


def track(groups, start: int, end: int, on_frame=lambda index: None) -> dict[int, dict[int, np.ndarray]]:
    tracked = {}

    def keep(frame):
        tracked[frame['frame_index']] = {item['object_id']: item['mask'] for item in frame['objects']}
        on_frame(frame['frame_index'])
    service.track_from_masks('p', session, groups, start, end, on_frame=keep)
    return tracked


config = get_settings()
service = SAMService(config, AnnotationStore(config.projects_dir))
session = ''
say(f'python {sys.version.split()[0]}, torch {torch.__version__}, {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no CUDA"}')
frames_dir, video_path = make_clip()


@step('sam3 version')
def _():
    return check_sam3(config.sam_repo_path)


@step('load the model and open the clip')
def loaded():
    global session
    session = service.start_video_session('p', str(video_path), str(frames_dir))
    return f'backend {service.backend_name()}'


if loaded:
    @step('one click per object')
    def _():
        return judge({0: {o: click(0, o, [(*center(o, 0), 1)]) for o in OBJECTS}}, [0], OBJECTS)

    @step('cut a part away from a mask')
    def _():
        both = disc(1, 0) | disc(2, 0)
        found = click(0, 1, [(*center(2, 0), 0)], both)
        kept, left = overlap(found, disc(1, 0)), 0.0 if found is None else float((found & disc(2, 0)).sum() / disc(2, 0).sum())
        assert kept >= GOOD and left <= 0.2, f'overlap with what stays {kept:.2f}, share left of what was cut {left:.2f}'
        return f'overlap with what stays {kept:.2f}, share left of what was cut {left:.2f}'

    @step('track 20 objects forward, with a click meanwhile')
    def _():
        memory, clicked, thread = {}, [], None

        def user():
            try:
                clicked.append(click(5, 3, [(*center(3, 5), 1)]))
            except Exception as exc:
                clicked.append(exc)

        def on_frame(index):
            nonlocal thread
            memory[index] = torch.cuda.memory_allocated() / 2**20
            if index == 10:
                thread = threading.Thread(target=user)
                thread.start()
        began = time.time()
        tracked = track([seeds(0, OBJECTS)], 1, FRAMES - 1, on_frame)
        speed = (FRAMES - 1) / (time.time() - began)
        assert thread is not None, 'no frames came back'
        thread.join(60)
        assert clicked and not isinstance(clicked[0], Exception), f'the click failed: {clicked}'
        assert overlap(clicked[0], disc(3, 5)) >= GOOD, f'the click found the wrong mask, overlap {overlap(clicked[0], disc(3, 5)):.2f}'
        growth = memory[FRAMES - 1] - memory[FRAMES // 2]
        assert growth < 300, f'GPU memory grew by {growth:.0f} MiB over the second half of the run'
        return f'{judge(tracked, range(1, FRAMES), OBJECTS)}; {speed:.1f} frames/s, GPU memory {growth:+.0f} MiB over the second half'

    @step('track backward from two frames')
    def _():
        first, second = range(1, 6), range(6, 11)
        tracked = track([seeds(40, first), seeds(30, second)], 39, 0)
        judge(tracked, range(0, 30), second)
        return judge(tracked, range(0, 40), first)

    @step('text prompt')
    def _():
        found = service.segment_frame('p', session, 0, '', None, text='circle', id_base=100, image_size=[HEIGHT, WIDTH])
        judge(track([seeds(0, [1])], 1, 5), range(1, 6), [1])  # the session still works afterwards
        return f'{len(found)} of {len(OBJECTS)} discs found for "circle" (for information only)'

    @step("SAM's own session: click, propagate, correct, propagate again")
    def _():
        global session
        service.config.sam_track_from_masks = False
        try:
            session = service.start_video_session('p', str(video_path), str(frames_dir))
            some = [1, 2, 3]

            def propagate():
                return {f['frame_index']: {item['object_id']: item['mask'] for item in f['objects']}
                        for f in service.propagate_in_video('p', session, some, 0, 20, 'forward')}
            for o in some:
                click(0, o, [(*center(o, 0), 1)])
            judge(propagate(), range(1, 21), some)
            click(10, 2, [(*center(2, 10), 1)])
            return judge(propagate(), range(1, 21), some)
        finally:
            service.config.sam_track_from_masks = True

    @step('Release SAM, then load it again')
    def _():
        global session
        held = torch.cuda.memory_allocated() / 2**20
        service.unload()
        left = torch.cuda.memory_allocated() / 2**20
        assert service.loaded() == (False, []), f'still loaded: {service.loaded()}'
        assert left < 500, f'{left:.0f} of {held:.0f} MiB of GPU memory not given back'
        session = service.start_video_session('p', str(video_path), str(frames_dir))
        judge({0: {1: click(0, 1, [(*center(1, 0), 1)])}}, [0], [1])
        return f'GPU memory {held:.0f} -> {left:.0f} MiB, and a click works again'

if torch.cuda.is_available():
    say(f'       GPU memory at most {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB')
say('RESULT: ' + (f'FAIL ({", ".join(failed)})' if failed else 'PASS'))
if args.log:
    Path(args.log).write_text('\n'.join(lines) + '\n')
shutil.rmtree(work, ignore_errors=True)
sys.exit(1 if failed else 0)

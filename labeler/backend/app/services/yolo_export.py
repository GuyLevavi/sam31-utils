"""label_ui_kit: export every clip marked Done as one YOLO detection dataset, in a folder on the pod.

<project>/exports/yolo_<date>_<time>/
  images/{train,val}/<clip>_f000123.jpg    labels/{train,val}/<clip>_f000123.txt    data.yaml    report.json
  frames.csv      one line per image: image, split, clip, frame, modality (rgb, ir or unsure)
  data_rgb.yaml   the same dataset with only the RGB (or IR) images as val, to score a model on each separately;
  data_ir.yaml    only written when there are such val images

A frame is left out when its labels cannot be trusted: it is in a skipped range, a mask on it is out of date, or an
object was not tracked there. Before its first mask an object counts as "not in the picture yet", because objects are
normally clicked where they first appear. Frames set by hand as without the object are fine too. A frame on which nothing is left to label gets an empty label file.
"""
import csv
import json
import re
import shutil
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from app.classes import yolo_classes
from app.services.annotation_store import AnnotationStore
from app.services.modality import ModalityService
from app.services.video_source import has_frame_images, open_decoder, rgb_frame
from app.utils.mask import main_bbox, read_mask_png
from app.utils.project_registry import project_root

JPEG_QUALITY = 95


def usable_frames(tracks: dict[str, dict], skip: list[list[int]], frame_count: int, stride: int) -> tuple[list[int], Counter]:
    """Every stride-th frame whose labels are complete, and why the others were left out."""
    skipped = _frames(skip)
    out_of_date, untracked = set(), set()
    for track in tracks.values():
        masks = _frames(track['masks'])
        if not masks:
            continue
        out_of_date |= _frames(track['stale'])
        untracked |= set(range(min(masks), frame_count)) - masks - _frames(track['empty']) - _frames(track.get('absent', []))
    frames, left_out = [], Counter()
    for frame in range(0, frame_count, stride):
        reason = 'skipped' if frame in skipped else 'out_of_date' if frame in out_of_date else 'not_tracked' if frame in untracked else None
        if reason:
            left_out[reason] += 1
        else:
            frames.append(frame)
    return frames, left_out


def export_yolo(projects_dir: Path, project: dict, stride: int = 5, progress: Callable[[float, str], None] = lambda value, stage: None) -> tuple[Path, str]:
    root = project_root(projects_dir, project['project_id'])
    store = AnnotationStore(projects_dir)
    names = yolo_classes()
    clips = [v for v in project.get('videos', []) if v.get('label_status') == 'done' and v.get('import_state') in (None, 'ready')]
    if not clips:
        raise ValueError('No clip is marked Done. Set the status of finished clips to Done in the Videos list, then export.')

    plans, unclassed = [], []
    for video in clips:
        project_id, video_id = project['project_id'], video['video_id']
        tracks = store.tracks(project_id, video_id)
        objects = store.object_records(project_id, video_id)
        labelled = {k: t for k, t in tracks.items() if t['masks']}
        missing = [f"#{k} ({objects[k]['category']})" for k in labelled if objects[k]['category'] not in names]
        if missing:
            unclassed.append(f"{video['name']}: {', '.join(missing)}")
        plans.append((video, labelled, {k: names.index(objects[k]['category']) for k in labelled if objects[k]['category'] in names},
                      *usable_frames(labelled, store.skip_ranges(project_id, video_id), int(video.get('frame_count') or 0), stride)))
    if unclassed:
        raise ValueError('Give these objects a class first. ' + '; '.join(unclassed))

    out = root / 'exports' / f"yolo_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    work = out.with_name(out.name + '.partial')
    report = {'classes': names, 'stride': stride, 'clips': []}
    modality, images = ModalityService(projects_dir, store), []
    try:
        for split in ('train', 'val'):
            (work / 'images' / split).mkdir(parents=True)
            (work / 'labels' / split).mkdir(parents=True)
        total, done = max(1, sum(len(plan[3]) for plan in plans)), 0
        for video, _tracks, class_of, frames, left_out in plans:
            split = 'val' if video.get('split') == 'val' else 'train'
            clip = _clip_id(video)
            write_image = _image_writer(root, video)
            boxes, empty = Counter(), 0
            tags = modality.tags(project['project_id'], video) if frames else []
            for frame in frames:
                write_image(frame, work / 'images' / split / f'{clip}_f{frame:06d}.jpg')
                lines = []
                annotations = store.frame_annotations(project['project_id'], frame, video['video_id'])['objects']
                for object_id, class_id in class_of.items():
                    if object_id not in annotations:
                        continue
                    mask = read_mask_png(root / annotations[object_id]['mask_path'])
                    box = main_bbox(mask)
                    if box:
                        lines.append(_yolo_line(class_id, box, mask.shape[1], mask.shape[0]))
                        boxes[names[class_id]] += 1
                (work / 'labels' / split / f'{clip}_f{frame:06d}.txt').write_text(''.join(lines), encoding='utf-8')
                empty += not lines
                images.append((f'images/{split}/{clip}_f{frame:06d}.jpg', split, clip, frame, tags[frame]))
                done += 1
                progress(2 + 96 * done / total, f"{video['name']}: frame {frame}")
            report['clips'].append({'clip': clip, 'name': video['name'], 'split': split, 'images': len(frames), 'without_objects': empty,
                                    'boxes': dict(boxes), 'modality': dict(Counter(tags[frame] for frame in frames)), 'left_out': dict(left_out)})
        with (work / 'frames.csv').open('w', newline='', encoding='utf-8') as file:
            csv.writer(file).writerows([('image', 'split', 'clip', 'frame', 'modality'), *images])
        (work / 'data.yaml').write_text(_data_yaml(out, names, 'images/val'), encoding='utf-8')
        for tag in ('rgb', 'ir'):
            chosen = [image for image, split, _clip, _frame, found in images if split == 'val' and found == tag]
            if chosen:
                (work / f'val_{tag}.txt').write_text(''.join(f'./{image}\n' for image in chosen), encoding='utf-8')
                (work / f'data_{tag}.yaml').write_text(_data_yaml(out, names, f'val_{tag}.txt'), encoding='utf-8')
        (work / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        work.rename(out)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return out, summarize(report)


def _data_yaml(folder: Path, names: list[str], val: str) -> str:
    return (f"path: {json.dumps(str(folder))}\ntrain: images/train\nval: {val}\nnames:\n"
            + ''.join(f'  {i}: {json.dumps(name)}\n' for i, name in enumerate(names)))


def summarize(report: dict) -> str:
    clips = report['clips']
    images = {split: sum(c['images'] for c in clips if c['split'] == split) for split in ('train', 'val')}
    left_out = sum((Counter(c['left_out']) for c in clips), Counter())
    text = (f"{len(clips)} clip{'s' if len(clips) != 1 else ''}: {images['train']} train and {images['val']} val images, "
            f"{sum(sum(c['boxes'].values()) for c in clips)} boxes, {sum(c['without_objects'] for c in clips)} images without objects.")
    counts = {split: sum((Counter(c['modality']) for c in clips if c['split'] == split), Counter()) for split in ('train', 'val')}
    text += ''.join(f" {split.capitalize()}: {', '.join(f'{found[tag]} {label}' for tag, label in (('rgb', 'RGB'), ('ir', 'IR'), ('unsure', 'unsure')) if found[tag])}."
                    for split, found in counts.items() if found)
    reasons = [f'{left_out[key]} {label}' for key, label in (('skipped', 'skipped by you'), ('out_of_date', 'out of date'), ('not_tracked', 'not tracked to the end')) if left_out[key]]
    if reasons:
        text += f" Left out: {', '.join(reasons)}."
    if not images['val']:
        text += ' No val images: set at least one clip to val before training.'
    return text


def _frames(ranges: list) -> set[int]:
    return {frame for low, high in ranges for frame in range(low, high + 1)}


def _clip_id(video: dict) -> str:
    stem = re.sub(r'[^A-Za-z0-9._-]+', '_', Path(video.get('name') or 'clip').stem).strip('_') or 'clip'
    return f"{stem}_{video['video_id'][:6]}"


def _yolo_line(class_id: int, box: list[float], width: int, height: int) -> str:
    x1, y1, x2, y2 = box
    return f'{class_id} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} {(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}\n'


def _image_writer(root: Path, video: dict) -> Callable[[int, Path], None]:
    """Saves a frame exactly as it was labelled."""
    frames_dir = root / (video.get('frames_dir') or f"{video.get('storage_dir') or 'videos/' + video['video_id']}/frames")
    if has_frame_images(frames_dir):
        return lambda frame, target: shutil.copyfile(frames_dir / f'{frame:06d}.jpg', target)
    source = root / video['video_path']
    if not source.exists():
        raise FileNotFoundError(f"Source video not found: {video.get('source_path') or source}. Put the file back, then export again.")
    decoder = open_decoder(source)

    def decode(frame: int, target: Path) -> None:
        import cv2
        if not cv2.imwrite(str(target), cv2.cvtColor(rgb_frame(decoder, frame), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
            raise OSError(f'Cannot write {target} (disk full?)')
    return decode

"""label_ui_kit: add videos that already live on the pod filesystem (no browser upload).

- Video files are symlinked into the project. With torchcodec they are only scanned (frames are decoded on
  demand, see video_source.py); without it they are decoded to JPEG frames in a background thread.
- Folders of JPEG frames are linked as-is (no re-encoding); PNG/other images are converted in the background.
- Progress lives in <video_root>/import_status.json, so it survives concurrent project.json writes and
  is merged into every project payload until the video is ready.
"""
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import cv2

logger = logging.getLogger(__name__)
VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".webm", ".ts"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
JPEG_QUALITY = int(os.getenv("LABEL_UI_JPEG_QUALITY", "95"))
STATUS = "import_status.json"
_lock = threading.Lock()
_active: set[str] = set()   # video_ids queued/running in this process
_cancel: set[str] = set()   # video_ids being removed while importing
_running: set[str] = set()  # video_ids whose import thread has started


class _Cancelled(Exception):
    pass
_pool = ThreadPoolExecutor(max_workers=max(1, int(os.getenv("LABEL_UI_IMPORT_WORKERS", "2"))), thread_name_prefix="pod-import")


def media_roots() -> list[Path]:
    raw = os.getenv("LABEL_UI_MEDIA_ROOTS", "")
    items = [p for p in raw.split(":") if p.strip()] if raw.strip() else \
        [str(Path.home()), "/data", "/datasets", "/mnt", "/workspace", "/scratch"]
    roots = []
    for item in items:
        path = Path(item).expanduser()
        if path.is_dir():
            resolved = path.resolve()
            if resolved not in roots:
                roots.append(resolved)
    return roots


def check_allowed(path: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    for root in media_roots():
        if resolved == root or root in resolved.parents:
            return resolved
    raise PermissionError(f"Not under an allowed folder (LABEL_UI_MEDIA_ROOTS): {path}")


def _natural_key(path: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def image_files(folder: Path) -> list[Path]:
    return sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS), key=_natural_key)


def list_dir(path: str | None) -> dict:
    roots = media_roots()
    if not path:
        return {"path": None, "parent": None, "roots": [str(r) for r in roots], "entries": [
            {"name": str(r), "path": str(r), "kind": "dir"} for r in roots], "image_count": 0}
    folder = check_allowed(path)
    if not folder.is_dir():
        raise NotADirectoryError(path)
    entries, images = [], 0
    with os.scandir(folder) as it:
        for entry in it:
            if entry.name.startswith("."):
                continue
            suffix = Path(entry.name).suffix.lower()
            try:
                if entry.is_dir():
                    entries.append({"name": entry.name, "path": str(folder / entry.name), "kind": "dir"})
                elif suffix in VIDEO_EXTENSIONS:
                    entries.append({"name": entry.name, "path": str(folder / entry.name), "kind": "video",
                                    "size": entry.stat().st_size})
                elif suffix in IMAGE_EXTENSIONS:
                    images += 1
            except OSError:
                continue
    entries.sort(key=lambda e: (e["kind"] != "dir", [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", e["name"])]))
    parent = str(folder.parent) if any(folder != r and r in folder.parents for r in roots) else None
    return {"path": str(folder), "parent": parent, "roots": [str(r) for r in roots], "entries": entries, "image_count": images}


def read_status(video_root: Path) -> dict | None:
    try:
        return json.loads((video_root / STATUS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_status(video_root: Path, data: dict) -> None:
    tmp = video_root / (STATUS + ".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, video_root / STATUS)


def merge_status(root: Path, project: dict) -> dict:
    """Overlay import progress onto videos that are not finished yet (called on every project load)."""
    for video in project.get("videos", []):
        if video.get("import_state") in (None, "ready"):
            continue
        status = read_status(root / video.get("storage_dir", ""))
        if status and status.get("import_state") in ("queued", "processing") and video.get("video_id") not in _active:
            status.update(import_state="failed", import_error="Server restarted during import; remove this video and add it again")
        if status:
            for key in ("import_state", "import_done", "import_total", "import_error", "fps", "width", "height", "frame_count", "duration", "frame_source", "import_note"):
                if key in status:
                    video[key] = status[key]
    active = next((v for v in project.get("videos", []) if v.get("video_id") == project.get("active_video_id")), None)
    if active:
        for field in ("fps", "width", "height", "frame_count", "duration"):
            project[field] = active.get(field)
    return project


def start_imports(service, annotation_store, project_id: str, paths: list[str]) -> dict:
    sources = []
    for raw in paths:
        source = check_allowed(raw)
        if source.is_file() and source.suffix.lower() in VIDEO_EXTENSIONS:
            sources.append((source, "video"))
        elif source.is_dir():
            if not image_files(source):
                raise ValueError(f"No images in folder: {source}")
            sources.append((source, "frames"))
        else:
            raise ValueError(f"Not a video file or frame folder: {source}")
    root = service.project_path(project_id)
    jobs = []
    with _lock:
        project = service.load_project(project_id)
        for source, kind in sources:
            video_id = uuid.uuid4().hex[:12]
            base = re.sub(r"[^A-Za-z0-9._-]+", "_", source.stem if kind == "video" else source.name).strip("_") or "video"
            storage_dir = Path("videos") / f"{base}_{video_id[:6]}"
            video_root = root / storage_dir
            for folder in ("frames", "masks", "overlays", "exports"):
                (video_root / folder).mkdir(parents=True, exist_ok=True)
            link_name = source.name if kind == "video" else "source"
            link = video_root / link_name
            if not link.exists():
                link.symlink_to(source)
            now = datetime.now(timezone.utc).isoformat()
            video = {
                "video_id": video_id, "name": source.name, "relative_path": str(source), "source_path": str(source),
                "source_kind": kind, "storage_dir": storage_dir.as_posix(),
                "video_path": (storage_dir / link_name).as_posix(), "frames_dir": (storage_dir / "frames").as_posix(),
                "masks_dir": (storage_dir / "masks").as_posix(), "overlays_dir": (storage_dir / "overlays").as_posix(),
                "created_at": now, "updated_at": now, "fps": 0, "width": 0, "height": 0, "frame_count": 0, "duration": 0,
                "import_state": "queued", "import_done": 0, "import_total": 0,
            }
            _write_status(video_root, {"import_state": "queued", "import_done": 0, "import_total": 0})
            project.setdefault("videos", []).append(video)
            jobs.append((video_id, source, kind, video_root, storage_dir))
        service.save_project(project_id, project)
    for video_id, *_ in jobs:
        annotation_store.init_annotations(project_id, video_id)
    for job in jobs:
        _active.add(job[0])
        _pool.submit(_run, service, project_id, *job)
    return service.load_project(project_id)


def _run(service, project_id, video_id, source: Path, kind: str, video_root: Path, storage_dir: Path) -> None:
    _running.add(video_id)
    try:
        _run_inner(service, project_id, video_id, source, kind, video_root)
    finally:
        _running.discard(video_id)
        _active.discard(video_id)
        _cancel.discard(video_id)


def _run_inner(service, project_id, video_id, source: Path, kind: str, video_root: Path) -> None:
    if video_id in _cancel:
        return
    status = {"import_state": "processing", "import_done": 0, "import_total": 0}
    try:
        _write_status(video_root, status)
        info = _decode_video(source, video_root, status, video_id) if kind == "video" else _link_frames(source, video_root, status, video_id)
        status.update(info, import_state="ready", import_done=info["frame_count"], import_total=info["frame_count"])
        _write_status(video_root, status)
    except _Cancelled:
        return
    except Exception as exc:  # noqa: BLE001 - reported to the UI
        if video_id in _cancel:
            return
        logger.exception('Import failed: %s', source)
        status.update(import_state="failed", import_error=str(exc)[:500])
        try:
            _write_status(video_root, status)
        except OSError:
            pass
        return
    with _lock:  # persist the final metadata (the status file already makes it visible)
        try:
            project = service.load_project(project_id)
            if not any(v.get("video_id") == video_id for v in project.get("videos", [])):
                return  # removed while importing
            for video in project.get("videos", []):
                if video.get("video_id") == video_id:
                    video.update({k: status[k] for k in ("fps", "width", "height", "frame_count", "duration", "frame_source", "import_note") if k in status})
                    video["import_state"] = "ready"
            if not project.get("active_video_id"):
                project["active_video_id"] = video_id
            service.save_project(project_id, merge_status(service.project_path(project_id), project))
        except Exception:  # noqa: BLE001 - status file still says ready
            logger.exception('Import of %s not written to project %s', source, project_id)


def _decode_video(source: Path, video_root: Path, status: dict, video_id: str = "") -> dict:
    from app.services import video_source
    decoder = video_source.decoder_status()
    if decoder["mode"] == "video":
        try:
            return video_source.probe(source)  # frames are decoded on demand; nothing is written
        except Exception as exc:  # noqa: BLE001 - fall back to OpenCV + JPEG frames, and say so
            if video_source.MODE == "video":
                raise
            status["import_note"] = f"Converted to JPEG frames: {str(exc).splitlines()[0][:160]}"
    else:
        status["import_note"] = f"Converted to JPEG frames: {decoder['reason']}"
    return to_jpeg_frames(source, video_root, status, video_id)


def to_jpeg_frames(source: Path, video_root: Path, status: dict, video_id: str = "", folder: str = "frames") -> dict:
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError(f"OpenCV cannot open {source.name} (codec not supported?)")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    status.update(import_total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0), fps=fps, width=width, height=height)
    frames_dir = video_root / folder
    params = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
    index = 0
    try:
        while True:
            if video_id in _cancel:
                raise _Cancelled()
            ok, frame = cap.read()
            if not ok:
                break
            if not cv2.imwrite(str(frames_dir / f"{index:06d}.jpg"), frame, params):
                raise OSError(f"Cannot write frames to {frames_dir} (disk full?)")
            index += 1
            if index % 25 == 0:
                status["import_done"] = index
                _write_status(video_root, status)
    finally:
        cap.release()
    if index == 0:
        raise ValueError(f"No frames decoded from {source.name}")
    return {"fps": fps, "width": width, "height": height, "frame_count": index, "duration": index / fps if fps > 0 else 0}


def _link_frames(source: Path, video_root: Path, status: dict, video_id: str = "") -> dict:
    files = image_files(source)
    status["import_total"] = len(files)
    frames_dir = video_root / "frames"
    params = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
    width = height = 0
    for index, path in enumerate(files):
        if video_id in _cancel:
            raise _Cancelled()
        target = frames_dir / f"{index:06d}.jpg"
        if path.suffix.lower() in (".jpg", ".jpeg"):
            if not target.exists():
                target.symlink_to(path)
            if index == 0:
                image = cv2.imread(str(path))
                if image is None:
                    raise ValueError(f"Cannot read {path}")
                height, width = image.shape[:2]
        else:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Cannot read {path}")
            height, width = image.shape[:2]
            if not cv2.imwrite(str(target), image, params):
                raise OSError(f"Cannot write frames to {frames_dir} (disk full?)")
        if index % 50 == 0:
            status["import_done"] = index
            _write_status(video_root, status)
    fps = float(os.getenv("LABEL_UI_FRAMES_FPS", "30"))
    return {"fps": fps, "width": width, "height": height, "frame_count": len(files), "duration": len(files) / fps}


def remove_video(service, sam_service, project_id: str, video_id: str) -> dict:
    """Take a video out of the project. The pod source file/folder is never touched; the clip's
    project folder (frames, masks, labels, exports) is moved to <project>/removed_videos/."""
    root = service.project_path(project_id).resolve()
    project = service.load_project(project_id)
    video = next((v for v in project.get("videos", []) if v.get("video_id") == video_id), None)
    if video is None:
        raise KeyError(video_id)
    video_root = (root / (video.get("storage_dir") or f"videos/{video_id}"))
    frames_dir = str(video_root / "frames")
    # release SAM sessions on this clip (refuses while a propagation is running)
    for _ in range(8):
        session = sam_service.find_video_session(project_id, frames_dir)
        if not session:
            break
        sam_service.close_session(project_id, session["session_id"])
    if video_id in _active:  # stop a running import (a queued one just skips)
        _cancel.add(video_id)
        deadline = time.monotonic() + 10
        while video_id in _running and time.monotonic() < deadline:
            time.sleep(0.1)
    with _lock:
        project = service.load_project(project_id)
        project["videos"] = [v for v in project.get("videos", []) if v.get("video_id") != video_id]
        if project.get("active_video_id") == video_id:
            nxt = next((v for v in project["videos"] if v.get("import_state") in (None, "ready")), None)
            project["active_video_id"] = nxt.get("video_id") if nxt else None
            for field in ("video_path", "frames_dir", "fps", "width", "height", "frame_count", "duration"):
                project[field] = nxt.get(field) if nxt else (0 if field in ("fps", "width", "height", "frame_count", "duration") else None)
        service.save_project(project_id, project)
    resolved = video_root.resolve() if video_root.exists() else None
    if resolved and resolved != root and root in resolved.parents:
        trash = root / "removed_videos"
        trash.mkdir(exist_ok=True)
        target = trash / f"{resolved.name}_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        shutil.move(str(resolved), str(target))
        for regenerable in ("frames", "overlays"):  # keep labels, masks, exports; drop decoded frames (disk)
            shutil.rmtree(target / regenerable, ignore_errors=True)
    if video_id not in _active:
        _cancel.discard(video_id)
    return service.load_project(project_id)


LABEL_STATUSES = ("todo", "in_progress", "done")
SPLITS = ("train", "val")


def video_stats(service, annotation_store, project_id: str) -> dict:
    """Per-video progress: labelled frames, objects, and the label status (manual 'done', else derived)."""
    project = service.load_project(project_id)
    stats = {}
    for video in project.get("videos", []):
        video_id = video.get("video_id")
        counts = {"annotated_frames": 0, "objects": 0}
        if video.get("import_state") in (None, "ready"):
            try:
                counts = annotation_store.counts(project_id, video_id)
            except Exception:  # noqa: BLE001 - a broken clip must not break the list
                logger.warning('Labels of %s could not be counted', video_id, exc_info=True)
        status = video.get("label_status")
        if status not in LABEL_STATUSES:
            status = "in_progress" if counts["annotated_frames"] else "todo"
        stats[video_id] = {**counts, "frame_count": video.get("frame_count") or 0, "label_status": status,
                           "split": video.get("split") if video.get("split") in SPLITS else "train",
                           "label_status_manual": video.get("label_status") in LABEL_STATUSES}
    return stats


def set_label_status(service, project_id: str, video_id: str, status: str | None) -> dict:
    if status is not None and status not in LABEL_STATUSES:
        raise ValueError(f"status must be one of {LABEL_STATUSES} or null")
    with _lock:
        project = service.load_project(project_id)
        video = next((v for v in project.get("videos", []) if v.get("video_id") == video_id), None)
        if video is None:
            raise KeyError(video_id)
        if status is None:
            video.pop("label_status", None)
        else:
            video["label_status"] = status
        service.save_project(project_id, project)
    return video


def set_split(service, project_id: str, video_id: str, split: str | None) -> dict:
    """Which half of the YOLO dataset the clip belongs to."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    with _lock:
        project = service.load_project(project_id)
        video = next((v for v in project.get("videos", []) if v.get("video_id") == video_id), None)
        if video is None:
            raise KeyError(video_id)
        video["split"] = split
        service.save_project(project_id, project)
    return video


def save_dataset(service, project_id: str, split: dict[str, str], flight: dict[str, str], settings: dict) -> None:
    """The split and flights of several clips and the settings of the export, all at once. An empty flight: the automatic name."""
    if any(side not in SPLITS for side in split.values()):
        raise ValueError(f"split must be one of {SPLITS}")
    with _lock:
        project = service.load_project(project_id)
        for video in project.get("videos", []):
            video_id = video.get("video_id")
            if video_id in split:
                video["split"] = split[video_id]
            if video_id in flight:
                name = " ".join(flight[video_id].split())[:100]
                if name:
                    video["flight"] = name
                else:
                    video.pop("flight", None)
        project["export"] = settings
        service.save_project(project_id, project)

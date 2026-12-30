from pathlib import Path
import json
import queue
import asyncio
import threading
import time
import traceback
import logging
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from contextlib import contextmanager
from functools import partial
from typing import Iterable, Iterator

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.api.deps import annotation_store, export_jobs, performance, sam_service, settings, undo_store, video_service, account_store
from app.api.numbers import NumbersInUse, changing_numbers, keeps_numbers
from app.services.sam_pool import GPUCapacityError
from app.services.gpu_resources import GPUResourceError
from app.services.gpu_settings import GPUSettings
from app.services.video_source import pictures_in_memory
from app.services.annotation_store import STALE
from app.services.propagation_plan import Pass, build_plan, seed_groups
from app.api.auth import admin_user
from app.schemas.sam import PropagateRequest, SegmentRequest
from app.utils.mask import area_from_mask, bbox_from_mask, polygons_from_mask, read_mask_png, save_mask_png
from app.utils.paths import project_dir, rel_to_project

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/projects/{project_id}/sam", tags=["sam"])


@dataclass
class PropagationRun:
    cancel: threading.Event = field(default_factory=threading.Event)
    finished: threading.Event = field(default_factory=threading.Event)
    client_seen: float = field(default_factory=time.monotonic)  # last time the browser took something off the stream
    # What the user does to objects while it runs. Everything below is guarded by `saving`, held while a frame is saved.
    saving: threading.RLock = field(default_factory=threading.RLock)
    ids: set[int] = field(default_factory=set)      # objects it tracks
    changed: set[int] = field(default_factory=set)  # touched since the last plan: what SAM finds for them now follows the old state
    left: dict[int, set[int]] = field(default_factory=dict)  # Redo: frames still to be done again
    marking: int = 0  # clicks waiting for their result


CLIENT_TIMEOUT = 45  # seconds without the browser reading before a run is stopped
_runs: dict[str, PropagationRun] = {}
_runs_lock = threading.Lock()
_savers = ThreadPoolExecutor(max_workers=4, thread_name_prefix='save-mask')  # masks of one frame
_prompted: dict[str, dict[int, set[int]]] = {}  # session id -> app object id -> frames prompted in this session
_unlinked: dict[str, set[int]] = {}  # session id -> objects the user took out of tracking


@dataclass
class Correction:
    """Clicks on a frame that already had a mask. They always apply to that mask, so taking a click back works."""
    points: list[dict]
    mask: np.ndarray | None
    annotation: dict | None
    state: tuple | None = None  # whether that mask was out of date
    since: set[int] = field(default_factory=set)  # other frames whose clicks changed after that


CORRECTIONS_KEPT = 200
_corrections: OrderedDict[tuple, Correction] = OrderedDict()  # (project, video, object, frame)


@contextmanager
def hold_runs(project_id: str, video_id: str | None, object_ids: Iterable[int] = (), join: bool = False, gone: bool = False) -> Iterator[list[PropagationRun]]:
    """Change saved masks while a propagation of this video may be running: it saves nothing meanwhile, drops what it finds
    for these objects from here on, and plans them again. join: objects it did not track take part from now on."""
    prefix = _propagation_cancel_key(project_id, '', video_id)
    with _runs_lock:
        runs = [run for key, run in _runs.items() if key.startswith(prefix) and not run.finished.is_set()]
    for run in runs:
        run.saving.acquire()
    try:
        for run in runs:
            run.changed.update(object_ids)
            if join:
                run.ids.update(object_ids)
            if gone:
                run.ids.difference_update(object_ids)
                for object_id in object_ids:
                    run.left.pop(object_id, None)
        yield runs
    finally:
        for run in runs:
            run.saving.release()


def join_runs(runs: list[PropagationRun], object_id: int) -> None:
    """A new object takes part in these runs, which are on hold."""
    for run in runs:
        run.ids.add(object_id)
        run.changed.add(object_id)


@contextmanager
def _marking(project_id: str, video_id: str | None, object_id: int) -> Iterator[None]:
    """A click on its way: a propagation that gets to its end meanwhile waits for it."""
    with hold_runs(project_id, video_id, [object_id]) as runs:
        for run in runs:
            run.marking += 1
    try:
        yield
    finally:
        for run in runs:
            with run.saving:
                run.marking -= 1


def _active_run(key: str) -> PropagationRun | None:
    run = _runs.get(key)
    return run if run and not run.finished.is_set() else None


def forget_prompts(session_id: str | None, object_id: int) -> None:
    """The object left the SAM session; frames it was prompted on no longer seed a propagation."""
    _prompted.get(session_id or '', {}).pop(object_id, None)
    if session_id:
        _unlinked.setdefault(session_id, set()).add(object_id)


def _trackable(project_id: str, session_id: str | None, video_id: str | None) -> dict[int, list[int]]:
    """Objects a propagation can continue from their saved masks -> frames set by hand."""
    left_out = _unlinked.get(session_id or '', set())
    return {o: frames for o, frames in annotation_store.anchors(project_id, video_id).items() if o not in left_out}


def _start_correction(project_id: str, video_id: str | None, object_id: int, frame_index: int, points: list[dict]) -> np.ndarray | None:
    """The mask these clicks correct: the one the frame had before the first of them."""
    key = (project_id, video_id, object_id, frame_index)
    annotation = annotation_store.frame_annotations(project_id, frame_index, video_id)['objects'].get(str(object_id))
    known = _corrections.get(key)
    if not (known and annotation and annotation.get('is_keyframe') and any(p in known.points for p in points)):
        path = project_dir(settings.projects_dir, project_id) / annotation['mask_path'] if annotation else None
        known = Correction([], read_mask_png(path) if path and path.is_file() else None, annotation,
                           annotation_store.track_state(project_id, object_id, frame_index, video_id))
    _corrections[key] = replace(known, points=points)
    _corrections.move_to_end(key)
    while len(_corrections) > CORRECTIONS_KEPT:
        _corrections.popitem(last=False)
    return known.mask


def undo_correction(project_id: str, video_id: str | None, object_id: int, frame_index: int) -> None:
    """All clicks on the frame were taken back: a tracked mask they corrected returns."""
    known = _corrections.pop((project_id, video_id, object_id, frame_index), None)
    if known and known.mask is not None and not known.annotation.get('is_keyframe'):
        save_mask_png(known.mask, project_dir(settings.projects_dir, project_id) / known.annotation['mask_path'])
        annotation_store.save_frame_object(project_id, frame_index, known.annotation, is_keyframe=False, video_id=video_id)
        changed = next((f for f in sorted(known.since) if annotation_store.follows(project_id, object_id, frame_index, f, video_id)), None)
        annotation_store.restore_track_state(project_id, object_id, frame_index, known.state if changed is None else (STALE, None), video_id)


def corrections_of(project_id: str, video_id: str | None, object_id: int) -> dict[int, Correction]:
    """As they are now, for undo."""
    return {key[3]: replace(known, since=set(known.since)) for key, known in _corrections.items() if key[:3] == (project_id, video_id, object_id)}


def take_corrections(project_id: str, video_id: str | None, object_id: int) -> dict[int, Correction]:
    """The object is deleted: what is kept for taking back its clicks must not end up with another object of that number."""
    keys = [key for key in list(_corrections) if key[:3] == (project_id, video_id, object_id)]
    return {key[3]: _corrections.pop(key) for key in keys}


def object_restored(project_id: str, session_id: str | None, video_id: str | None, object_id: int, corrections: dict[int, Correction] | None) -> None:
    """A deleted object is back, perhaps with another number."""
    _unlinked.get(session_id or '', set()).discard(object_id)
    for frame, known in (corrections or {}).items():
        annotation = known.annotation and {**known.annotation, 'object_id': object_id, 'track_id': object_id}
        _corrections[(project_id, video_id, object_id, frame)] = replace(known, annotation=annotation)


def clicks_changed(project_id: str, video_id: str | None, object_id: int, frame_index: int) -> None:
    """Masks kept for taking back clicks on other frames may follow from the clicks on this one."""
    for key, known in list(_corrections.items()):
        if key[:3] == (project_id, video_id, object_id) and key[3] != frame_index:
            known.since.add(frame_index)


def still_tracked(project_id: str, session_id: str | None, video_id: str | None, object_id: int) -> bool:
    return sam_service.tracks_from_masks() and object_id in _trackable(project_id, session_id, video_id)


def _remember_prompt(session_id: str | None, object_ids: list[int], frame_index: int, reset: bool) -> None:
    if not session_id:
        return
    _unlinked.get(session_id, set()).difference_update(object_ids)
    frames = _prompted.setdefault(session_id, {})
    if reset:
        frames.clear()
    for object_id in object_ids:
        frames.setdefault(int(object_id), set()).add(int(frame_index))


class BackendSwitchRequest(BaseModel):
    backend: str


class DeviceSwitchRequest(BaseModel):
    device: str


class CancelPropagationRequest(BaseModel):
    session_id: str
    wait: float = 0  # seconds to wait for SAM to actually stop


class ResetSessionRequest(BaseModel):
    session_id: str


status_router = APIRouter(prefix="/api/sam", tags=["sam"])


class AdminReleaseRequest(BaseModel):
    force: bool = False


@status_router.get('/admin')
def admin_gpu_snapshot(request: Request) -> dict:
    admin_user(request)
    snapshot = sam_service.admin_snapshot()
    users = {user['id']: user['username'] for user in account_store.users()}
    for session in snapshot['sessions']:
        session['username'] = users.get(session['owner_id'], session['owner_id'])
        record = account_store.project_record(session['project_id'], include_deleted=True)
        session['project_name'] = record['name'] if record else session['project_id']
    return snapshot


@status_router.put('/admin/settings')
def save_admin_gpu_settings(payload: GPUSettings, request: Request) -> dict:
    admin_user(request)
    try:
        return {'settings': sam_service.update_admin_settings(payload)}
    except GPUCapacityError as exc:
        raise HTTPException(409, str(exc)) from exc
    except OSError as exc:
        logger.exception('Failed to save GPU settings')
        raise HTTPException(500, 'Failed to save settings: check storage directory permissions.') from exc


@status_router.post('/admin/sessions/{session_id}/release')
def admin_release_gpu_session(session_id: str, payload: AdminReleaseRequest, request: Request) -> dict:
    admin_user(request)
    try:
        sam_service.admin_release_session(session_id, force=payload.force)
    except GPUCapacityError as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {'ok': True}


@status_router.get('/resources')
def gpu_resources() -> dict:
    devices = sam_service.available_devices()
    return {'devices': devices, 'free': sum(bool(device['available']) for device in devices),
            'pool': sam_service.config.sam_gpu_pool and sam_service.backend_name() != 'mock',
            'idle_seconds': sam_service.config.sam_session_idle_seconds}


def _own_sessions(request: Request) -> tuple[bool, list[dict], list[dict]]:
    """Is the model loaded, the clips it has open for this user (an admin sees all), and those of others."""
    loaded, sessions = sam_service.loaded()
    user = request.state.user
    mine = [s for s in sessions if s['owner_id'] in ('', user['id']) or account_store.owner(s['project_id']) == user['id'] or user['admin']]
    return loaded, mine, [s for s in sessions if s not in mine]


@status_router.get('/memory')
def memory(request: Request) -> dict:
    """What SAM and the viewer hold now, for the page."""
    loaded, mine, others = _own_sessions(request)
    clips = []
    for session in mine:
        try:
            project = video_service.load_project(session['project_id'])
        except Exception:  # deleted meanwhile
            continue
        for video in project.get('videos') or [{'video_id': None, 'name': project.get('name')}]:
            if str(video_service.video_path(session['project_id'], video['video_id']) / 'frames') == session['frames_dir']:
                clips.append({'session_id': session['session_id'], 'project_id': session['project_id'], 'project': project.get('name'),
                              'video_id': video['video_id'], 'name': video.get('name'), 'busy': session['busy']})
    return {'loaded': loaded, 'clips': clips, 'others': len(others), 'pictures': pictures_in_memory(), **performance.now()}


@status_router.post('/memory/release')
def release_memory(request: Request) -> dict:
    """Unload SAM. Labels are on disk; the next click or run loads it again."""
    _, mine, others = _own_sessions(request)
    if others and not mine:
        raise HTTPException(409, 'SAM is in use by another account.')
    try:
        sam_service.release_memory(mine)
    except RuntimeError as exc:
        raise HTTPException(409, f'SAM is working. Stop Propagate first (G), or wait for the click. ({exc})') from exc
    for session in mine:
        _prompted.pop(session['session_id'], None)
        _unlinked.pop(session['session_id'], None)
    return {'ok': True}


@status_router.post("/backend")
def switch_backend(payload: BackendSwitchRequest) -> dict:
    return _switch_backend(payload)


@status_router.post("/device")
def switch_device(payload: DeviceSwitchRequest) -> dict:
    try:
        device = sam_service.set_device(payload.device)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "device": device,
        "devices": sam_service.available_devices(),
        "backend": sam_service.backend_name(),
        "fallback_error": sam_service.fallback_error(),
    }


@router.post("/backend")
def switch_project_backend(project_id: str, payload: BackendSwitchRequest) -> dict:
    return _switch_backend(payload)


def _switch_backend(payload: BackendSwitchRequest) -> dict:
    try:
        backend = sam_service.set_backend(payload.backend)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "backend": backend,
        "video_supported": sam_service.is_video_supported(),
        "multiplex_supported": sam_service.is_multiplex_supported(),
        "fallback_error": sam_service.fallback_error(),
    }


def _session_frames(project_id: str, video_id: str | None) -> str:
    resolved = video_service.active_video_id(project_id, video_id)
    base = video_service.video_path(project_id, resolved) if resolved else project_dir(settings.projects_dir, project_id)
    return str(base / 'frames')


def _check_video_session(project_id: str, session_id: str | None, video_id: str | None) -> None:
    if session_id:
        try:
            sam_service.check_video_session(project_id, session_id, _session_frames(project_id, video_id))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc


@router.get('/session')
def current_session(project_id: str, request: Request, video_id: str | None = Query(default=None)) -> dict:
    session = sam_service.find_video_session(project_id, _session_frames(project_id, video_id), owner_id=request.state.user['id'])
    if session and sam_service.tracks_from_masks():
        session['object_ids'] = sorted(_trackable(project_id, session['session_id'], video_service.active_video_id(project_id, video_id)))
    return {'session': session, 'backend': (session or {}).get('backend', sam_service.backend_name()),
            'device': (session or {}).get('device', sam_service.device_name())}


@router.post("/session")
def start_session(project_id: str, request: Request, video_id: str | None = Query(default=None)) -> dict:
    try:
        root = project_dir(settings.projects_dir, project_id)
        resolved_video_id = video_service.active_video_id(project_id, video_id)
        video = video_service.video_info(project_id, resolved_video_id)
        if not video:
            raise ValueError("No video selected")
        base = video_service.video_path(project_id, resolved_video_id) if resolved_video_id else root
        session_id = sam_service.start_video_session(project_id, str(root / video["video_path"]), str(base / "frames"), owner_id=request.state.user["id"])
    except GPUCapacityError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except GPUResourceError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception('SAM session did not start: project=%s', project_id)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    session = sam_service.find_video_session(project_id, str(base / "frames"), owner_id=request.state.user["id"]) or {}
    from_masks = sam_service.tracks_from_masks()
    return {
        "session_id": session_id,
        "object_ids": sorted(_trackable(project_id, session_id, resolved_video_id)) if from_masks else session.get("object_ids", []),
        "backend": session.get("backend", sam_service.backend_name()),
        "device": session.get("device", sam_service.device_name()),
        "video_supported": sam_service.is_video_supported(),
        "multiplex_supported": sam_service.is_multiplex_supported(),
        "fallback_error": sam_service.fallback_error(),
    }


@router.post("/session/reset")
def reset_session(project_id: str, payload: ResetSessionRequest, video_id: str | None = Query(default=None)) -> dict:
    _check_video_session(project_id, payload.session_id, video_id)
    try:
        sam_service.reset_session(project_id, payload.session_id)
        _prompted.pop(payload.session_id, None)
        _unlinked.pop(payload.session_id, None)
    except Exception as exc:
        logger.exception('SAM session not reset: project=%s', project_id)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "session_id": payload.session_id}


@router.post("/session/close")
def close_session(project_id: str, payload: ResetSessionRequest) -> dict:
    try:
        sam_service.close_session(project_id, payload.session_id)
        _prompted.pop(payload.session_id, None)
        _unlinked.pop(payload.session_id, None)
    except Exception as exc:
        logger.exception('SAM session not closed: project=%s', project_id)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True}


@router.post("/segment")
@keeps_numbers
def segment(project_id: str, payload: SegmentRequest, video_id: str | None = Query(default=None)) -> dict:
    _check_video_session(project_id, payload.session_id, video_id)
    with hold_runs(project_id, video_service.active_video_id(project_id, video_id)) as runs:
        if runs and not (payload.points and sam_service.marks_while_tracking()):
            raise HTTPException(409, "Propagation is running. Stop it first (G).")
    root = project_dir(settings.projects_dir, project_id)
    resolved_video_id = video_service.active_video_id(project_id, video_id)
    base = video_service.video_path(project_id, resolved_video_id) if resolved_video_id else root
    image_path = base / "frames" / f"{payload.frame_index:06d}.jpg"
    image_size = None
    if not image_path.exists():
        # label_ui_kit: clips read from the video have no JPEG files; SAM reads the frame itself
        video = video_service.video_info(project_id, resolved_video_id) if resolved_video_id else None
        if not (video and video.get("frame_source") == "video" and 0 <= payload.frame_index < int(video.get("frame_count") or 0)):
            raise HTTPException(status_code=404, detail="Frame not found")
        image_size = [int(video["height"]), int(video["width"])]
    object_id = payload.object_id
    created_object_id = None
    # SAM 3.1: text/box = concept prompt (new objects, session restarts); points = add/refine one object
    concept = not payload.points and bool(payload.text or payload.box)
    if concept:
        object_id = None
    id_base = max([int(k) for k in annotation_store.object_records(project_id, resolved_video_id)] + [0]) + 1
    if payload.retrack and (object_id is None or not payload.points):
        raise HTTPException(status_code=400, detail="Tracking an object again needs its id and its clicks.")
    if object_id is None and payload.points:
        created = annotation_store.ensure_object(project_id, None, payload.category or payload.text, payload.frame_index, resolved_video_id)
        object_id = int(created["object_id"])
        created_object_id = object_id
    from_masks = sam_service.tracks_from_masks()
    points = [p.model_dump() for p in payload.points]
    if not points:
        return _segment(project_id, payload, resolved_video_id, root, image_path, image_size, object_id, created_object_id, id_base, from_masks, points)
    with _marking(project_id, resolved_video_id, object_id):
        return _segment(project_id, payload, resolved_video_id, root, image_path, image_size, object_id, created_object_id, id_base, from_masks, points)


def _segment(project_id: str, payload: SegmentRequest, resolved_video_id: str | None, root: Path, image_path: Path, image_size: list[int] | None,
             object_id: int | None, created_object_id: int | None, id_base: int, from_masks: bool, points: list[dict]) -> dict:
    kept = corrections_of(project_id, resolved_video_id, object_id) if points and object_id is not None else {}
    try:
        if not from_masks and payload.points and created_object_id is None and not payload.retrack and _prompted.get(payload.session_id or '', {}).get(object_id) \
                and annotation_store.is_lost(project_id, object_id, payload.frame_index, resolved_video_id):
            # SAM lost the object before this frame, typically at an RGB/IR switch. On a frame it has already tracked SAM
            # takes a click as a mere correction and keeps following the old look, so give the object a fresh tracker here.
            sam_service.remove_object(project_id, payload.session_id, object_id)
            forget_prompts(payload.session_id, object_id)
        results = sam_service.segment_frame(
            project_id=project_id,
            session_id=payload.session_id,
            frame_index=payload.frame_index,
            image_path=str(image_path),
            object_id=object_id,
            text=payload.text,
            box=payload.box,
            points=points,
            category=payload.category,
            id_base=id_base,
            image_size=image_size,
            **({'prior': _start_correction(project_id, resolved_video_id, object_id, payload.frame_index, points)} if from_masks and points else {}),
        )
    except Exception as exc:
        logger.exception('SAM segmentation failed: project=%s video=%s session=%s frame=%s object=%s',
                         project_id, resolved_video_id, payload.session_id, payload.frame_index, object_id)
        if created_object_id is not None:
            annotation_store.delete_object(project_id, created_object_id, resolved_video_id)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not results:
        if created_object_id is not None:
            annotation_store.delete_object(project_id, created_object_id, resolved_video_id)
        raise HTTPException(status_code=400, detail="SAM returned no masks for this prompt. Select only one prompt type, then try a larger box or a positive point near the object center.")
    session_reset = any(result.pop("session_reset", False) for result in results)
    if object_id is not None:
        results = [_merge_results_for_object(results, object_id)]
    if payload.retrack:
        _remember_prompt(payload.session_id, [object_id], payload.frame_index, session_reset)
        return {"frame_index": payload.frame_index, "objects": {str(object_id): {"object": annotation_store.object_records(project_id, resolved_video_id).get(str(object_id))}}, "session_reset": session_reset}
    objects = {}
    with hold_runs(project_id, resolved_video_id, [object_id] if points else [], join=True):
        if points and str(object_id) not in annotation_store.object_records(project_id, resolved_video_id):
            raise HTTPException(status_code=409, detail=f"#{object_id} was deleted while SAM worked on the click.")
        token = None
        if not points:
            token = undo_store.cut(project_id, resolved_video_id, [int(result["object_id"]) for result in results])
            for item in undo_store.objects(token):
                item.row = item.row if item.object_id < id_base else None  # it did not exist before
        elif from_masks:  # else SAM's session would keep the click
            token = undo_store.cut(project_id, resolved_video_id, [object_id], files={object_id: {payload.frame_index}})
            for item in undo_store.objects(token):
                item.extra = kept
                item.row = item.row if created_object_id is None else None
        for result in results:
            result_object_id = int(result["object_id"])
            obj = annotation_store.ensure_object(
                project_id,
                result_object_id,
                payload.category or payload.text,
                payload.frame_index,
                resolved_video_id,
            )
            path = annotation_store.mask_files(project_id, payload.frame_index, resolved_video_id)[result_object_id]
            before = annotation_store.frame_annotations(project_id, payload.frame_index, resolved_video_id)['objects'].get(str(result_object_id)) or {}
            again = bool(before.get('is_keyframe')) and before.get('source') != 'manual'
            save_mask_png(result["mask"], path)
            ann = _annotation(project_id, result, path, is_keyframe=True)
            annotation_store.save_frame_object(project_id, payload.frame_index, ann, is_keyframe=True, video_id=resolved_video_id)
            overlay_url = f"api/projects/{project_id}/frames/{payload.frame_index}/overlay"
            if resolved_video_id:
                overlay_url = f"{overlay_url}?video_id={resolved_video_id}"
            objects[str(result["object_id"])] = {**ann, "mask_url": _mask_url(project_id, result["object_id"], payload.frame_index, resolved_video_id), "overlay_url": overlay_url, "object": obj}
        _remember_prompt(payload.session_id, [int(v) for v in objects], payload.frame_index, session_reset)
        if payload.points and object_id is not None:
            annotation_store.mark_corrected(project_id, object_id, payload.frame_index, resolved_video_id, again)
            clicks_changed(project_id, resolved_video_id, object_id, payload.frame_index)
        annotation_store.add_prompt(project_id, {
            "frame_index": payload.frame_index,
            "object_id": object_id,
            "prompt_type": "box" if payload.box else ("point" if payload.points else "text"),
            "box": payload.box,
            "points": points,
            "text": payload.text,
        }, resolved_video_id)
        if token and points:
            undo_store.seal(token)
    return {"frame_index": payload.frame_index, "objects": objects, "session_reset": session_reset, "undo": token}


def _plan(project_id: str, payload: PropagateRequest, video_id: str | None, left: dict[int, set[int]] | None = None) -> tuple[list[Pass], dict[int, set[int]], dict]:
    """What a propagation with these settings does: its passes, the frames each object needs, and both in short for the page.
    left: when planning again during Redo, the frames not done again yet; the others count as done."""
    from_masks = sam_service.tracks_from_masks()
    tracked = _trackable(project_id, payload.session_id, video_id) if from_masks else _prompted.get(payload.session_id, {})
    low, high = sorted((max(0, payload.start_frame), max(0, payload.end_frame)))

    def passes(anchors: dict[int, Iterable[int]]) -> tuple[list[Pass], dict[int, set[int]]]:
        need = annotation_store.frames_to_track(project_id, list(anchors), low, high, payload.redo and left is None, video_id)
        if payload.redo and left is not None:
            allowed = annotation_store.frames_to_track(project_id, list(anchors), low, high, True, video_id)
            need = {o: frames | (allowed[o] & left.get(o, set())) for o, frames in need.items()}
        if from_masks:
            need = {o: frames.difference(anchors[o]) for o, frames in need.items()}
        return build_plan(need, anchors, payload.direction, annotation_store.frames_to_refill(project_id, list(anchors), video_id), from_masks), need

    finished = {int(k) for k, obj in annotation_store.object_records(project_id, video_id).items() if obj.get('finished')}
    wanted = [int(o) for o in payload.object_ids or sorted(tracked) if int(o) not in finished]
    plan, need = passes({o: tracked[o] for o in wanted if tracked.get(o)})
    anchors = annotation_store.anchors(project_id, video_id) if payload.others else {}
    missed, _ = passes({o: anchors[o] for o in payload.others if anchors.get(o) and o not in need and o not in finished})
    return plan, need, {
        "total": sum(len(item) for item in plan), "object_ids": sorted({o for item in plan for o in item.objects}),
        "passes": [[list(item.objects), item.start, item.end] for item in plan],
        "untracked": sorted({o for o in wanted if o not in need} | {o for item in missed for o in item.objects})}


@router.post("/propagate/plan")
def propagation_plan(project_id: str, payload: PropagateRequest, video_id: str | None = Query(default=None)) -> dict:
    """The plan of a propagation without running it, so that the number on the button is what the run will do."""
    return _plan(project_id, payload, video_service.active_video_id(project_id, video_id))[2]


@router.post("/propagate")
def propagate(project_id: str, payload: PropagateRequest, request: Request, video_id: str | None = Query(default=None)) -> StreamingResponse:
    """Track only what is missing: frames without a mask, or whose mask a later correction made out of date."""
    _check_video_session(project_id, payload.session_id, video_id)
    resolved_video_id = video_service.active_video_id(project_id, video_id)
    key = _propagation_cancel_key(project_id, payload.session_id, resolved_video_id)
    previous = _active_run(key)
    if previous and previous.cancel.is_set():
        previous.finished.wait(5)
    run = PropagationRun()
    with _runs_lock:
        if _active_run(key):
            raise HTTPException(409, "SAM is still finishing the previous propagation; try again in a moment.")
        _runs[key] = run
    events: queue.Queue[dict] = queue.Queue(maxsize=64)
    measured = None

    def publish(event: dict, last: bool = False) -> None:
        # Never wait on the browser once stopped: a frozen tab or a stalled proxy used to block SAM here for good.
        deadline = time.monotonic() + 2
        while not run.cancel.is_set() or (last and time.monotonic() < deadline):
            try:
                events.put(event, timeout=0.2)
                return
            except queue.Full:
                if time.monotonic() - run.client_seen > CLIENT_TIMEOUT:
                    run.cancel.set()

    def report(row: dict) -> None:
        try:
            events.put_nowait({"type": "speed", **row})
        except queue.Full:
            pass

    def worker() -> None:
        nonlocal measured
        try:
            from_masks = sam_service.tracks_from_masks()
            job, first = payload, True
            while not run.cancel.is_set():
                with run.saving:
                    run.changed.clear()
                plan, need, summary = _plan(project_id, job, resolved_video_id, None if first else run.left)
                if first and not need and any(annotation_store.object_records(project_id, resolved_video_id).get(str(o), {}).get('finished') for o in payload.object_ids or []):
                    raise RuntimeError("These objects are finished. Open one again first (F).")
                if first and not need:
                    raise RuntimeError("These objects have no mask to track from. Click on each one once, then propagate.")
                with run.saving:
                    if first:
                        run.ids.update(need)
                        run.left = {o: set(frames) for o, frames in need.items()} if payload.redo else {}
                publish({"type": "plan", **summary, **({} if first else {"untracked": []})})
                if plan and not measured:
                    performance.refuse()
                    clip = (video_service.video_info(project_id, resolved_video_id) or {}).get('name') or project_id
                    measured = performance.begin(clip, len(summary["object_ids"]), summary["total"], report, run.cancel.set)
                elif measured:
                    measured.planned = measured.frames + summary["total"]
                    measured.objects = max(measured.objects, len(run.ids))
                for index, item in enumerate(plan):
                    if run.cancel.is_set() or run.changed:  # plan again: an object that was touched may start over with the others
                        break
                    publish({"type": "pass", "index": index})
                    track(item, need, from_masks)
                deadline = time.monotonic() + 30
                while run.marking and not run.cancel.is_set() and time.monotonic() < deadline:
                    time.sleep(0.05)
                with run.saving:
                    if not run.changed:
                        break
                    job = payload.model_copy(update={'object_ids': sorted(run.ids) or [-1], 'others': []})
                first = False
            final = {"type": "cancelled" if run.cancel.is_set() else "done", "backend": sam_service.backend_name()}
        except Exception as exc:
            traceback.print_exc()
            final = {"type": "error", "detail": str(exc)}
        run.finished.set()  # SAM is free from here on, whether or not the browser hears about it
        with _runs_lock:
            if _runs.get(key) is run:
                _runs.pop(key)
        if measured:
            if measured.halted and final['type'] == 'cancelled':
                final['reason'] = measured.halted
            final['speed'] = performance.end(measured, final['type'] if final['type'] != 'error' else f"error: {final['detail']}"[:200])
        publish(final, last=True)

    def track(item: Pass, need: dict[int, set[int]], from_masks: bool) -> None:
        def pointless() -> bool:
            return run.cancel.is_set() or run.changed.issuperset(item.objects)
        if not from_masks:
            sam_service.propagate_in_video(
                project_id, payload.session_id, list(item.objects), item.start, item.end, item.direction, resolved_video_id,
                on_frame=partial(save, item, need), should_cancel=pointless)
            return
        step = -1 if item.direction == 'backward' else 1
        seeds = annotation_store.seed_masks(project_id, list(item.objects), item.start, step, resolved_video_id)
        if seeds:
            sam_service.track_from_masks(
                project_id, payload.session_id, seed_groups(seeds, step), item.start, item.end,
                on_frame=partial(save, replace(item, objects=tuple(seeds)), need), should_cancel=pointless)

    def save(item: Pass, need: dict[int, set[int]], frame: dict) -> None:
        if run.cancel.is_set():
            return
        frame_index = int(frame["frame_index"])
        began = time.monotonic()
        with run.saving:
            object_ids = [o for o in item.objects if frame_index in need[o] and o not in run.changed]
            if object_ids:
                _save_propagated_frame(project_id, frame_index, frame.get("objects") or [], object_ids, resolved_video_id, back=item.direction == 'backward')
                for o in object_ids:
                    run.left.get(o, set()).discard(frame_index)
        if measured:
            measured.frame(time.monotonic() - began)
        publish({"type": "frame", "frame_index": frame_index, "object_ids": object_ids, "held": frame.get("held") or []})

    async def stream():
        last_sent = time.monotonic()
        try:
            while not await request.is_disconnected():
                run.client_seen = time.monotonic()
                try:
                    event = await asyncio.to_thread(events.get, True, 0.25)
                except queue.Empty:
                    if time.monotonic() - last_sent > 10:  # keep idle-timeout proxies from cutting a slow start
                        last_sent = time.monotonic()
                        yield "{\"type\":\"heartbeat\"}\n"
                    continue
                yield json.dumps(event, ensure_ascii=False) + "\n"
                last_sent = time.monotonic()
                if event['type'] in {'done', 'cancelled', 'error'}:
                    break
        finally:
            run.cancel.set()

    threading.Thread(target=worker, daemon=True).start()
    return StreamingResponse(stream(), media_type="application/x-ndjson", headers={"X-Accel-Buffering": "no"})


@router.post("/renumber")
def renumber_objects(project_id: str, payload: ResetSessionRequest, video_id: str | None = Query(default=None)) -> dict:
    """Close gaps in the object numbers. Refused while anything runs that remembers the old numbers."""
    resolved_video_id = video_service.active_video_id(project_id, video_id)
    if not sam_service.tracks_from_masks():
        raise HTTPException(409, "Numbers cannot change while SAM's own session does the tracking (SAM_TRACK_FROM_MASKS=false).")
    if export_jobs.active(project_id):
        raise HTTPException(409, "An export is running. Try again when it is finished.")
    with _runs_lock:
        if any(key.startswith(_propagation_cancel_key(project_id, '', resolved_video_id)) and _active_run(key) for key in list(_runs)):
            raise HTTPException(409, "Propagation is running. Stop it first.")
        try:
            with changing_numbers(project_id):
                numbers = annotation_store.renumber(project_id, resolved_video_id)
        except NumbersInUse as exc:
            raise HTTPException(409, str(exc)) from exc
        corrections = {key: known for key, known in _corrections.items() if key[:2] == (project_id, resolved_video_id)}
        for key in corrections:
            del _corrections[key]
        for key, known in corrections.items():
            if key[2] in numbers:  # a deleted object's number now belongs to another one
                number = numbers[key[2]]
                _corrections[(*key[:2], number, key[3])] = replace(known, annotation=known.annotation and {**known.annotation, 'object_id': number, 'track_id': number})
        undo_store.renumbered(project_id, resolved_video_id, numbers)
        if payload.session_id in _unlinked:
            _unlinked[payload.session_id] = {numbers[old] for old in _unlinked[payload.session_id] if old in numbers}
    return {"moved": {old: new for old, new in numbers.items() if old != new}, "objects": list(annotation_store.object_records(project_id, resolved_video_id).values())}


@router.post("/propagate/cancel")
def cancel_propagation(project_id: str, payload: CancelPropagationRequest, video_id: str | None = Query(default=None)) -> dict:
    """Stop the run. `finished` says whether SAM has let go of the session, so the page need not trust the stream."""
    run = _active_run(_propagation_cancel_key(project_id, payload.session_id, video_service.active_video_id(project_id, video_id)))
    if run is None:
        return {"cancelled": False, "finished": True}
    run.cancel.set()
    return {"cancelled": True, "finished": run.finished.wait(min(max(payload.wait, 0), 10))}


def _save_propagated_frame(project_id: str, frame_index: int, results: list[dict], object_ids: list[int], video_id: str | None, back: bool = False) -> None:
    files = annotation_store.mask_files(project_id, frame_index, video_id)
    by_hand = annotation_store.set_by_hand(project_id, frame_index, video_id)
    object_ids = [o for o in object_ids if o not in by_hand]

    def store(result: dict) -> dict:
        path = files[int(result["object_id"])]
        save_mask_png(result["mask"], path)
        return _annotation(project_id, result, path, is_keyframe=False)

    annotations = list(_savers.map(store, [result for result in results if int(result["object_id"]) in object_ids and int(result["object_id"]) in files]))
    found = {int(ann["object_id"]) for ann in annotations}
    annotation_store.save_tracked_frame(project_id, frame_index, annotations, [o for o in object_ids if o not in found], video_id, back)


def _merge_results_for_object(results: list[dict], object_id: int) -> dict:
    if len(results) == 1:
        result = {**results[0]}
        result["object_id"] = object_id
        result["track_id"] = object_id
        return result
    merged_mask = np.zeros_like(results[0]["mask"], dtype=bool)
    for result in results:
        merged_mask |= np.asarray(result["mask"]).astype(bool)
    first = results[0]
    return {
        **first,
        "object_id": object_id,
        "track_id": object_id,
        "mask": merged_mask,
        "bbox": bbox_from_mask(merged_mask),
        "area": area_from_mask(merged_mask),
        "score": max(float(result.get("score") or 0) for result in results),
    }


def _annotation(project_id: str, result: dict, path: Path, is_keyframe: bool) -> dict:
    root = project_dir(settings.projects_dir, project_id)
    polygons = polygons_from_mask(result["mask"])
    return {
        "object_id": result["object_id"],
        "track_id": result["track_id"],
        "frame_index": result["frame_index"],
        "mask_path": rel_to_project(path, root),
        "polygons": polygons,
        "bbox": result["bbox"],
        "area": result["area"],
        "score": result["score"],
        "source": result["source"],
        "is_keyframe": is_keyframe,
    }


def _mask_url(project_id: str, object_id: int, frame_index: int, video_id: str | None) -> str:
    url = f"api/projects/{project_id}/masks/{object_id}/{frame_index}"
    if video_id:
        url += f"?video_id={video_id}"
    return url


def _propagation_cancel_key(project_id: str, session_id: str, video_id: str | None) -> str:
    return f"{project_id}:{video_id or ''}:{session_id}"

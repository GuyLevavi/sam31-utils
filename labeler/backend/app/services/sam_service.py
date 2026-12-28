import os
import sys
import time
import uuid
import inspect
from collections.abc import Callable
from contextlib import nullcontext, contextmanager
from functools import partial, wraps
from threading import RLock
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.config import Settings
from app.services.annotation_store import AnnotationStore
from app.services.guest_calls import GuestCalls
from app.services.performance import give_back_ram
from app.services.frame_loader import LazyFrameLoader, VideoFrameLoader, lazy_frame_source
from app.services.video_source import has_frame_images
from app.services.sam_tracker import MEMORY_FRAMES, MultiplexTracker
from app.services.sam_state import preserve_prompt_cache, align_multiplex_devices, tolerate_uncached_frames
from app.utils.mask import area_from_mask, bbox_from_mask, read_mask_png


def exclusive_inference(method=None, *, wait: float = 0):
    """wait: seconds to wait for SAM; a propagation may find it finishing a click."""
    if method is None:
        return partial(exclusive_inference, wait=wait)

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        if not (self._inference_lock.acquire(timeout=wait) if wait else self._inference_lock.acquire(blocking=False)):
            raise RuntimeError("SAM is busy with another inference operation; retry when it finishes.")
        try:
            return method(self, *args, **kwargs)
        except Exception as exc:
            if 'out of memory' in str(exc).lower() and self._active_backend != 'mock':
                if self._guests.tracking:  # a click during a propagation: that one goes on
                    raise RuntimeError('Not enough GPU memory for this click while Propagate runs. Stop it first (G).') from None
                self._close_real_sessions()
                self._sessions.clear()
                raise RuntimeError('CUDA out of memory. The inference session was released; start a new session and use fewer objects or a shorter propagation range.') from None
            raise
        finally:
            self._inference_lock.release()
    return wrapped


def _ranges(frames: list[int]) -> list[list[int]]:
    out: list[list[int]] = []
    for frame in frames:
        if out and frame == out[-1][1] + 1:
            out[-1][1] = frame
        else:
            out.append([frame, frame])
    return out


class SAMService:
    def __init__(self, config: Settings, store: AnnotationStore):
        self._inference_lock = RLock()
        self._guests = GuestCalls(self._inference_lock)
        self.config = config
        self.store = store
        self._model: Any | None = None
        self._sessions: dict[str, dict[str, Any]] = {}
        self._active_backend = config.sam_backend
        self._active_device = self._normalize_device(config.sam_device)
        self._fallback_error: str | None = None

    @exclusive_inference
    def load_model(self) -> None:
        if self._active_backend == "mock" or self._model is not None:
            return
        self._activate_torch_device()
        if str(self.config.sam_repo_path) not in sys.path:
            sys.path.insert(0, str(self.config.sam_repo_path))
        from sam3.model_builder import build_sam3_predictor

        attempts: list[tuple[str, Any, Path]] = []
        if self._active_backend == "sam3_multiplex_video":
            attempts.append(("sam3_multiplex_video", "sam3.1", self.config.sam31_checkpoint_path))
            attempts.append(("sam3_video", "sam3", self.config.sam_checkpoint_path))
        elif self._active_backend == "sam3_video":
            attempts.append(("sam3_video", "sam3", self.config.sam_checkpoint_path))
        else:
            raise RuntimeError(f"Unsupported SAM_BACKEND={self._active_backend}")

        errors: list[str] = []
        for backend, version, checkpoint in attempts:
            try:
                with self._torch_device_context():
                    self._model = build_sam3_predictor(
                        checkpoint_path=str(checkpoint),
                        version=version,
                        use_fa3=os.getenv('SAM_USE_FA3', 'false').lower() == 'true',
                        use_rope_real=False,
                        compile=False,
                        warm_up=False,
                        async_loading_frames=False,
                    )
                self._active_backend = backend
                self._configure_state_offload()
                self._configure_interactive_video_tracking()
                self._fallback_error = None
                return
            except Exception as exc:
                errors.append(f"{backend}: {exc}")
        self._active_backend = "mock"
        self._model = None
        self._fallback_error = self._format_fallback_error("real SAM backend failed", " | ".join(errors))
        print(f"Warning: {self._fallback_error}")

    def backend_name(self) -> str:
        return self._active_backend

    def device_name(self) -> str:
        return self._active_device

    def fallback_error(self) -> str | None:
        return self._fallback_error

    def available_devices(self) -> list[dict[str, Any]]:
        try:
            import torch

            if not torch.cuda.is_available():
                return [{"id": "cpu", "label": "CPU", "available": True}]
            devices = []
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                devices.append({
                    "id": f"cuda:{index}",
                    "index": index,
                    "label": f"cuda:{index} - {props.name}",
                    "total_memory_mb": props.total_memory // 1024 // 1024,
                    "available": True,
                })
            return devices
        except Exception as exc:
            return [{"id": self._active_device, "label": f"{self._active_device} ({exc})", "available": False}]

    @exclusive_inference
    def set_device(self, device: str) -> str:
        normalized = self._normalize_device(device)
        self._validate_device(normalized)
        if normalized != self._active_device:
            self._close_real_sessions()
            self._sessions.clear()
            self._model = None
            self._active_device = normalized
            self._fallback_error = None
        return self._active_device

    @exclusive_inference
    def set_backend(self, backend: str) -> str:
        allowed = {"mock", "sam3_video", "sam3_multiplex_video"}
        if backend not in allowed:
            raise ValueError(f"Unsupported SAM backend: {backend}")
        if backend != self._active_backend:
            self._close_real_sessions()
            self._sessions.clear()
            self._model = None
            self._active_backend = backend
            self._fallback_error = None
        return self._active_backend

    def is_video_supported(self) -> bool:
        return self._active_backend in {"mock", "sam3_video", "sam3_multiplex_video"}

    def is_multiplex_supported(self) -> bool:
        return self._active_backend == "sam3_multiplex_video"

    def tracks_from_masks(self) -> bool:
        """label_ui_kit: clicks and propagation work from the saved masks (services/sam_tracker.py), not from what SAM's session
        remembers. SAM_TRACK_FROM_MASKS=false goes back to the session, with its limit of 16 objects."""
        return self.config.sam_track_from_masks and self._active_backend in {'mock', 'sam3_multiplex_video'}

    def find_video_session(self, project_id: str, frames_dir: str) -> dict | None:
        for session_id, session in list(self._sessions.items()):
            if session['project_id'] == project_id and session['frames_dir'] == frames_dir:
                resident = session_id in getattr(self._model, '_all_inference_states', {})
                if self._active_backend == 'mock' or resident:
                    return {'session_id': session_id, 'object_ids': list(session.get('object_ids', []))}
        return None

    def check_video_session(self, project_id: str, session_id: str, frames_dir: str) -> None:
        self._check_project_session(project_id, session_id)
        if self._sessions[session_id]['frames_dir'] != frames_dir:
            raise ValueError('Session does not belong to this video')

    @exclusive_inference
    def start_video_session(self, project_id: str, video_path: str, frames_dir: str) -> str:
        existing = self.find_video_session(project_id, frames_dir)
        if existing:
            return existing['session_id']
        # Browsing another video does not touch the live session. Starting a new
        # one explicitly releases it, keeping only one video resident in memory.
        self._close_real_sessions()
        self._sessions.clear()
        if self._active_backend != 'mock':
            self.load_model()
        session_id = uuid.uuid4().hex if self._active_backend == 'mock' else self._start_real_session(frames_dir, video_path)
        self._sessions[session_id] = {'project_id': project_id, 'frames_dir': frames_dir, 'object_ids': []}
        return session_id

    def marks_while_tracking(self) -> bool:
        """Clicks are possible during a propagation."""
        return self.tracks_from_masks()

    def segment_frame(self, project_id: str, session_id: str | None, frame_index: int, image_path: str, object_id: int | None, **kwargs: Any) -> list[dict]:
        def segment() -> list[dict]:
            return self._segment_frame(project_id, session_id, frame_index, image_path, object_id, **kwargs)
        if kwargs.get('points') and object_id is not None and self.tracks_from_masks():
            return self._guests.call(segment)
        return segment()

    @exclusive_inference
    def _segment_frame(
        self,
        project_id: str,
        session_id: str | None,
        frame_index: int,
        image_path: str,
        object_id: int | None,
        text: str | None = None,
        box: list[float] | None = None,
        points: list[dict] | None = None,
        mask: np.ndarray | None = None,
        category: str | None = None,
        id_base: int | None = None,
        image_size: list[int] | None = None,
        prior: np.ndarray | None = None,
    ) -> list[dict]:
        self._check_project_session(project_id, session_id)
        self._frame_size = tuple(image_size) if image_size else None  # (height, width) when no JPEG on disk
        if self._active_backend != 'mock':
            if not session_id:
                raise RuntimeError('Start a video session before segmenting')
            if points and object_id is not None and self.tracks_from_masks():
                with self._inference_context():
                    mask = self._mask_tracker(session_id).segment(frame_index, points, prior)
                return [self._result_from_mask(frame_index, object_id, mask, self._source_name())] if mask.any() else []
            results = self._real_segment(frame_index, image_path, session_id, object_id, text, box, points or [], id_base)
            if self.tracks_from_masks():
                self.reset_session(project_id, session_id)  # the masks are all we need of what it found
        else:
            results = self._mock_segment(project_id, frame_index, image_path, object_id, text, box, points or [], mask, category, prior)
        if session_id:
            record = self._sessions[session_id]
            previous = [] if any(result.get('session_reset') for result in results) else record.get('object_ids', [])
            record['object_ids'] = sorted(set(previous) | {int(result['object_id']) for result in results})
        return results

    # label_ui_kit: app object ids <-> SAM obj ids. SAM 3.1 treats a text or box prompt as a *concept*
    # prompt: it resets the session and numbers the detections 0..n. Without a map those ids collide with
    # objects already labelled (overwriting their category and masks). Each concept prompt therefore maps
    # SAM id s -> app id (id_base + s); point prompts map an app id to a free SAM id.
    def _maps(self, session_id: str) -> tuple[dict[int, int], dict[int, int]]:
        record = self._sessions[session_id]
        return record.setdefault('app_of', {}), record.setdefault('sam_of', {})

    def _sam_id_for(self, session_id: str, app_id: int) -> int:
        app_of, sam_of = self._maps(session_id)
        if app_id in sam_of:
            return sam_of[app_id]
        sam_id = max([int(app_id)] + [value + 1 for value in app_of])  # identity when it is free
        app_of[sam_id] = int(app_id)
        sam_of[int(app_id)] = sam_id
        return sam_id

    def _reset_maps(self, session_id: str, sam_ids: list[int], id_base: int) -> None:
        app_of, sam_of = self._maps(session_id)
        app_of.clear()
        sam_of.clear()
        for sam_id in sam_ids:
            app_of[int(sam_id)] = int(id_base) + int(sam_id)
            sam_of[int(id_base) + int(sam_id)] = int(sam_id)

    def _check_project_session(self, project_id: str, session_id: str | None) -> None:
        if session_id and self._sessions.get(session_id, {}).get("project_id") != project_id:
            raise ValueError("Session does not belong to this project")

    def add_prompt(self, *args: Any, **kwargs: Any) -> dict:
        results = self.segment_frame(*args, **kwargs)
        return {"objects": results}

    @exclusive_inference
    def propagate_in_video(
        self,
        project_id: str,
        session_id: str,
        object_ids: list[int] | None,
        start_frame: int,
        end_frame: int,
        direction: str,
        video_id: str | None = None,
        on_frame: Callable[[dict], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> list[dict]:
        self._check_project_session(project_id, session_id)
        project = self.store.project_dir(project_id)
        if self._active_backend != "mock":
            return self._real_propagate(session_id, object_ids, start_frame, end_frame, direction, on_frame, should_cancel)
        ids = object_ids or [int(k) for k in self.store.object_records(project_id, video_id)]
        frames: list[dict] = []
        frame_range = self._frame_range(start_frame, end_frame, direction)
        for frame_index in frame_range:
            if should_cancel and should_cancel():
                break
            frame_objects: list[dict] = []
            for object_id in ids:
                if should_cancel and should_cancel():
                    break
                nearest = self.store.nearest_object_mask(project_id, object_id, frame_index, video_id)
                if nearest is None:
                    continue
                _, ann = nearest
                src_mask = project / ann["mask_path"]
                mask = read_mask_png(src_mask)
                frame_objects.append(self._result_from_mask(frame_index, object_id, mask, "mock"))
            if frame_objects:
                frame = {"frame_index": frame_index, "objects": frame_objects}
                if should_cancel and should_cancel():
                    break
                if on_frame:
                    on_frame(frame)
                frames.append({'frame_index': frame_index} if on_frame else frame)
            elif on_frame:
                on_frame({"frame_index": frame_index, "objects": []})  # progress only
        return frames

    def _mask_tracker(self, session_id: str) -> MultiplexTracker:
        record = self._sessions[session_id]
        if 'mask_tracker' not in record:
            record['mask_tracker'] = MultiplexTracker(self._model.model, self._model._all_inference_states[session_id]['state'])
        return record['mask_tracker']

    @exclusive_inference(wait=60)
    def track_from_masks(
        self,
        project_id: str,
        session_id: str,
        groups: list[tuple[int, dict[int, str]]],
        start: int,
        end: int,
        on_frame: Callable[[dict], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> None:
        """label_ui_kit: propagate from saved masks. groups: (seed frame, object id -> mask file); start > end goes backwards."""
        self._check_project_session(project_id, session_id)
        if not self.tracks_from_masks():
            raise RuntimeError(self._fallback_error or 'Tracking from saved masks needs the SAM 3.1 multiplex model.')
        seeds = [(frame, {int(o): read_mask_png(Path(path)) for o, path in masks.items()}) for frame, masks in groups]
        if self._active_backend == 'mock':
            held = {o: mask for _, masks in seeds for o, mask in masks.items()}
            step = 1 if end >= start else -1
            tracked = ((frame, held) for frame in range(start, end + step, step))
            kept = lambda now: sorted({*(seed for seed, _ in seeds), *(f for f in range(now - step * (MEMORY_FRAMES - 1), now + step, step) if (f - start) * step >= 0)})
            context = nullcontext()
        else:
            tracker = self._mask_tracker(session_id)
            tracked = tracker.track(seeds, start, end)
            kept = lambda now: tracker.held
            context = self._inference_context()
        with context, self._guests as guests:
            for frame, masks in tracked:
                guests.serve()
                if should_cancel and should_cancel():
                    return
                if masks is not None and on_frame:
                    on_frame({'frame_index': frame, 'held': _ranges(kept(frame)), 'objects': [self._result_from_mask(frame, o, mask, self._source_name()) for o, mask in masks.items()]})

    @exclusive_inference
    def remove_object(self, project_id: str, session_id: str, object_id: int) -> None:
        self._check_project_session(project_id, session_id)
        if not session_id:
            return
        if self._active_backend == 'mock':
            record = self._sessions[session_id]
            record['object_ids'] = [value for value in record.get('object_ids', []) if value != object_id]
            return
        if self._model is None:
            raise RuntimeError("SAM model is not loaded.")
        app_of, sam_of = self._maps(session_id)
        sam_id = sam_of.pop(int(object_id), None)
        if sam_id is not None:
            app_of.pop(sam_id, None)
            request = {
                "type": "remove_object",
                "session_id": session_id,
                "obj_id": int(sam_id),
            }
            with self._inference_context():
                self._model.handle_request(request)
        record = self._sessions[session_id]
        record['object_ids'] = [value for value in record.get('object_ids', []) if value != object_id]

    @exclusive_inference
    def reset_session(self, project_id: str, session_id: str) -> None:
        self._check_project_session(project_id, session_id)
        if self._active_backend != 'mock':
            with self._inference_context():
                self._model.handle_request({'type': 'reset_session', 'session_id': session_id})
        self._sessions[session_id]['object_ids'] = []
        self._sessions[session_id].pop('app_of', None)
        self._sessions[session_id].pop('sam_of', None)
        self._sessions[session_id].pop('mask_tracker', None)

    def close_project_sessions(self, project_id: str) -> None:
        if not any(session['project_id'] == project_id for session in self._sessions.values()):
            return
        if not self._inference_lock.acquire(blocking=False):
            raise RuntimeError('Project inference is busy')
        try:
            for session_id, session in list(self._sessions.items()):
                if session['project_id'] == project_id:
                    self.close_session(project_id, session_id)
        finally:
            self._inference_lock.release()

    @exclusive_inference
    def close_session(self, project_id: str, session_id: str) -> None:
        self._check_project_session(project_id, session_id)
        if self._model is not None:
            with self._inference_context():
                self._model.handle_request({'type': 'close_session', 'session_id': session_id})
        self._sessions.pop(session_id, None)

    @exclusive_inference
    def unload(self) -> None:
        """Give all of SAM's memory back: the clip it has loaded and the model. The next click or run loads them again."""
        self._close_real_sessions()
        self._sessions.clear()
        self._model = None
        give_back_ram()  # collects garbage first, so that the model is really gone
        torch = sys.modules.get('torch')
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def loaded(self) -> tuple[bool, list[dict]]:
        """Whether the model is in memory, and the clips it has open: session_id, project_id, frames_dir, owner_id, busy."""
        sessions = [{'session_id': session_id, 'busy': self._guests.tracking, **{key: session.get(key, '') for key in ('project_id', 'frames_dir', 'owner_id')}}
                    for session_id, session in list(self._sessions.items())]
        return self._model is not None or bool(sessions), sessions

    def _start_real_session(self, frames_dir: str, video_path: str | None = None) -> str:
        model = self._model.model
        # label_ui_kit: clips with JPEG frames (older imports, frame folders) read those; others read the video
        if not has_frame_images(frames_dir) and video_path and Path(video_path).is_file():
            from app.services.video_source import decoder_status
            decoder = decoder_status()
            if decoder['mode'] != 'video':
                raise RuntimeError(f"This clip is read from the video with torchcodec, which is not available now: {decoder['reason']}")
            loader = VideoFrameLoader(video_path, model.image_size, model.image_mean,
                                      model.image_std, self.config.sam_frame_cache_size)
        else:
            loader = LazyFrameLoader(frames_dir, model.image_size, model.image_mean,
                                     model.image_std, self.config.sam_frame_cache_size)
        kwargs: dict[str, Any] = {'resource_path': frames_dir, 'offload_video_to_cpu': True,
                                  'async_loading_frames': False}
        parameters = inspect.signature(model.init_state).parameters
        if 'offload_state_to_cpu' in parameters:
            kwargs['offload_state_to_cpu'] = self.config.sam_offload_state_to_cpu
        if 'video_loader_type' in parameters:
            kwargs['video_loader_type'] = getattr(self._model, 'video_loader_type', 'cv2')
        # Preserve the official init_state, including subclass-specific state. Only
        # replace its eager frame source while this serialized call is running.
        with self._inference_context(), lazy_frame_source(model, loader):
            inference_state = model.init_state(**kwargs)
        session_id = str(uuid.uuid4())
        self._model._all_inference_states[session_id] = {
            'state': inference_state, 'session_id': session_id,
            'start_time': time.time(), 'last_use_time': time.time(), 'frame_loader': loader}
        return session_id

    def _trim_feature_cache(self, session_id: str) -> None:
        session = getattr(self._model, '_all_inference_states', {}).get(session_id, {})
        cache = session.get('state', {}).get('feature_cache', {})
        keys = [key for key in cache if isinstance(key, int)]
        for key in keys[:-self.config.sam_feature_cache_size]:
            cache.pop(key, None)

    @contextmanager
    def _inference_context(self):
        import torch
        with self._torch_device_context(), torch.inference_mode():
            precision = {'float16': torch.float16, 'bfloat16': torch.bfloat16}.get(self.config.sam_precision)
            autocast = torch.autocast(device_type='cuda', dtype=precision) if precision and self._active_device != 'cpu' else nullcontext()
            with autocast:
                yield

    def _close_real_sessions(self) -> None:
        if self._model is None or not hasattr(self._model, "_all_inference_states"):
            return
        for session_id in list(self._model._all_inference_states.keys()):
            try:
                self._model.handle_request({"type": "close_session", "session_id": session_id})
            except Exception as exc:
                print(f"Warning: failed to close stale SAM session {session_id}: {exc}")
                self._model._all_inference_states.pop(session_id, None)
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _normalize_device(self, device: str | None) -> str:
        value = (device or "cuda:0").strip().lower()
        if value in {"auto", "cuda"}:
            return "cuda:0"
        if value.isdigit():
            return f"cuda:{value}"
        return value

    def _validate_device(self, device: str) -> None:
        if device == "cpu":
            return
        if not device.startswith("cuda:"):
            raise ValueError(f"Unsupported SAM_DEVICE={device}. Use cuda:N, N, auto, or cpu.")
        try:
            index = int(device.split(":", 1)[1])
        except ValueError as exc:
            raise ValueError(f"Unsupported SAM_DEVICE={device}. Use cuda:N.") from exc
        try:
            import torch

            if not torch.cuda.is_available():
                raise ValueError("CUDA is not available in this Python environment.")
            count = torch.cuda.device_count()
            if index < 0 or index >= count:
                raise ValueError(f"CUDA device index {index} is out of range; available devices: 0..{count - 1}.")
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Could not validate CUDA device {device}: {exc}") from exc

    def _activate_torch_device(self) -> None:
        if self._active_device == "cpu":
            raise RuntimeError("Real SAM3 backends require CUDA because the local SAM3 code calls .cuda(). Use SAM_BACKEND=mock for CPU.")
        self._validate_device(self._active_device)
        import torch

        index = int(self._active_device.split(":", 1)[1])
        torch.cuda.set_device(index)
        print(f"SAM using CUDA device {self._active_device}: {torch.cuda.get_device_name(index)}", flush=True)

    def _torch_device_context(self):
        if self._active_device == "cpu":
            return nullcontext()
        import torch

        index = int(self._active_device.split(":", 1)[1])
        torch.cuda.set_device(index)
        return torch.cuda.device(index)

    def _real_segment(self, frame_index: int, image_path: str, session_id: str | None, object_id: int | None, text: str | None, box: list[float] | None, points: list[dict], id_base: int | None = None) -> list[dict]:
        if not session_id:
            raise RuntimeError("A SAM video session is required for real SAM segmentation.")
        height, width = self._image_shape(image_path)
        if points:
            text = None
            box = None
        concept = not points  # text and/or box: SAM resets the session and detects every match
        if concept:
            object_id = None
            if id_base is None:
                id_base = max([int(v) for v in self.store.object_records(self._sessions[session_id]['project_id'])] + [0]) + 1
        request: dict[str, Any] = {
            "type": "add_prompt",
            "session_id": session_id,
            "frame_index": frame_index,
            "text": text,
        }
        if object_id is not None:
            request["obj_id"] = self._sam_id_for(session_id, int(object_id))
        if box:
            x1, y1, x2, y2 = box
            x1 = max(0.0, min(float(width), float(x1)))
            x2 = max(0.0, min(float(width), float(x2)))
            y1 = max(0.0, min(float(height), float(y1)))
            y2 = max(0.0, min(float(height), float(y2)))
            x1, x2 = sorted((x1, x2))
            y1, y2 = sorted((y1, y2))
            if x2 - x1 < 1 or y2 - y1 < 1:
                raise RuntimeError(f"Box prompt is too small after clamping: {[x1, y1, x2, y2]}")
            request["bounding_boxes"] = [[
                x1 / width,
                y1 / height,
                (x2 - x1) / width,
                (y2 - y1) / height,
            ]]
            request["bounding_box_labels"] = [1]
            request["output_prob_thresh"] = 0.25
        if points:
            request["points"] = [
                [
                    max(0.0, min(1.0, float(p["x"]) / width)),
                    max(0.0, min(1.0, float(p["y"]) / height)),
                ]
                for p in points
            ]
            request["point_labels"] = [int(p.get("label", 1)) for p in points]
        base = id_base if concept else None
        results = self._run_real_prompt_request(frame_index, width, height, request, base)
        if not results:
            time.sleep(0.15)
            print("SAM prompt returned no masks on first attempt; retrying once.", flush=True)
            results = self._run_real_prompt_request(frame_index, width, height, request, base)
        # (the old point->box fallback is gone: a box prompt silently reset the whole SAM session)
        if box and len(results) > 1:
            results = [max(results, key=lambda result: self._box_iou(result["bbox"], box))]
        if points and object_id is not None:
            own = [result for result in results if int(result["object_id"]) == int(object_id)]
            if own:
                results = own
        if points and len(results) > 1:
            results = [min(results, key=lambda result: self._point_bbox_distance(result["bbox"], points))]
        if object_id is not None and len(results) == 1:
            results[0]["object_id"] = object_id
            results[0]["track_id"] = object_id
        if concept and not self.tracks_from_masks():
            for result in results:
                result["session_reset"] = True
        return results

    def _run_real_prompt_request(self, frame_index: int, width: int, height: int, request: dict[str, Any], concept_base: int | None = None) -> list[dict]:
        self._log_real_prompt_request(frame_index, width, height, request)
        session_id = request['session_id']
        try:
            with self._inference_context():
                response = self._model.handle_request(request)
                outputs = response.get("outputs", {})
                self._log_real_prompt_response(outputs)
                if concept_base is not None:
                    sam_ids = [int(v) for v in self._to_numpy(outputs.get("out_obj_ids", [])).reshape(-1)]
                    self._reset_maps(session_id, sam_ids, concept_base)
                    print(f"SAM concept prompt reset the session: sam ids {sam_ids} -> app ids {[concept_base + v for v in sam_ids]}", flush=True)
                return self._results_from_outputs(frame_index, outputs, width, height, self._source_name(), session_id=session_id)
        finally:
            self._trim_feature_cache(request['session_id'])

    def _point_box_fallback_request(self, request: dict[str, Any], points: list[dict], width: int, height: int) -> dict[str, Any]:
        positives = [p for p in points if int(p.get("label", 1)) == 1]
        center_x = sum(float(p["x"]) for p in positives) / len(positives)
        center_y = sum(float(p["y"]) for p in positives) / len(positives)
        side = max(96.0, min(float(width), float(height)) * 0.10)
        x1 = max(0.0, center_x - side / 2)
        y1 = max(0.0, center_y - side / 2)
        x2 = min(float(width), center_x + side / 2)
        y2 = min(float(height), center_y + side / 2)
        fallback = {
            "type": "add_prompt",
            "session_id": request["session_id"],
            "frame_index": request["frame_index"],
            "text": request.get("text"),
            "bounding_boxes": [[
                x1 / width,
                y1 / height,
                (x2 - x1) / width,
                (y2 - y1) / height,
            ]],
            "bounding_box_labels": [1],
            "output_prob_thresh": 0.25,
        }
        print("SAM point prompt returned no masks; retrying as a local box prompt.", flush=True)
        return fallback

    def _real_propagate(
        self,
        session_id: str,
        object_ids: list[int] | None,
        start_frame: int,
        end_frame: int,
        direction: str,
        on_frame: Callable[[dict], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> list[dict]:
        sam_of = self._maps(session_id)[1]
        if object_ids:
            untracked = [int(v) for v in object_ids if int(v) not in sam_of]
            if untracked:
                print(f"SAM propagate: objects {untracked} are not tracked in this SAM session (labelled before a text/box prompt reset it); skipping them", flush=True)
            object_ids = [sam_of[int(v)] for v in object_ids if int(v) in sam_of]
            if not object_ids:
                raise RuntimeError("None of these objects are tracked in the current SAM session (a text or box prompt restarts it). Re-add them with point prompts, then propagate.")
        propagation_object_ids = self._multiplex_propagation_object_ids(session_id, object_ids)
        app_of = self._maps(session_id)[0]
        result_filter = [app_of[v] for v in propagation_object_ids if v in app_of] if propagation_object_ids else None
        request = self._propagation_request(session_id, start_frame, end_frame, direction)
        self._force_multiplex_partial_propagation(session_id, propagation_object_ids, start_frame)
        self._log_multiplex_propagation_state(session_id, start_frame, propagation_object_ids, "before-propagation")
        print(f"SAM propagate request: {request}", flush=True)
        frames: list[dict] = []
        aborted_empty_start = self._consume_real_propagation_stream(request, start_frame, end_frame, propagation_object_ids, on_frame, frames, abort_on_empty_start=True, should_cancel=should_cancel, result_filter=result_filter)
        if should_cancel and should_cancel():
            print(f"SAM propagate cancelled after {len(frames)} frame(s).", flush=True)
            return frames
        if aborted_empty_start or not frames:
            time.sleep(0.15)
            if aborted_empty_start:
                reason = "empty start item"
            else:
                reason = "no frames"
            print(f"SAM propagate returned {reason} on first attempt; retrying once.", flush=True)
            self._consume_real_propagation_stream(request, start_frame, end_frame, propagation_object_ids, on_frame, frames, abort_on_empty_start=False, should_cancel=should_cancel, result_filter=result_filter)
        print(f"SAM propagate frames saved candidates: {len(frames)}", flush=True)
        return frames

    def _propagation_request(self, session_id: str, start_frame: int, end_frame: int, direction: str) -> dict[str, Any]:
        propagation_direction = {"bidirectional": "both"}.get(direction, direction)
        if self._active_backend == "sam3_multiplex_video":
            # label_ui_kit: forward tracks [start, start+max]; backward tracks [start-1 .. start-max]
            backward = propagation_direction == "backward"
            return {
                "type": "propagate_in_video",
                "session_id": session_id,
                "propagation_direction": propagation_direction,
                "start_frame_index": start_frame + 1 if backward else start_frame,
                "max_frame_num_to_track": abs(end_frame - start_frame) + (1 if backward else 0),
            }
        return {
            "type": "propagate_in_video",
            "session_id": session_id,
            "propagation_direction": propagation_direction,
            "start_frame_index": start_frame,
            "max_frame_num_to_track": abs(end_frame - start_frame) + 1,
        }

    def _consume_real_propagation_stream(
        self,
        request: dict[str, Any],
        start_frame: int,
        end_frame: int,
        propagation_object_ids: list[int] | None,
        on_frame: Callable[[dict], None] | None,
        frames: list[dict],
        abort_on_empty_start: bool,
        should_cancel: Callable[[], bool] | None = None,
        result_filter: list[int] | None = None,
    ) -> bool:
        with self._inference_context():
            from contextlib import closing
            with closing(self._model.handle_stream_request(request)) as stream:
                for item in stream:
                    if should_cancel and should_cancel():
                        return False
                    frame_index = int(item["frame_index"])
                    try:
                        if self._handle_propagation_item(item, frame_index, request, start_frame, end_frame, propagation_object_ids, on_frame, frames, abort_on_empty_start, should_cancel, result_filter):
                            return True
                        if should_cancel and should_cancel():
                            return False
                    finally:
                        self._evict_cached_output(str(request['session_id']), frame_index)
                        self._trim_tracker_memory(str(request['session_id']), frame_index, request.get('propagation_direction') == 'backward')
        return False

    # label_ui_kit: for every propagated frame SAM 3.1 keeps the frame's image features, their positional
    # encoding and the encoded mask (~10-13 MB) once per point-made object, for the life of the session. It only
    # ever reads them back from the 6 frames next to the one being tracked and from the prompted frames.
    MEMORY_WINDOW = 8

    def _tracker_states(self, session_id: str) -> list[dict]:
        session = getattr(self._model, '_all_inference_states', {}).get(session_id)
        state = session.get('state') if isinstance(session, dict) else None
        return list(state.get('sam2_inference_states') or []) if isinstance(state, dict) else []

    @staticmethod
    def _drop_memory(output: Any) -> None:
        # SAM skips a memory frame whose maskmem_features is None; mask logits and object pointers stay
        if isinstance(output, dict):
            for key in ('maskmem_features', 'image_features', 'image_pos_enc'):
                if output.get(key) is not None:
                    output[key] = None

    def _trim_tracker_memory(self, session_id: str, frame_index: int, backward: bool) -> None:
        if not self.config.sam_trim_tracker_memory or self._active_backend != 'sam3_multiplex_video':
            return
        behind = frame_index + self.MEMORY_WINDOW if backward else frame_index - self.MEMORY_WINDOW
        for state in self._tracker_states(session_id):
            if len(state.get('obj_ids', [])) != 1:
                continue  # objects of a text prompt share one state (and one copy); SAM re-slices those tensors
            outputs = state.get('output_dict', {})
            prompted = outputs.get('cond_frame_outputs', {})
            if any(abs(behind - int(f)) <= self.MEMORY_WINDOW for f in prompted):
                continue  # needed when tracking starts from a prompt in the other direction
            self._drop_memory(outputs.get('non_cond_frame_outputs', {}).get(behind))

    def _evict_cached_output(self, session_id: str, frame_index: int) -> None:
        # label_ui_kit: SAM keeps a full-resolution mask per object for every propagated frame on the GPU
        # (cached_frame_outputs, ~W*H bytes per object per frame) until the session is reset. The app has
        # saved the frame by now, so drop SAM's copy; newer SAM 3.1 does the same with
        # evict_cached_frame_outputs=True. tolerate_uncached_frames covers later prompts on this frame.
        if not self.config.sam_evict_frame_outputs:
            return
        session = getattr(self._model, '_all_inference_states', {}).get(session_id)
        state = session.get('state') if isinstance(session, dict) else None
        cache = state.get('cached_frame_outputs') if isinstance(state, dict) else None
        if isinstance(cache, dict):
            cache.pop(frame_index, None)

    def _handle_propagation_item(self, item, frame_index, request, start_frame, end_frame, propagation_object_ids,
                                 on_frame, frames, abort_on_empty_start, should_cancel, result_filter) -> bool:
        """Save one propagated frame. Returns True to restart the propagation (cold-start empty item)."""
        if frame_index < min(start_frame, end_frame) or frame_index > max(start_frame, end_frame):
            return False
        outputs = item.get("outputs", item)
        if abort_on_empty_start and not frames and self._is_empty_propagation_outputs(outputs):
            print(f"SAM propagate cold-start empty item at frame {frame_index}; restarting propagation.", flush=True)
            return True
        self._log_propagate_item(frame_index, outputs)
        if self._is_empty_propagation_outputs(outputs):
            self._log_multiplex_propagation_state(
                str(request.get("session_id", "")),
                frame_index,
                propagation_object_ids,
                "empty-propagation-output",
            )
        masks = outputs.get("out_binary_masks")
        if masks is None:
            if on_frame:
                on_frame({"frame_index": frame_index, "objects": []})
            return False
        if len(masks.shape) >= 3:
            height, width = masks.shape[-2], masks.shape[-1]
        else:
            height, width = 0, 0
        results = self._results_from_outputs(frame_index, outputs, width, height, self._source_name(), result_filter, session_id=str(request['session_id']))
        if results:
            frame = {"frame_index": frame_index, "objects": results}
            if should_cancel and should_cancel():
                return False
            if on_frame:
                on_frame(frame)
            frames.append({'frame_index': frame_index} if on_frame else frame)
            self._trim_feature_cache(str(request['session_id']))
        elif on_frame:
            on_frame({"frame_index": frame_index, "objects": []})  # progress only
            self._trim_feature_cache(str(request['session_id']))
        return False

    def _is_empty_propagation_outputs(self, outputs: dict[str, Any]) -> bool:
        obj_ids = self._to_numpy(outputs.get("out_obj_ids", []))
        masks = self._to_numpy(outputs.get("out_binary_masks", []))
        if obj_ids.size == 0:
            return True
        return masks.ndim >= 3 and masks.shape[0] == 0

    def _multiplex_propagation_object_ids(self, session_id: str, object_ids: list[int] | None) -> list[int] | None:
        if self._active_backend != "sam3_multiplex_video" or not object_ids:
            return object_ids
        session = getattr(self._model, "_all_inference_states", {}).get(session_id)
        inference_state = session.get("state") if isinstance(session, dict) else None
        if not isinstance(inference_state, dict):
            return object_ids
        valid_ids: set[int] = set()
        for state in inference_state.get("sam2_inference_states", []):
            valid_ids.update(int(obj_id) for obj_id in state.get("obj_ids", []))
        filtered = [int(object_id) for object_id in object_ids if int(object_id) in valid_ids]
        skipped = [int(object_id) for object_id in object_ids if int(object_id) not in valid_ids]
        if skipped:
            print(f"SAM skipping non-SAM2 propagation object_ids={skipped}; valid_sam2_object_ids={sorted(valid_ids)}", flush=True)
        if not filtered:
            raise RuntimeError("No selected objects are registered in the current SAM3.1 tracker state. Add/refine an object with a point prompt in this session before propagating.")
        return filtered

    def _force_multiplex_partial_propagation(self, session_id: str, object_ids: list[int] | None, start_frame: int) -> None:
        if self._active_backend != "sam3_multiplex_video" or not object_ids:
            return
        session = getattr(self._model, "_all_inference_states", {}).get(session_id)
        inference_state = session.get("state") if isinstance(session, dict) else None
        if not isinstance(inference_state, dict):
            return
        model = getattr(self._model, "model", None)
        add_action_history = getattr(model, "add_action_history", None)
        if not callable(add_action_history):
            return
        add_action_history(
            inference_state,
            action_type="refine",
            frame_idx=start_frame,
            obj_ids=[int(object_id) for object_id in object_ids],
        )

    def _mock_segment(self, project_id: str, frame_index: int, image_path: str, object_id: int | None, text: str | None, box: list[float] | None, points: list[dict], mask: np.ndarray | None, category: str | None, prior: np.ndarray | None = None) -> list[dict]:
        height, width = self._image_shape(image_path)
        tracked = self.store.ensure_object(project_id, object_id, category, frame_index)
        object_id = int(tracked["object_id"])
        if mask is None:
            mask = np.zeros((height, width), dtype=bool) if prior is None else prior.copy()
            if box:
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                x1, x2 = sorted((max(0, x1), min(width, x2)))
                y1, y2 = sorted((max(0, y1), min(height, y2)))
                mask[y1:y2, x1:x2] = True
            elif points:
                for point in points:
                    center = (int(point["x"]), int(point["y"]))
                    layer = np.zeros((height, width), dtype=np.uint8)
                    cv2.circle(layer, center, 28, 1, -1)
                    if int(point.get("label", 1)) == 1:
                        mask |= layer.astype(bool)
                    else:
                        mask &= ~layer.astype(bool)
            elif text:
                x1, x2 = width // 3, width * 2 // 3
                y1, y2 = height // 3, height * 2 // 3
                mask[y1:y2, x1:x2] = True
        return [self._result_from_mask(frame_index, object_id, mask, "mock")]

    def _result_from_mask(self, frame_index: int, object_id: int, mask: np.ndarray, source: str) -> dict:
        return {
            "frame_index": frame_index,
            "object_id": object_id,
            "track_id": object_id,
            "mask": mask,
            "bbox": bbox_from_mask(mask),
            "area": area_from_mask(mask),
            "score": 1.0,
            "source": source,
        }

    def _results_from_outputs(self, frame_index: int, outputs: dict[str, Any], width: int, height: int, source: str, filter_object_ids: list[int] | None = None, session_id: str | None = None) -> list[dict]:
        obj_ids = self._to_numpy(outputs.get("out_obj_ids", []))
        masks = self._to_numpy(outputs.get("out_binary_masks", []))
        if masks.ndim == 2:
            masks = masks[None, :, :]
        app_of = self._maps(session_id)[0] if session_id in self._sessions else None
        results: list[dict] = []
        for index, mask in enumerate(masks):
            object_id = int(obj_ids[index]) if index < len(obj_ids) else index + 1
            if app_of is not None:
                if object_id not in app_of:
                    continue  # a SAM id this session never handed to the app
                object_id = app_of[object_id]
            if filter_object_ids and object_id not in filter_object_ids:
                continue
            binary = mask.astype(bool)
            if binary.ndim == 3:
                binary = binary.squeeze()
            if not binary.any():
                continue
            results.append(self._result_from_mask(frame_index, object_id, binary, source))
        return results

    def _log_real_prompt_request(self, frame_index: int, width: int, height: int, request: dict[str, Any]) -> None:
        if not self.config.sam_debug_logging:
            return
        prompt_type = "point" if request.get("points") is not None else ("box" if request.get("bounding_boxes") is not None else "text")
        details = {
            "backend": self._active_backend,
            "frame": frame_index,
            "image_size": [width, height],
            "prompt_type": prompt_type,
            "obj_id": request.get("obj_id"),
            "box_xywh_norm": request.get("bounding_boxes"),
            "points_norm": request.get("points"),
            "point_labels": request.get("point_labels"),
            "text": request.get("text"),
            "output_prob_thresh": request.get("output_prob_thresh"),
        }
        print(f"SAM prompt request: {details}", flush=True)

    def _log_real_prompt_response(self, outputs: dict[str, Any]) -> None:
        if not self.config.sam_debug_logging:
            return
        obj_ids = self._to_numpy(outputs.get("out_obj_ids", []))
        masks = self._to_numpy(outputs.get("out_binary_masks", []))
        boxes = self._to_numpy(outputs.get("out_boxes_xywh", []))
        mask_sums = []
        if masks.size:
            masks_for_sum = masks
            if masks_for_sum.ndim == 2:
                masks_for_sum = masks_for_sum[None, :, :]
            mask_sums = [int(np.asarray(mask).astype(bool).sum()) for mask in masks_for_sum]
        details = {
            "obj_ids_shape": list(obj_ids.shape),
            "obj_ids": obj_ids.tolist() if obj_ids.size <= 20 else obj_ids[:20].tolist(),
            "masks_shape": list(masks.shape),
            "mask_sums": mask_sums[:20],
            "boxes_shape": list(boxes.shape),
        }
        print(f"SAM prompt response: {details}", flush=True)

    def _log_propagate_item(self, frame_index: int, outputs: dict[str, Any]) -> None:
        if not self.config.sam_debug_logging:
            return
        obj_ids = self._to_numpy(outputs.get("out_obj_ids", []))
        masks = self._to_numpy(outputs.get("out_binary_masks", []))
        mask_sums = []
        if masks.size:
            masks_for_sum = masks
            if masks_for_sum.ndim == 2:
                masks_for_sum = masks_for_sum[None, :, :]
            mask_sums = [int(np.asarray(mask).astype(bool).sum()) for mask in masks_for_sum[:20]]
        print(
            "SAM propagate item: "
            f"{{'frame': {frame_index}, 'obj_ids': {obj_ids.tolist() if obj_ids.size <= 20 else obj_ids[:20].tolist()}, "
            f"'masks_shape': {list(masks.shape)}, 'mask_sums': {mask_sums}}}",
            flush=True,
        )

    def _log_multiplex_propagation_state(
        self,
        session_id: str,
        frame_index: int,
        object_ids: list[int] | None,
        label: str,
    ) -> None:
        if not self.config.sam_debug_logging:
            return
        if self._active_backend != "sam3_multiplex_video" or self._model is None:
            return
        session = getattr(self._model, "_all_inference_states", {}).get(session_id)
        inference_state = session.get("state") if isinstance(session, dict) else None
        if not isinstance(inference_state, dict):
            print(f"SAM multiplex state {label}: missing session state for {session_id}", flush=True)
            return

        selected = {int(obj_id) for obj_id in object_ids} if object_ids else None
        tracker_metadata = inference_state.get("tracker_metadata", {})
        rank0_metadata = tracker_metadata.get("rank0_metadata", {}) if isinstance(tracker_metadata, dict) else {}
        suppressed = rank0_metadata.get("suppressed_obj_ids", {})
        try:
            suppressed_at_frame = sorted(int(obj_id) for obj_id in suppressed.get(frame_index, set()))
        except Exception:
            suppressed_at_frame = []

        details: dict[str, Any] = {
            "label": label,
            "frame": frame_index,
            "selected_object_ids": sorted(selected) if selected is not None else None,
            "sam2_state_count": len(inference_state.get("sam2_inference_states", [])),
            "cached_frame_output_keys_nearby": self._nearby_keys(inference_state.get("cached_frame_outputs", {}), frame_index),
            "tracker_obj_ids_all": self._small_int_list(tracker_metadata.get("obj_ids_all_gpu", [])) if isinstance(tracker_metadata, dict) else [],
            "suppressed_at_frame": suppressed_at_frame,
            "states": [],
        }

        for state_index, sam2_state in enumerate(inference_state.get("sam2_inference_states", [])):
            state_obj_ids = self._small_int_list(sam2_state.get("obj_ids", []))
            if selected is not None and not (set(state_obj_ids) & selected):
                continue
            obj_id_to_idx = sam2_state.get("obj_id_to_idx", {})
            state_detail: dict[str, Any] = {
                "state_index": state_index,
                "obj_ids": state_obj_ids,
                "tracked_frame": sam2_state.get("frames_already_tracked", {}).get(frame_index),
                "output_cond_keys_nearby": self._nearby_keys(sam2_state.get("output_dict", {}).get("cond_frame_outputs", {}), frame_index),
                "output_non_cond_keys_nearby": self._nearby_keys(sam2_state.get("output_dict", {}).get("non_cond_frame_outputs", {}), frame_index),
                "objects": [],
            }
            inspect_obj_ids = state_obj_ids if selected is None else [obj_id for obj_id in state_obj_ids if obj_id in selected]
            for obj_id in inspect_obj_ids[:8]:
                obj_idx = obj_id_to_idx.get(obj_id)
                if obj_idx is None:
                    obj_idx = obj_id_to_idx.get(str(obj_id))
                object_detail: dict[str, Any] = {
                    "obj_id": obj_id,
                    "obj_idx": int(obj_idx) if obj_idx is not None else None,
                    "point_frames": [],
                    "mask_frames": [],
                    "temp_cond_keys_nearby": [],
                    "temp_non_cond_keys_nearby": [],
                    "frame_output": self._sam2_object_frame_output_summary(sam2_state, obj_idx, frame_index),
                }
                if obj_idx is not None:
                    point_inputs = sam2_state.get("point_inputs_per_obj", {}).get(obj_idx, {})
                    mask_inputs = sam2_state.get("mask_inputs_per_obj", {}).get(obj_idx, {})
                    temp_outputs = sam2_state.get("temp_output_dict_per_obj", {}).get(obj_idx, {})
                    object_detail["point_frames"] = self._small_int_list(point_inputs.keys())
                    object_detail["mask_frames"] = self._small_int_list(mask_inputs.keys())
                    object_detail["temp_cond_keys_nearby"] = self._nearby_keys(temp_outputs.get("cond_frame_outputs", {}), frame_index)
                    object_detail["temp_non_cond_keys_nearby"] = self._nearby_keys(temp_outputs.get("non_cond_frame_outputs", {}), frame_index)
                state_detail["objects"].append(object_detail)
            details["states"].append(state_detail)

        print(f"SAM multiplex propagation state: {details}", flush=True)

    def _sam2_object_frame_output_summary(self, sam2_state: dict[str, Any], obj_idx: Any, frame_index: int) -> dict[str, Any] | None:
        if obj_idx is None:
            return None
        per_obj = sam2_state.get("output_dict_per_obj", {}).get(obj_idx, {})
        for storage_key in ("cond_frame_outputs", "non_cond_frame_outputs"):
            frame_out = per_obj.get(storage_key, {}).get(frame_index)
            if frame_out is None:
                continue
            pred_masks = self._to_numpy(frame_out.get("pred_masks", []))
            score_logits = self._to_numpy(frame_out.get("object_score_logits", []))
            return {
                "storage_key": storage_key,
                "pred_masks_shape": list(pred_masks.shape),
                "pred_mask_positive_sum": int((pred_masks > 0).sum()) if pred_masks.size else 0,
                "object_score_logits": score_logits.reshape(-1).tolist()[:8] if score_logits.size else [],
            }
        return None

    def _nearby_keys(self, mapping: Any, frame_index: int, radius: int = 3) -> list[int]:
        if not hasattr(mapping, "keys"):
            return []
        keys: list[int] = []
        for key in mapping.keys():
            try:
                value = int(key)
            except Exception:
                continue
            if abs(value - frame_index) <= radius:
                keys.append(value)
        return sorted(keys)

    def _small_int_list(self, values: Any, limit: int = 20) -> list[int]:
        result: list[int] = []
        for value in list(values)[:limit]:
            try:
                result.append(int(value))
            except Exception:
                continue
        return result

    def _source_name(self) -> str:
        if self._active_backend == "sam3_multiplex_video":
            return "sam3_multiplex"
        if self._active_backend == "sam3_video":
            return "sam3_video"
        return self._active_backend

    def _configure_state_offload(self) -> None:
        tracker = getattr(self._model.model, 'tracker', None)
        if tracker is None or not hasattr(tracker, 'init_state'):
            return
        original = tracker.init_state
        if 'offload_state_to_cpu' not in inspect.signature(original).parameters:
            return
        @wraps(original)
        def init_state(*args, **kwargs):
            kwargs.setdefault('offload_state_to_cpu', self.config.sam_offload_state_to_cpu)
            return original(*args, **kwargs)
        tracker.init_state = init_state

    def _configure_interactive_video_tracking(self) -> None:
        if self._active_backend != "sam3_multiplex_video" or self._model is None:
            return
        model = getattr(self._model, "model", None)
        if model is None:
            return
        tracker = getattr(model, 'tracker', None)
        if tracker is not None:
            preserve_prompt_cache(tracker)
            align_multiplex_devices(tracker)
        guarded = tolerate_uncached_frames(model)
        for name, value in {
            "hotstart_delay": 0,
            "masklet_confirmation_enable": False,
            "postprocess_batch_size": 1,
        }.items():
            if hasattr(model, name):
                setattr(model, name, value)
        if self.config.sam_track_from_masks:
            model.max_num_objects = 128  # the model's own default; the predictor's 16 also cuts what a text prompt finds
        print(
            "SAM3.1 multiplex interactive tracking config: "
            f"uncached_frame_guard={guarded}, "
            f"hotstart_delay={getattr(model, 'hotstart_delay', None)}, "
            f"masklet_confirmation_enable={getattr(model, 'masklet_confirmation_enable', None)}, "
            f"postprocess_batch_size={getattr(model, 'postprocess_batch_size', None)}",
            flush=True,
        )

    def _format_fallback_error(self, context: str, detail: str) -> str:
        message = f"{context}; falling back to mock. {detail}"
        if "CUDA error" in detail:
            message += " Restart the backend process before retrying a real SAM backend; CUDA launch failures can leave the process CUDA context invalid. Set CUDA_LAUNCH_BLOCKING=1 before starting the backend for a more accurate stack trace."
        return message

    def _to_numpy(self, value: Any) -> np.ndarray:
        if value is None:
            return np.array([])
        if hasattr(value, "detach"):
            if str(getattr(value, "dtype", "")) == "torch.bfloat16":
                value = value.float()
            value = value.detach().cpu().numpy()
        return np.asarray(value)

    def _image_shape(self, image_path: str) -> tuple[int, int]:
        size = getattr(self, '_frame_size', None)
        if size:  # label_ui_kit: frame read from the video on demand; size comes from the video metadata
            return int(size[0]), int(size[1])
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(image_path)
        height, width = image.shape[:2]
        return height, width

    def _box_iou(self, first: list[float], second: list[float]) -> float:
        ax1, ay1, ax2, ay2 = first
        bx1, by1, bx2, by2 = second
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        first_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        second_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = first_area + second_area - intersection
        return intersection / union if union > 0 else 0.0

    def _point_bbox_distance(self, bbox: list[float], points: list[dict]) -> float:
        positives = [p for p in points if int(p.get("label", 1)) == 1] or points
        px = sum(float(p["x"]) for p in positives) / len(positives)
        py = sum(float(p["y"]) for p in positives) / len(positives)
        x1, y1, x2, y2 = bbox
        if x1 <= px <= x2 and y1 <= py <= y2:
            return 0.0
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        return (cx - px) ** 2 + (cy - py) ** 2

    def _frame_range(self, start_frame: int, end_frame: int, direction: str) -> range:
        if direction == "backward":
            return range(start_frame, end_frame - 1, -1)
        return range(start_frame, end_frame + 1)

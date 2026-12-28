"""label_ui_kit: browse the pod filesystem and add videos/frame folders from it (nothing is uploaded)."""
import logging

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from app.api.deps import annotation_store, sam_service, video_service
from app.api.numbers import keeps_numbers
from app.services import pod_import, run_import

logger = logging.getLogger(__name__)
router = APIRouter(tags=["pod-files"])


class ImportRequest(BaseModel):
    paths: list[str]


class ImportRunRequest(BaseModel):
    """A pipeline run dir (or its frames.jsonl) on the pod; see app/services/run_import.py."""
    run: str
    classes: list[str] | None = None
    min_score: float = 0.0
    skip_suspect: bool = True
    stride: int = 1
    frame_offset: int = 0
    start_frame: int | None = None
    end_frame: int | None = None
    modalities: list[str] | None = None


class VideoStatusRequest(BaseModel):
    label_status: str | None = None
    split: str | None = None


@router.get("/api/podfs/list")
def list_pod_dir(path: str | None = Query(default=None)) -> dict:
    try:
        from app.services.video_source import decoder_status
        return {**pod_import.list_dir(path), "decoder": decoder_status()}
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise HTTPException(404, f"Folder not found: {path}") from exc


@router.post("/api/projects/{project_id}/videos/import")
def import_from_pod(project_id: str, payload: ImportRequest) -> dict:
    if not payload.paths:
        raise HTTPException(400, "Pick at least one video file or frame folder")
    try:
        return {"project": pod_import.start_imports(video_service, annotation_store, project_id, payload.paths)}
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(400, str(exc)) from exc


@router.delete("/api/projects/{project_id}/videos/{video_id}")
def remove_video(project_id: str, video_id: str) -> dict:
    try:
        return {"project": pod_import.remove_video(video_service, sam_service, project_id, video_id)}
    except FileNotFoundError as exc:
        raise HTTPException(404, "Project not found") from exc
    except KeyError as exc:
        raise HTTPException(404, "Video not found") from exc
    except Exception as exc:  # GPU session busy (propagation running) etc.
        logger.exception('Video %s not removed: project=%s', video_id, project_id)
        raise HTTPException(409, f"Cannot remove the video now: {exc}") from exc


@router.post("/api/projects/{project_id}/import_run")
@keeps_numbers
def import_pipeline_run(project_id: str, payload: ImportRunRequest, video_id: str | None = Query(default=None)) -> dict:
    """Load SAM 3.1 pseudo-labels from a pipeline run into the (active) video, for review."""
    try:
        run = pod_import.check_allowed(payload.run)
        opts = run_import.ImportOptions(**payload.model_dump(exclude={"run"}))
        resolved = video_service.active_video_id(project_id, video_id)
        result = run_import.import_run(annotation_store.projects_dir, annotation_store, project_id, run, resolved, opts)
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except (ValueError, KeyError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"result": result.as_dict()}


@router.get("/api/projects/{project_id}/videos/stats")
def video_stats(project_id: str) -> dict:
    try:
        return {"videos": pod_import.video_stats(video_service, annotation_store, project_id)}
    except FileNotFoundError as exc:
        raise HTTPException(404, "Project not found") from exc


@router.patch("/api/projects/{project_id}/videos/{video_id}")
def set_video_status(project_id: str, video_id: str, payload: VideoStatusRequest) -> dict:
    try:
        if "split" in payload.model_fields_set:
            pod_import.set_split(video_service, project_id, video_id, payload.split)
        if "label_status" in payload.model_fields_set:
            pod_import.set_label_status(video_service, project_id, video_id, payload.label_status)
        return {"videos": pod_import.video_stats(video_service, annotation_store, project_id)}
    except KeyError as exc:
        raise HTTPException(404, "Video not found") from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

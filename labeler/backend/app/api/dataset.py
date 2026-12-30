"""label_ui_kit: RGB/IR of every clip for the filter, and the YOLO dataset before it is exported."""
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.api.deps import annotation_store, dataset_planner, modality_service, video_service
from app.classes import yolo_classes
from app.services import pod_import
from app.services.dataset import modality_summary, ready, settings_of, suggest_split

router = APIRouter(prefix="/api/projects/{project_id}", tags=["dataset"])


class DatasetRequest(BaseModel):
    stride: int = Field(default=5, ge=1, le=1000)
    leave_out: list[str] = []


class SuggestRequest(DatasetRequest):
    share: float = Field(default=0.33, ge=0.05, le=0.5)
    keep_val: bool = False
    all_clips: bool = False  # also those that are not marked Done
    split: dict[str, str] = {}  # changed in the window and not saved yet
    flight: dict[str, str] = {}


class SaveRequest(DatasetRequest):
    split: dict[str, str] = {}
    flight: dict[str, str] = {}


def _project(project_id: str) -> dict:
    try:
        return video_service.load_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, "Project not found") from exc


def _leave_out(names: list[str]) -> list[str]:
    left = [name for name in yolo_classes() if name in names]
    if len(left) == len(yolo_classes()):
        raise HTTPException(400, "Keep at least one class.")
    return left


@router.get("/videos/modality")
def clip_modality(project_id: str) -> dict:
    """RGB/IR of each clip; null while its frames are looked at (one clip after the other), so ask again."""
    out = {}
    for video in _project(project_id).get("videos", []):
        if ready(video) and video.get("video_id"):
            tags = modality_service.known_tags(project_id, video)
            out[video["video_id"]] = tags and modality_summary(tags, float(video.get("fps") or 0))
    return {"videos": out}


@router.get("/dataset")
def dataset(project_id: str, stride: int | None = Query(default=None, ge=1, le=1000), leave_out: list[str] | None = Query(default=None)) -> dict:
    """What an export would hold. Without settings: those used last."""
    project = _project(project_id)
    settings = settings_of(project)
    stride, left = stride or settings["stride"], settings["leave_out"] if leave_out is None else _leave_out(leave_out)
    return {"classes": yolo_classes(), "stride": stride, "leave_out": left, "clips": dataset_planner.overview(project, stride, left)}


@router.post("/dataset/suggest")
def suggest(project_id: str, payload: SuggestRequest) -> dict:
    """A balanced split. Nothing is saved."""
    clips = [{**clip, "split": payload.split.get(clip["video_id"], clip["split"]), "flight": payload.flight.get(clip["video_id"], "").strip() or clip["flight"]}
             for clip in dataset_planner.overview(_project(project_id), payload.stride, _leave_out(payload.leave_out)) if clip["done"] or payload.all_clips]
    if not clips:
        raise HTTPException(400, "No clip is marked Done yet.")
    try:
        return {"split": suggest_split(clips, payload.share, payload.keep_val)}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.put("/dataset")
def save(project_id: str, payload: SaveRequest) -> dict:
    left = _leave_out(payload.leave_out)
    try:
        pod_import.save_dataset(video_service, project_id, payload.split, payload.flight, {"leave_out": left, "stride": payload.stride})
    except FileNotFoundError as exc:
        raise HTTPException(404, "Project not found") from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"videos": pod_import.video_stats(video_service, annotation_store, project_id)}

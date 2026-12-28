import logging

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response

from app.api.deps import annotation_store, settings, video_service
from app.utils.mask import overlay_masks, read_mask_png
from app.utils.paths import project_dir

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/projects/{project_id}", tags=["videos"])


@router.post("/video")
async def upload_video(project_id: str, video: UploadFile = File(...), relative_path: str | None = Form(default=None)) -> dict:
    try:
        project = await video_service.save_upload_and_decode(project_id, video, relative_path)
        video_id = project.get("active_video_id")
        annotation_store.init_annotations(project_id, video_id)
        return {
            "project_id": project_id,
            "project": project,
            "video_id": video_id,
            "fps": project["fps"],
            "width": project["width"],
            "height": project["height"],
            "frame_count": project["frame_count"],
            "duration": project["duration"],
        }
    except Exception as exc:
        logger.exception('Upload failed: project=%s', project_id)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/videos/upload-folder")
async def upload_video_folder(project_id: str, videos: list[UploadFile] = File(...)) -> dict:
    try:
        before = {video.get("video_id") for video in video_service.load_project(project_id).get("videos", [])}
        project = await video_service.save_folder_uploads_and_decode(project_id, videos)
        for video in project.get("videos", []):
            if video.get("video_id") not in before:
                annotation_store.init_annotations(project_id, video.get("video_id"))
        return {"project_id": project_id, "project": project}
    except Exception as exc:
        logger.exception('Upload failed: project=%s', project_id)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def frame_image(project_id: str, frame_index: int, video_id: str | None):
    """label_ui_kit: the frame's JPEG file if the clip has one, else JPEG bytes decoded from the video."""
    resolved_video_id = video_service.active_video_id(project_id, video_id)
    root = project_dir(settings.projects_dir, project_id)
    base = video_service.video_path(project_id, resolved_video_id) if resolved_video_id else root
    path = base / "frames" / f"{frame_index:06d}.jpg"
    if path.exists():
        return resolved_video_id, path
    video = video_service.video_info(project_id, resolved_video_id) if resolved_video_id else None
    if video and video.get("frame_source") == "video":
        from app.services import video_source
        decoder = video_source.decoder_status()
        if decoder["mode"] != "video":
            raise HTTPException(status_code=503, detail=f"This clip is read from the video with torchcodec, which is not available now: {decoder['reason']}")
        try:
            return resolved_video_id, video_source.clip(root / video["video_path"]).jpeg(frame_index)
        except IndexError:
            pass
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"{exc}. Put the file back to keep labelling this clip.") from exc
    raise HTTPException(status_code=404, detail="Frame not found")


@router.get("/frames/{frame_index}")
def get_frame(project_id: str, frame_index: int, video_id: str | None = Query(default=None)):
    _, image = frame_image(project_id, frame_index, video_id)
    if isinstance(image, bytes):
        return Response(content=image, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})
    return FileResponse(image, media_type="image/jpeg")


@router.get("/frames/{frame_index}/overlay")
def get_overlay(project_id: str, frame_index: int, video_id: str | None = Query(default=None)) -> FileResponse:
    root = project_dir(settings.projects_dir, project_id)
    resolved_video_id, frame_path = frame_image(project_id, frame_index, video_id)
    base = video_service.video_path(project_id, resolved_video_id) if resolved_video_id else root
    objects = annotation_store.object_records(project_id, resolved_video_id)
    masks = []
    frame = annotation_store.frame_annotations(project_id, frame_index, resolved_video_id)
    for object_id, ann in frame.get("objects", {}).items():
        obj = objects.get(str(object_id), {})
        if not obj.get("visible", True):
            continue
        mask_file = root / ann["mask_path"]
        if mask_file.exists():
            masks.append((read_mask_png(mask_file), tuple(obj.get("color", [255, 0, 0])), ann.get("bbox")))
    out = base / "overlays" / f"{frame_index:06d}.jpg"
    overlay_masks(frame_path, masks, out)
    return FileResponse(out, media_type="image/jpeg")


@router.get("/masks/{object_id}/{frame_index}")
def get_mask(project_id: str, object_id: int, frame_index: int, video_id: str | None = Query(default=None)) -> FileResponse:
    root = project_dir(settings.projects_dir, project_id)
    resolved_video_id = video_service.active_video_id(project_id, video_id)
    frame = annotation_store.frame_annotations(project_id, frame_index, resolved_video_id)
    ann = frame.get("objects", {}).get(str(object_id))
    if not ann:
        raise HTTPException(status_code=404, detail="Mask not found")
    mask_file = root / ann.get("mask_path", "")
    if not mask_file.exists():
        raise HTTPException(status_code=404, detail="Mask file not found")
    return FileResponse(mask_file, media_type="image/png")

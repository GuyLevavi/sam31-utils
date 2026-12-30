import logging
import shutil

from fastapi import APIRouter, HTTPException, Query, Request

from app.api.sam import clicks_changed, corrections_of, forget_prompts, hold_runs, still_tracked, take_corrections, undo_correction
from app.services.undo import CannotUndo
from app.api.deps import account_store, annotation_store, sam_service, settings, undo_store, video_service, export_jobs
from app.schemas.annotation import ObjectUpdate, TrackedObjectCreate
from app.schemas.project import ProjectCreate, ProjectRename, ProjectTransfer, ProjectPermanentDelete
from app.services.account_store import DuplicateProjectNameError
from app.utils.paths import project_dir
from app.services.project_management import ProjectManagement, ProjectAccessError, ProjectPermissionError

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/projects", tags=["projects"])
management = ProjectManagement(account_store, video_service)


@router.post("")
def create_project(payload: ProjectCreate, request: Request) -> dict:
    if payload.project_dir and not request.state.user['admin']:
        raise HTTPException(403, 'Custom storage path requires admin rights')
    owner_id = payload.owner_id or request.state.user['id']
    if owner_id != request.state.user['id'] and not request.state.user['admin']:
        raise HTTPException(403, 'Cannot create projects for other accounts')
    owner = account_store.user(owner_id)
    if not owner or not owner['active']:
        raise HTTPException(400, 'Target account does not exist or is disabled')
    try:
        with account_store.project_creation(owner_id, payload.name) as db:
            project = video_service.create_project(payload.name, payload.project_dir)
            account_store.index_project(project, owner_id, connection=db)
        return project
    except DuplicateProjectNameError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except FileExistsError as exc:
        raise HTTPException(status_code=400, detail="Project directory already contains a project.json") from exc


@router.get("")
def list_projects(request: Request, q: str = Query(default='', max_length=120),
                  offset: int = Query(default=0, ge=0), limit: int = Query(default=50, ge=1, le=200),
                  owner_id: str | None = None, all_accounts: bool = False, deleted: bool = False) -> dict:
    user = request.state.user
    if not user['admin'] and (all_accounts or owner_id not in (None, user['id'])):
        raise HTTPException(403, 'You can only manage your own projects')
    owner = owner_id if user['admin'] and all_accounts else owner_id or user['id']
    result = account_store.list_projects(owner, q, offset, limit, deleted=deleted)
    availability = video_service.project_availability([row['project_id'] for row in result['projects']])
    for row in result['projects']:
        row.update(availability[row['project_id']])
        try:  # label_ui_kit: progress at a glance in the Projects screen
            videos = video_service.load_project(row['project_id']).get('videos', [])
            row['video_count'] = len(videos)
            row['videos_done'] = sum(1 for video in videos if video.get('label_status') == 'done')
        except Exception:  # noqa: BLE001 - missing project files are reported by data_status
            row['video_count'] = row['videos_done'] = None
    return result


def change_project(project_id: str, request: Request, **changes) -> dict:
    try:
        return management.change(project_id, request.state.user, **changes)
    except ProjectAccessError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ProjectPermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    except DuplicateProjectNameError as exc:
        raise HTTPException(409, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, 'Project file not found') from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, 'Project is running inference; stop the job first') from exc


@router.patch('/{project_id}')
def rename_project(project_id: str, payload: ProjectRename, request: Request) -> dict:
    return change_project(project_id, request, name=payload.name)


@router.post('/{project_id}/transfer')
def transfer_project(project_id: str, payload: ProjectTransfer, request: Request) -> dict:
    if not request.state.user['admin']:
        raise HTTPException(403, 'Only admins can transfer projects')
    return change_project(project_id, request, owner_id=payload.owner_id,
                          before_change=lambda: sam_service.close_project_sessions(project_id))


@router.delete('/{project_id}')
def recycle_project(project_id: str, request: Request) -> dict:
    return change_project(project_id, request, deleted=True,
                          before_change=lambda: sam_service.close_project_sessions(project_id))


@router.delete('/{project_id}/permanent')
def permanently_delete_project(project_id: str, payload: ProjectPermanentDelete, request: Request) -> dict:
    try:
        with export_jobs.project_deletion(project_id):
            management.permanently_delete(project_id, request.state.user, payload.confirmation_name,
                                          before_delete=lambda: sam_service.close_project_sessions(project_id))
    except ProjectAccessError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(409, 'Failed to delete project files (record kept); check directory permissions and retry') from exc
    return {'ok': True}


@router.post('/{project_id}/restore')
def restore_project(project_id: str, request: Request) -> dict:
    return change_project(project_id, request, deleted=False)


@router.get("/{project_id}")
def get_project(project_id: str, video_id: str | None = Query(default=None), summary: bool = False) -> dict:
    try:
        project = video_service.load_project(project_id)
        if video_id:
            project = video_service.set_active_video(project_id, video_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Project not found") from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Video not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"project": project, "annotations": (annotation_store.summary(project_id, video_id) if summary else annotation_store.load(project_id, video_id))}


@router.get("/{project_id}/videos")
def list_videos(project_id: str) -> dict:
    try:
        project = video_service.load_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Project not found") from exc
    return {"videos": project.get("videos", []), "active_video_id": project.get("active_video_id")}


@router.post("/{project_id}/videos/{video_id}/activate")
def activate_video(project_id: str, video_id: str, summary: bool = False) -> dict:
    try:
        project = video_service.set_active_video(project_id, video_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Video not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"project": project, "annotations": (annotation_store.summary(project_id, video_id) if summary else annotation_store.load(project_id, video_id))}


@router.post("/{project_id}/objects")
def create_object(project_id: str, payload: TrackedObjectCreate, video_id: str | None = Query(default=None)) -> dict:
    obj = annotation_store.ensure_object(project_id, None, payload.category, payload.frame_index, video_id)
    if payload.color is not None:
        obj = annotation_store.update_object(project_id, obj["object_id"], {"color": list(payload.color)}, video_id)
    return obj


@router.patch("/{project_id}/objects/{object_id}")
def update_object(project_id: str, object_id: int, payload: ObjectUpdate, video_id: str | None = Query(default=None)) -> dict:
    try:
        return annotation_store.update_object(project_id, object_id, payload.model_dump(), video_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Object not found") from exc


@router.post("/{project_id}/objects/{object_id}/session/remove")
def remove_object_from_session(
    project_id: str,
    object_id: int,
    session_id: str = Query(...),
    video_id: str | None = Query(default=None),
) -> dict:
    resolved_video_id = video_service.active_video_id(project_id, video_id)
    if not sam_service.tracks_from_masks():  # else SAM knows no objects
        try:
            sam_service.remove_object(project_id, session_id, object_id)
        except Exception as exc:
            logger.exception('Object %s not removed from the SAM session: project=%s', object_id, project_id)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    with hold_runs(project_id, resolved_video_id, [object_id], gone=True):
        forget_prompts(session_id, object_id)
    return {"ok": True, "object_id": object_id, "session_id": session_id}


@router.delete("/{project_id}/objects/{object_id}/clicks/{frame_index}")
def forget_click(project_id: str, object_id: int, frame_index: int, video_id: str | None = Query(default=None), session_id: str | None = Query(default=None),
                 undo: str | None = Query(default=None)) -> dict:
    """label_ui_kit: undo the clicks on one frame. undo: what the first of them returned, to get the mask before it back. Without tracking from masks SAM cannot forget a single frame, so the
    object leaves the session and the page sends its other clicks again (retrack)."""
    resolved_video_id = video_service.active_video_id(project_id, video_id)
    from_masks = sam_service.tracks_from_masks()
    if session_id and not from_masks:
        remove_object_from_session(project_id, object_id, session_id, video_id)
    with hold_runs(project_id, resolved_video_id, [object_id]):
        token = undo_store.cut(project_id, resolved_video_id, [object_id], files={object_id: {frame_index}}) if from_masks else None
        for item in undo_store.objects(token or ''):
            item.extra = corrections_of(project_id, resolved_video_id, object_id)
        annotation_store.forget_click(project_id, object_id, frame_index, resolved_video_id)
        if from_masks:
            undo_correction(project_id, resolved_video_id, object_id, frame_index)
            clicks_changed(project_id, resolved_video_id, object_id, frame_index)
        if undo:
            try:
                undo_store.put_back(undo, project_id, object_id, frame_index, resolved_video_id)
            except CannotUndo:
                pass  # the labeler was restarted since: the frame is left empty, for Propagate
        if token:
            undo_store.seal(token)
    return {"ok": True, "undo": token, "from_masks": from_masks, "tracked": still_tracked(project_id, session_id, resolved_video_id, object_id)}


@router.delete("/{project_id}/objects/{object_id}")
def delete_object(
    project_id: str,
    object_id: int,
    video_id: str | None = Query(default=None),
    session_id: str | None = Query(default=None),
) -> dict:
    sam_warning = None
    sam_removed = False
    if session_id:
        try:
            if not sam_service.tracks_from_masks():
                sam_service.remove_object(project_id, session_id, object_id)
            sam_removed = True
            forget_prompts(session_id, object_id)
        except Exception as exc:
            logger.exception('Object %s not removed from the SAM session: project=%s', object_id, project_id)
            sam_warning = str(exc)
    resolved_video_id = video_service.active_video_id(project_id, video_id)
    with hold_runs(project_id, resolved_video_id, [object_id], gone=True):
        mask_file = annotation_store.mask_files(project_id, 0, resolved_video_id).get(object_id)
        if not mask_file:
            raise HTTPException(status_code=404, detail="Object not found")
        token = undo_store.cut(project_id, resolved_video_id, [object_id])
        for item in undo_store.objects(token):
            item.extra = take_corrections(project_id, resolved_video_id, object_id)
        annotation_store.delete_object(project_id, object_id, resolved_video_id)
        undo_store.deleted(token, [object_id])
        shutil.rmtree(mask_file.parent, ignore_errors=True)
    return {"ok": True, "sam_removed": sam_removed, "sam_warning": sam_warning, "undo": token}

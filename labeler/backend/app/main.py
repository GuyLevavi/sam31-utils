import os
import sys
import uuid
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from urllib.parse import urlsplit
import re
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.classes import yolo_classes
from app.api import annotations, auth, dataset, exports, podfs, projects, sam, videos
from app.api.deps import sam_service, account_store, video_service, export_jobs, performance
from app.config import get_settings
from app.services.login_guard import SETUP_CODE
from app.services.sam_check import Sam3VersionError, check_sam3


settings = get_settings()
sys.setswitchinterval(0.001)  # SAM's Python work and the web server share one lock: let requests in more often (default 5 ms)

app = FastAPI(title="Video Segmentation Labeling", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def protect_data(request: Request, call_next):
    path = request.url.path
    if path == "/projects" or path.startswith("/projects/"):
        return JSONResponse({"detail": "Use the protected project API"}, status_code=404)
    if path.startswith("/api/"):
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            hosts = {request.headers.get("host"), *[h.strip() for h in request.headers.get("x-forwarded-host", "").split(",") if h.strip()]}
            if origin and urlsplit(origin).netloc not in hosts:
                return JSONResponse({"detail": "Cross-site modification not allowed"}, status_code=403)
        public = {"/api/ping", "/api/auth/status", "/api/auth/setup", "/api/auth/login"}
        if path not in public:
            user = account_store.current_user(request.cookies.get(auth.COOKIE, ""))
            if not user:
                return JSONResponse({"detail": "Please log in first"}, status_code=401)
            request.state.user = user
            match = re.match(r"^/api/projects/([^/]+)", path)
            if match:
                restoring = request.method == 'POST' and path == f'/api/projects/{match[1]}/restore'
                purging = request.method == 'DELETE' and path == f'/api/projects/{match[1]}/permanent'
                record = account_store.project_record(match[1], include_deleted=restoring or purging)
                if not record or (not user['admin'] and record['owner_id'] != user['id']):
                    return JSONResponse({'detail': 'Project not found'}, status_code=404)
            if match:
                video_id = request.query_params.get("video_id")
                if video_id:
                    project = video_service.load_project(match[1])
                    if not any(v.get("video_id") == video_id for v in project.get("videos", [])):
                        return JSONResponse({"detail": "Video not found"}, status_code=404)
            if (path.startswith("/api/sam/") or path.endswith("/sam/backend")) and not (path == "/api/sam/resources" and request.method == "GET") and not user["admin"]:
                return JSONResponse({"detail": "Admin rights required"}, status_code=403)
    response = await call_next(request)
    if path.startswith("/api/"):
        if request.method == "GET" and re.match(r"^/api/projects/[^/]+/frames/\d+$", path) and response.status_code == 200:
            response.headers["Cache-Control"] = "private, max-age=86400"   # frames never change
        else:
            response.headers["Cache-Control"] = "no-store, no-transform"   # no-transform: proxies must not gzip-buffer the propagation stream
    elif "/assets/" not in path:
        response.headers["Cache-Control"] = "no-cache"   # index.html: always pick up a new build (assets are content-hashed)
    return response


app.include_router(auth.router)
app.include_router(projects.router)
app.include_router(videos.router)
app.include_router(sam.status_router)
app.include_router(sam.router)
app.include_router(annotations.router)
app.include_router(dataset.router)
app.include_router(exports.router)
app.include_router(podfs.router)



@app.on_event("startup")
def check_model_code() -> None:
    """Stop here if the installed sam3 is not one this labeler works with, rather than at the first click."""
    if sam_service.backend_name() == "mock":
        print("WARNING: mock mode. Masks are placeholders, not SAM's; do not use them as labels.", flush=True)
        return
    try:
        print(check_sam3(settings.sam_repo_path), flush=True)
    except Sam3VersionError as exc:
        print(f"\nThe labeler does not start: {exc}\n", flush=True)
        raise


@app.on_event("startup")
def show_setup_code() -> None:
    if not account_store.initialized():
        print(f"First visit: create the admin account. Setup code, asked for only when not connecting through a port-forward: {SETUP_CODE}", flush=True)


@app.on_event("startup")
def start_monitor() -> None:
    performance.start()


@app.on_event("shutdown")
def stop_export_workers() -> None:
    export_jobs.shutdown()
    sam_service.shutdown()
    performance.stop()


SERVER = uuid.uuid4().hex[:12]  # another one after a restart


@app.get("/api/ping")
async def ping() -> dict:
    """The page asks every few seconds whether the labeler is still there. It answers without waiting for anything."""
    return {"server": SERVER}


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "sam_backend": sam_service.backend_name(),
        "sam_device": sam_service.device_name(),
        "sam_devices": sam_service.available_devices(),
        "sam_fallback_error": sam_service.fallback_error(),
        "classes": yolo_classes(),
        "marks_while_tracking": sam_service.marks_while_tracking(),
        "memory_warning": performance.warning,
    }


frontend_dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if frontend_dist.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")


# --- label_ui_kit patch: serve under a gateway path prefix as well as at / ----------------------
_prefix = os.getenv("LABEL_UI_PREFIX")
if _prefix is None and os.getenv("RUNAI_PROJECT") and os.getenv("RUNAI_JOB_NAME"):
    _prefix = f"{os.getenv('RUNAI_PROJECT')}/{os.getenv('RUNAI_JOB_NAME')}"
_prefix = "/" + (_prefix or "").strip("/") if (_prefix or "").strip("/") else ""
_inner = app


async def app(scope, receive, send):  # noqa: F811  (ASGI wrapper; uvicorn imports app.main:app)
    if _prefix and scope["type"] in ("http", "websocket"):
        path = scope.get("path", "")
        if path == _prefix:
            if scope["type"] == "http":
                await send({"type": "http.response.start", "status": 307,
                            "headers": [(b"location", (_prefix + "/").encode())]})
                await send({"type": "http.response.body", "body": b""})
                return
        elif path.startswith(_prefix + "/"):
            scope = dict(scope, path=path[len(_prefix):], root_path=scope.get("root_path", "") + _prefix)
    await _inner(scope, receive, send)


# label_ui_kit: the browser fetches frames/annotations/masks per frame and polls status every few seconds;
# keep those successful GETs out of the access log unless LABEL_UI_DEBUG=1.
import logging as _logging
import os as _os


class _QuietPolls(_logging.Filter):
    _noisy = re.compile(r'"GET /(?:[^ ]*/)?api/(?:projects/[^/ ]+/(?:frames|annotations|masks|videos/stats|sam/session)|sam/resources|health|ping|projects(?:\?| |/[^/ ]+(?:\?| )))[^"]*" (?:200|304)')

    def filter(self, record: _logging.LogRecord) -> bool:
        return not self._noisy.search(record.getMessage())


if _os.getenv("LABEL_UI_DEBUG", "") not in ("1", "true", "yes"):
    _logging.getLogger("uvicorn.access").addFilter(_QuietPolls())

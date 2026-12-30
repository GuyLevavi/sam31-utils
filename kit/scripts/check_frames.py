"""See check_frames.sh. Compares the frames torchcodec gives with those OpenCV reads from start to end."""
import os
import shutil
import sys
from pathlib import Path

from app.services import pod_import, video_source
from app.services.video_service import VideoService

fix = sys.argv[1:] == ["--fix"]
if sys.argv[1:] and not fix:
    sys.exit("usage: check_frames.sh [--fix]")
service = VideoService(Path(os.environ["PROJECTS_DIR"]))
if video_source.decoder_status()["mode"] != "video":
    sys.exit(f"Nothing to compare: {video_source.decoder_status()['reason']}")

wrong = checked = unreadable = 0
for listed in service.list_projects():
    project = service.load_project(listed["project_id"])
    root = service.project_path(listed["project_id"])
    for video in project.get("videos", []):
        if video.get("frame_source") != "video" or video.get("import_state") not in (None, "ready"):
            continue  # shown from JPEG frames, which OpenCV made
        name, folder, source = f"{project['name']} / {video['name']}", root / video["storage_dir"], root / video["video_path"]
        try:
            problem = video_source.wrong_frames(source)
        except Exception as exc:  # noqa: BLE001 - go on with the other clips
            unreadable += 1
            print(f"?      {name}: cannot be read ({exc})", flush=True)
            continue
        checked += 1
        if not problem:
            print(f"ok     {name}", flush=True)
            continue
        wrong += 1
        print(f"WRONG  {name}: {problem}", flush=True)
        if not fix:
            continue
        part = folder / "frames.partial"
        shutil.rmtree(part, ignore_errors=True)
        part.mkdir(parents=True)
        info = pod_import.to_jpeg_frames(source, folder, {}, folder=part.name)
        shutil.rmtree(folder / "frames", ignore_errors=True)
        part.rename(folder / "frames")
        (folder / "modality.json").unlink(missing_ok=True)
        now = service.load_project(project["project_id"])
        for item in now["videos"]:
            if item["video_id"] == video["video_id"]:
                item.pop("frame_source", None)
                item.update(info, import_note=f"Converted to JPEG frames: {problem}. Check the labels made before.")
        service.save_project(project["project_id"], now)
        print(f"       fixed: {info['frame_count']} frames written to {folder / 'frames'}", flush=True)

print(f"\n{checked} clips checked, {wrong} with wrong frames" + (f", {unreadable} could not be read" if unreadable else "") + ".")
if wrong and fix:
    print("Clear the browser's cache (it keeps pictures for a day), open each fixed clip and look at the frames you clicked on: their "
          "masks may belong to another frame. Correct those first, then Propagate the whole clip with Redo.")
elif wrong:
    print("Do not train on these clips yet. Stop the labeler and run this again with --fix.")

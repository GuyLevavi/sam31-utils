"""Import SAM 3.1 pipeline pseudo-labels into a labeler project from the shell (no server needed).

    python import_run.py --data ~/label_ui_data/vsl --project <project_id> --run runs/v \\
        [--video <video_id>] [--classes person,car] [--min-score 0.5] [--stride 5] [--keep-suspect]

--data is the labeler's PROJECTS_DIR (start_primary.sh default: ~/label_ui_data/vsl; defaults to $PROJECTS_DIR).
Stop the labeler first or reload the page afterwards. Same logic as POST /api/projects/{id}/import_run.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.services.annotation_store import AnnotationStore  # noqa: E402
from app.services.run_import import ImportOptions, import_run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.getenv("PROJECTS_DIR"), help="the labeler's PROJECTS_DIR")
    ap.add_argument("--project", required=True)
    ap.add_argument("--run", required=True, help="pipeline run dir or frames.jsonl")
    ap.add_argument("--video", default=None, help="video id (default: the project's active video)")
    ap.add_argument("--classes", default=None, help="comma list of class names to keep")
    ap.add_argument("--modalities", default=None, help="comma list: rgb,ir,ir_palette")
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--frame-offset", type=int, default=0, help="labeler frame = run frame - offset")
    ap.add_argument("--start-frame", type=int, default=None)
    ap.add_argument("--end-frame", type=int, default=None)
    ap.add_argument("--keep-suspect", action="store_true", help="also import boxes the jump guard flagged")
    a = ap.parse_args()
    if not a.data:
        ap.error("--data is required (or set PROJECTS_DIR)")
    projects = Path(a.data).expanduser()
    opts = ImportOptions(classes=a.classes.split(",") if a.classes else None, min_score=a.min_score,
                         skip_suspect=not a.keep_suspect, stride=a.stride, frame_offset=a.frame_offset,
                         start_frame=a.start_frame, end_frame=a.end_frame,
                         modalities=a.modalities.split(",") if a.modalities else None)
    res = import_run(projects, AnnotationStore(projects), a.project, Path(a.run), a.video, opts,
                     progress=lambda i, n: print(f"\r{i}/{n} lines", end="", file=sys.stderr))
    print(file=sys.stderr)
    print(json.dumps(res.as_dict(), indent=2))


if __name__ == "__main__":
    main()

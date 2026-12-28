"""Try the labeler on your own computer, without a GPU or SAM 3.1:   uv run demo.py

Builds the web page (first run only), draws a short aerial clip, and opens the labeler with that clip loaded.
The stand-in for SAM paints a disc where you click and repeats it on the other frames. It does not look at the picture,
so this shows how the labeler works, not how well SAM 3.1 segments.
"""
import argparse
import http.cookiejar
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
FRONTEND = HERE / "frontend"


def build_page() -> None:
    dist = FRONTEND / "dist" / "index.html"
    sources = [p for p in (FRONTEND / "src").rglob("*") if p.is_file()] + [FRONTEND / "package-lock.json"]
    if dist.exists() and dist.stat().st_mtime > max(p.stat().st_mtime for p in sources):
        return
    print("Building the web page (first run, about a minute) ...", flush=True)
    # without Node.js on this computer, take it from PyPI
    npm = ["npm"] if shutil.which("npm") else ["uvx", "--from", "nodejs-wheel==22.*", "npm"]
    # the lock file may name a mirror that is not reachable everywhere; its checksums still apply
    registry = ["--registry=https://registry.npmjs.org/", "--replace-registry-host=always"]
    for step in (["ci", "--ignore-scripts", "--no-audit", "--no-fund", *registry], ["run", "build"]):
        done = subprocess.run([*npm, *step], cwd=FRONTEND, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if done.returncode:
            sys.exit(f"{done.stdout}\nnpm {step[0]} failed in {FRONTEND}")


def draw_clip(path: Path, frames: int = 120) -> None:
    """A made-up view from above: a road with traffic and a row of parked cars."""
    import cv2
    import numpy as np

    width, height = 960, 540
    rng = np.random.default_rng(1)
    noise = cv2.resize(rng.integers(0, 40, (68, 120), np.uint8), (width, height), interpolation=cv2.INTER_CUBIC)
    ground = np.full((height, width, 3), (62, 92, 78), np.uint8)
    ground = cv2.add(ground, cv2.merge([noise // 2, noise, noise // 2]))
    cv2.rectangle(ground, (0, 200), (width, 330), (88, 86, 84), -1)
    for x in range(0, width, 60):
        cv2.rectangle(ground, (x, 263), (x + 30, 266), (205, 210, 210), -1)
    cv2.rectangle(ground, (170, 390), (790, 500), (104, 102, 100), -1)
    for x in range(170, 791, 62):
        cv2.line(ground, (x, 390), (x, 500), (190, 195, 195), 2)

    def car(image, x, y, length, breadth, color):
        x, y = int(x), int(y)
        cv2.rectangle(image, (x + 3, y + 4), (x + length + 3, y + breadth + 4), (45, 48, 46), -1)
        cv2.rectangle(image, (x, y), (x + length, y + breadth), color, -1)
        inset = (length // 4, 3) if length > breadth else (3, breadth // 4)
        cv2.rectangle(image, (x + inset[0], y + inset[1]), (x + length - inset[0], y + breadth - inset[1]),
                      tuple(c // 2 for c in color), -1)

    for slot, color in ((0, (60, 60, 190)), (2, (205, 205, 205)), (3, (150, 95, 50)), (6, (70, 170, 205)), (8, (120, 125, 60))):
        car(ground, 187 + slot * 62, 418, 28, 52, color)

    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (width, height))
    for i in range(frames):
        image = ground.copy()
        car(image, -60 + 5 * i, 288, 52, 26, (200, 200, 60))
        car(image, 300 + 4 * i, 288, 52, 26, (80, 80, 210))
        car(image, 900 - 6 * i, 218, 52, 26, (225, 225, 225))
        video.write(image)
    video.release()


def load_clip(url: str, clip: Path, password: str) -> None:
    """Do what a first visitor would: create the account and add the clip."""
    client = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))

    def call(method: str, path: str, body: dict | None = None):
        request = urllib.request.Request(url + path, method=method, headers={"Content-Type": "application/json"},
                                         data=None if body is None else json.dumps(body).encode())
        return json.loads(client.open(request, timeout=60).read())

    for _ in range(100):
        try:
            call("GET", "/api/auth/status")
            break
        except (urllib.error.URLError, ConnectionError):
            time.sleep(0.2)
    login = {"username": "demo", "password": password}
    call("POST", "/api/auth/setup", login)
    call("POST", "/api/auth/login", login)
    project = call("POST", "/api/projects", {"name": "demo"})["project_id"]
    call("POST", f"/api/projects/{project}/videos/import", {"paths": [str(clip)]})
    while True:
        video = call("GET", f"/api/projects/{project}?summary=true")["project"]["videos"][0]
        if video.get("import_state") == "ready":
            break
        if video.get("import_state") == "failed":
            raise RuntimeError(video.get("import_error"))
        time.sleep(0.3)
    call("POST", f"/api/projects/{project}/videos/{video['video_id']}/activate?summary=true")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--videos", type=Path, help="folder with your own videos, offered under Add from pod")
    parser.add_argument("--data", type=Path, help="keep accounts and labels here (default: a temporary folder)")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    build_page()
    with tempfile.TemporaryDirectory(prefix="labeler_demo_") as scratch:
        clip = Path(scratch).resolve() / "clips" / "demo.mp4"
        clip.parent.mkdir()
        draw_clip(clip)
        data = args.data.expanduser().resolve() if args.data else Path(scratch) / "data"
        roots = [str(clip.parent)] + ([str(args.videos.expanduser().resolve())] if args.videos else [])
        os.environ.update(SAM_BACKEND="mock", PROJECTS_DIR=str(data), LABEL_UI_MEDIA_ROOTS=":".join(roots))
        sys.path.insert(0, str(HERE / "backend"))
        os.chdir(HERE / "backend")
        url, password = f"http://127.0.0.1:{args.port}", secrets.token_urlsafe(6)

        def welcome() -> None:
            print(f"\n  Open     {url}")
            if args.data:
                print("  Sign in  the first visit asks you to create an account")
            else:
                load_clip(url, clip, password)
                print(f"  Sign in  demo / {password}")
                print("  Try      open the demo project, click a parked car, press G to propagate. ? opens the help.")
            print("  Stop     Ctrl+C\n", flush=True)
            if not args.no_browser:
                webbrowser.open(url)

        import uvicorn
        threading.Thread(target=welcome, daemon=True).start()
        uvicorn.run("app.main:app", host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

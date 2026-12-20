#!/usr/bin/env python3
"""smoke_test.py - one prompt through the web labeler's HTTP API, end to end (run via smoke_test.sh).

  python smoke_test.py --url http://127.0.0.1:18011 [--video clip.mp4] [--frames 30] [--text person]

Fresh data dir expected (it creates the first admin). Steps: setup admin -> login -> project -> add video
from pod path (background decode) -> SAM session -> box prompt -> mask non-empty -> propagate -> export zip.
Without --video it writes a 30-frame synthetic clip (a bright square moving on a dark background).
"""
import argparse, http.cookiejar, io, json, os, secrets, sys, tempfile, time, urllib.request, zipfile

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--video")
ap.add_argument("--frames", type=int, default=30)
ap.add_argument("--text", default=None, help="also try a text prompt on frame 0")
a = ap.parse_args()
base = a.url.rstrip("/")
jar = http.cookiejar.CookieJar()
op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))


def call(method, path, body=None, ctype="application/json", raw=False, timeout=600):
    data = json.dumps(body).encode() if (body is not None and ctype == "application/json") else body
    req = urllib.request.Request(base + path, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", ctype)
    try:
        r = op.open(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        sys.exit(f"FAIL {method} {path}: HTTP {e.code} {e.read()[:400]!r}")
    return r if raw else json.loads(r.read() or b"null")


def step(msg):
    print(f"[smoke] {msg}", flush=True)


# synthetic clip
video = a.video
box = [40, 40, 120, 120]
if not video:
    import cv2, numpy as np
    video = os.path.join(os.environ.get("SMOKE_MEDIA") or tempfile.mkdtemp(), "smoke.mp4")
    w = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for i in range(a.frames):
        f = np.full((240, 320, 3), 30, np.uint8)
        x = 40 + 4 * i
        cv2.rectangle(f, (x, 50), (x + 70, 110), (230, 230, 230), -1)
        w.write(f)
    w.release()
    box = [36, 46, 114, 114]

h = call("GET", "/api/auth/status")
if h.get("initialized"):
    sys.exit("FAIL: data dir already has accounts - smoke_test.sh uses a fresh one; run it from there")
pw = secrets.token_urlsafe(12)
call("POST", "/api/auth/setup", {"username": "smoke", "password": pw})
call("POST", "/api/auth/login", {"username": "smoke", "password": pw})
health = call("GET", "/api/health")
step(f"health: backend={health['sam_backend']} device={health['sam_device']} fallback_error={health['sam_fallback_error']}")
pid = call("POST", "/api/projects", {"name": "smoke"})["project_id"]

t = time.time()
p = call("POST", f"/api/projects/{pid}/videos/import", {"paths": [os.path.realpath(video)]})["project"]
vid = p["videos"][-1]["video_id"]
while True:
    p = call("GET", f"/api/projects/{pid}?summary=true")["project"]
    v = next(x for x in p["videos"] if x["video_id"] == vid)
    if v.get("import_state") == "ready":
        break
    if v.get("import_state") == "failed":
        sys.exit(f"FAIL import from pod: {v.get('import_error')}")
    if time.time() - t > 1800:
        sys.exit("FAIL import from pod: timeout")
    time.sleep(1)
step(f"add from pod + decode: {v['frame_count']} frames {v['width']}x{v['height']} in {time.time() - t:.1f}s")
call("POST", f"/api/projects/{pid}/videos/{vid}/activate?summary=true")

t = time.time()
s = call("POST", f"/api/projects/{pid}/sam/session?video_id={vid}")
step(f"session: {s['session_id']} backend={s['backend']} multiplex={s['multiplex_supported']} in {time.time() - t:.1f}s")
if s.get("fallback_error"):
    step(f"WARNING fallback_error: {s['fallback_error']}")
expect_mock = os.environ.get("SAM_BACKEND") == "mock"
if s["backend"] == "mock" and not expect_mock:
    sys.exit("FAIL: real SAM backend did not load (fell back to mock) - see fallback_error above")

t = time.time()
r = call("POST", f"/api/projects/{pid}/sam/segment?video_id={vid}",
         {"session_id": s["session_id"], "frame_index": 0, "box": box, "category": "object"})
dt = time.time() - t
objs = r["objects"]
if not objs:
    sys.exit("FAIL: no object returned")
oid, ann = next(iter(objs.items()))
area = ann.get("area") or (ann.get("bbox") and ann["bbox"][2] * ann["bbox"][3])
step(f"box prompt -> object {oid}, bbox {ann.get('bbox')}, area {area}, {dt * 1000:.0f} ms (server side)")
m = call("GET", "/" + ann["mask_url"].lstrip("/"), raw=True).read()
step(f"mask png {len(m)} bytes")
if not area:
    sys.exit("FAIL: empty mask")

t = time.time()
r = call("POST", f"/api/projects/{pid}/sam/propagate?video_id={vid}",
         {"session_id": s["session_id"], "start_frame": 0, "end_frame": v["frame_count"] - 1, "direction": "forward"}, raw=True)
n = 0
last = {}
for line in r:
    ev = json.loads(line)
    if ev["type"] == "frame":
        n += 1
    else:
        last = ev
dt = time.time() - t
if last.get("type") != "done":
    sys.exit(f"FAIL propagate: {last}")
step(f"propagate forward: {n} frames in {dt:.1f}s = {n / max(dt, 1e-6):.1f} fps")
if a.text:
    r = call("POST", f"/api/projects/{pid}/sam/segment?video_id={vid}",
             {"session_id": s["session_id"], "frame_index": 0, "text": a.text})
    step(f"text '{a.text}': {len(r['objects'])} object(s)")
t = time.time()
job = call("POST", f"/api/projects/{pid}/export", {"format": "mask_png", "video_id": vid})
while job["status"] not in ("completed", "failed", "cancelled"):
    time.sleep(0.5)
    job = call("GET", f"/api/projects/{pid}/export/{job['job_id']}")
if job["status"] != "completed":
    sys.exit(f"FAIL export: {job.get('error')}")
blob = call("GET", "/" + job["download_url"].lstrip("/"), raw=True).read()
z = zipfile.ZipFile(io.BytesIO(blob))
bad = z.testzip()
if bad or not z.namelist():
    sys.exit(f"FAIL export zip invalid ({bad})")
if not os.path.isfile(job.get("pod_path") or ""):
    sys.exit(f"FAIL export not on pod: {job.get('pod_path')}")
step(f"export mask_png: {len(z.namelist())} files, {len(blob)} bytes, valid zip, on pod at {job['pod_path']} ({time.time() - t:.1f}s)")
print("[smoke] PASS")

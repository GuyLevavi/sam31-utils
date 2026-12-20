#!/usr/bin/env python3
"""Patch VideoSegLabeling (Alioth5670/VideoSegLabeling @ df4de7f, Apache-2.0) for the pod.

  python3 patch_w1.py <checkout>

1. Relative URLs (frontend + URLs the backend hands out), vite base './': works at / and behind the
   Run:ai gateway path /<project>/<job>/.
2. Backend strips a path prefix (LABEL_UI_PREFIX, default <RUNAI_PROJECT>/<RUNAI_JOB_NAME>) so both
   gateway styles (prefix kept or stripped) work.
3. CSRF same-origin check also accepts X-Forwarded-Host (Host is rewritten behind a gateway).
4. Frame JPEGs are cacheable by the browser (they never change); other /api responses stay no-store.
5. SAM_USE_FA3=true|false (upstream hardcodes False; the pod has FA3 3.0.1).
Each edit asserts its anchor, so a changed upstream fails loudly instead of half-patching.
"""
import sys
from pathlib import Path

root = Path(sys.argv[1])


def sub(rel, *pairs, count=1):
    p = root / rel
    s = p.read_text()
    for a, b in pairs:
        assert a in s, f"{rel}: anchor not found: {a[:60]!r}"
        s = s.replace(a, b) if count == 0 else s.replace(a, b, count)
    p.write_text(s)
    print("patched", rel)


# 1. frontend
sub("frontend/src/api/client.ts", ('baseURL: "/api"', 'baseURL: "api"'))
sub("frontend/src/api/sam.ts", ("fetch(`/api/projects/", "fetch(`api/projects/"))
sub("frontend/src/components/Timeline.tsx", ("return `/api/projects/", "return `api/projects/"))
sub("frontend/src/components/VideoCanvas.tsx", ("return `/api/projects/", "return `api/projects/"))
sub("frontend/vite.config.ts", ("plugins: [react()],", "base: \"./\",\n  plugins: [react()],"))
# backend-issued URLs
sub("backend/app/api/annotations.py", ('url = f"/api/projects/', 'url = f"api/projects/'))
sub("backend/app/api/sam.py", ('overlay_url = f"/api/projects/', 'overlay_url = f"api/projects/'),
    ('url = f"/api/projects/{project_id}/masks/', 'url = f"api/projects/{project_id}/masks/'))

# 2-4. main.py
sub("backend/app/main.py",
    ("from pathlib import Path\n", "import os\nfrom pathlib import Path\n"),
    ("            if origin and urlsplit(origin).netloc != request.headers.get(\"host\"):",
     "            hosts = {request.headers.get(\"host\"), *[h.strip() for h in request.headers.get(\"x-forwarded-host\", \"\").split(\",\") if h.strip()]}\n"
     "            if origin and urlsplit(origin).netloc not in hosts:"),
    ("    if path.startswith(\"/api/\"):\n        response.headers[\"Cache-Control\"] = \"no-store\"",
     "    if path.startswith(\"/api/\"):\n"
     "        if request.method == \"GET\" and re.match(r\"^/api/projects/[^/]+/frames/\\d+$\", path) and response.status_code == 200:\n"
     "            response.headers[\"Cache-Control\"] = \"private, max-age=86400\"   # frames never change\n"
     "        else:\n"
     "            response.headers[\"Cache-Control\"] = \"no-store\""),
    )
p = root / "backend/app/main.py"
p.write_text(p.read_text() + '''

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
''')
print("patched backend/app/main.py (prefix wrapper)")

# 5. FA3 switch
sub("backend/app/services/sam_service.py",
    ("                        use_fa3=False,",
     "                        use_fa3=os.getenv('SAM_USE_FA3', 'false').lower() == 'true',"))
s = (root / "backend/app/services/sam_service.py").read_text()
if "\nimport os\n" not in s:
    (root / "backend/app/services/sam_service.py").write_text("import os\n" + s)
print("done")

# How this kit was built (online PC)
- primary: `git clone https://github.com/Alioth5670/VideoSegLabeling` @ df4de7f → `python3 patch_w1.py <checkout>` → `python3 translate_w1.py <checkout>` (Chinese → English) →
  `cd frontend && npm ci --ignore-scripts && npm run build` → copy `backend/` + `frontend/dist/` to `primary/vsl/`.
- Python packages: not in the kit. `install.sh` gets the versions in `pyproject.toml` from the package index uv is set up with. For
  an index that lacks them: `uv pip compile pyproject.toml -o req.txt`, then `pip download --only-binary=:all: --python-version 3.12
  --platform manylinux_2_28_x86_64 --no-deps -r req.txt -d wheels`, and upload `wheels/`.
- fallback: `resolve.sh` (in a ubuntu:24.04 container) lists + downloads the debs; `dpkg -x` all; patch Xkasmvnc (see
  fallback/PACKAGES.txt); `closure.sh` lists the libraries actually needed; copy those + X11 data, openbox theme, fonts.
- shards: `bash make_shards.sh label_ui_kit <out> 50`.
- our changes on top of upstream live only in `labeler/` (what changed per version: `labeler/UPSTREAM.txt`). To see them as a diff, make
  the English upstream copy with the two scripts of the first step, then from the repo root:
  `git diff --no-index <checkout>/backend/app labeler/backend/app` and `git diff --no-index <checkout>/frontend/src labeler/frontend/src`.

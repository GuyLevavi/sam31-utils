# SAM 3.1 offline kit (Python 3.12, Linux x86_64, H100)

Installs SAM 3.1 runtime dependencies into an existing env on an air-gapped pod.
The pod provides **torch (cu128) and torchvision**; this kit never installs torch,
torchvision or triton.

## What's inside

| Path | What | Why |
|---|---|---|
| `wheelhouse/sam3-0.1.0-py3-none-any.whl` | facebookresearch/sam3 @ 31cb7e6 | SAM 3.1 code (includes `sam3/assets/bpe_simple_vocab_16e6.txt.gz`) |
| `wheelhouse/*.whl` (44 more) | cp312 manylinux_2_28 x86_64 / pure-python runtime deps | timm, numpy 2.5, scipy, opencv-headless, pycocotools, huggingface_hub, ... (`iopath` built from its sdist) |
| `wheelhouse/torchcodec/` | torchcodec 0.7.0 / 0.9.1 / 0.10.0 / 0.11.1 (PyPI) | match torch 2.8 / 2.9 / 2.10 / 2.11. No CUDA deps (checked with `readelf`). **Never use >= 0.12**: sam3 calls `torchcodec._core.create_from_file`, `add_video_stream`, ..., removed in 0.12; PyPI >= 0.14 also links `libcudart.so.13` |
| `wheelhouse/fa3/flash_attn_3-3.0.1-...whl` | FlashAttention 3 (sm_90) | `sam3.perflib.fa3`. sha256 `ad5a4df356a786e817dd2ba2e63bb6406dc13d1695fae0b6ba090b8968832ad9` |
| `ffmpeg-7.1.1/{bin,lib}` | ffmpeg/ffprobe + libav* shared libs and their full NEEDED closure (conda-forge), ~200 MB | torchcodec needs FFmpeg 7 sonames (`libavutil.so.59`, ...). Self-contained: RPATH `$ORIGIN`, only glibc from the host. Includes `lib/pulseaudio/` and `libSDL3*` (dlopened by sdl2-compat) and the two core OpenVINO libs that `libavfilter` links against |
| `scripts/ffmpeg_preload.py` | `ctypes.CDLL(..., RTLD_GLOBAL)` the FFmpeg libs from `$SAM31_FFMPEG_DIR/lib`, prepends `bin/` to PATH | no `LD_LIBRARY_PATH` needed |
| `scripts/sam31_video.py` | long-video runner | preloads FFmpeg when `SAM31_FFMPEG_DIR` is set; `--loader torchcodec` exits with a clear message if torchcodec is missing or >= 0.12 (use `--loader cv2`) |
| `pyproject.toml`, `uv.lock` | uv project (48 packages, no torch) | primary install path |
| `requirements.txt` | same pins, for pip | used by `install.sh` |
| `install.sh` | pip fallback installer | when uv is not available |
| `check_env.py` | environment check | run after installing |

## Install with uv (preferred)

```bash
cd sam31_offline
UV_PROJECT_ENVIRONMENT=/path/to/env uv sync --inexact --offline --frozen
export SAM31_FFMPEG_DIR="$PWD/ffmpeg-7.1.1"
/path/to/env/bin/python check_env.py --require-gpu
```

- `UV_PROJECT_ENVIRONMENT` points at the env that already has torch.
- `--inexact` keeps packages not in the lock (torch, torchvision, nvidia-*, ...).
- `--frozen` uses `uv.lock` as-is; `--offline` never touches the network.
- The lock pins **torchcodec 0.11.1 (torch 2.11)**. For another torch, install the
  matching wheel afterwards:
  `uv pip install -p /path/to/env/bin/python --offline --no-deps wheelhouse/torchcodec/torchcodec-0.9.1-*.whl`

Key `[tool.uv]` settings:

| Setting | Value | Purpose |
|---|---|---|
| `package` | `false` | the kit itself is not a package |
| `no-index` | `true` | never contact PyPI |
| `find-links` | `wheelhouse`, `wheelhouse/torchcodec`, `wheelhouse/fa3` | local wheels only (paths in `uv.lock` are relative) |
| `exclude-dependencies` | `torch`, `torchvision`, `triton` | dropped from the resolution, so the pod's cu128 torch is never replaced |
| `override-dependencies` | `numpy>=1.26`, `ftfy>=6.1.1` | sam3 0.1.0 pins `numpy<2` and `ftfy==6.1.1` |
| `environments` | linux / x86_64 | lock for the pod only |
| `no-build` | `true` | wheels only, nothing is compiled on the pod |

## Install with pip (fallback)

```bash
source /path/to/env/bin/activate        # Python 3.12 with torch
bash sam31_offline/install.sh           # or: bash install.sh /path/to/python
source sam31_offline/sam31_env.sh       # written by install.sh
```

`install.sh` checks for Python 3.12 and torch, installs `requirements.txt` from the
wheelhouse, installs sam3 with `--no-deps` (pip can't apply the overrides), picks the
torchcodec matching torch, installs FA3 with `--no-deps`, writes `sam31_env.sh`, and
runs `check_env.py`.

## Running

```bash
export SAM31_FFMPEG_DIR=/path/to/sam31_offline/ffmpeg-7.1.1
python sam31_offline/scripts/sam31_video.py --video in.mp4 --text person --out runs/people
```

The checkpoint is read from the HF cache (`facebook/sam3.1`, `sam3.1_multiplex.pt`);
copy the cache over separately and set `HF_HOME` / `HF_HUB_OFFLINE=1`. `check_env.py`
reports whether it is found.

## Uploading to Artifactory

Wheels go to a **PyPI-local** repository (for example `pypi-sam31`):

```bash
pip install twine
export TWINE_REPOSITORY_URL=https://artifactory.example.com/artifactory/api/pypi/pypi-sam31
export TWINE_USERNAME=<user> TWINE_PASSWORD=<api-key>
twine upload --skip-existing wheelhouse/*.whl wheelhouse/torchcodec/*.whl wheelhouse/fa3/*.whl
```

Then in `pyproject.toml` set `no-index = false`, remove `find-links`, uncomment the
`[[tool.uv.index]]` block (URL `.../api/pypi/pypi-sam31/simple`) and re-run
`uv lock`. With pip: `--index-url https://.../api/pypi/pypi-sam31/simple`.

FFmpeg is not a Python package, so it goes to a **generic** repository as a tarball:

```bash
tar czf ffmpeg-7.1.1-linux-x86_64.tar.gz ffmpeg-7.1.1     # keeps the symlinks
curl -u <user>:<api-key> -T ffmpeg-7.1.1-linux-x86_64.tar.gz \
  https://artifactory.example.com/artifactory/generic-local/sam31/ffmpeg-7.1.1-linux-x86_64.tar.gz
```

## Provenance

- sam3: `git clone https://github.com/facebookresearch/sam3` @ 31cb7e6, `pip wheel --no-deps`.
- Deps: `uv pip compile --python-version 3.12 --python-platform x86_64-manylinux_2_28`
  (torch/torchvision/triton excluded), then `pip download --no-deps --only-binary=:all:`.
- torchcodec: PyPI. FA3: supplied wheel, sha256 above.
- FFmpeg: `micromamba create -c conda-forge --override-channels ffmpeg=7.1.1`, readelf closure.

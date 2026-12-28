# Build the SAM 3.1 runtime kit (PC with internet)

One folder with everything SAM 3.1 needs on an offline pod except uv, Python 3.12, the checkpoint and the GPU driver.
It brings its own torch in an isolated venv, because a pod's global torch is often too old for flash-attn-3 (needs 2.9)
and mixing the two breaks numpy and torchcodec. Installing it on the pod: [`kit/README_POD.md`](../../kit/README_POD.md), step 0.

**Pinned stack** (Python 3.12, linux x86_64, H100, CUDA 12.8):

| Package | Version | Note |
|---|---|---|
| torch | 2.11.0+cu128 | from download.pytorch.org/whl/cu128 |
| torchvision | 0.26.0+cu128 | same index |
| torchcodec | 0.11.1 | PyPI CPU-decode build, matches torch 2.11 |
| flash-attn-3 | 3.0.1 | you supply the wheel, sha256 ad5a4df3…832ad9 |
| numpy | 1.26.x | sam3's own `<2` pin. Safe now, because the venv doesn't mix with global numpy |
| opencv-python-headless | < 4.12 | 4.12+ requires numpy 2 |
| sam3, iopath | 0.1.0, 0.1.10 | wheels come from the previous kit (the sam3 on PyPI has no SAM 3.1 model; iopath is sdist-only) |

CUDA runtime, cuDNN and NCCL arrive as `nvidia-*-cu12` wheels pulled in by torch. The pod needs only the NVIDIA driver (it has one: CUDA 13 capable). No CUDA toolkit.

## Files
`build_kit.sh`, `../../kit/build/make_shards.sh`, `reassemble.sh`, `pyproject.build.toml` (online lock), `pyproject.offline.toml` (airgap), `pyproject.artifactory.toml`, `TROUBLESHOOTING.md`.

## A. Build
1. Inputs:
   - `OLD_KIT`: a `.tar.gz` of the first kit, one top-level folder with `ffmpeg-7.1.1/{bin,lib}` and `wheelhouse/` holding the sam3 and
     iopath wheels. **It is not in git and has no build script**, see "The first kit" below.
   - `FA3_WHL`: `flash_attn_3-3.0.1-cp310-abi3-manylinux_2_28_x86_64.whl` (`build_kit.sh` checks its sha256).
   - Tools: `uv`, `pip`, `tar`, `base64`, `sha256sum`.
2. Run:
   ```bash
   OLD_KIT=~/Downloads/sam31_offline_py312.tar.gz \
   FA3_WHL=~/Downloads/flash_attn_3-3.0.1-cp310-abi3-manylinux_2_28_x86_64.whl \
   bash build_kit.sh
   ```
   What it does:
   - reuses scripts, FFmpeg, the sam3/iopath wheels and check_env.py from the old kit;
   - locks online, with torch/torchvision from the cu128 index;
   - downloads every locked wheel for cp312/manylinux;
   - re-locks offline against `wheelhouse/`;
   - writes `sam31_env.sh` and `sam31_env.fish`;
   - smoke-tests a clean offline sync and the imports (CPU only).
3. It must show:
   - `torch 2.11.0+cu128 cuda 12.8`;
   - `torchcodec 0.11.1`, `numpy 1.26.x`;
   - `ffmpeg libs` ok and `torchcodec decode` ok in check_env.

   GPU, FA3 and checkpoint lines may fail or warn on a machine without a GPU; that's expected. The kit should be about 5 GB, mostly torch plus the nvidia-* wheels.
4. If the online lock fails:
   - **On sam3:** check that `wheelhouse/sam3-0.1.0-py3-none-any.whl` exists.
   - **On numpy/opencv:** keep `opencv-python-headless<4.12`.
   - **Anything else:** see TROUBLESHOOTING §8.

## B. Shard
```bash
bash ../../kit/build/make_shards.sh ./sam31_kit ./sam31_shards 50     # 50 MB shards (base64 adds ~33%)
```
- The output is `sam31_kit.tar.b64.0000…`, `SHA256SUMS`, `sam31_kit.tar.sha256` and `reassemble.sh`. Expect roughly 130 shards for a 5 GB kit; raise the shard size if the transfer channel allows.
- Before transferring, run `bash sam31_shards/reassemble.sh /tmp/verify` locally and run `ls -l` on `ffmpeg-7.1.1/lib/libavutil.so.59`: it must be a symlink. Then delete `/tmp/verify`.

## C. Install on the pod
See [`kit/README_POD.md`](../../kit/README_POD.md), step 0.

## D. Publish to Artifactory and switch to it
Do this only after C passes.

1. Wheels → a PyPI-type repo, using uv itself (no twine needed):
   ```bash
   cd ~/sam31/sam31_kit
   uv publish --publish-url https://ARTIFACTORY_HOST/artifactory/api/pypi/PYPI_REPO \
     --check-url https://ARTIFACTORY_HOST/artifactory/api/pypi/PYPI_REPO/simple \
     --username "$ART_USER" --password "$ART_TOKEN" \
     wheelhouse/*.whl wheelhouse/torchcodec/*.whl wheelhouse/fa3/*.whl
   ```
   - `--check-url` skips files that are already there, so re-runs are safe.
   - Keep the `+cu128` filenames as they are.
2. FFmpeg → a generic repo (it isn't a wheel):
   ```bash
   tar -czf ffmpeg-7.1.1-linux-x86_64.tar.gz ffmpeg-7.1.1
   curl -fu "$ART_USER:$ART_TOKEN" -T ffmpeg-7.1.1-linux-x86_64.tar.gz \
     https://ARTIFACTORY_HOST/artifactory/GENERIC_REPO/sam31/ffmpeg-7.1.1-linux-x86_64.tar.gz
   ```
3. Switch the project to the index:
   ```bash
   mkdir -p ~/sam31-art && cp pyproject.artifactory.toml ~/sam31-art/pyproject.toml && cp -r scripts check_env.py sam31_env.* ~/sam31-art/
   cd ~/sam31-art
   # in pyproject.toml, fill in ARTIFACTORY_HOST and PYPI_REPO
   # (use a VIRTUAL repo if it should also serve future PyPI packages)
   export UV_INDEX_ARTIFACTORY_USERNAME=$ART_USER UV_INDEX_ARTIFACTORY_PASSWORD=$ART_TOKEN
   uv lock                                   # resolves only from Artifactory
   uv venv --python /usr/bin/python3.12 .venv && UV_LINK_MODE=copy uv sync --frozen --all-groups
   # FFmpeg: download + untar from GENERIC_REPO next to the project, then:
   set -gx SAM31_FFMPEG_DIR ~/sam31-art/ffmpeg-7.1.1     # fish
   .venv/bin/python check_env.py
   ```
4. Commit `pyproject.toml` and `uv.lock` (from `~/sam31-art`). From now on, every pod only needs `uv sync --frozen` plus the FFmpeg tarball. The shards and wheelhouse can be deleted once `check_env.py` passes from Artifactory.

## The first kit
`OLD_KIT` supplies the parts that `build_kit.sh` does not make. They came from:
- **sam3:** `git clone https://github.com/facebookresearch/sam3`, commit 31cb7e6, then `pip wheel --no-deps`. The `sam3` on PyPI
  (0.1.4 checked) does not contain the SAM 3.1 multiplex model.
- **iopath 0.1.10:** `pip wheel --no-deps` of its source package.
- **FFmpeg:** `micromamba create -c conda-forge --override-channels ffmpeg=7.1.1`, plus every library it needs according to
  `readelf`, with RPATH `$ORIGIN` and the symlinks kept.

`install.sh`, `pyproject.toml` and `requirements.txt` in this folder belong to that first kit, which used the pod's own torch.
`build_kit.sh` does not use them.

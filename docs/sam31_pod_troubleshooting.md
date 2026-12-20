# SAM 3.1 kit on the pod: check_env failures and fixes

Setup: Python 3.12, global torch (cu128), a venv made with `uv venv --system-site-packages`, and the kit installed with `uv sync --inexact`. Failures seen: pandas, cv2 decode, torchcodec, FA3 (import + run), and an HF checkpoint warning.

---

## 0. Get these facts first

```bash
python -c "import torch; print(torch.__version__, torch.__file__)"     # decides FA3 + torchcodec
pip list 2>/dev/null | grep -iE "^(numpy|pandas|opencv|scipy|matplotlib|scikit-image|pillow) "
ldconfig -p | grep -E "libav(util|codec)\.so\.[0-9]+"                  # empty = no shared FFmpeg
```

---

## 1. numpy / pandas / cv2: two numpys in one process

**Symptom:** pandas reports `C extension: None not built`. The cv2 decode fails too.

**Cause:**
- With `--system-site-packages`, the venv's packages take priority over the global ones.
- The venv got numpy 1.26 while global pandas/OpenCV/... were built against the global numpy 2.
- uv never looks at the global site-packages when resolving. `override-dependencies = ["numpy>=1.26"]` allows numpy 2, so against an index that has numpy 2, uv picks it. Forcing 1.26 with pip "fixed" sam3 and broke the global packages.

**Fix:** let the venv borrow whatever the global env already has, instead of shadowing it. In `pyproject.toml`:

```toml
[tool.uv]
# only list packages the global env really provides
exclude-dependencies = [
  "torch", "torchvision", "triton",
  "numpy", "pandas", "scipy", "matplotlib", "scikit-image",
  "opencv-python", "opencv-python-headless", "pillow",
]
```

- sam3 then runs on the global numpy 2. Its `numpy<2` pin is conservative: its inference code uses no APIs removed in numpy 2.
- Don't pin `numpy==1.26.4` in overrides. It installs into the venv and shadows the global numpy again.

Rebuild cleanly:

```bash
rm -rf .venv
uv venv --system-site-packages --python "$(which python3.12)" .venv
uv lock --offline            # or against Artifactory
UV_LINK_MODE=copy uv sync --inexact --offline --frozen
```

**cv2 check:** there must be exactly one OpenCV, with FFmpeg video support.

```bash
pip list | grep -i opencv
python -c "import cv2; print(cv2.__file__); print(cv2.getBuildInformation())" | grep -A4 "Video I/O"
```

- If both `opencv-python` and `opencv-python-headless` are installed, they overwrite the same `cv2/` folder. Uninstall both and reinstall **headless** only.
- If it shows `FFMPEG: NO`, that OpenCV can't decode MP4 and every frame comes back `None` (the `'NoneType' ... shape` error).

---

## 2. torchcodec: "could not load libtorchcodec" (libavutil.so.60, .59, ... not found)

**Cause:**
- torchcodec tries each FFmpeg major version, and none of `libavutil.so.NN` exist.
- The pod's global `ffmpeg` is a standalone static binary. That's fine for splitting video into chunks, but it has no shared libraries for torchcodec.

**Fix:** use the bundled FFmpeg 7.1.1 libraries. They're loaded by the scripts, so no `LD_LIBRARY_PATH` is needed.

```bash
export SAM31_FFMPEG_DIR=/path/to/sam31_offline/ffmpeg-7.1.1
export PATH="$SAM31_FFMPEG_DIR/bin:$PATH"
python check_env.py
```

**Next error to expect:** a torch / torchcodec version mismatch. torchcodec must match torch:

| torch | torchcodec | sam3 loader verified |
|---|---|---|
| 2.8 | 0.7.0 | yes |
| 2.9 | 0.9.1 | yes |
| 2.10 | 0.10.0 | yes |
| 2.11 | 0.11.1 (kit default) | yes |
| ≥ 2.12 or < 2.8 | – | no: sam3 uses private `torchcodec._core` functions that 0.12 removed; older versions weren't checked → use `--loader cv2` |

Change the `torchcodec==` pin in `pyproject.toml` to match, then lock and sync again.

---

## 3. FA3: `undefined symbol: aoti_torch_abi_version`

**Cause:** the loaded torch is too old for the wheel.

- Checked directly in the torch libraries: the symbol is exported by torch **2.7 through 2.11**, and **not by 2.6**.
- The FA3 3.0.1 wheel declares `torch>=2.9`.
- So the pod's torch is either < 2.7 or a vendor build (e.g. NGC `2.x.0a0+nv...`).
- FA3's `_C.abi3.so` also needs `libcudart.so.12`, i.e. a cu12x torch. That part matches your cu128.

**Fix:**
- **torch < 2.9:** run with `--no-fa3`. You lose only speed; SAM 3.1 falls back to PyTorch attention.
- **To get FA3:** move the image to torch ≥ 2.9 cu128. That's the one case where the image needs rebuilding.
- H100 + driver are fine as is. No CUDA toolkit or extra drivers are needed; the FA3 kernels are prebuilt for sm_90 (FP8).

---

## 4. HF checkpoint warning: ignore it

- Not needed. With `--checkpoint /path/sam3.1_multiplex.pt`, sam3 loads the file directly, and the tokenizer vocabulary ships inside the sam3 package.
- Don't populate `~/.local/share/huggingface` or `~/.cache/huggingface`.
- Add `export HF_HUB_OFFLINE=1` so nothing ever tries the network.

---

## 5. Run command once check_env is clean

```bash
source .venv/bin/activate
export SAM31_FFMPEG_DIR=/path/to/sam31_offline/ffmpeg-7.1.1 PATH=/path/to/sam31_offline/ffmpeg-7.1.1/bin:$PATH HF_HUB_OFFLINE=1
export UV_LINK_MODE=copy     # only silences uv's cross-filesystem hardlink warning
python scripts/sam31_video.py --video in.mp4 --text person --text dog \
  --checkpoint /models/sam3.1_multiplex.pt --loader torchcodec \
  --no-fa3            # drop once torch >= 2.9 and check_env's FA3 run passes; then add --compile (needs gcc)
```

If torchcodec still won't load, run with `--loader cv2`. The run works the same; only frame loading differs (cv2 loads each chunk eagerly as fp32: ~18 MB RAM per frame at peak, so keep `--chunk-sec` ≤ 20).

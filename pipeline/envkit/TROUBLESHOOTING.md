# SAM 3.1 kit: troubleshooting (pod side)

Run `.venv/bin/python check_env.py` after every change. First gather:
```bash
which python; python -c "import torch,sys; print(sys.executable, torch.__version__, torch.version.cuda, torch.__file__)"
echo $LD_LIBRARY_PATH
```
If `torch.__file__` isn't under `.venv/`, you're running the wrong python. Activate the venv, or call `.venv/bin/python` directly.

## 1. Reassembly
| Symptom | Fix |
|---|---|
| `sam31_kit.tar.b64.NNNN: FAILED` | That shard got corrupted or truncated in transit. Re-copy just that shard and re-run. |
| `expected N shards, found M` | A shard is missing. Copy it over. |
| `ffmpeg symlinks missing` | You extracted onto a filesystem without symlinks (SMB/NTFS/some mounts). Extract onto a normal Linux disk. |

## 2. Shell: fish
- bash `export A=… PATH=…:$PATH` lines don't work as expected in fish (`$PATH` is a list there). Use `source sam31_env.fish`, which uses `set -gx` and `fish_add_path`.
- Verify with `type -a ffmpeg`: the kit's `ffmpeg-7.1.1/bin/ffmpeg` must be listed first.
- `reassemble.sh`, `build_kit.sh` and `make_shards.sh` are bash scripts. Run them with `bash script.sh`, not from fish directly.

## 3. Nix on the pod
- **Venv base Python:** prefer a non-Nix Python 3.12 (`/usr/bin/python3.12`). A `/nix/store` Python has its own glibc/libstdc++ and can clash with manylinux wheels (torch, nvidia-*, opencv).
- **Library paths:** Nix profiles may set `LD_LIBRARY_PATH` to `/nix/store/...` paths, which then win over the kit's libraries. Test with `env -u LD_LIBRARY_PATH .venv/bin/python check_env.py`. If that's cleaner, keep it unset for these runs.
- **Nix packages:** `cv2`, `torch` or `ffmpeg` coming from `/nix/store` means you're not using the kit's version. Check `__file__` and `type -a ffmpeg`.

## 4. FFmpeg / torchcodec
| Symptom | Cause / fix |
|---|---|
| `...: file too short` | The bundled `.so` symlinks became small text files during a copy. Re-extract with `reassemble.sh` on a Linux disk, or repair them with the snippet below. |
| `Could not load libtorchcodec` (tries libavutil.so.60, .59, …) | `SAM31_FFMPEG_DIR` isn't set in this shell, or it points to the wrong folder. `source sam31_env.fish`. The pod's global `ffmpeg` is a static binary with no shared libs, so it can't serve torchcodec. |
| torchcodec loads, but errors on torch symbols | The torchcodec version doesn't match torch. Kit: torch 2.11 ↔ torchcodec 0.11.1. Others: 2.8 ↔ 0.7.0, 2.9 ↔ 0.9.1, 2.10 ↔ 0.10.0. Not 0.12 or newer: sam3 uses private torchcodec functions that 0.12 removed. |
| Anything else | Run with `--loader cv2`. It works the same but uses more RAM (~18 MB/frame at peak), so keep `--chunk-sec` ≤ 20. |

Symlink repair (works from fish):
```fish
python -c 'import os,glob;d=os.environ["SAM31_FFMPEG_DIR"]+"/lib"
for p in glob.glob(d+"/*.so*")+glob.glob(d+"/pulseaudio/*.so*"):
    if os.path.isfile(p) and not os.path.islink(p) and os.path.getsize(p)<256:
        t=open(p).read().strip()
        if os.path.exists(os.path.join(os.path.dirname(p),t)): os.remove(p); os.symlink(t,p); print("fixed",os.path.basename(p))'
```

## 5. OpenCV
- **Exactly one OpenCV:** `.venv/bin/python -m pip list | grep -i opencv` must show only `opencv-python-headless`. If `opencv-python` is also present, both write the same `cv2/` folder: uninstall both and re-sync.
- **Video support:** `python -c "import cv2;print(cv2.getBuildInformation())" | grep -A4 "Video I/O"` must say `FFMPEG: YES`. Otherwise frames come back `None` (`'NoneType' object has no attribute 'shape'`).

## 6. flash-attn-3
| Symptom | Cause / fix |
|---|---|
| `undefined symbol: aoti_torch_abi_version` | The torch being loaded is < 2.7 (checked: 2.6 lacks this symbol; 2.7–2.11 export it). This means the global torch 2.7 env is in use instead of the venv: see "wrong python" above. FA3 3.0.1 also requires torch ≥ 2.9. |
| `libcudart.so.12: cannot open` | The torch isn't a cu12x build. The kit's torch is 2.11.0+cu128; re-sync. |
| check_env `flash-attn-3 run` warns or fails | Not an H100/H200, or a kernel problem. Run with `--no-fa3`; you lose only speed. |
| `--compile` fails with compiler errors | The pod has no `gcc`. Drop `--compile`. |

## 7. numpy / pandas
- **pandas `C extension: None not built`:** that's numpy ABI mixing. It came from the old `--system-site-packages` venv; the kit's venv is now isolated. Recreate it: `rm -rf .venv && uv venv --python /usr/bin/python3.12 .venv && uv sync --offline --frozen`.
- **Forcing numpy:** don't use pip inside the venv. Change the pin in `pyproject.toml` (sam3's `numpy<2` is already respected), then run `uv lock --offline` and `uv sync`.

## 8. uv
| Symptom | Fix |
|---|---|
| `Failed to hardlink files; falling back to full copy` | Harmless: the cache and the venv are on different filesystems. `UV_LINK_MODE=copy`, or put the cache on the same volume with `UV_CACHE_DIR=/same/volume/.uv-cache`. |
| `uv sync --frozen` complains the lock is stale | You changed `pyproject.toml`. Run `uv lock --offline` (kit) or `uv lock` (Artifactory) first. |
| `No solution found … sam3` | `wheelhouse/sam3-0.1.0-py3-none-any.whl` is missing, or (Artifactory) wasn't published. |
| uv wants to download Python | Pass an existing interpreter: `uv venv --python /usr/bin/python3.12`. With `--offline`, uv can't fetch one. |

## 9. Artifactory
| Symptom | Fix |
|---|---|
| `401` on publish/lock | Creds: `uv publish --username/--password`; for installs, `UV_INDEX_ARTIFACTORY_USERNAME` / `UV_INDEX_ARTIFACTORY_PASSWORD`. The env-var names follow the index name `artifactory` in `pyproject.toml`. |
| `413` / timeout uploading torch or nvidia wheels | Files up to ~1 GB. Raise the repo's or reverse proxy's max upload size, or upload those few with `jf rt u` (chunked). |
| TLS / certificate errors | `export SSL_CERT_FILE=/path/corp-ca.pem`, or `UV_NATIVE_TLS=1` to use the system trust store. |
| `uv lock` picks plain `torch 2.11.0` (cu130) | The pin must carry the local label: `torch==2.11.0+cu128`. If a virtual repo also proxies PyPI, keep the explicit `+cu128` pins. |
| Newly published packages not found | Artifactory metadata recalculation lags. Wait a minute, or run `uv lock --refresh`. |

## 10. Runtime
- **OOM:** shorter `--chunk-sec` (history is freed per chunk), `--offload-video`, a sensible `--max-objects`. With several `--text` prompts the detector batch is split automatically; `--det-frames 4` lowers the peak further.
- **Checkpoint:** use `--checkpoint /path/sam3.1_multiplex.pt` with `HF_HUB_OFFLINE=1`. No Hugging Face cache needed.

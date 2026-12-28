#!/usr/bin/env python3
"""check_env.py - is this pod ready for the label UI kit?   .venv/bin/python scripts/check_env.py [--sam]

Checks imports and where they come from, versions, CUDA, checkpoint, ports, fallback prefix.
--sam also builds the SAM 3.1 predictor and runs one prompt + a 30-frame propagation (needs the GPU).
"""
import argparse, os, socket, subprocess, sys, tempfile, time
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
ok = True


def res(good, msg, hard=True):
    global ok
    print(("  ok   " if good else ("  FAIL " if hard else "  warn ")) + msg)
    if hard and not good:
        ok = False


def env_local():
    d = {}
    f = KIT / "env/label_ui_local.sh"
    if f.exists():
        for line in f.read_text().splitlines():
            if line.startswith("export "):
                k, v = line[7:].split("=", 1)
                v = v.strip("'\"")
                if v.startswith("${") and ":-" in v:
                    v = os.environ.get(k) or v.split(":-", 1)[1].rstrip("}").strip("'\"")
                d[k] = os.environ.get(k, v)
    return d


ap = argparse.ArgumentParser()
ap.add_argument("--sam", action="store_true")
a = ap.parse_args()
E = env_local()
print(f"kit {KIT}\npython {sys.executable} {sys.version.split()[0]}")
res(Path(sys.prefix).resolve() == (KIT / ".venv").resolve(), f"running in the kit venv ({sys.prefix})")
res(bool(E), "env/label_ui_local.sh exists (install.sh ran)")
sam_venv = Path(E.get("SAM_VENV", "/nonexistent"))

print("imports")
for mod, want_sam in [("fastapi", False), ("uvicorn", False), ("numpy", True), ("cv2", True), ("PIL", True),
                      ("torch", True), ("sam3", True), ("pycocotools", True), ("psutil", True)]:
    try:
        m = __import__(mod)
        f = str(Path(getattr(m, "__file__", "") or "").resolve())
        v = getattr(m, "__version__", "")
        where = "SAM venv" if f.startswith(str(sam_venv.resolve())) else ("kit venv" if f.startswith(str(KIT)) else "ELSEWHERE")
        good = (where == "SAM venv") if want_sam else (where == "kit venv")
        res(good, f"{mod:12s} {v:14s} {where:9s} {f}", hard=mod in ("torch", "numpy", "cv2", "fastapi", "uvicorn") or not want_sam)
    except Exception as e:
        res(False, f"{mod}: {e}", hard=mod != "sam3" or a.sam)

try:
    import torch
    cuda = torch.cuda.is_available()
    res(cuda, f"CUDA: {torch.cuda.get_device_name(0) if cuda else 'not available'}  torch {torch.__version__} cuda {torch.version.cuda}", hard=a.sam)
except Exception:
    cuda = False
try:
    from sam3.model_builder import build_sam3_predictor  # noqa: F401
    res(True, "sam3.model_builder.build_sam3_predictor present (needed for 3.1 checkpoints)")
except Exception as e:
    res(False, f"sam3 too old or broken: {e}", hard=a.sam)
try:
    sys.path.insert(0, str(KIT / "primary/vsl/backend"))
    from app.services.sam_check import check_sam3
    line = check_sam3()
    res(not line.startswith("WARNING"), line, hard=False)
except Exception as e:
    res(False, str(e), hard=os.environ.get("SAM_BACKEND") != "mock")
try:
    import flash_attn_interface  # noqa: F401
    res(True, "FA3 importable (SAM_USE_FA3=auto -> on)", hard=False)
except Exception as e:
    res(False, f"FA3 not importable ({str(e)[:80]}) -> runs with SDPA", hard=False)
ld = os.environ.get("LD_LIBRARY_PATH", "")
res("/nix/" not in ld, "no /nix entries in LD_LIBRARY_PATH (start scripts strip them anyway)", hard=False)

ck = Path(E.get("SAM_CKPT", ""))
res(ck.is_file(), f"checkpoint {ck} ({ck.stat().st_size / 1e9:.2f} GB)" if ck.is_file() else f"checkpoint missing: {ck}", hard=a.sam)

print("ports")
for p, what in [(8010, "primary"), (6901, "fallback"), (8000, "XAL server")]:
    s = socket.socket()
    busy = s.connect_ex(("127.0.0.1", p)) == 0
    s.close()
    res(not busy or p == 8000, f"{p} ({what}) {'in use' if busy else 'free'}", hard=False)

print("fallback")
pfx = KIT / "fallback/kasm-prefix"
xv = pfx / "usr/bin/Xkasmvnc"
if xv.exists():
    lib = f"{pfx}/usr/lib/x86_64-linux-gnu:{pfx}/lib/x86_64-linux-gnu"
    out = subprocess.run(["ldd", str(xv)], capture_output=True, text=True, env={**os.environ, "LD_LIBRARY_PATH": lib}).stdout
    res("not found" not in out, "Xkasmvnc libraries resolve" + ("" if "not found" not in out else ": " + ", ".join(l.split()[0] for l in out.splitlines() if "not found" in l)), hard=False)
    res(os.access("/tmp", os.W_OK), "/tmp writable (X sockets, /tmp/kxb)", hard=False)
else:
    res(False, "fallback/kasm-prefix missing", hard=False)
xb = E.get("XAL_BIN", "")
res(bool(xb) and Path(xb).is_file(), f"X-AnyLabeling client: {xb or 'not found (XAL_BUNDLE)'}", hard=False)

if a.sam and ok:
    print("SAM 3.1 run")
    import numpy as np
    from PIL import Image
    d = Path(tempfile.mkdtemp())
    for i in range(30):
        im = np.full((480, 640, 3), 25, np.uint8)
        im[150:260, 100 + 8 * i:220 + 8 * i] = 230
        Image.fromarray(im).save(d / f"{i:06d}.jpg")
    t = time.time()
    fa3 = os.environ.get("SAM_USE_FA3", "auto")
    import importlib.util
    use_fa3 = fa3 == "true" or (fa3 == "auto" and importlib.util.find_spec("flash_attn_interface") is not None)
    pred = build_sam3_predictor(checkpoint_path=str(ck), version="sam3.1", use_fa3=bool(use_fa3), use_rope_real=False,
                                compile=False, warm_up=False, async_loading_frames=False)
    res(True, f"built {type(pred).__name__} (fa3={bool(use_fa3)}) in {time.time() - t:.1f}s")
    res("Multiplex" in type(pred).__name__ or "multiplex" in str(type(pred)).lower(),
        f"multiplex predictor in use: {type(pred)}", hard=False)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        sid = pred.handle_request({"type": "start_session", "resource_path": str(d)})["session_id"]
        t = time.time()
        r = pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": 0,
                                 "bounding_boxes": [[100 / 640, 150 / 480, 120 / 640, 110 / 480]], "bounding_box_labels": [1]})
        res(True, f"box prompt in {(time.time() - t) * 1000:.0f} ms")
        t = time.time()
        n = sum(1 for _ in pred.handle_stream_request({"type": "propagate_in_video", "session_id": sid}))
        dt = time.time() - t
        res(n >= 29, f"propagated {n} frames in {dt:.1f}s = {n / dt:.1f} fps")
        pred.handle_request({"type": "close_session", "session_id": sid})
    print(f"  GPU memory peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")

print("RESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)

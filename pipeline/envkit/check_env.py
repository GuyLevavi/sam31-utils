#!/usr/bin/env python3
"""check_env.py - verify a SAM 3.1 offline install.

    source sam31_env.sh            # sets SAM31_FFMPEG_DIR (install.sh writes it)
    python check_env.py [--require-gpu]

Prints one line per check (PASS / WARN / SKIP / FAIL) and exits 1 if any FAIL.
GPU and FA3 checks are SKIP without CUDA unless --require-gpu is given.
"""
import argparse
import importlib
import importlib.util
import os
import subprocess
import sys
import tempfile
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "scripts"))

DEPS = [
    "sam3", "timm", "numpy", "tqdm", "ftfy", "regex", "iopath", "typing_extensions",
    "huggingface_hub", "einops", "scipy", "psutil", "skimage", "matplotlib", "pandas",
    "pycocotools.mask", "cv2", "networkx", "ninja", "flash_attn_interface",
]
results = []


def report(status, name, msg=""):
    results.append(status)
    print(f"[{status:4}] {name:<22} {msg}", flush=True)


def check(name, fn, skip_if=None):
    if skip_if:
        report("SKIP", name, skip_if)
        return None
    try:
        out = fn()
        if isinstance(out, tuple):  # (status, msg)
            report(out[0], name, out[1])
        else:
            report("PASS", name, out or "")
        return out
    except Exception as e:
        report("FAIL", name, f"{type(e).__name__}: {e}")
        if os.environ.get("SAM31_CHECK_DEBUG"):
            traceback.print_exc()
        return None


def ver(mod):
    return getattr(mod, "__version__", "?")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-gpu", action="store_true",
                    help="treat missing CUDA / FA3 as FAIL instead of SKIP")
    args = ap.parse_args()

    # --- python / torch / GPU
    check("python", lambda: sys.version.split()[0] if sys.version_info[:2] == (3, 12)
          else ("FAIL", f"{sys.version.split()[0]} (need 3.12)"))
    try:
        import torch
        report("PASS", "torch", f"{torch.__version__} (cuda {torch.version.cuda})")
    except Exception as e:
        report("FAIL", "torch", f"{e} - torch must be preinstalled in this env")
        return finish()
    has_cuda = torch.cuda.is_available()
    no_gpu = None if has_cuda else "no CUDA device"
    if not has_cuda and args.require_gpu:
        report("FAIL", "gpu", "torch.cuda.is_available() is False")
    else:
        def gpu():
            cap = torch.cuda.get_device_capability(0)
            name = torch.cuda.get_device_name(0)
            if cap != (9, 0):
                return ("WARN", f"{name} sm_{cap[0]}{cap[1]} (FA3 wheel targets sm_90)")
            arches = torch.cuda.get_arch_list()
            if "sm_90" not in arches:
                return ("WARN", f"{name} sm_90, but torch arch list lacks sm_90: {arches}")
            return f"{name} sm_90"
        check("gpu", gpu, skip_if=no_gpu)

    # --- FFmpeg preload (before any torchcodec import)
    ffdir = os.environ.get("SAM31_FFMPEG_DIR")
    if not ffdir and os.path.isdir(os.path.join(HERE, "ffmpeg-7.1.1")):
        ffdir = os.environ["SAM31_FFMPEG_DIR"] = os.path.join(HERE, "ffmpeg-7.1.1")

    def ff():
        import ffmpeg_preload
        libs = ffmpeg_preload.preload(ffdir)
        v = subprocess.run(["ffmpeg", "-hide_banner", "-version"], capture_output=True,
                           text=True, check=True).stdout.split("\n")[0]
        return f"{len(libs)} libs from {ffdir}; {v}"
    check("ffmpeg preload", ff, skip_if=None if ffdir else "SAM31_FFMPEG_DIR not set")

    # --- deps importable
    for m in DEPS:
        check(f"import {m}", lambda m=m: ver(importlib.import_module(m.split(".")[0])),
              skip_if=no_gpu if m == "flash_attn_interface" else None)

    # --- torchcodec + sam3 decoder
    tmp = tempfile.mkdtemp(prefix="sam31_check_")
    clip = os.path.join(tmp, "clip.mp4")

    def make_clip():
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
                        "-i", "testsrc2=size=320x240:rate=25", "-t", "1", "-pix_fmt", "yuv420p",
                        "-c:v", "libx264", clip], check=True)
        return clip
    have_clip = check("ffmpeg clip", make_clip)

    def tc():
        import torchcodec
        v = torchcodec.__version__
        major, minor = (int(x) for x in v.split("+")[0].split(".")[:2])
        if (major, minor) > (0, 11):
            return ("FAIL", f"{v}: >= 0.12 removed the _core API sam3 uses")
        return v
    tc_ok = check("torchcodec <= 0.11", tc)

    def tc_decode():
        from sam3.model.io_utils import TorchCodecDecoder
        d = TorchCodecDecoder(clip, dimension_order="NCHW", device="cpu", num_threads=2)
        f0, flast = d[0], d[len(d) - 1]
        assert tuple(f0.shape) == (3, 240, 320), f0.shape
        return f"{len(d)} frames, frame shape {tuple(f0.shape)} {f0.dtype}"
    check("TorchCodecDecoder", tc_decode,
          skip_if=None if (have_clip and tc_ok) else "needs clip + torchcodec")

    def cv2_decode():
        import cv2
        cap = cv2.VideoCapture(clip)
        n = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            n, frame = n + 1, f
        assert n > 0, "cv2 decoded 0 frames"
        return f"{n} frames, {frame.shape}"
    check("cv2 decode", cv2_decode, skip_if=None if have_clip else "needs clip")

    # --- FA3 vs SDPA
    def fa3():
        from sam3.perflib.fa3 import flash_attn_func
        torch.manual_seed(0)
        q, k, v = (torch.randn(1, 256, 8, 64, device="cuda", dtype=torch.bfloat16)
                   for _ in range(3))
        out = flash_attn_func(q, k, v)                         # (B, S, H, D)
        ref = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
        diff = (out.float() - ref.float()).abs().max().item()
        if diff >= 0.1:
            return ("FAIL", f"max|diff| vs SDPA = {diff:.4f} (>= 0.1)")
        return f"max|diff| vs SDPA = {diff:.4f} (fp8 path)"
    check("FA3 flash_attn_func", fa3, skip_if=no_gpu)

    # --- checkpoint in HF cache
    def ckpt():
        from huggingface_hub import try_to_load_from_cache
        p = try_to_load_from_cache("facebook/sam3.1", "sam3.1_multiplex.pt")
        if not isinstance(p, str):
            return ("WARN", "facebook/sam3.1 sam3.1_multiplex.pt not in HF cache "
                    f"(HF_HOME={os.environ.get('HF_HOME', '~/.cache/huggingface')})")
        return f"{p} ({os.path.getsize(p) / 2**30:.2f} GiB)"
    check("checkpoint", ckpt)

    # --- optional groups (uv sync --all-groups): WARN, not FAIL, when absent
    def group(mods, name):
        def fn():
            missing = [m for m in mods if importlib.util.find_spec(m.split(".")[0]) is None]
            if missing:
                return ("WARN", f"{', '.join(missing)} missing: uv sync --offline --frozen --group {name}")
            for m in mods:
                importlib.import_module(m)
            return ", ".join(mods)
        return fn
    check("group train", group(["hydra", "omegaconf", "submitit", "torchmetrics",
                                "fvcore.common.param_scheduler", "torch.utils.tensorboard"], "train"))
    check("group search", group(["open_clip", "faiss"], "search"))

    return finish()


def finish():
    n_fail = results.count("FAIL")
    print(f"\n{len(results)} checks: {results.count('PASS')} pass, {results.count('WARN')} warn, "
          f"{results.count('SKIP')} skip, {n_fail} fail")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())

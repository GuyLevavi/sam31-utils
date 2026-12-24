"""Load the bundled FFmpeg 7.1.1 shared libs into the process (RTLD_GLOBAL).

torchcodec's libtorchcodec_core7.so has NEEDED entries for these sonames. Once
they are loaded globally, the dynamic linker reuses them, so no LD_LIBRARY_PATH
is needed. Call preload() before importing torchcodec.

    export SAM31_FFMPEG_DIR=/path/to/sam31_offline/ffmpeg-7.1.1
"""
import ctypes
import os

# dependency order: each lib only needs the ones before it
SONAMES = [
    "libavutil.so.59",
    "libswresample.so.5",
    "libswscale.so.8",
    "libavcodec.so.61",
    "libavformat.so.61",
    "libavfilter.so.10",
    "libavdevice.so.61",
]
_loaded = None


def preload(ffmpeg_dir=None):
    """Return the list of loaded lib paths. Idempotent."""
    global _loaded
    if _loaded is not None:
        return _loaded
    ffmpeg_dir = ffmpeg_dir or os.environ.get("SAM31_FFMPEG_DIR")
    if not ffmpeg_dir:
        raise RuntimeError("SAM31_FFMPEG_DIR is not set")
    lib = os.path.join(ffmpeg_dir, "lib")
    loaded = []
    for so in SONAMES:
        path = os.path.join(lib, so)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} missing (wrong SAM31_FFMPEG_DIR?)")
        # the libs' own RPATH ($ORIGIN) resolves their deps inside lib/
        ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
        loaded.append(path)
    bin_dir = os.path.join(ffmpeg_dir, "bin")
    if bin_dir not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
    _loaded = loaded
    return loaded


if __name__ == "__main__":
    for p in preload():
        print("loaded", p)

"""label_ui_kit: read video frames on demand with torchcodec instead of storing every frame as a JPEG.

- Adding a video only scans the file (frame count, fps, size); nothing is written to frames/.
- A browser frame request decodes that frame, encodes a JPEG and keeps it in memory. A background thread with its own
  decoder reads the rest of the clip, so after a few seconds every step and jump is served from memory, also while SAM
  is tracking. LABEL_UI_FRAME_CACHE_MB limits how much is kept.
- SAM's frame loader opens its own decoder (a torchcodec decoder is not thread-safe).
- torchcodec 0.11 returns the wrong frames of some files, so probe() compares some with OpenCV first (wrong_frames).
- Without torchcodec/FFmpeg (or with LABEL_UI_FRAME_SOURCE=jpeg) videos are converted to JPEG frames as before.
- Clips imported before this change keep their JPEG frames and are served from them.
"""
import os
import threading
from collections import OrderedDict
from pathlib import Path

MODE = os.getenv("LABEL_UI_FRAME_SOURCE", "auto").strip().lower()  # auto | video | jpeg
JPEG_QUALITY = int(os.getenv("LABEL_UI_FRAME_JPEG_QUALITY", "90"))
CACHE_BYTES = max(16, int(os.getenv("LABEL_UI_FRAME_CACHE_MB", "400"))) * 2 ** 20  # pictures of all open clips together
READAHEAD = max(0, int(os.getenv("LABEL_UI_FRAME_READAHEAD", "100000")))  # frames read in the background around the last one asked for
CHECK_FRAMES = 600  # the start of a video that wrong_frames() compares
THREADS = max(0, int(os.getenv("LABEL_UI_DECODE_THREADS", "2")))
MAX_OPEN = max(1, int(os.getenv("LABEL_UI_OPEN_VIDEOS", "4")))

_status: dict | None = None
_status_lock = threading.Lock()


def _short_reason(exc: BaseException) -> str:
    text = str(exc)
    if isinstance(exc, ModuleNotFoundError):
        return "torchcodec is not installed in the SAM venv"
    if "libtorchcodec" in text or "FFmpeg" in text or ".so" in text:
        return "torchcodec cannot load FFmpeg 4-8 shared libraries (libavcodec etc.)"
    return f"torchcodec failed to load: {text.splitlines()[0][:200] if text else type(exc).__name__}"


def decoder_status() -> dict:
    """{'mode': 'video'|'jpeg', 'reason': str|None, 'version': str|None}, computed once per process."""
    global _status
    with _status_lock:
        if _status is None:
            if MODE == "jpeg":
                _status = {"mode": "jpeg", "reason": "LABEL_UI_FRAME_SOURCE=jpeg", "version": None}
            else:
                try:
                    import torchcodec
                    from torchcodec.decoders import VideoDecoder  # noqa: F401 - loads the FFmpeg libraries
                    _status = {"mode": "video", "reason": None, "version": getattr(torchcodec, "__version__", None)}
                except Exception as exc:  # noqa: BLE001 - any load failure means "use JPEG frames"
                    _status = {"mode": "jpeg", "reason": _short_reason(exc), "version": None}
        return dict(_status)


def open_decoder(path: str | Path):
    from torchcodec.decoders import VideoDecoder
    # exact mode scans the file once, so frame indices match what SAM and the browser see
    return VideoDecoder(str(path), seek_mode="exact", num_ffmpeg_threads=THREADS)


def wrong_frames(path: str | Path) -> str | None:
    """Why the frames torchcodec gives for this file cannot be trusted; None if they can.

    torchcodec 0.11 seeks to the wrong place in MPEG-TS, MPEG-PS and AVI files with B-frames, and in some .mp4 files made or
    cut with `ffmpeg -c copy`: frame 0 can be frame 49. Its timestamps do not show it. OpenCV, reading from the start, is right.
    """
    import random
    import cv2
    import numpy as np
    with open(path, "rb") as file:
        head = file.read(377)
    if head[:4] == b"RIFF" or head[:4] == b"\x00\x00\x01\xba" or (len(head) > 376 and head[0] == head[188] == head[376] == 0x47) \
            or (len(head) > 196 and head[4] == head[196] == 0x47):
        return "torchcodec returns wrong frames from .ts, .mpg and .avi files"

    def small(gray):
        scale = min(1.0, 320 / gray.shape[1])
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.int16)
        return gray - int(gray.mean())  # the two decoders differ a little in brightness

    cap = cv2.VideoCapture(str(path))
    right = []
    try:
        while len(right) < CHECK_FRAMES:
            ok, frame = cap.read()
            if not ok:
                break
            right.append(small(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))
    finally:
        cap.release()
    if not right:
        return None  # OpenCV cannot read it, so there is nothing to compare with
    right = np.stack(right)
    order = random.Random(0)
    frames = sorted({*range(min(8, len(right))), *order.sample(range(len(right)), min(40, len(right)))})
    order.shuffle(frames)  # jumping around is what goes wrong
    decoder = open_decoder(path)
    count = int(decoder.metadata.num_frames or 0)
    for index in frames:
        if index >= count:
            continue
        try:
            frame = small(cv2.cvtColor(rgb_frame(decoder, index), cv2.COLOR_RGB2GRAY))
        except RuntimeError:
            return f"torchcodec cannot decode frame {index}"
        if frame.shape != right[0].shape:
            return None  # one of them applies the rotation stored in the file
        apart = np.array([np.abs(frame - other).mean() for other in right])
        nearest = int(apart.argmin())
        if apart[index] - apart[nearest] > 1 and apart[nearest] < apart[index] / 2:
            return f"torchcodec returns frame {nearest} as frame {index}"
    return None


def probe(path: str | Path) -> dict:
    """Frame count, fps and size of a video, after checking that its frames are the right ones."""
    problem = wrong_frames(path)
    if problem:
        raise ValueError(problem)
    decoder = open_decoder(path)
    meta = decoder.metadata
    count = int(meta.num_frames or 0)
    if count <= 0:
        raise ValueError(f"No frames in {Path(path).name}")
    decoder.get_frame_at(0)
    fps = float(meta.average_fps or 0)
    return {"fps": fps, "width": int(meta.width or 0), "height": int(meta.height or 0),
            "frame_count": count, "duration": count / fps if fps > 0 else 0, "frame_source": "video"}


def rgb_frame(decoder, index: int):
    """HxWx3 uint8 RGB numpy array."""
    return decoder.get_frame_at(index).data.permute(1, 2, 0).contiguous().numpy()


class _Clip:
    """One open video for the browser: JPEGs in memory, a decoder for frames asked for, and one that reads the rest."""

    def __init__(self, path: str):
        self.path = path
        self.decoder = open_decoder(path)  # guarded by self.decoding
        self.count = int(self.decoder.metadata.num_frames or 0)
        self.cond = threading.Condition()  # guards everything below; never held while decoding
        self.decoding = threading.Lock()
        self.cache: dict[int, bytes] = {}
        self.bytes = 0
        self.near = 0  # the frame asked for last: the reading goes on from there
        self.cursor = 0  # all frames from near to here are in memory
        self.asked = 0  # requests that are decoding now; reading ahead waits for them
        self.reading: int | None = None  # the frame being read ahead
        self.worker: threading.Thread | None = None
        self.closed = False

    @staticmethod
    def _encode(decoder, index: int) -> bytes:
        import cv2
        rgb = rgb_frame(decoder, index)
        ok, buffer = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            raise ValueError(f"Cannot encode frame {index}")
        return buffer.tobytes()

    def _store(self, index: int, data: bytes) -> None:  # caller holds self.cond
        if index not in self.cache and not self.closed:
            self.cache[index] = data
            self.bytes += len(data)

    def jpeg(self, index: int) -> bytes:
        if not 0 <= index < self.count:
            raise IndexError(index)
        with self.cond:
            self.near = self.cursor = index
            if self.reading is not None and 0 <= index - self.reading <= 3:  # it is about to be read: quicker than seeking
                self.cond.wait_for(lambda: index in self.cache or self.reading is None or self.reading > index, 0.5)
            data = self.cache.get(index)
            if data is not None:
                self._read_on()
                return data
            self.asked += 1
        try:
            with self.decoding:
                data = self.cache.get(index) or self._encode(self.decoder, index)
        finally:
            with self.cond:
                self.asked -= 1
                if data is not None:
                    self._store(index, data)
                self.cond.notify_all()
                self._read_on()
        return data

    def _read_on(self) -> None:  # caller holds self.cond
        if READAHEAD and self.worker is None and not self.closed and self._next() is not None:
            self.worker = threading.Thread(target=self._run, name="frame-readahead", daemon=True)
            self.worker.start()

    def _next(self) -> int | None:  # caller holds self.cond
        """The next frame to read: from the current one to the end, then what is before it; None when all that fits is there."""
        low, high = max(0, self.near - READAHEAD), min(self.count - 1, self.near + READAHEAD)
        if self.bytes >= CACHE_BYTES * 0.9:  # it does not all fit: keep to the frames around this one
            around = int(CACHE_BYTES * 0.45 / (self.bytes / len(self.cache)))
            low, high = max(low, self.near - around // 3), min(high, self.near + around)
        before = (max(self.cursor, low) if self.cursor < self.near else low, self.near - 1)
        for first, last in ([(self.cursor, high), before] if self.cursor >= self.near else [before]):
            for index in range(first, last + 1):
                if index not in self.cache:
                    self.cursor = index  # so that the next search need not start over
                    return index
        return None

    def _run(self) -> None:
        try:
            decoder = open_decoder(self.path)
            while True:
                with self.cond:
                    self.cond.wait_for(lambda: not self.asked, 1)
                    index = None if self.closed else self._next()
                    self.reading = index
                    if index is None:
                        self.worker = None
                        break
                data = self._encode(decoder, index)
                with self.cond:
                    self._store(index, data)
                    self.cond.notify_all()
                _make_room(self)
        except Exception:  # noqa: BLE001 - asking for the frame will report it
            pass
        finally:
            with self.cond:
                if self.worker is threading.current_thread():
                    self.worker = None
                self.reading = None
                self.cond.notify_all()

    def drop(self, most: int) -> None:
        """Forget the pictures furthest from the current frame until at most this many bytes are left. Those behind it go first."""
        with self.cond:
            for index in sorted(self.cache, key=lambda i: self.near - i if i >= self.near else 3 * (i - self.near)):
                if self.bytes <= most:
                    break
                self.bytes -= len(self.cache.pop(index))

    def close(self) -> None:
        with self.cond:
            self.closed = True
            self.cache.clear()
            self.bytes = 0
            self.cond.notify_all()


_clips: OrderedDict[str, _Clip] = OrderedDict()
_clips_lock = threading.Lock()


def clip(path: str | Path) -> _Clip:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Source video not found: {source.resolve() if source.is_symlink() else source}")
    key = str(source.resolve())
    with _clips_lock:
        item = _clips.get(key)
        if item is None:
            item = _clips[key] = _Clip(key)
            while len(_clips) > MAX_OPEN:
                _clips.popitem(last=False)[1].close()
        else:
            _clips.move_to_end(key)
        return item


def _make_room(current: _Clip) -> None:
    """Keep within CACHE_BYTES: first the clips not looked at lately give up theirs."""
    with _clips_lock:
        items = list(_clips.values())
    over = sum(item.bytes for item in items) - CACHE_BYTES
    for item in [*(item for item in items if item is not current), current]:
        if over <= 0:
            return
        before = item.bytes
        item.drop(max(0, before - over) if item is not current else int(CACHE_BYTES * 0.95))
        over -= before - item.bytes


def pictures_in_memory() -> dict:
    """What clip() keeps for the browser, in RAM."""
    with _clips_lock:
        items = list(_clips.values())
    return {"clips": len(items), "frames": sum(len(item.cache) for item in items), "mb": sum(item.bytes for item in items) / 2 ** 20}


def has_frame_images(frames_dir: str | Path) -> bool:
    try:
        with os.scandir(frames_dir) as entries:
            return any(Path(entry.name).suffix.lower() in {".jpg", ".jpeg", ".png"} for entry in entries)
    except OSError:
        return False

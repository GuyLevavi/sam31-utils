"""label_ui_kit: clicks while a propagation runs.

A propagation holds SAM from its first frame to its last. A click only needs SAM for about one frame, so it is handed to
the tracking thread, which runs it between two frames. SAM still does one thing at a time and nothing is loaded twice."""
import threading
import time
from collections import deque
from concurrent.futures import Future
from typing import Any, Callable

WAIT_SECONDS = 60  # for the frame SAM is on, or for trackers being set up


class _Ended(Exception):
    """The propagation ended before the call had its turn."""


class GuestCalls:
    def __init__(self, inference_lock: Any):
        self._inference_lock = inference_lock
        self._lock = threading.Lock()
        self._waiting: deque[tuple[Callable[[], Any], Future]] = deque()
        self._open = False

    def call(self, function: Callable[[], Any]) -> Any:
        """Run it now if SAM is free, else between two frames of the propagation that holds it."""
        deadline = time.monotonic() + WAIT_SECONDS
        while True:
            if self._inference_lock.acquire(blocking=False):
                try:
                    return function()
                finally:
                    self._inference_lock.release()
            with self._lock:
                future = Future() if self._open else None
                if future:
                    self._waiting.append((function, future))
            if future:
                try:
                    return future.result()
                except _Ended:
                    continue
            if time.monotonic() > deadline:
                raise RuntimeError('SAM is busy with something else. Try again in a moment.')
            time.sleep(0.02)

    @property
    def tracking(self) -> bool:
        return self._open

    def __enter__(self) -> 'GuestCalls':
        with self._lock:
            self._open = True
        return self

    def serve(self) -> None:
        """Called by the propagation between two frames."""
        while self._waiting:
            with self._lock:
                function, future = self._waiting.popleft()
            try:
                future.set_result(function())
            except Exception as exc:  # the click fails, not the propagation
                future.set_exception(exc)

    def __exit__(self, *_: Any) -> None:
        with self._lock:
            self._open = False
            left = list(self._waiting)
            self._waiting.clear()
        for _function, future in left:
            future.set_exception(_Ended())
